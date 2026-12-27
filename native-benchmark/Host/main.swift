import CoreML
import Foundation
import Network
import Darwin
import CoreVideo
import IOSurface

// Chrome owns the process lifetime via a native messaging port. Only session
// setup travels over stdio. Raw tensors use a capability-authenticated loopback socket.
struct Setup: Decodable { let model: String; let width: Int; let height: Int; let digest: String }
struct HostError: Error { let message: String; init(_ s: String) { message = s } }
func exact(_ n: Int) throws -> Data {
    var result = Data()
    while result.count < n {
        let d = FileHandle.standardInput.readData(ofLength: n - result.count)
        if d.isEmpty { throw HostError("eof") }
        result.append(d)
    }
    return result
}
func reply(_ body: [String: Any]) {
    let data = try! JSONSerialization.data(withJSONObject: body)
    var len = UInt32(data.count).littleEndian
    FileHandle.standardOutput.write(Data(bytes: &len, count: 4) + data)
}
final class Tensor {
    let pixel: CVPixelBuffer
    let array: MLMultiArray
    let bytes: UnsafeMutableRawPointer
    let count: Int
    init(_ c: Int, _ w: Int, _ h: Int) throws {
        var buf: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]
        guard CVPixelBufferCreate(nil, w, h*c, kCVPixelFormatType_OneComponent16Half,
                                  attrs as CFDictionary, &buf) == kCVReturnSuccess, let pb = buf,
              let surface = CVPixelBufferGetIOSurface(pb)?.takeUnretainedValue()
        else { throw HostError("Cannot allocate tensor") }
        pixel = pb
        array = MLMultiArray(pixelBuffer: pb, shape: [1,c,h,w].map { NSNumber(value: $0) })
        bytes = IOSurfaceGetBaseAddress(surface)
        count = 2*c*w*h
    }
}
final class Engine {
    let model: MLModel
    let input: Tensor
    let outputs: [Tensor]
    var next = 0
    let free = DispatchSemaphore(value: 3)
    let provider: MLFeatureProvider
    let options = MLPredictionOptions()
    let inBytes: Int, outBytes: Int
    init(_ s: Setup) throws {
        guard ["low","medium","streaming-low","streaming-medium","highbitrate-low","highbitrate-medium"].contains(s.model),
              s.digest.count == 64, s.digest.allSatisfy({ $0.isHexDigit }), (16...2048).contains(s.width),
              (16...1200).contains(s.height) else { throw HostError("bad configuration") }
        let file = "\(s.model)_\(s.width)x\(s.height)_\(s.digest).mlmodelc"
        let url = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().appendingPathComponent(file)
        guard FileManager.default.fileExists(atPath: url.path) else { throw HostError("model not installed") }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        model = try MLModel(contentsOf: url, configuration: config)
        input = try Tensor(12, s.width, s.height)
        outputs = try (0..<3).map { _ in try Tensor(s.model.hasSuffix("medium") ? 32 : 16, s.width, s.height) }
        inBytes = input.count
        outBytes = outputs[0].count
        provider = try MLDictionaryFeatureProvider(dictionary: ["x0": MLFeatureValue(multiArray: input.array)])
    }
    func predict(_ data: Data) throws -> Data {
        guard data.count == inBytes else { throw HostError("invalid frame") }
        let output = outputs[next]
        next = (next + 1) % outputs.count
        func copyIn(_ p: UnsafeRawPointer) {
            let line = input.array.strides[2].intValue * 2
            let row = input.array.shape[3].intValue * 2
            if line == row { memcpy(input.bytes, p, inBytes) }
            else { for y in 0..<(inBytes / row) { memcpy(input.bytes + y*line, p + y*row, row) } }
        }
        data.withUnsafeBytes { copyIn($0.baseAddress!) }
        options.outputBackings = ["d3": output.array]
        let result = try model.prediction(from: provider, options: options)
        guard let y = result.featureValue(for: "d3")?.multiArrayValue, y.count*2 == outBytes,
              y.dataType == .float16 else { throw HostError("invalid output") }
        return y.withUnsafeBytes { raw in
            let line = y.strides[2].intValue * 2
            let row = y.shape[3].intValue * 2
            if line == row { return Data(bytes: raw.baseAddress!, count: outBytes) }
            var packed = Data(count: outBytes)
            packed.withUnsafeMutableBytes { (dest: UnsafeMutableRawBufferPointer) in
                for r in 0..<(outBytes/row) { memcpy(dest.baseAddress! + r*row, raw.baseAddress! + r*line, row) }
            }
            return packed
        }
    }
}
let io = DispatchQueue(label: "vsr.io", qos: .userInteractive)
let infer = DispatchQueue(label: "vsr.coreml", qos: .userInteractive)
let token = UUID().uuidString + UUID().uuidString
var clients = 0
func send(_ c: NWConnection, _ data: Data, next: @escaping () -> Void) {
    let meta = NWProtocolWebSocket.Metadata(opcode: .binary)
    let context = NWConnection.ContentContext(identifier: "tensor", metadata: [meta])
    c.send(content: data, contentContext: context, isComplete: true, completion: .contentProcessed { err in
        if err != nil { c.cancel() } else { next() }
    })
}
func receive(_ c: NWConnection, _ engine: Engine) {
    c.receiveMessage { data, _, complete, error in
        guard error == nil, complete, let data, data.count == engine.inBytes else { c.cancel(); return }
        infer.async {
            autoreleasepool {
                do {
                    let result = try engine.predict(data)
                    send(c, result) { receive(c, engine) }
                } catch { c.cancel() }
            }
        }
    }
}
func start(_ engine: Engine) throws -> NWListener {
    let tcp = NWProtocolTCP.Options()
    tcp.noDelay = true
    let params = NWParameters(tls: nil, tcp: tcp)
    params.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
    let ws = NWProtocolWebSocket.Options()
    ws.maximumMessageSize = engine.inBytes
    ws.autoReplyPing = true
    params.defaultProtocolStack.applicationProtocols.insert(ws, at: 0)
    let server = try NWListener(using: params)
    server.stateUpdateHandler = { state in
        switch state {
        case .ready: reply(["port": Int(server.port!.rawValue), "token": token])
        case .failed: exit(1)
        default: break
        }
    }
    server.newConnectionHandler = { c in
        guard clients < 6 else { c.cancel(); return }
        clients += 1
        var accepted = false
        c.stateUpdateHandler = { state in
            switch state {
            case .failed: c.cancel()
            case .cancelled: clients -= 1
            default: break
            }
        }
        c.start(queue: io)
        io.asyncAfter(deadline: .now() + 4) { if !accepted { c.cancel() } }
        c.receiveMessage { data, _, done, error in
            guard done, error == nil, data == Data(token.utf8) else { c.cancel(); return }
            accepted = true
            send(c, Data([1])) { receive(c, engine) }
        }
    }
    server.start(queue: io)
    return server
}
do {
    let length = Int(try exact(4).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) })
    guard length > 0 && length < 1024 else { exit(1) }
    let setup = try JSONDecoder().decode(Setup.self, from: exact(length))
    let engine = try Engine(setup)
    if CommandLine.arguments.contains("--bench") {
        let x = Data(repeating: 52, count: engine.inBytes)
        var times = [Double]()
        for i in 0..<45 {
            let t = DispatchTime.now().uptimeNanoseconds
            _ = try autoreleasepool { try engine.predict(x) }
            if i >= 5 { times.append(Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6) }
        }
        print("Core ML + input/output copies median", times.sorted()[20], "p95", times.sorted()[37])
    } else {
        let listener = try start(engine)
        withExtendedLifetime(listener) { _ = FileHandle.standardInput.readData(ofLength: 1) }
    }
} catch {
    reply(["error": (error as? HostError)?.message ?? "Core ML initialization failed"])
    exit(1)
}
