import CoreML
import CommonCrypto
import Foundation
import Darwin
import CoreVideo
import IOSurface

// Chrome owns the process lifetime via a native messaging port. Only session
// setup travels over stdio. Raw tensors use a capability-authenticated loopback socket.
struct Setup: Decodable {
    let model: String; let width: Int; let height: Int; let digest: String
    /// Largest output message in bytes. Without it each output is a single message.
    let chunk: Int?
}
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
/// One FP16 NCHW tensor on an IOSurface, which the Neural Engine reads and writes in place.
final class Tensor {
    let array: MLMultiArray
    let count: Int
    private let row: Int
    init(_ c: Int, _ w: Int, _ h: Int) throws {
        var buf: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]
        guard CVPixelBufferCreate(nil, w, h*c, kCVPixelFormatType_OneComponent16Half,
                                  attrs as CFDictionary, &buf) == kCVReturnSuccess, let pb = buf
        else { throw HostError("Cannot allocate tensor") }
        array = MLMultiArray(pixelBuffer: pb, shape: [1,c,h,w].map { NSNumber(value: $0) })
        count = 2*c*w*h
        row = 2*w
    }
    /// Contiguous spans of the tensor in wire order. Rows are padded for some widths.
    private func spans(_ base: UnsafeMutableRawPointer, _ strides: [Int]) -> [UnsafeMutableRawBufferPointer] {
        let line = strides[2] * 2
        if line == row { return [UnsafeMutableRawBufferPointer(start: base, count: count)] }
        return (0..<(count / row)).map { UnsafeMutableRawBufferPointer(start: base + $0*line, count: row) }
    }
    func fill(_ body: ([UnsafeMutableRawBufferPointer]) throws -> Void) rethrows {
        try array.withUnsafeMutableBytes { raw, strides in try body(spans(raw.baseAddress!, strides)) }
    }
    func read(_ body: ([UnsafeMutableRawBufferPointer]) throws -> Void) rethrows {
        let strides = array.strides.map(\.intValue)
        try array.withUnsafeBytes { raw in try body(spans(UnsafeMutableRawPointer(mutating: raw.baseAddress!), strides)) }
    }
}
/// The tensors of one connection. Each has at most one frame outstanding, so a frame can arrive
/// or leave on one connection while the Neural Engine works on another.
final class Slot {
    let input: Tensor, output: Tensor
    let provider: MLFeatureProvider
    let options = MLPredictionOptions()
    init(_ s: Setup) throws {
        input = try Tensor(12, s.width, s.height)
        output = try Tensor(s.model.hasSuffix("medium") ? 32 : 16, s.width, s.height)
        provider = try MLDictionaryFeatureProvider(dictionary: ["x0": MLFeatureValue(multiArray: input.array)])
        options.outputBackings = ["d3": output.array]
    }
}
final class Engine {
    let model: MLModel
    let setup: Setup
    private let queue = DispatchQueue(label: "vsr.coreml", qos: .userInteractive)
    init(_ s: Setup) throws {
        guard ["low","medium","streaming-low","streaming-medium","highbitrate-low","highbitrate-medium"].contains(s.model),
              s.digest.count == 64, s.digest.allSatisfy({ $0.isHexDigit }), (16...2048).contains(s.width),
              (16...1200).contains(s.height), s.chunk ?? 65536 >= 65536 else { throw HostError("bad configuration") }
        let file = "\(s.model)_\(s.width)x\(s.height)_\(s.digest).mlmodelc"
        let url = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().appendingPathComponent(file)
        guard FileManager.default.fileExists(atPath: url.path) else { throw HostError("model not installed") }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        model = try MLModel(contentsOf: url, configuration: config)
        setup = s
    }
    /// Only the prediction itself is serialised. Socket reads and writes stay outside.
    func predict(_ slot: Slot) throws {
        try queue.sync {
            try autoreleasepool {
                let result = try model.prediction(from: slot.provider, options: slot.options)
                guard result.featureValue(for: "d3")?.multiArrayValue === slot.output.array
                else { throw HostError("output backing not used") }
            }
        }
    }
}

// The server half of RFC 6455 for binary messages, on a blocking socket. Payloads move straight
// between the socket and the tensors.
final class Socket {
    static let maxHeader = 4096
    private let fd: Int32
    /// Limits all reads together until the client is authenticated, so that a slow one cannot
    /// hold its connection.
    var deadline: DispatchTime?
    init(_ fd: Int32) { self.fd = fd }
    deinit { close(fd) }

    func option(_ level: Int32, _ name: Int32, _ value: Int32) {
        var v = value
        setsockopt(fd, level, name, &v, socklen_t(MemoryLayout<Int32>.size))
    }
    private func readSome(_ p: UnsafeMutableRawPointer, _ n: Int) throws -> Int {
        while true {
            if let deadline {
                let now = DispatchTime.now().uptimeNanoseconds
                let left = deadline.uptimeNanoseconds > now ? (deadline.uptimeNanoseconds - now) / 1_000_000 : 0
                var event = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                let ready = poll(&event, 1, Int32(left))
                if ready < 0 && errno == EINTR { continue }
                guard ready > 0 else { throw HostError("timeout") }
            }
            let got = Darwin.read(fd, p, n)
            if got > 0 { return got }
            if got < 0 && errno == EINTR { continue }
            throw HostError("closed")
        }
    }
    private func readExact(_ p: UnsafeMutableRawPointer, _ n: Int) throws {
        var done = 0
        while done < n { done += try readSome(p + done, n - done) }
    }
    private func bytes(_ n: Int) throws -> [UInt8] {
        var b = [UInt8](repeating: 0, count: n)
        try b.withUnsafeMutableBytes { try readExact($0.baseAddress!, n) }
        return b
    }
    /// Writes header and payload together. Batches rows of a padded tensor.
    private func write(_ spans: [UnsafeMutableRawBufferPointer]) throws {
        var vecs = spans.map { iovec(iov_base: $0.baseAddress, iov_len: $0.count) }
        var first = 0
        while first < vecs.count {
            let sent = vecs.withUnsafeMutableBufferPointer {
                writev(fd, $0.baseAddress! + first, Int32(min($0.count - first, 512)))
            }
            if sent < 0 && errno == EINTR { continue }
            guard sent > 0 else { throw HostError("closed") }
            var left = sent
            while first < vecs.count && left >= vecs[first].iov_len { left -= vecs[first].iov_len; first += 1 }
            if left > 0 { vecs[first].iov_base += left; vecs[first].iov_len -= left }
        }
    }
    func send(opcode: UInt8 = 2, _ payload: [UnsafeMutableRawBufferPointer]) throws {
        let n = payload.reduce(0) { $0 + $1.count }
        var header: [UInt8] = [0x80 | opcode]
        if n < 126 { header.append(UInt8(n)) }
        else if n < 65536 { header += [126, UInt8(n >> 8), UInt8(n & 255)] }
        else { header += [127] + (0..<8).map { UInt8(truncatingIfNeeded: n >> (56 - 8*$0)) } }
        try header.withUnsafeMutableBytes { try write([$0] + payload) }
    }
    func send(opcode: UInt8 = 2, _ payload: [UInt8]) throws {
        var copy = payload
        try copy.withUnsafeMutableBytes { try send(opcode: opcode, $0.count > 0 ? [$0] : []) }
    }

    /// Answers the opening handshake. No subprotocol or extension is negotiated.
    func handshake() throws {
        var text = [UInt8]()
        while !text.suffix(4).elementsEqual([13, 10, 13, 10]) {
            guard text.count < Socket.maxHeader else { throw HostError("bad handshake") }
            text += try bytes(1)
        }
        let lines = String(decoding: text, as: UTF8.self).components(separatedBy: "\r\n")
        var fields = [String: String]()
        for line in lines.dropFirst() {
            guard let colon = line.firstIndex(of: ":") else { continue }
            fields[line[..<colon].lowercased()] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        guard lines[0] == "GET / HTTP/1.1", fields["upgrade"]?.lowercased() == "websocket",
              fields["sec-websocket-version"] == "13", let key = fields["sec-websocket-key"] else { throw HostError("bad handshake") }
        let source = Array((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").utf8)
        var digest = [UInt8](repeating: 0, count: Int(CC_SHA1_DIGEST_LENGTH))
        CC_SHA1(source, CC_LONG(source.count), &digest)
        var answer = Array(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n" +
            "Sec-WebSocket-Accept: \(Data(digest).base64EncodedString())\r\n\r\n").utf8)
        try answer.withUnsafeMutableBytes { try write([$0]) }
    }

    /// Receives one message of exactly the size of `spans`, unmasking it in place. The token
    /// arrives as text (opcode 1), tensors as binary (opcode 2).
    func receive(opcode expected: UInt8 = 2, into spans: [UnsafeMutableRawBufferPointer]) throws {
        let total = spans.reduce(0) { $0 + $1.count }
        var span = 0, offset = 0, done = 0
        var started = false
        while true {
            let h = try bytes(2)
            let opcode = h[0] & 15
            var length = Int(h[1] & 127)
            // Clients must mask, and no extension that would use a reserved bit was accepted.
            guard h[0] & 0x70 == 0, h[1] & 128 != 0 else { throw HostError("bad frame") }
            if length >= 126 {
                let ext = try bytes(length == 126 ? 2 : 8)
                guard ext.count == 2 || ext[0] < 128 else { throw HostError("bad frame") }
                length = ext.reduce(0) { $0 << 8 | Int($1) }
            }
            let mask = try bytes(4)
            if opcode >= 8 {
                guard h[0] & 128 != 0, length < 126 else { throw HostError("bad frame") }
                var body = try bytes(length)
                for i in body.indices { body[i] ^= mask[i & 3] }
                if opcode == 9 { try send(opcode: 10, body) }
                else if opcode == 8 { try? send(opcode: 8, Array(body.prefix(2))); throw HostError("closed") }
                continue
            }
            guard opcode == (started ? 0 : expected), length <= total - done else { throw HostError("bad frame") }
            started = true
            done += length
            var phase = 0
            while length > 0 {
                if offset == spans[span].count { span += 1; offset = 0 }
                // Chunks stay within the L2 cache between the copy from the kernel and the unmask.
                let p = spans[span].baseAddress! + offset
                let got = try readSome(p, min(length, spans[span].count - offset, 1 << 19))
                unmask(p, got, mask, phase)
                phase = (phase + got) & 3
                offset += got
                length -= got
            }
            if h[0] & 128 != 0 {
                guard done == total else { throw HostError("bad frame") }
                return
            }
        }
    }
}
func unmask(_ p: UnsafeMutableRawPointer, _ n: Int, _ mask: [UInt8], _ phase: Int) {
    var key: UInt32 = 0
    for i in 0..<4 { key |= UInt32(mask[(phase + i) & 3]) << (8*i) }
    let wide = SIMD16<UInt32>(repeating: key)
    var i = 0
    while i + 64 <= n {
        let v = p.loadUnaligned(fromByteOffset: i, as: SIMD16<UInt32>.self)
        p.storeBytes(of: v ^ wide, toByteOffset: i, as: SIMD16<UInt32>.self)
        i += 64
    }
    while i < n {
        p.storeBytes(of: p.load(fromByteOffset: i, as: UInt8.self) ^ UInt8(truncatingIfNeeded: key >> (8*(i & 3))),
                     toByteOffset: i, as: UInt8.self)
        i += 1
    }
}

/// Divides a tensor into consecutive messages of at most `limit` bytes.
func split(_ spans: [UnsafeMutableRawBufferPointer], _ limit: Int) -> [[UnsafeMutableRawBufferPointer]] {
    var parts: [[UnsafeMutableRawBufferPointer]] = [[]]
    var room = limit
    for span in spans {
        var rest = span[...]
        while !rest.isEmpty {
            if room == 0 { parts.append([]); room = limit }
            let piece = rest.prefix(room)
            parts[parts.count - 1].append(UnsafeMutableRawBufferPointer(rebasing: piece))
            rest = rest.dropFirst(piece.count)
            room -= piece.count
        }
    }
    return parts
}

let token = UUID().uuidString + UUID().uuidString
let clients = DispatchSemaphore(value: 6)
func serve(_ socket: Socket, _ engine: Engine) throws {
    socket.option(IPPROTO_TCP, TCP_NODELAY, 1)
    socket.option(SOL_SOCKET, SO_NOSIGPIPE, 1)
    socket.option(SOL_SOCKET, SO_SNDBUF, 4 << 20)
    socket.option(SOL_SOCKET, SO_RCVBUF, 4 << 20)
    socket.deadline = .now() + 4
    try socket.handshake()
    var given = [UInt8](repeating: 0, count: token.utf8.count)
    try given.withUnsafeMutableBytes { try socket.receive(opcode: 1, into: [$0]) }
    guard given.elementsEqual(token.utf8) else { throw HostError("bad token") }
    socket.deadline = nil
    let slot = try Slot(engine.setup)
    try socket.send([1])
    while true {
        try slot.input.fill { try socket.receive(into: $0) }
        try engine.predict(slot)
        try slot.output.read { spans in
            for part in split(spans, engine.setup.chunk ?? .max) { try socket.send(part) }
        }
    }
}
func start(_ engine: Engine) throws {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    var address = sockaddr_in()
    address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    address.sin_family = sa_family_t(AF_INET)
    address.sin_addr.s_addr = inet_addr("127.0.0.1")
    var size = socklen_t(MemoryLayout<sockaddr_in>.size)
    let bound = withUnsafeMutablePointer(to: &address) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            fd >= 0 && bind(fd, $0, size) == 0 && listen(fd, 8) == 0 && getsockname(fd, $0, &size) == 0
        }
    }
    guard bound else { throw HostError("Cannot listen") }
    let port = Int(UInt16(bigEndian: address.sin_port))
    let acceptor = Thread {
        while true {
            let client = accept(fd, nil, nil)
            if client < 0 { if errno == EINTR || errno == ECONNABORTED { continue }; exit(1) }
            let socket = Socket(client)
            guard clients.wait(timeout: .now()) == .success else { continue }
            let worker = Thread {
                try? serve(socket, engine)
                clients.signal()
            }
            worker.qualityOfService = .userInteractive
            worker.start()
        }
    }
    acceptor.start()
    reply(["port": port, "token": token])
}
do {
    let length = Int(try exact(4).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) })
    guard length > 0 && length < 1024 else { exit(1) }
    let setup = try JSONDecoder().decode(Setup.self, from: exact(length))
    let engine = try Engine(setup)
    if CommandLine.arguments.contains("--bench") {
        let slot = try Slot(setup)
        slot.input.fill { for s in $0 { memset(s.baseAddress!, 52, s.count) } }
        var times = [Double]()
        for i in 0..<45 {
            let t = DispatchTime.now().uptimeNanoseconds
            try engine.predict(slot)
            if i >= 5 { times.append(Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6) }
        }
        print("Core ML median", times.sorted()[20], "p95", times.sorted()[37])
    } else {
        try start(engine)
        // Chrome closes stdin when the port disconnects.
        _ = FileHandle.standardInput.readData(ofLength: 1)
    }
} catch {
    reply(["error": (error as? HostError)?.message ?? "Core ML initialization failed"])
    exit(1)
}
