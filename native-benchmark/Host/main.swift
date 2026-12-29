import CoreML
import CommonCrypto
import Foundation
import Darwin
import CoreVideo
import IOSurface

// Chrome owns the process lifetime via a native messaging port. Only session
// setup travels over stdio. Raw tensors use a capability-authenticated loopback socket.
struct Part: Decodable { let model: String; let width: Int; let height: Int; let digest: String }
struct Setup: Decodable {
    /// Version of the messages between extension and host. Change it together with HOST_PROTOCOL in
    /// extension/src/pipeline/ane_backend.ts, so that an old build of one is refused by the other.
    static let version = 2
    let version: Int?
    /// Networks that every frame may use, in the order they run. The first one is required.
    let parts: [Part]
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
    // Chrome closes the pipe when it no longer needs the host.
    do { try FileHandle.standardOutput.write(contentsOf: Data(bytes: &len, count: 4) + data) } catch { exit(0) }
}
/// One NCHW tensor on an IOSurface, which the Neural Engine reads and writes in place.
final class Tensor {
    let array: MLMultiArray
    let count: Int
    private let row: Int
    private let size: Int
    init(_ constraint: MLMultiArrayConstraint) throws {
        let shape = constraint.shape.map(\.intValue)
        let wide = constraint.dataType == .float16
        guard shape.count == 4, wide || constraint.dataType == .int8 else { throw HostError("unexpected tensor") }
        size = wide ? 2 : 1
        row = size * shape[3]
        count = row * shape[0] * shape[1] * shape[2]
        var buf: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]
        guard CVPixelBufferCreate(nil, shape[3], count / row, wide ? kCVPixelFormatType_OneComponent16Half : kCVPixelFormatType_OneComponent8,
                                  attrs as CFDictionary, &buf) == kCVReturnSuccess, let pb = buf
        else { throw HostError("Cannot allocate tensor") }
        array = MLMultiArray(pixelBuffer: pb, shape: constraint.shape)
    }
    /// Contiguous spans of the tensor in wire order. Rows are padded for some widths.
    private func spans(_ base: UnsafeMutableRawPointer, _ strides: [Int]) -> [UnsafeMutableRawBufferPointer] {
        let line = strides[2] * size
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
/// One Core ML network and the size it was exported for.
final class Network {
    /// Part of every model file name. Change it together with FORMAT in tools/export_host.py.
    static let format = "c3"
    /// With the suffix -fp16 the network runs in FP16 instead of 8 bits.
    static let vsr: Set = ["low", "medium", "streaming-low", "streaming-medium", "highbitrate-low", "highbitrate-medium", "high"]
    /// One instance per lane of the engine, because a synchronous prediction is not thread safe.
    private var models: [MLModel]
    private let lock = NSLock()
    let url: URL
    let description: MLModelDescription
    let width: Int, height: Int
    /// Time of one prediction. The extension uses it to see how much work fits between two frames.
    var milliseconds: Double { lock.withLock { time } }
    private var time = 0.0
    let inputs: [String], outputs: [String]

    /// A source may be padded up to the size of a VSR network, so the smallest one that contains it
    /// will do. The other networks take resampled pictures of one exact size.
    init(_ part: Part) throws {
        let padded = Network.vsr.contains(part.model.hasSuffix("-fp16") ? String(part.model.dropLast(5)) : part.model)
        guard padded || part.model == "deband" || part.model == "flow",
              part.digest.count == 64, part.digest.allSatisfy(\.isHexDigit),
              (16...4096).contains(part.width), (16...4096).contains(part.height) else { throw HostError("bad configuration") }
        let directory = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
        let prefix = "\(Network.format)-\(part.model)_", suffix = "_\(part.digest).mlmodelc"
        let sizes = try FileManager.default.contentsOfDirectory(atPath: directory.path).compactMap { name -> (Int, Int)? in
            guard name.hasPrefix(prefix), name.hasSuffix(suffix) else { return nil }
            let size = name.dropFirst(prefix.count).dropLast(suffix.count).split(separator: "x").compactMap { Int($0) }
            guard size.count == 2 else { return nil }
            let fits = padded ? size[0] >= part.width && size[1] >= part.height : size == [part.width, part.height]
            return fits ? (size[0], size[1]) : nil
        }
        guard let best = sizes.min(by: { $0.0 * $0.1 < $1.0 * $1.1 }) else { throw HostError("model not installed") }
        (width, height) = best
        url = directory.appendingPathComponent("\(prefix)\(width)x\(height)\(suffix)")
        models = try Network.load(url, .default)
        description = models[0].modelDescription
        // Larger tensors come first on the wire.
        func order(_ features: [String: MLFeatureDescription]) -> [String] {
            func count(_ name: String) -> Int { features[name]?.multiArrayConstraint?.shape.reduce(1) { $0 * $1.intValue } ?? 0 }
            return features.keys.sorted { count($0) > count($1) }
        }
        inputs = order(description.inputDescriptionsByName)
        outputs = order(description.outputDescriptionsByName)
        time = try warm(models)
    }
    /// Changes to the specialization for fast predictions, which returns the same bytes in 10 to 40 %
    /// less time. The system needs up to 15 s per network to create it once, see `--prepare`. Frames
    /// may run meanwhile, because this predicts on tensors of its own.
    func accelerate() throws {
        let fast = try Network.load(url, .fastPrediction)
        let best = try warm(fast)
        lock.withLock { models = fast; time = min(time, best) }
    }
    func model(_ lane: Int) -> MLModel { lock.withLock { models[lane] } }

    static func load(_ url: URL, _ strategy: MLOptimizationHints.SpecializationStrategy) throws -> [MLModel] {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        config.optimizationHints.specializationStrategy = strategy
        return try (0..<Engine.lanes).map { _ in try MLModel(contentsOf: url, configuration: config) }
    }
    /// The first predictions are slow. Runs them before the first video frame and returns the time of the fastest.
    private func warm(_ models: [MLModel]) throws -> Double {
        let slot = try Slot(self)
        for tensor in slot.inputs { tensor.fill { for s in $0 { memset(s.baseAddress!, 0, s.count) } } }
        return try models.flatMap { Array(repeating: $0, count: 4) }.map { model in
            let start = DispatchTime.now().uptimeNanoseconds
            try autoreleasepool { _ = try model.prediction(from: slot.provider, options: slot.options) }
            return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        }.min()!
    }
}
/// The tensors of one network on one connection. A connection has at most one frame outstanding, so
/// a frame can arrive or leave on it while the Neural Engine works on another.
final class Slot {
    let network: Network
    let inputs: [Tensor], outputs: [Tensor]
    let provider: MLFeatureProvider
    let options = MLPredictionOptions()
    init(_ network: Network) throws {
        self.network = network
        let description = network.description
        func tensors(_ names: [String], _ features: [String: MLFeatureDescription]) throws -> [Tensor] {
            try names.map {
                guard let constraint = features[$0]?.multiArrayConstraint else { throw HostError("unexpected tensor") }
                return try Tensor(constraint)
            }
        }
        inputs = try tensors(network.inputs, description.inputDescriptionsByName)
        outputs = try tensors(network.outputs, description.outputDescriptionsByName)
        provider = try MLDictionaryFeatureProvider(dictionary: Dictionary(uniqueKeysWithValues:
            zip(network.inputs, inputs.map { MLFeatureValue(multiArray: $0.array) })))
        options.outputBackings = Dictionary(uniqueKeysWithValues: zip(network.outputs, outputs.map(\.array)))
    }
}
final class Engine {
    /// A frame message starts with this many bytes. Byte i is 1 if the frame uses part i.
    static let header = 256
    /// nil for an optional network that is not installed.
    let networks: [Network?]
    let chunk: Int
    /// Predictions given to Core ML at once: one runs and one waits, so that the Neural Engine has no
    /// pause between them. A third one gains nothing.
    static let lanes = 2
    private final class Job {
        let slot: Slot
        let ready: (Slot) throws -> Void
        let finished = DispatchSemaphore(value: 0)
        var error: Error?
        init(_ slot: Slot, _ ready: @escaping (Slot) throws -> Void) { self.slot = slot; self.ready = ready }
    }
    private var jobs: [Job] = []
    private let lock = NSLock()
    private let pending = DispatchSemaphore(value: 0)
    /// Held by the lane that takes the next job until it has submitted it.
    private let turn = NSLock()
    private var submitted: UInt64 = 0
    init(_ s: Setup) throws {
        guard s.version == Setup.version else { throw HostError("host and extension differ, rebuild both") }
        guard (1...3).contains(s.parts.count), s.chunk ?? 65536 >= 65536 else { throw HostError("bad configuration") }
        chunk = s.chunk ?? .max
        networks = try s.parts.enumerated().map { i, part in
            do { return try Network(part) } catch { if i == 0 { throw error }; return nil }
        }
        // Specializations that the system has cached load at once. Others arrive while frames already run.
        let accelerated = DispatchGroup()
        let networks = networks
        // Not at a lower priority: the system compiles for one client at a time, so a compilation that
        // gets no CPU would hold up every other load.
        DispatchQueue.global(qos: .userInitiated).async(group: accelerated) {
            for case let network? in networks { try? network.accelerate() }
        }
        _ = accelerated.wait(timeout: .now() + 1)
        for lane in 0..<Engine.lanes {
            let thread = Thread { [unowned self] in serve(lane) }
            thread.qualityOfService = .userInteractive
            thread.start()
        }
    }
    /// Submits jobs in order. The engine lives as long as the process.
    private func serve(_ lane: Int) {
        while true {
            turn.lock()
            pending.wait()
            let job = lock.withLock { jobs.removeFirst() }
            do {
                try job.ready(job.slot)
                // Two predictions submitted at the same moment could run in either order.
                let next = submitted + 1_000_000, now = DispatchTime.now().uptimeNanoseconds
                if next > now { usleep(UInt32((next - now) / 1000)) }
                submitted = DispatchTime.now().uptimeNanoseconds
                turn.unlock()
            } catch {
                turn.unlock()
                job.error = error
                job.finished.signal()
                continue
            }
            do { try predict(job.slot, lane) } catch { job.error = error }
            job.finished.signal()
        }
    }
    func slots() throws -> [Slot?] { try networks.map { try $0.map(Slot.init) } }
    /// Runs the networks of one frame without another frame in between. If two frames took turns,
    /// both would end together and the Neural Engine would wait for the next one to arrive. Calls
    /// `ready`, which waits for the input of a network, and `done` in the order of the networks.
    /// Socket reads and writes stay outside.
    func run(_ slots: [Slot], ready: @escaping (Slot) throws -> Void, done: (Slot) -> Void) throws {
        let frame = slots.map { Job($0, ready) }
        lock.withLock { jobs += frame }
        for _ in frame { pending.signal() }
        var failure: Error?
        for job in frame {
            job.finished.wait()
            failure = failure ?? job.error
            if failure == nil { done(job.slot) }
        }
        if let failure { throw failure }
    }
    func predict(_ slot: Slot, _ lane: Int = 0) throws {
        try autoreleasepool {
            let result = try slot.network.model(lane).prediction(from: slot.provider, options: slot.options)
            for (name, tensor) in zip(slot.network.outputs, slot.outputs) {
                guard result.featureValue(for: name)?.multiArrayValue === tensor.array
                else { throw HostError("output backing not used") }
            }
        }
    }
}
// The server half of RFC 6455 for binary messages, on a blocking socket. Payloads move straight
// between the socket and the tensors.
final class Socket {
    static let maxHeader = 4096
    private let writing = NSLock()
    /// What is still to come of the current frame from the client, and how to unmask it.
    private var left = 0, phase = 0, mask = [UInt8](repeating: 0, count: 4)
    private let fd: Int32
    /// Limits all reads together until the client is authenticated, so that a slow one cannot
    /// hold its connection.
    var deadline: DispatchTime?
    init(_ fd: Int32) { self.fd = fd }
    deinit { close(fd) }
    func shut() { shutdown(fd, SHUT_RDWR) }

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
        // A pong may meet an output.
        writing.lock()
        defer { writing.unlock() }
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

    /// Receives the token, which arrives as text.
    func authenticate() throws {
        try nextFrame(1)
        guard left == token.utf8.count else { throw HostError("bad token") }
        var text = [UInt8](repeating: 0, count: left)
        try text.withUnsafeMutableBytes { try receive(into: $0) }
        guard text.elementsEqual(token.utf8) else { throw HostError("bad token") }
    }
    /// Fills `span` with the payload of the next binary messages, unmasking it in place. The client
    /// may divide a frame into messages as it likes.
    func receive(into span: UnsafeMutableRawBufferPointer) throws {
        var offset = 0
        while offset < span.count {
            if left == 0 { try nextFrame(2); continue }
            // Chunks stay within the L2 cache between the copy from the kernel and the unmask.
            let p = span.baseAddress! + offset
            let got = try readSome(p, min(left, span.count - offset, 1 << 19))
            unmask(p, got, mask, phase)
            phase = (phase + got) & 3
            offset += got
            left -= got
        }
    }
    /// A frame of tensors ends with a message.
    func endOfFrame() throws { guard left == 0 else { throw HostError("bad frame") } }
    /// Reads up to the payload of the next data frame.
    private func nextFrame(_ expected: UInt8) throws {
        while left == 0 {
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
            mask = try bytes(4)
            if opcode >= 8 {
                guard h[0] & 128 != 0, length < 126 else { throw HostError("bad frame") }
                var body = try bytes(length)
                for i in body.indices { body[i] ^= mask[i & 3] }
                if opcode == 9 { try send(opcode: 10, body) }
                else if opcode == 8 { try? send(opcode: 8, Array(body.prefix(2))); throw HostError("closed") }
                continue
            }
            guard opcode == (continued ? 0 : expected) else { throw HostError("bad frame") }
            continued = h[0] & 128 == 0
            (left, phase) = (length, 0)
        }
    }
    /// The next data frame continues a fragmented message.
    private var continued = false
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

/// Codes the residual (pack.h) and sends it. Each segment of the tensor is one message.
final class Coder {
    /// The extension knows this size, see CODED_SEGMENT in pipeline/ane_backend.ts.
    static let segment = 1 << 19
    private let helper = DispatchQueue(label: "vsr.code", qos: .userInteractive)
    private let stride = pack_bound(segment)
    private let buffer: UnsafeMutableRawPointer
    private let sizes: UnsafeMutablePointer<Int>
    init(_ bytes: Int) {
        let count = (bytes + Coder.segment - 1) / Coder.segment
        buffer = .allocate(byteCount: count * stride, alignment: 16)
        sizes = .allocate(capacity: count)
    }
    deinit { buffer.deallocate(); sizes.deallocate() }

    func send(_ spans: [UnsafeMutableRawBufferPointer], to socket: Socket) throws {
        let total = spans.reduce(0) { $0 + $1.count }, row = spans[0].count
        let count = (total + Coder.segment - 1) / Coder.segment
        func code(_ i: Int) {
            let n = min(Coder.segment, total - i * Coder.segment)
            let out = (buffer + i * stride).assumingMemoryBound(to: UInt8.self)
            if spans.count == 1 {
                sizes[i] = pack_segment((spans[0].baseAddress! + i * Coder.segment).assumingMemoryBound(to: Int8.self), n, out)
                return
            }
            // Rows are padded. Take the padding out first.
            withUnsafeTemporaryAllocation(byteCount: n, alignment: 16) { dense in
                var at = i * Coder.segment, done = 0
                while done < n {
                    let part = min(row - at % row, n - done)
                    memcpy(dense.baseAddress! + done, spans[at / row].baseAddress! + at % row, part)
                    at += part
                    done += part
                }
                sizes[i] = pack_segment(dense.baseAddress!.assumingMemoryBound(to: Int8.self), n, out)
            }
        }
        // The helper takes every second segment.
        let coded = DispatchSemaphore(value: 0)
        helper.async { for i in Swift.stride(from: 1, to: count, by: 2) { code(i); coded.signal() } }
        defer { helper.sync {} }
        for i in 0..<count {
            if i % 2 == 0 { code(i) } else { coded.wait() }
            try socket.send([UnsafeMutableRawBufferPointer(start: buffer + i * stride, count: sizes[i])])
        }
    }
}

let token = UUID().uuidString + UUID().uuidString
let clients = DispatchSemaphore(value: 6)
func serve(_ socket: Socket, _ engine: Engine) throws {
    socket.option(IPPROTO_TCP, TCP_NODELAY, 1)
    socket.option(SOL_SOCKET, SO_SNDBUF, 4 << 20)
    socket.option(SOL_SOCKET, SO_RCVBUF, 4 << 20)
    socket.deadline = .now() + 4
    try socket.handshake()
    try socket.authenticate()
    socket.deadline = nil
    let slots = try engine.slots()
    try socket.send([1])
    let header = UnsafeMutableRawBufferPointer.allocate(byteCount: Engine.header, alignment: 16)
    let coder = Coder(slots[0]!.outputs[0].count)
    let receiver = DispatchQueue(label: "vsr.receive", qos: .userInteractive)
    let sender = DispatchQueue(label: "vsr.send", qos: .userInteractive)
    // The tensors and the header must outlive a transfer that is still under way after an error.
    defer { receiver.sync {}; sender.sync {}; header.deallocate() }
    // Ends reads and writes of the other threads, which the line above waits for.
    defer { socket.shut() }
    while true {
        try socket.receive(into: header)
        guard header[0] == 1 else { throw HostError("bad frame") }
        let used = try slots.enumerated().filter { header[$0.offset] == 1 }.map { _, slot -> Slot in
            guard let slot else { throw HostError("bad frame") }
            return slot
        }
        func receive(_ slot: Slot) throws {
            for tensor in slot.inputs { try tensor.fill { for span in $0 { try socket.receive(into: span) } } }
            if slot === used.last { try socket.endOfFrame() }
        }
        // The first network starts while the inputs of the others still arrive.
        try receive(used[0])
        let arrived = DispatchSemaphore(value: 0), state = NSLock()
        var lost: Error?, unsent: Error?
        if used.count > 1 {
            // The lane that waits for an input holds up the frames of all clients.
            socket.deadline = .now() + 1
            receiver.async {
                for slot in used.dropFirst() {
                    if state.withLock({ lost == nil }) { do { try receive(slot) } catch { state.withLock { lost = error } } }
                    arrived.signal()
                }
            }
        }
        // One output leaves while the next network runs.
        try engine.run(used, ready: { slot in
            if slot !== used[0] { arrived.wait() }
            if let lost = state.withLock({ lost }) { throw lost }
        }, done: { slot in
            sender.async {
                guard unsent == nil else { return }
                do {
                    if slot === used[0] { return try slot.outputs[0].read { try coder.send($0, to: socket) } }
                    for tensor in slot.outputs {
                        try tensor.read { spans in
                            for part in split(spans, engine.chunk) { try socket.send(part) }
                        }
                    }
                } catch { unsent = error }
            }
        })
        receiver.sync {}
        socket.deadline = nil
        sender.sync {}
        if let unsent { throw unsent }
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
    reply(["port": port, "token": token, "version": Setup.version,
           "parts": engine.networks.map { $0.map { [Double($0.width), Double($0.height), $0.milliseconds] as Any } ?? NSNull() }])
}
/// `--prepare [text ...]` specializes the installed networks whose file name contains one of the texts,
/// so that no video has to wait for it. The system keeps the result for this executable name until its
/// next update.
if let at = CommandLine.arguments.firstIndex(of: "--prepare") {
    let directory = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent(), wanted = CommandLine.arguments[(at + 1)...]
    let names = ((try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []).filter { name in
        name.hasPrefix(Network.format + "-") && name.hasSuffix(".mlmodelc") && (wanted.isEmpty || wanted.contains { name.contains($0) })
    }
    guard !names.isEmpty else {
        print("no such \(Network.format) network in \(directory.path)")
        exit(1)
    }
    setlinebuf(stdout)
    for name in names.sorted() {
        let start = DispatchTime.now().uptimeNanoseconds
        do {
            for strategy in [.default, .fastPrediction] as [MLOptimizationHints.SpecializationStrategy] {
                _ = try Network.load(directory.appendingPathComponent(name), strategy)
            }
        } catch {
            print(name, error)
            exit(1)
        }
        print(name.split(separator: "_").dropLast().joined(separator: " "), String(format: "%.1f s", Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9))
    }
    exit(0)
}
/// `--predict MODEL.mlmodelc FILE ...` runs a network with one input on raw tensors for tools/int8/check_int8.py
/// and writes FILE.out.
if let at = CommandLine.arguments.firstIndex(of: "--predict"), CommandLine.arguments.count > at + 1 {
    let name = URL(fileURLWithPath: CommandLine.arguments[at + 1]).deletingPathExtension().lastPathComponent.split(separator: "_")
    let size = name.count == 3 ? name[1].split(separator: "x").compactMap { Int($0) } : []
    guard size.count == 2 else { exit(1) }
    do {
        let network = try Network(Part(model: String(name[0].dropFirst(Network.format.count + 1)), width: size[0], height: size[1], digest: String(name[2])))
        guard network.url.standardizedFileURL.path == URL(fileURLWithPath: CommandLine.arguments[at + 1]).standardizedFileURL.path
        else { throw HostError("not a network of this host") }
        try network.accelerate()
        let slot = try Slot(network)
        for file in CommandLine.arguments[(at + 2)...] {
            let data = try Data(contentsOf: URL(fileURLWithPath: file))
            guard slot.inputs.count == 1, data.count == slot.inputs[0].count else { throw HostError("wrong input size") }
            slot.inputs[0].fill { spans in
                var start = 0
                for span in spans { data.copyBytes(to: span, from: start..<(start + span.count)); start += span.count }
            }
            _ = try network.model(0).prediction(from: slot.provider, options: slot.options)
            var out = Data()
            slot.outputs[0].read { for span in $0 { out.append(contentsOf: span) } }
            try out.write(to: URL(fileURLWithPath: file + ".out"))
        }
    } catch {
        print(error)
        exit(1)
    }
    exit(0)
}
// A client may close its socket before the host answers, which must not end the process.
signal(SIGPIPE, SIG_IGN)
do {
    let length = Int(try exact(4).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) })
    guard length > 0 && length < 1024 else { exit(1) }
    let setup = try JSONDecoder().decode(Setup.self, from: exact(length))
    let engine = try Engine(setup)
    if CommandLine.arguments.contains("--bench") {
        for case let slot? in try engine.slots() {
            for tensor in slot.inputs { tensor.fill { for s in $0 { memset(s.baseAddress!, 52, s.count) } } }
            var times = [Double]()
            for i in 0..<45 {
                let t = DispatchTime.now().uptimeNanoseconds
                try engine.predict(slot)
                if i >= 5 { times.append(Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6) }
            }
            print("Core ML median", times.sorted()[20], "p95", times.sorted()[37])
        }
    } else {
        try start(engine)
        // Chrome closes stdin when the port disconnects.
        _ = FileHandle.standardInput.readData(ofLength: 1)
    }
} catch {
    reply(["error": (error as? HostError)?.message ?? "Core ML initialization failed"])
    exit(1)
}
