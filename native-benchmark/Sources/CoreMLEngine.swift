import CoreML
import CoreVideo
import Foundation
import IOSurface
import Metal

// ANE feasibility experiment (`--coreml d3|logits`). The U-Net body of a folded model runs as a
// Core ML ML Program exported by tools/export_coreml.py; the fold (vsr_prep) and the head stay on
// Metal, so their bit-exact contracts are unchanged. Input and output tensors live in
// IOSurface-backed CVPixelBuffers (OneComponent16Half, NCHW with one CVPixelBuffer row per
// channel row), which Core ML can hand to the ANE without a copy; Metal reaches the same memory
// through a no-copy MTLBuffer. Two small Metal kernels convert between the engine's padded NHWC
// layout and NCHW. The Core ML part has no exact contract: it is checked against tolerances.

enum ComputeUnitsOption: String, CaseIterable {
    case ane, gpu, all, cpu
    var mlUnits: MLComputeUnits {
        switch self {
        case .ane: return .cpuAndNeuralEngine
        case .gpu: return .cpuAndGPU
        case .all: return .all
        case .cpu: return .cpuOnly
        }
    }
}

enum CoreMLCut: String { case d3, logits }

private let bridgeSource = """
#include <metal_stdlib>
using namespace metal;
struct BridgeParams { uint w, h, c, pitch, stride, offset, rowHalves; };
// Padded NHWC (pitch pixels per row, `stride` halves per pixel, channels at `offset`) -> NCHW.
kernel void nhwc_to_nchw(device const half *src [[buffer(0)]], device half *dst [[buffer(1)]],
                         constant BridgeParams &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    device const half *s = src + (gid.y * p.pitch + gid.x) * p.stride + p.offset;
    for (uint c = 0; c < p.c; ++c) dst[(c * p.h + gid.y) * p.rowHalves + gid.x] = s[c];
}
kernel void nchw_to_nhwc(device const half *src [[buffer(0)]], device half *dst [[buffer(1)]],
                         constant BridgeParams &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    device half *d = dst + (gid.y * p.pitch + gid.x) * p.stride + p.offset;
    for (uint c = 0; c < p.c; ++c) d[c] = src[(c * p.h + gid.y) * p.rowHalves + gid.x];
}
"""

private struct BridgeParams {
    var w: UInt32, h: UInt32, c: UInt32, pitch: UInt32, stride: UInt32, offset: UInt32, rowHalves: UInt32
}

/// An NCHW FP16 tensor [1, C, H, W] in an IOSurface-backed CVPixelBuffer, visible to Core ML as an
/// MLMultiArray and to Metal as a no-copy MTLBuffer over the same pages.
final class SurfaceTensor {
    let pixelBuffer: CVPixelBuffer
    let array: MLMultiArray
    let buffer: MTLBuffer
    let rowHalves: Int
    let c: Int, h: Int, w: Int

    init(device: MTLDevice, c: Int, h: Int, w: Int) throws {
        self.c = c; self.h = h; self.w = w
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
            kCVPixelBufferMetalCompatibilityKey: true,
        ]
        guard CVPixelBufferCreate(nil, w, c * h, kCVPixelFormatType_OneComponent16Half, attrs as CFDictionary, &pb) == kCVReturnSuccess,
              let pixelBuffer = pb, let surface = CVPixelBufferGetIOSurface(pixelBuffer)?.takeUnretainedValue()
        else { throw BenchError("cannot create a \(w)x\(c * h) IOSurface pixel buffer") }
        self.pixelBuffer = pixelBuffer
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard bytesPerRow % 2 == 0 else { throw BenchError("odd pixel buffer row pitch \(bytesPerRow)") }
        rowHalves = bytesPerRow / 2
        array = MLMultiArray(pixelBuffer: pixelBuffer, shape: [1, NSNumber(value: c), NSNumber(value: h), NSNumber(value: w)])
        IOSurfaceLock(surface, [], nil)
        let base = IOSurfaceGetBaseAddress(surface)
        let length = IOSurfaceGetAllocSize(surface)
        IOSurfaceUnlock(surface, [], nil)
        guard let b = device.makeBuffer(bytesNoCopy: base, length: length, options: .storageModeShared, deallocator: nil) else {
            throw BenchError("cannot alias the IOSurface as an MTLBuffer")
        }
        memset(base, 0, length)
        buffer = b
    }

    /// Dense [C][H][W] copy (validation).
    func read() -> [Float16] {
        let p = buffer.contents().bindMemory(to: Float16.self, capacity: buffer.length / 2)
        var out = [Float16](repeating: 0, count: c * h * w)
        for ch in 0..<c {
            for y in 0..<h {
                let row = (ch * h + y) * rowHalves
                for x in 0..<w { out[(ch * h + y) * w + x] = p[row + x] }
            }
        }
        return out
    }
}

struct CoreMLTiming: Codable {
    let model: String
    let input: String
    let cut: String
    let computeUnits: String
    let frames: Int
    let loadMs: Double            // MLModel load (includes the ANE compile on first use)
    let predictMedianMs: Double   // Core ML prediction wall time
    let predictP95Ms: Double
    let toNCHWMedianMs: Double    // GPU: vsr_prep + NHWC -> NCHW (d3 cut only)
    let fromNCHWMedianMs: Double  // GPU: NCHW -> NHWC + vsr_head (d3 cut only)
    let endToEndMedianMs: Double  // wall: prep, predict, head, serial (d3 cut only)
    let endToEndP95Ms: Double
}

final class CoreMLVSR {
    let engine: VSREngine          // supplies x0, the head and the d3 location
    let mlModel: MLModel
    let cut: CoreMLCut
    let input: SurfaceTensor
    let output: SurfaceTensor
    let loadMs: Double
    private let inputName: String
    private let outputName: String
    private let provider: MLFeatureProvider
    private let options = MLPredictionOptions()
    private let toNCHW: MTLComputePipelineState
    private let fromNCHW: MTLComputePipelineState

    init(ctx: MetalContext, model: LoadedModel, width: Int, height: Int, format: OutputFormat,
         coremlDir: URL, cut: CoreMLCut, units: ComputeUnitsOption) throws {
        guard model.folded else { throw BenchError("--coreml supports the folded models (low, medium) only") }
        engine = try VSREngine(ctx: ctx, model: model, width: width, height: height, format: format)
        self.cut = cut
        let url = coremlDir.appendingPathComponent("\(model.id)_\(width)x\(height)_\(cut.rawValue).mlmodelc")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw BenchError("missing \(url.path) (run `make coreml`)")
        }
        let config = MLModelConfiguration()
        config.computeUnits = units.mlUnits
        let t0 = DispatchTime.now().uptimeNanoseconds
        mlModel = try MLModel(contentsOf: url, configuration: config)
        loadMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        guard let inName = mlModel.modelDescription.inputDescriptionsByName.keys.first,
              let outName = mlModel.modelDescription.outputDescriptionsByName.keys.first else {
            throw BenchError("\(url.lastPathComponent): expected one input and one output")
        }
        inputName = inName; outputName = outName
        let g = engine.geometry
        let outC = cut == .d3 ? model.widths[0] : model.headOutputs
        input = try SurfaceTensor(device: ctx.device, c: model.inputChannels, h: g.levelH[0], w: g.levelW[0])
        output = try SurfaceTensor(device: ctx.device, c: outC, h: g.levelH[0], w: g.levelW[0])
        provider = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: input.array)])
        options.outputBackings = [outputName: output.array]
        let lib = try ctx.device.makeLibrary(source: bridgeSource, options: nil)
        toNCHW = try ctx.device.makeComputePipelineState(function: lib.makeFunction(name: "nhwc_to_nchw")!)
        fromNCHW = try ctx.device.makeComputePipelineState(function: lib.makeFunction(name: "nchw_to_nhwc")!)
    }

    private func encodeBridge(_ cb: MTLCommandBuffer, _ pso: MTLComputePipelineState, src: (MTLBuffer, Int),
                              dst: (MTLBuffer, Int), _ p: BridgeParams) {
        guard let enc = cb.makeComputeCommandEncoder(dispatchType: .serial) else { fatalError("no compute encoder") }
        var params = p
        enc.setComputePipelineState(pso)
        enc.setBuffer(src.0, offset: src.1, index: 0)
        enc.setBuffer(dst.0, offset: dst.1, index: 1)
        enc.setBytes(&params, length: MemoryLayout<BridgeParams>.stride, index: 2)
        enc.dispatchThreads(MTLSize(width: Int(p.w), height: Int(p.h), depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
        enc.endEncoding()
    }

    /// GPU: vsr_prep, then x0 -> NCHW input surface. Returns GPU ms.
    func runPrep(source: MTLBuffer) throws -> Double {
        let g = engine.geometry
        guard let cb = engine.ctx.queue.makeCommandBuffer() else { throw BenchError("no command buffer") }
        engine.encode(cb, source: source, steps: 0..<1)
        let c = engine.model.inputChannels
        encodeBridge(cb, toNCHW, src: (engine.x0, 0), dst: (input.buffer, 0),
                     BridgeParams(w: UInt32(g.levelW[0]), h: UInt32(g.levelH[0]), c: UInt32(c), pitch: UInt32(g.pitch[0]),
                                  stride: UInt32(c), offset: 0, rowHalves: UInt32(input.rowHalves)))
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { throw BenchError("prep: \(e)") }
        return (cb.gpuEndTime - cb.gpuStartTime) * 1000
    }

    /// Core ML prediction on the input surface into the output surface. Returns wall ms.
    func runPredict() throws -> Double {
        let t0 = DispatchTime.now().uptimeNanoseconds
        _ = try mlModel.prediction(from: provider, options: options)
        return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
    }

    /// GPU: NCHW d3 -> the engine's d3 location, then vsr_head. Returns GPU ms.
    func runHead(source: MTLBuffer) throws -> Double {
        precondition(cut == .d3, "the logits cut has no Metal head")
        let g = engine.geometry
        let d = engine.decodedRef
        guard let cb = engine.ctx.queue.makeCommandBuffer() else { throw BenchError("no command buffer") }
        encodeBridge(cb, fromNCHW, src: (output.buffer, 0), dst: (d.buffer, d.byteOffset),
                     BridgeParams(w: UInt32(g.levelW[0]), h: UInt32(g.levelH[0]), c: UInt32(d.channels), pitch: UInt32(g.pitch[0]),
                                  stride: UInt32(d.stride), offset: 0, rowHalves: UInt32(output.rowHalves)))
        engine.encode(cb, source: source, steps: (engine.dispatchCount - 1)..<engine.dispatchCount)
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { throw BenchError("head: \(e)") }
        return (cb.gpuEndTime - cb.gpuStartTime) * 1000
    }

    /// One serial frame; returns (prep GPU ms, predict wall ms, head GPU ms, wall ms).
    func runFrame(source: MTLBuffer) throws -> (Double, Double, Double, Double) {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let a = try runPrep(source: source)
        let b = try runPredict()
        let c = cut == .d3 ? try runHead(source: source) : 0
        return (a, b, c, Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
    }
}

func runCoreMLBenchmark(ctx: MetalContext, model: LoadedModel, width: Int, height: Int, frames: Int, warmup: Int,
                        coremlDir: URL, cut: CoreMLCut, units: ComputeUnitsOption) throws -> CoreMLTiming {
    let vsr = try CoreMLVSR(ctx: ctx, model: model, width: width, height: height, format: .rgba8,
                            coremlDir: coremlDir, cut: cut, units: units)
    let sources = try (0..<3).map { try makeSourceBuffer(ctx.device, syntheticFrame(width: width, height: height, seed: UInt32(100 + $0))) }
    for i in 0..<warmup { _ = try vsr.runFrame(source: sources[i % 3]) }
    // Prediction alone, back to back (input surface left as the last frame's).
    var predict: [Double] = []
    for _ in 0..<frames { predict.append(try vsr.runPredict()) }
    // Whole serial frames.
    var prep: [Double] = [], head: [Double] = [], wall: [Double] = []
    if cut == .d3 {
        for i in 0..<frames {
            let r = try vsr.runFrame(source: sources[i % 3])
            prep.append(r.0); head.append(r.2); wall.append(r.3)
        }
    }
    func med(_ v: [Double]) -> Double { v.isEmpty ? 0 : percentile(v.sorted(), 0.5) }
    func p95(_ v: [Double]) -> Double { v.isEmpty ? 0 : percentile(v.sorted(), 0.95) }
    return CoreMLTiming(model: model.id, input: "\(width)x\(height)", cut: cut.rawValue, computeUnits: units.rawValue,
                        frames: frames, loadMs: vsr.loadMs, predictMedianMs: med(predict), predictP95Ms: p95(predict),
                        toNCHWMedianMs: med(prep), fromNCHWMedianMs: med(head),
                        endToEndMedianMs: med(wall), endToEndP95Ms: p95(wall))
}

func printCoreMLTable(_ rows: [CoreMLTiming]) {
    let header = ["model", "input", "cut", "units", "load ms", "predict med", "predict p95", "prep+bridge", "bridge+head", "e2e med", "e2e p95"]
    var lines = [header]
    func f(_ v: Double) -> String { v == 0 ? "-" : String(format: "%.3f", v) }
    for r in rows {
        lines.append([r.model, r.input, r.cut, r.computeUnits, String(format: "%.0f", r.loadMs), f(r.predictMedianMs),
                      f(r.predictP95Ms), f(r.toNCHWMedianMs), f(r.fromNCHWMedianMs), f(r.endToEndMedianMs), f(r.endToEndP95Ms)])
    }
    let widths = (0..<header.count).map { c in lines.map { $0[c].count }.max()! }
    for (i, l) in lines.enumerated() {
        print(l.enumerated().map { $0.element.padding(toLength: widths[$0.offset], withPad: " ", startingAt: 0) }.joined(separator: "  "))
        if i == 0 { print(widths.map { String(repeating: "-", count: $0) }.joined(separator: "  ")) }
    }
}

// MARK: accuracy (`--coreml d3 --coreml-accuracy [--quality DIR]`)

struct CoreMLAccuracy: Codable {
    let model: String
    let input: String
    let computeUnits: String
    let frames: Int
    let d3MaxAbs: Double          // Core ML d3 vs the Metal engine's d3
    let d3MeanAbs: Double
    let outMaxAbs: Double         // planar half output vs Metal
    let outMeanAbs: Double
    let outPsnrDb: Double         // on the half output clamped to [0, 1], peak 1
    let byteMaxDiff: Int          // after dlpp_postProcessE (clamp, trunc(v*255))
    let byteDiffFraction: Double
}

private func postProcessByte(_ v: Float16) -> Int { Int(min(max(Float(v), 0), 1) * 255) }

/// Runs the Metal engine and the Core ML hybrid on the same frames and compares d3 and the output.
/// The Metal engine is itself checked against the independent CPU reference by --validate.
func runCoreMLAccuracy(ctx: MetalContext, model: LoadedModel, width: Int, height: Int, frames images: [RGBAImage],
                       coremlDir: URL, units: ComputeUnitsOption) throws -> CoreMLAccuracy {
    let metal = try VSREngine(ctx: ctx, model: model, width: width, height: height, format: .half)
    let vsr = try CoreMLVSR(ctx: ctx, model: model, width: width, height: height, format: .half,
                            coremlDir: coremlDir, cut: .d3, units: units)
    var d3Max = 0.0, d3Sum = 0.0, d3N = 0
    var oMax = 0.0, oSum = 0.0, oSq = 0.0, oN = 0
    var bMax = 0, bDiff = 0
    for img in images {
        precondition(img.w == width && img.h == height)
        let src = try makeSourceBuffer(ctx.device, img)
        try runFrame(metal, source: src)
        _ = try vsr.runFrame(source: src)
        let ref = metal.readDecoded()                 // NHWC
        let got = vsr.output.read()                  // NCHW
        for y in 0..<ref.h {
            for x in 0..<ref.w {
                for c in 0..<ref.c {
                    let e = abs(Double(ref.d[(y * ref.w + x) * ref.c + c]) - Double(got[(c * ref.h + y) * ref.w + x]))
                    d3Max = max(d3Max, e); d3Sum += e; d3N += 1
                }
            }
        }
        let a = metal.readOutputHalf(), b = vsr.engine.readOutputHalf()
        for i in 0..<a.count {
            let e = abs(Double(a[i]) - Double(b[i]))
            oMax = max(oMax, e); oSum += e; oN += 1
            let ca = min(max(Double(a[i]), 0), 1), cb = min(max(Double(b[i]), 0), 1)
            oSq += (ca - cb) * (ca - cb)
            let db = abs(postProcessByte(a[i]) - postProcessByte(b[i]))
            bMax = max(bMax, db)
            if db != 0 { bDiff += 1 }
        }
    }
    let mse = oSq / Double(oN)
    return CoreMLAccuracy(model: model.id, input: "\(width)x\(height)", computeUnits: units.rawValue, frames: images.count,
                          d3MaxAbs: d3Max, d3MeanAbs: d3Sum / Double(d3N), outMaxAbs: oMax, outMeanAbs: oSum / Double(oN),
                          outPsnrDb: mse == 0 ? 99 : 10 * log10(1 / mse), byteMaxDiff: bMax,
                          byteDiffFraction: Double(bDiff) / Double(oN))
}

func printCoreMLAccuracy(_ rows: [CoreMLAccuracy]) {
    print("model   input      units  frames  d3 max    d3 mean   out max   out mean  PSNR dB  byte max  bytes differ")
    for r in rows {
        let head = r.model.padding(toLength: 8, withPad: " ", startingAt: 0) + r.input.padding(toLength: 11, withPad: " ", startingAt: 0)
            + r.computeUnits.padding(toLength: 6, withPad: " ", startingAt: 0)
        print(head + String(format: " %6d  %.6f  %.6f  %.6f  %.6f  %7.2f  %8d  %.4f%%", r.frames, r.d3MaxAbs, r.d3MeanAbs,
                            r.outMaxAbs, r.outMeanAbs, r.outPsnrDb, r.byteMaxDiff, 100 * r.byteDiffFraction))
    }
}

/// `--quality DIR` scoring of the Core ML hybrid next to the Metal engine (same metrics as runQuality).
func runCoreMLQuality(ctx: MetalContext, modelsDir: URL, dir: URL, coremlDir: URL, units: ComputeUnitsOption) throws -> [QualityRow] {
    let fm = FileManager.default
    let refDir = dir.appendingPathComponent("ref")
    let sets = try fm.contentsOfDirectory(atPath: dir.path).filter { name in
        var isDir: ObjCBool = false
        return name != "ref" && name != "src" && name != "out" && fm.fileExists(atPath: dir.appendingPathComponent(name).path, isDirectory: &isDir) && isDir.boolValue
    }.sorted()
    var rows: [QualityRow] = []
    for id in ["low", "medium"] {
        let m = try LoadedModel.load(id: id, modelsDir: modelsDir)
        var metal: VSREngine?
        var hybrid: CoreMLVSR?
        for set in sets {
            let files = try fm.contentsOfDirectory(atPath: dir.appendingPathComponent(set).path).filter { $0.hasSuffix(".png") }.sorted()
            var acc: [String: [String: [(Double, Double, Double)]]] = [:]
            for f in files {
                let input = try loadPNG(dir.appendingPathComponent(set).appendingPathComponent(f))
                let ref = try loadPNG(refDir.appendingPathComponent(f))
                let clip = String(f[..<f.range(of: "_", options: .backwards)!.lowerBound])
                if metal == nil {
                    metal = try VSREngine(ctx: ctx, model: m, width: input.w, height: input.h, format: .rgba8)
                    hybrid = try CoreMLVSR(ctx: ctx, model: m, width: input.w, height: input.h, format: .rgba8,
                                           coremlDir: coremlDir, cut: .d3, units: units)
                }
                let src = try makeSourceBuffer(ctx.device, input)
                try runFrame(metal!, source: src)
                _ = try hybrid!.runFrame(source: src)
                let refY = luma(ref), refDetail = laplacianRMS(refY, ref.w, ref.h)
                let g = metal!.geometry
                for (name, e) in [(id, metal!), ("\(id)-coreml-\(units.rawValue)", hybrid!.engine)] {
                    let img = RGBAImage(w: g.outW, h: g.outH, px: e.readOutputRGBA())
                    let y = luma(img)
                    acc[name, default: [:]][clip, default: []].append(
                        (psnr(y, refY), ssim(y, refY, img.w, img.h), laplacianRMS(y, img.w, img.h) / refDetail))
                }
            }
            for name in [id, "\(id)-coreml-\(units.rawValue)"] {
                let clips = acc[name]!
                let all = clips.values.flatMap { $0 }
                func mean(_ v: [Double]) -> Double { v.reduce(0, +) / Double(v.count) }
                let per = clips.mapValues { v in [mean(v.map { $0.0 }), mean(v.map { $0.1 }), mean(v.map { $0.2 })] }
                rows.append(QualityRow(set: set, method: name, frames: all.count, psnrY: mean(all.map { $0.0 }),
                                       ssimY: mean(all.map { $0.1 }), detailRatio: mean(all.map { $0.2 }), perClip: per))
            }
        }
    }
    return rows
}

// MARK: concurrency (`--coreml d3 --coreml-concurrency`)

struct ConcurrencyResult: Codable {
    let vsrModel: String
    let vsrInput: String
    let vsrFps: Double             // paced rate of the VSR frames (0 = back to back)
    let loadModel: String
    let loadInput: String
    let seconds: Double
    let loadAloneFps: Double
    let loadWithAneVsrFps: Double
    let loadWithMetalVsrFps: Double
    let aneVsrAloneMs: Double      // hybrid frame wall time (prep, predict, head), median
    let aneVsrUnderLoadMs: Double
    let aneVsrPredictAloneMs: Double
    let aneVsrPredictUnderLoadMs: Double
    let metalVsrAloneMs: Double    // Metal frame wall time, median
    let metalVsrUnderLoadMs: Double
    let aneVsrFramesUnderLoad: Int
    let metalVsrFramesUnderLoad: Int
}

/// A GPU load that keeps two frames of a Metal VSR engine in flight on its own queue and counts
/// completed frames: a stand-in for the VFG + TrueHDR work the GPU would keep.
private final class GPULoad {
    let engine: VSREngine
    let source: MTLBuffer
    private let lock = NSLock()
    private var completed = 0
    private var running = false
    private let done = DispatchSemaphore(value: 0)

    init(engine: VSREngine, source: MTLBuffer) { self.engine = engine; self.source = source }

    func start() {
        running = true
        Thread.detachNewThread { [self] in
            let inFlight = DispatchSemaphore(value: 2)
            while lock.withLock({ running }) {
                inFlight.wait()
                guard let cb = engine.ctx.queue.makeCommandBuffer() else { break }
                engine.encode(cb, source: source)
                cb.addCompletedHandler { [self] _ in
                    lock.withLock { completed += 1 }
                    inFlight.signal()
                }
                cb.commit()
            }
            inFlight.wait(); inFlight.wait()
            // Back to the initial value: libdispatch traps on releasing a semaphore below it.
            inFlight.signal(); inFlight.signal()
            done.signal()
        }
    }

    func count() -> Int { lock.withLock { completed } }

    func stop() {
        lock.withLock { running = false }
        done.wait()
    }
}

/// Runs `body` repeatedly, paced at `fps` (0 = back to back), for `seconds`; returns per-call results.
private func paced<T>(seconds: Double, fps: Double, _ body: () throws -> T) rethrows -> [T] {
    var out: [T] = []
    let start = DispatchTime.now().uptimeNanoseconds
    let period = fps > 0 ? UInt64(1e9 / fps) : 0
    var next = start
    while Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9 < seconds {
        out.append(try body())
        if period > 0 {
            next += period
            let now = DispatchTime.now().uptimeNanoseconds
            if next > now { usleep(UInt32((next - now) / 1000)) } else { next = now }
        }
    }
    return out
}

func runCoreMLConcurrency(metallib: URL, modelsDir: URL, coremlDir: URL, vsrModel: String, vsrSize: (Int, Int),
                          loadModel: String, loadSize: (Int, Int), seconds: Double, vsrFps: Double,
                          units: ComputeUnitsOption) throws -> ConcurrencyResult {
    // Separate contexts give the load and the VSR their own command queues.
    let loadCtx = try MetalContext(metallib: metallib)
    let vsrCtx = try MetalContext(metallib: metallib)
    let vm = try LoadedModel.load(id: vsrModel, modelsDir: modelsDir)
    let lm = try LoadedModel.load(id: loadModel, modelsDir: modelsDir)
    let load = GPULoad(engine: try VSREngine(ctx: loadCtx, model: lm, width: loadSize.0, height: loadSize.1, format: .rgba8),
                       source: try makeSourceBuffer(loadCtx.device, syntheticFrame(width: loadSize.0, height: loadSize.1, seed: 7)))
    let hybrid = try CoreMLVSR(ctx: vsrCtx, model: vm, width: vsrSize.0, height: vsrSize.1, format: .rgba8,
                               coremlDir: coremlDir, cut: .d3, units: units)
    let metal = try VSREngine(ctx: vsrCtx, model: vm, width: vsrSize.0, height: vsrSize.1, format: .rgba8)
    let src = try makeSourceBuffer(vsrCtx.device, syntheticFrame(width: vsrSize.0, height: vsrSize.1, seed: 100))
    for _ in 0..<10 { _ = try hybrid.runFrame(source: src); try runFrame(metal, source: src) }

    func metalFrameWall() throws -> Double {
        let t0 = DispatchTime.now().uptimeNanoseconds
        try runFrame(metal, source: src)
        return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
    }
    func med(_ v: [Double]) -> Double { percentile(v.sorted(), 0.5) }
    func loadPhase(_ vsr: (() throws -> Void)?) throws -> Double {
        load.start()
        usleep(200_000)
        let c0 = load.count(), t0 = DispatchTime.now().uptimeNanoseconds
        if let v = vsr { _ = try paced(seconds: seconds, fps: vsrFps, v) } else { usleep(UInt32(seconds * 1e6)) }
        let fps = Double(load.count() - c0) / (Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9)
        load.stop()
        return fps
    }

    let loadAlone = try loadPhase(nil)
    let aneAlone = try paced(seconds: seconds, fps: vsrFps) { try hybrid.runFrame(source: src) }
    let metalAlone = try paced(seconds: seconds, fps: vsrFps) { try metalFrameWall() }
    var aneUnder: [(Double, Double, Double, Double)] = []
    let loadWithAne = try loadPhase { aneUnder.append(try hybrid.runFrame(source: src)) }
    var metalUnder: [Double] = []
    let loadWithMetal = try loadPhase { metalUnder.append(try metalFrameWall()) }

    return ConcurrencyResult(
        vsrModel: vsrModel, vsrInput: "\(vsrSize.0)x\(vsrSize.1)", vsrFps: vsrFps, loadModel: loadModel,
        loadInput: "\(loadSize.0)x\(loadSize.1)", seconds: seconds,
        loadAloneFps: loadAlone, loadWithAneVsrFps: loadWithAne, loadWithMetalVsrFps: loadWithMetal,
        aneVsrAloneMs: med(aneAlone.map { $0.3 }), aneVsrUnderLoadMs: med(aneUnder.map { $0.3 }),
        aneVsrPredictAloneMs: med(aneAlone.map { $0.1 }), aneVsrPredictUnderLoadMs: med(aneUnder.map { $0.1 }),
        metalVsrAloneMs: med(metalAlone), metalVsrUnderLoadMs: med(metalUnder),
        aneVsrFramesUnderLoad: aneUnder.count, metalVsrFramesUnderLoad: metalUnder.count)
}

func printConcurrency(_ r: ConcurrencyResult) {
    print("VSR \(r.vsrModel) \(r.vsrInput) at \(r.vsrFps > 0 ? String(format: "%.0f fps", r.vsrFps) : "back to back"); " +
          "GPU load: Metal \(r.loadModel) \(r.loadInput), 2 in flight; \(Int(r.seconds)) s per phase")
    print(String(format: "  GPU load alone            %7.1f frames/s", r.loadAloneFps))
    print(String(format: "  GPU load + VSR on ANE     %7.1f frames/s   VSR frame %.2f ms (predict %.2f), %d frames",
                 r.loadWithAneVsrFps, r.aneVsrUnderLoadMs, r.aneVsrPredictUnderLoadMs, r.aneVsrFramesUnderLoad))
    print(String(format: "  GPU load + VSR on Metal   %7.1f frames/s   VSR frame %.2f ms, %d frames",
                 r.loadWithMetalVsrFps, r.metalVsrUnderLoadMs, r.metalVsrFramesUnderLoad))
    print(String(format: "  VSR alone: ANE frame %.2f ms (predict %.2f), Metal frame %.2f ms",
                 r.aneVsrAloneMs, r.aneVsrPredictAloneMs, r.metalVsrAloneMs))
}

// MARK: sustained run for power measurement (`--coreml d3 --coreml-sustain ane|metal`)

/// Runs VSR frames paced at `fps` for `seconds`, on the Core ML hybrid or on the Metal engine, so
/// an external `powermetrics` can sample a steady state (tools/coreml_power.sh).
func runCoreMLSustain(ctx: MetalContext, model: LoadedModel, width: Int, height: Int, coremlDir: URL, path: String,
                      units: ComputeUnitsOption, seconds: Double, fps: Double) throws {
    let src = try makeSourceBuffer(ctx.device, syntheticFrame(width: width, height: height, seed: 100))
    let frame: () throws -> Double
    if path == "metal" {
        let e = try VSREngine(ctx: ctx, model: model, width: width, height: height, format: .rgba8)
        frame = {
            let t0 = DispatchTime.now().uptimeNanoseconds
            try runFrame(e, source: src)
            return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        }
    } else {
        let h = try CoreMLVSR(ctx: ctx, model: model, width: width, height: height, format: .rgba8,
                              coremlDir: coremlDir, cut: .d3, units: units)
        frame = { try h.runFrame(source: src).3 }
    }
    for _ in 0..<10 { _ = try frame() }
    let t0 = DispatchTime.now().uptimeNanoseconds
    let times = try paced(seconds: seconds, fps: fps, frame)
    let wall = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
    print(String(format: "sustain %@ %@ %dx%d: %d frames in %.2f s (%.2f fps), frame median %.2f ms",
                 path, model.id, width, height, times.count, wall, Double(times.count) / wall, percentile(times.sorted(), 0.5)))
}

// MARK: reference dump for the WebNN experiment (`--coreml d3 --coreml-dump DIR`)

/// Writes, for synthetic frame seed 100 at --input: the Metal engine's x0 and d3 and the Core ML
/// (--compute-units) d3, each as raw little-endian FP16 NCHW [1, C, H0, W0], plus meta.json.
func dumpCoreMLReference(ctx: MetalContext, model: LoadedModel, width: Int, height: Int, coremlDir: URL,
                         units: ComputeUnitsOption, dir: URL) throws {
    let fm = FileManager.default
    try fm.createDirectory(at: dir, withIntermediateDirectories: true)
    let src = try makeSourceBuffer(ctx.device, syntheticFrame(width: width, height: height, seed: 100))
    let metal = try VSREngine(ctx: ctx, model: model, width: width, height: height, format: .half)
    try runFrame(metal, source: src)
    let vsr = try CoreMLVSR(ctx: ctx, model: model, width: width, height: height, format: .half,
                            coremlDir: coremlDir, cut: .d3, units: units)
    _ = try vsr.runFrame(source: src)
    func nchw(_ t: Tensor) -> [Float16] {
        var o = [Float16](repeating: 0, count: t.c * t.h * t.w)
        for y in 0..<t.h { for x in 0..<t.w { for c in 0..<t.c { o[(c * t.h + y) * t.w + x] = t.d[(y * t.w + x) * t.c + c] } } }
        return o
    }
    let tag = "\(model.id)_\(width)x\(height)"
    func write(_ v: [Float16], _ name: String) throws {
        try v.withUnsafeBytes { Data($0) }.write(to: dir.appendingPathComponent("\(tag)_\(name).f16"))
    }
    let x0 = metal.readX0(), d3 = metal.readDecoded()
    try write(nchw(x0), "x0")
    try write(nchw(d3), "d3_metal")
    try write(vsr.output.read(), "d3_coreml_\(units.rawValue)")
    let meta: [String: Any] = ["model": model.id, "source": [width, height], "x0": [1, x0.c, x0.h, x0.w],
                               "d3": [1, d3.c, d3.h, d3.w], "seed": 100]
    try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys])
        .write(to: dir.appendingPathComponent("\(tag)_meta.json"))
    print("wrote \(tag)_{x0,d3_metal,d3_coreml_\(units.rawValue)}.f16 and \(tag)_meta.json to \(dir.path)")
}
