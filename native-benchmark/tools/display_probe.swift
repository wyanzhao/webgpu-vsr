import CoreMedia
// Display test only. Decode a 128 x 8 pixel source timestamp tag without saving any image.
// Usage: display-probe <screen origin x in points> <duration in seconds>
import Foundation
import ScreenCaptureKit

final class Counter: NSObject, SCStreamOutput {
  var prev = -1
  var invalid = 0
  var total = 0
  func stream(
    _ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer, of type: SCStreamOutputType
  ) {
    guard let b = sample.imageBuffer, CVPixelBufferGetWidth(b) == 128,
      CVPixelBufferGetHeight(b) == 8
    else { return }
    CVPixelBufferLockBaseAddress(b, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(b, .readOnly) }
    guard let ptr = CVPixelBufferGetBaseAddress(b) else { return }
    total += 1
    let row = (ptr + 4 * CVPixelBufferGetBytesPerRow(b)).assumingMemoryBound(to: UInt8.self)
    var val = 0
    for i in 0..<32 { if row[(i * 4 + 2) * 4 + 1] > 128 { val |= 1 << i } }
    if val >> 20 != 0xa53 {
      invalid += 1
      return
    }
    if prev != val {
      print(sample.presentationTimeStamp.seconds, val & 0xfffff)
      prev = val
      fflush(stdout)
    }
  }
}
@main struct Run {
  static func main() async throws {
    guard CommandLine.arguments.count == 3, let x = Int(CommandLine.arguments[1]),
      let duration = UInt64(CommandLine.arguments[2]), (1...3600).contains(duration),
      CGPreflightScreenCaptureAccess()
    else {
      print("Requires screen capture access, display origin and duration in seconds")
      exit(1)
    }
    let c = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
    let apps = c.applications.filter { $0.applicationName.contains("Chrome for Testing") }
    print("#", apps.count, c.displays.map { $0.frame })
    guard
      let d = c.displays.first(where: {
        $0.frame.minX == CGFloat(x) && $0.frame.minY == 0 && $0.frame.width == 1920
          && $0.frame.height == 1080
      }), !apps.isEmpty, CGDisplayCopyDisplayMode(d.displayID)?.pixelWidth == 3840
    else {
      print("Display or Chrome for Testing not found")
      exit(1)
    }
    let filter = SCContentFilter(display: d, excludingWindows: [])
    let cfg = SCStreamConfiguration()
    cfg.sourceRect = CGRect(x: 928, y: 320, width: 64, height: 4)
    cfg.width = 128
    cfg.height = 8
    cfg.showsCursor = false
    cfg.pixelFormat = kCVPixelFormatType_32BGRA
    cfg.minimumFrameInterval = CMTime(value: 1, timescale: 240)
    cfg.queueDepth = 5
    let ctr = Counter()
    let stream = SCStream(filter: filter, configuration: cfg, delegate: nil)
    let queue = DispatchQueue(label: "tick")
    try stream.addStreamOutput(ctr, type: .screen, sampleHandlerQueue: queue)
    try await stream.startCapture()
    try await Task.sleep(nanoseconds: duration * 1_000_000_000)
    try? await stream.stopCapture()
    queue.sync { print("# counts", ctr.total, ctr.invalid) }
  }
}
