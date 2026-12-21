import AVFoundation
import Foundation

func openVideo(_ path: String) throws -> (AVAssetReader, AVAssetReaderTrackOutput) {
    let asset = AVURLAsset(url: URL(fileURLWithPath: path))
    let reader = try AVAssetReader(asset: asset)
    let track = asset.tracks(withMediaType: .video)[0]
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
    ])
    reader.add(output)
    precondition(reader.startReading())
    return (reader, output)
}

func luma(_ frame: CMSampleBuffer) -> [UInt8] {
    let image = CMSampleBufferGetImageBuffer(frame)!
    precondition(CVPixelBufferGetWidth(image) == 768 && CVPixelBufferGetHeight(image) == 1376)
    CVPixelBufferLockBaseAddress(image, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(image, .readOnly) }
    let bytes = CVPixelBufferGetBaseAddressOfPlane(image, 0)!.assumingMemoryBound(to: UInt8.self)
    let stride = CVPixelBufferGetBytesPerRowOfPlane(image, 0)
    var plane = [UInt8]()
    plane.reserveCapacity(768 * 1376)
    for y in 0..<1376 {
        plane.append(contentsOf: UnsafeBufferPointer(start: bytes + y * stride, count: 768))
    }
    return plane
}

let (ref, a) = try openVideo(CommandLine.arguments[1])
let (test, b) = try openVideo(CommandLine.arguments[2])
var mse = 0.0, ssim = 0.0
var count = 0
let c1 = pow(0.01 * 255.0, 2.0)
let c2 = pow(0.03 * 255.0, 2.0)
print("frame,mse_y,psnr_y_db,ssim_y")
while let fa = a.copyNextSampleBuffer() {
    let fb = b.copyNextSampleBuffer()!
    precondition(CMSampleBufferGetPresentationTimeStamp(fa) == CMSampleBufferGetPresentationTimeStamp(fb))
    let x = luma(fa), y = luma(fb)
    var err = 0.0, score = 0.0
    for i in stride(from: 0, to: 1376, by: 8) {
        for j in stride(from: 0, to: 768, by: 8) {
            var u = 0.0, v = 0.0, uu = 0.0, vv = 0.0, uv = 0.0
            for row in i..<(i + 8) {
                for col in j..<(j + 8) {
                    let k = row * 768 + col
                    let p = Double(x[k]), q = Double(y[k])
                    u += p
                    v += q
                    uu += p * p
                    vv += q * q
                    uv += p * q
                    err += (p - q) * (p - q)
                }
            }
            u /= 64
            v /= 64
            let luminance = (2*u*v + c1) / (u*u + v*v + c1)
            let structure = (2*(uv/64 - u*v) + c2) / ((uu + vv)/64 - u*u - v*v + c2)
            score += luminance * structure
        }
    }
    err /= Double(x.count)
    score /= Double(x.count / 64)
    print("\(count),\(err),\(10*log10(65025/err)),\(score)")
    mse += err
    ssim += score
    count += 1
}
precondition(b.copyNextSampleBuffer() == nil && count == 37)
precondition(ref.status == .completed && test.status == .completed)
print("all,\(mse/37),\(10*log10(65025/(mse/37))),\(ssim/37)")
