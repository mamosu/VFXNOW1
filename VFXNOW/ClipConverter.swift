import AVFoundation
import CoreImage
import Metal
import UIKit
import Vision

/// Converts existing footage into a Metavido clip:
///   color  — the source video, cropped to 16:9
///   depth  — Depth Anything V2 (AI), mapped between Near and Far
///   stencil — Vision person segmentation
///   metadata — fixed camera with the chosen field of view
final class ClipConverter {
    struct Settings {
        var near: Float = 0.3
        var far: Float = 6
        var horizontalFOV: Float = 65
        var invertDepth = false
        var detectPeople = true
    }

    enum ConverterError: LocalizedError {
        case noVideoTrack, metal, reader(String), writer(String), cancelled
        var errorDescription: String? {
            switch self {
            case .noVideoTrack: return "This file has no video track."
            case .metal: return "Couldn't set up the GPU."
            case .reader(let m): return "Couldn't read the video: \(m)"
            case .writer(let m): return "Couldn't write the video: \(m)"
            case .cancelled: return "Conversion cancelled."
            }
        }
    }

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private let blackTexture: MTLTexture
    private var textureCache: CVMetalTextureCache!
    private var colorPool: CVPixelBufferPool!
    private var outputPool: CVPixelBufferPool!
    private let ciContext = CIContext(options: [.workingColorSpace: NSNull()])

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary() else { throw ConverterError.metal }
        self.device = device
        self.queue = queue

        let d = MTLRenderPipelineDescriptor()
        d.vertexFunction = library.makeFunction(name: "encoderVertex")
        d.fragmentFunction = library.makeFunction(name: "importEncoderFragment")
        d.colorAttachments[0].pixelFormat = .bgra8Unorm
        pipeline = try device.makeRenderPipelineState(descriptor: d)

        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm,
                                                          width: 1, height: 1, mipmapped: false)
        td.usage = .shaderRead
        guard let black = device.makeTexture(descriptor: td) else { throw ConverterError.metal }
        var zero: UInt8 = 0
        black.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                      withBytes: &zero, bytesPerRow: 1)
        blackTexture = black

        CVMetalTextureCacheCreate(nil, nil, device, nil, &textureCache)
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: 1920,
            kCVPixelBufferHeightKey as String: 1080,
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()
        ]
        CVPixelBufferPoolCreate(nil, nil, attrs as CFDictionary, &colorPool)
        CVPixelBufferPoolCreate(nil, nil, attrs as CFDictionary, &outputPool)
    }

    // MARK: - Conversion

    /// Blocking; call from a background thread.
    /// `progress` gets (0...1, optional preview image) on an arbitrary thread.
    func convert(source: URL, settings: Settings,
                 isCancelled: () -> Bool,
                 progress: (Double, UIImage?) -> Void) throws -> URL {
        let asset = AVURLAsset(url: source)
        guard let track = asset.tracks(withMediaType: .video).first else {
            throw ConverterError.noVideoTrack
        }
        let duration = max(asset.duration.seconds, 0.001)
        let orientation = Self.orientation(of: track.preferredTransform)
        let fps = Int(track.nominalFrameRate.rounded()) > 0 ? Int(track.nominalFrameRate.rounded()) : 30

        // Reader
        let reader: AVAssetReader
        do { reader = try AVAssetReader(asset: asset) }
        catch { throw ConverterError.reader(error.localizedDescription) }
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()
        ])
        output.alwaysCopiesSampleData = false
        reader.add(output)

        // Writer
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("VFXNOW_import_\(Int(Date().timeIntervalSince1970)).mov")
        try? FileManager.default.removeItem(at: url)
        let writer: AVAssetWriter
        do { writer = try AVAssetWriter(outputURL: url, fileType: .mov) }
        catch { throw ConverterError.writer(error.localizedDescription) }
        let input = AVAssetWriterInput(mediaType: .video,
                                       outputSettings: VideoRecorder.videoSettings(frameRate: fps))
        input.expectsMediaDataInRealTime = false
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input,
                                                           sourcePixelBufferAttributes: nil)
        writer.add(input)

        // Models
        let estimator = try DepthEstimator()
        let segmentation = VNGeneratePersonSegmentationRequest()
        segmentation.qualityLevel = .balanced
        segmentation.outputPixelFormat = kCVPixelFormatType_OneComponent8

        guard reader.startReading() else {
            throw ConverterError.reader(reader.error?.localizedDescription ?? "unknown error")
        }
        guard writer.startWriting() else {
            throw ConverterError.writer(writer.error?.localizedDescription ?? "unknown error")
        }

        var started = false
        var dispRange: (Float, Float)?
        var frameIndex = 0

        while let sample = output.copyNextSampleBuffer() {
            if isCancelled() {
                reader.cancelReading()
                writer.cancelWriting()
                throw ConverterError.cancelled
            }
            guard let source = CMSampleBufferGetImageBuffer(sample) else { continue }
            let time = CMSampleBufferGetPresentationTimeStamp(sample)

            try autoreleasepool {
                // 1. Orient + crop to 1920x1080
                var colorOut: CVPixelBuffer?
                CVPixelBufferPoolCreatePixelBuffer(nil, colorPool, &colorOut)
                guard let color = colorOut else { return }
                renderFilled(source, orientation: orientation, into: color)

                // 2. AI depth + temporally smoothed normalization (less flicker)
                let disparity = try estimator.estimate(color)
                let r = DepthEstimator.range(of: disparity)
                if let p = dispRange {
                    dispRange = (p.0 + (r.0 - p.0) * 0.2, p.1 + (r.1 - p.1) * 0.2)
                } else {
                    dispRange = r
                }

                // 3. People
                var stencil: CVPixelBuffer?
                if settings.detectPeople {
                    let handler = VNImageRequestHandler(cvPixelBuffer: color, options: [:])
                    try? handler.perform([segmentation])
                    stencil = segmentation.results?.first?.pixelBuffer
                }

                // 4. Encode
                var outBuffer: CVPixelBuffer?
                CVPixelBufferPoolCreatePixelBuffer(nil, outputPool, &outBuffer)
                guard let out = outBuffer else { return }
                encode(color: color, disparity: disparity, stencil: stencil,
                       dispRange: dispRange ?? r, settings: settings, into: out)

                // 5. Write
                if !started {
                    writer.startSession(atSourceTime: time)
                    started = true
                }
                while !input.isReadyForMoreMediaData {
                    if isCancelled() { return }
                    usleep(2000)
                }
                if !adaptor.append(out, withPresentationTime: time) {
                    throw ConverterError.writer(writer.error?.localizedDescription ?? "append failed")
                }

                // Progress (+ preview every 10 frames)
                let preview = frameIndex % 10 == 0 ? previewImage(out) : nil
                progress(min(time.seconds / duration, 1), preview)
                frameIndex += 1
            }
        }

        if reader.status == .failed {
            writer.cancelWriting()
            throw ConverterError.reader(reader.error?.localizedDescription ?? "unknown error")
        }
        guard started else {
            writer.cancelWriting()
            throw ConverterError.reader("no frames")
        }

        input.markAsFinished()
        let done = DispatchSemaphore(value: 0)
        writer.finishWriting { done.signal() }
        done.wait()
        guard writer.status == .completed else {
            throw ConverterError.writer(writer.error?.localizedDescription ?? "unknown error")
        }
        progress(1, nil)
        return url
    }

    // MARK: - Helpers

    private static func orientation(of t: CGAffineTransform) -> CGImagePropertyOrientation {
        switch (t.a, t.b, t.c, t.d) {
        case (0, 1, -1, 0): return .right
        case (0, -1, 1, 0): return .left
        case (-1, 0, 0, -1): return .down
        default: return .up
        }
    }

    /// Orients the frame and scales it to fill 1920x1080 (center crop).
    private func renderFilled(_ source: CVPixelBuffer, orientation: CGImagePropertyOrientation,
                              into target: CVPixelBuffer) {
        var image = CIImage(cvPixelBuffer: source).oriented(orientation)
        let e = image.extent
        let s = max(1920 / e.width, 1080 / e.height)
        image = image
            .transformed(by: CGAffineTransform(translationX: -e.minX, y: -e.minY))
            .transformed(by: CGAffineTransform(scaleX: s, y: s))
            .transformed(by: CGAffineTransform(translationX: (1920 - e.width * s) / 2,
                                               y: (1080 - e.height * s) / 2))
            .cropped(to: CGRect(x: 0, y: 0, width: 1920, height: 1080))
        ciContext.render(image, to: target, bounds: CGRect(x: 0, y: 0, width: 1920, height: 1080),
                         colorSpace: nil)
    }

    private func cacheTexture(_ buffer: CVPixelBuffer,
                              format: MTLPixelFormat) -> (MTLTexture, CVMetalTexture)? {
        var ref: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(nil, textureCache, buffer, nil, format,
                                                  CVPixelBufferGetWidth(buffer),
                                                  CVPixelBufferGetHeight(buffer), 0, &ref)
        guard let ref, let tex = CVMetalTextureGetTexture(ref) else { return nil }
        return (tex, ref)
    }

    /// Copies a small single-channel buffer into a texture (works for any backing).
    private func copyTexture(_ buffer: CVPixelBuffer, format: MTLPixelFormat,
                             bytesPerPixel: Int) -> MTLTexture? {
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w,
                                                          height: h, mipmapped: false)
        td.usage = .shaderRead
        guard let tex = device.makeTexture(descriptor: td) else { return nil }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer),
              CVPixelBufferGetBytesPerRow(buffer) >= w * bytesPerPixel else { return nil }
        tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base,
                    bytesPerRow: CVPixelBufferGetBytesPerRow(buffer))
        return tex
    }

    private func encode(color: CVPixelBuffer, disparity: CVPixelBuffer, stencil: CVPixelBuffer?,
                        dispRange: (Float, Float), settings: Settings, into out: CVPixelBuffer) {
        guard let colorTex = cacheTexture(color, format: .bgra8Unorm),
              let outTex = cacheTexture(out, format: .bgra8Unorm),
              let cmd = queue.makeCommandBuffer() else { return }
        let (dispFormat, dispBpp) = DepthEstimator.metalFormat(of: disparity)
        let dispTex = copyTexture(disparity, format: dispFormat, bytesPerPixel: dispBpp)
        let stencilTex = stencil.flatMap { copyTexture($0, format: .r8Unorm, bytesPerPixel: 1) }

        let near = min(settings.near, settings.far - 0.01)
        let range = SIMD2<Float>(max(near, 0.01), settings.far)
        var params = ImportParams(depthRange: range,
                                  dispRange: SIMD2(dispRange.0, dispRange.1),
                                  options: SIMD4(settings.invertDepth ? 1 : 0, 0, 0, 0))
        var metadata = MetavidoMetadata.makeStatic(horizontalFOVDegrees: settings.horizontalFOV,
                                                   depthRange: range)

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = outTex.0
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        guard let enc = cmd.makeRenderCommandEncoder(descriptor: pass) else { return }
        enc.setRenderPipelineState(pipeline)
        enc.setFragmentTexture(colorTex.0, index: 0)
        enc.setFragmentTexture(dispTex ?? blackTexture, index: 1)
        enc.setFragmentTexture(stencilTex ?? blackTexture, index: 2)
        enc.setFragmentBytes(&params, length: MemoryLayout<ImportParams>.stride, index: 0)
        enc.setFragmentBytes(&metadata, length: MemoryLayout<Float>.size * MetavidoMetadata.count,
                             index: 1)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        _ = (colorTex.1, outTex.1) // keep CoreVideo textures alive until here
    }

    private func previewImage(_ buffer: CVPixelBuffer) -> UIImage? {
        let image = CIImage(cvPixelBuffer: buffer)
            .transformed(by: CGAffineTransform(scaleX: 0.4, y: 0.4))
        guard let cg = ciContext.createCGImage(image, from: image.extent) else { return nil }
        return UIImage(cgImage: cg)
    }
}

// Must match ImportParams in Shaders.metal (32 bytes)
struct ImportParams {
    var depthRange: SIMD2<Float>
    var dispRange: SIMD2<Float>
    var options: SIMD4<Float>
}
