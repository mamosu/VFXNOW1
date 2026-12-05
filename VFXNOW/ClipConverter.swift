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

    private let encoder: AIFrameEncoder
    private var colorPool: CVPixelBufferPool!
    private let ciContext = CIContext(options: [.workingColorSpace: NSNull()])

    init() throws {
        guard let encoder = AIFrameEncoder() else { throw ConverterError.metal }
        self.encoder = encoder
        CVPixelBufferPoolCreate(nil, nil, AIFrameEncoder.bgraAttributes as CFDictionary, &colorPool)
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
        var normalizer = DisparityNormalizer()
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
                normalizer.update(DepthEstimator.range(of: disparity))

                // 3. People
                var stencil: CVPixelBuffer?
                if settings.detectPeople {
                    let handler = VNImageRequestHandler(cvPixelBuffer: color, options: [:])
                    try? handler.perform([segmentation])
                    stencil = segmentation.results?.first?.pixelBuffer
                }

                // 4. Encode
                let near = max(min(settings.near, settings.far - 0.01), 0.01)
                let range = SIMD2<Float>(near, settings.far)
                let metadata = MetavidoMetadata.makeStatic(
                    horizontalFOVDegrees: settings.horizontalFOV, depthRange: range)
                guard let frame = encoder.encode(color: color, disparity: disparity,
                                                 stencil: stencil,
                                                 dispRange: normalizer.range ?? (0, 1),
                                                 depthRange: range,
                                                 invert: settings.invertDepth,
                                                 metadata: metadata) else { return }
                let out = frame.buffer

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

    private func previewImage(_ buffer: CVPixelBuffer) -> UIImage? {
        let image = CIImage(cvPixelBuffer: buffer)
            .transformed(by: CGAffineTransform(scaleX: 0.4, y: 0.4))
        guard let cg = ciContext.createCGImage(image, from: image.extent) else { return nil }
        return UIImage(cgImage: cg)
    }
}
