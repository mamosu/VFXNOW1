import CoreImage
import CoreML
import CoreVideo
import Metal

/// Runs Apple's Core ML build of Depth Anything V2 (Small, Float16).
///
/// The model (DepthAnythingV2SmallF16.mlpackage) is downloaded by
/// `scripts/fetch_model.sh` at build time and compiled into the app bundle.
/// Input: "image" 518x392 RGB. Output: "depth" grayscale relative inverse
/// depth (disparity — brighter = closer), same 518x392 size.
final class DepthEstimator {
    static let inputSize = CGSize(width: 518, height: 392)

    private let model: MLModel
    private let input: CVPixelBuffer
    private let context = CIContext(options: [.workingColorSpace: NSNull()])

    enum EstimatorError: LocalizedError {
        case modelMissing, noOutput
        var errorDescription: String? {
            switch self {
            case .modelMissing:
                return "The Depth Anything model isn't in this build. Rebuild with scripts/fetch_model.sh (Codemagic does this automatically)."
            case .noOutput:
                return "The depth model returned no depth map."
            }
        }
    }

    init() throws {
        guard let url = Bundle.main.url(forResource: "DepthAnythingV2SmallF16",
                                        withExtension: "mlmodelc") else {
            throw EstimatorError.modelMissing
        }
        let config = MLModelConfiguration()
        config.computeUnits = .all // Neural Engine when available
        model = try MLModel(contentsOf: url, configuration: config)

        var buffer: CVPixelBuffer?
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()]
        CVPixelBufferCreate(nil, Int(Self.inputSize.width), Int(Self.inputSize.height),
                            kCVPixelFormatType_32ARGB, attrs as CFDictionary, &buffer)
        guard let buffer else { throw EstimatorError.noOutput }
        input = buffer
    }

    /// Estimates disparity for a full 16:9 frame. The frame is stretched to the
    /// model's input size, so the output lines up with the whole frame.
    func estimate(_ frame: CVPixelBuffer) throws -> CVPixelBuffer {
        let w = CGFloat(CVPixelBufferGetWidth(frame))
        let h = CGFloat(CVPixelBufferGetHeight(frame))
        let image = CIImage(cvPixelBuffer: frame)
            .transformed(by: CGAffineTransform(scaleX: Self.inputSize.width / w,
                                               y: Self.inputSize.height / h))
        context.render(image, to: input)

        let features = try MLDictionaryFeatureProvider(
            dictionary: ["image": MLFeatureValue(pixelBuffer: input)])
        let result = try model.prediction(from: features)
        guard let depth = result.featureValue(for: "depth")?.imageBufferValue else {
            throw EstimatorError.noOutput
        }
        return depth
    }

    /// Min/max of a single-channel depth map (Float16, Float32 or 8-bit).
    static func range(of buffer: CVPixelBuffer) -> (Float, Float) {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return (0, 1) }
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        let format = CVPixelBufferGetPixelFormatType(buffer)
        var lo = Float.greatestFiniteMagnitude, hi = -Float.greatestFiniteMagnitude

        for y in 0..<h {
            let row = base.advanced(by: y * rowBytes)
            for x in 0..<w {
                let v: Float
                switch format {
                case kCVPixelFormatType_OneComponent16Half, kCVPixelFormatType_DepthFloat16,
                     kCVPixelFormatType_DisparityFloat16:
                    v = Float(row.assumingMemoryBound(to: Float16.self)[x])
                case kCVPixelFormatType_OneComponent8:
                    v = Float(row.assumingMemoryBound(to: UInt8.self)[x]) / 255
                default:
                    v = row.assumingMemoryBound(to: Float.self)[x]
                }
                if v.isFinite { lo = min(lo, v); hi = max(hi, v) }
            }
        }
        return lo <= hi ? (lo, hi) : (0, 1)
    }

    /// Metal pixel format and bytes per pixel for a depth map.
    static func metalFormat(of buffer: CVPixelBuffer) -> (MTLPixelFormat, Int) {
        switch CVPixelBufferGetPixelFormatType(buffer) {
        case kCVPixelFormatType_OneComponent16Half, kCVPixelFormatType_DepthFloat16,
             kCVPixelFormatType_DisparityFloat16:
            return (.r16Float, 2)
        case kCVPixelFormatType_OneComponent8:
            return (.r8Unorm, 1)
        default:
            return (.r32Float, 4)
        }
    }
}
