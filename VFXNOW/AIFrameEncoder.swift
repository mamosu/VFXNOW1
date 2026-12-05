import CoreVideo
import Metal

// Must match ImportParams in Shaders.metal (32 bytes)
struct ImportParams {
    var depthRange: SIMD2<Float>
    var dispRange: SIMD2<Float>
    var options: SIMD4<Float>
}

/// One encoded Metavido frame (keeps its CoreVideo texture alive).
struct EncodedFrame {
    let buffer: CVPixelBuffer
    let texture: MTLTexture
    let textureRef: CVMetalTexture
}

/// GPU encoder for AI-depth frames: a 1920x1080 BGRA color frame +
/// Depth Anything disparity + optional person stencil -> Metavido frame.
/// Used by live AI capture (front camera / optical lenses) and footage import.
final class AIFrameEncoder {
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private let blackTexture: MTLTexture
    private var textureCache: CVMetalTextureCache!
    private var outputPool: CVPixelBufferPool!

    static let bgraAttributes: [String: Any] = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        kCVPixelBufferWidthKey as String: 1920,
        kCVPixelBufferHeightKey as String: 1080,
        kCVPixelBufferMetalCompatibilityKey as String: true,
        kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()
    ]

    init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary() else { return nil }
        self.device = device
        self.queue = queue

        let d = MTLRenderPipelineDescriptor()
        d.vertexFunction = library.makeFunction(name: "encoderVertex")
        d.fragmentFunction = library.makeFunction(name: "importEncoderFragment")
        d.colorAttachments[0].pixelFormat = .bgra8Unorm
        guard let p = try? device.makeRenderPipelineState(descriptor: d) else { return nil }
        pipeline = p

        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm,
                                                          width: 1, height: 1, mipmapped: false)
        td.usage = .shaderRead
        guard let black = device.makeTexture(descriptor: td) else { return nil }
        var zero: UInt8 = 0
        black.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                      withBytes: &zero, bytesPerRow: 1)
        blackTexture = black

        CVMetalTextureCacheCreate(nil, nil, device, nil, &textureCache)
        CVPixelBufferPoolCreate(nil, nil, Self.bgraAttributes as CFDictionary, &outputPool)
    }

    func cacheTexture(_ buffer: CVPixelBuffer,
                      format: MTLPixelFormat) -> (MTLTexture, CVMetalTexture)? {
        var ref: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(nil, textureCache, buffer, nil, format,
                                                  CVPixelBufferGetWidth(buffer),
                                                  CVPixelBufferGetHeight(buffer), 0, &ref)
        guard let ref, let tex = CVMetalTextureGetTexture(ref) else { return nil }
        return (tex, ref)
    }

    /// Copies a small single-channel buffer into a texture (works for any backing).
    func copyTexture(_ buffer: CVPixelBuffer, format: MTLPixelFormat,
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

    /// Encodes one frame. Blocks until the GPU is done (~1-2 ms).
    func encode(color: CVPixelBuffer, disparity: CVPixelBuffer?, stencil: CVPixelBuffer?,
                dispRange: (Float, Float), depthRange: SIMD2<Float>, invert: Bool,
                metadata: [Float]) -> EncodedFrame? {
        guard let colorTex = cacheTexture(color, format: .bgra8Unorm) else { return nil }
        var outBuffer: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, outputPool, &outBuffer)
        guard let outBuffer, let outTex = cacheTexture(outBuffer, format: .bgra8Unorm),
              let cmd = queue.makeCommandBuffer() else { return nil }

        let dispTex = disparity.flatMap { d -> MTLTexture? in
            let (format, bpp) = DepthEstimator.metalFormat(of: d)
            return copyTexture(d, format: format, bytesPerPixel: bpp)
        }
        let stencilTex = stencil.flatMap { copyTexture($0, format: .r8Unorm, bytesPerPixel: 1) }

        var params = ImportParams(depthRange: depthRange,
                                  dispRange: SIMD2(dispRange.0, dispRange.1),
                                  options: SIMD4(invert ? 1 : 0, 0, 0, 0))
        var meta = metadata

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = outTex.0
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        guard let enc = cmd.makeRenderCommandEncoder(descriptor: pass) else { return nil }
        enc.setRenderPipelineState(pipeline)
        enc.setFragmentTexture(colorTex.0, index: 0)
        enc.setFragmentTexture(dispTex ?? blackTexture, index: 1)
        enc.setFragmentTexture(stencilTex ?? blackTexture, index: 2)
        enc.setFragmentBytes(&params, length: MemoryLayout<ImportParams>.stride, index: 0)
        enc.setFragmentBytes(&meta, length: MemoryLayout<Float>.size * MetavidoMetadata.count,
                             index: 1)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        _ = colorTex.1 // keep the source texture alive until the GPU is done
        return EncodedFrame(buffer: outBuffer, texture: outTex.0, textureRef: outTex.1)
    }
}

/// Smooths Depth Anything's per-frame min/max to reduce flicker.
struct DisparityNormalizer {
    private(set) var range: (Float, Float)?
    mutating func update(_ r: (Float, Float), amount: Float = 0.2) {
        if let p = range {
            range = (p.0 + (r.0 - p.0) * amount, p.1 + (r.1 - p.1) * amount)
        } else {
            range = r
        }
    }
}
