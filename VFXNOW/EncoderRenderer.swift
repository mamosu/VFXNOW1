import ARKit
import AVFoundation
import Metal
import MetalKit
import CoreVideo

// Must match the structs in Shaders.metal (16 bytes each)
struct EncoderParams {
    var depthRange: SIMD2<Float>
    var padding: SIMD2<Float> = .zero
    var row0: SIMD4<Float>
    var row1: SIMD4<Float>
}

struct MonitorParams {
    var scale: SIMD2<Float>
    var depthRange: SIMD2<Float>
}

/// Pulls ARKit frames, encodes them into Metavido 1920x1080 frames on the GPU,
/// feeds the recorder, and draws the decoded preview into the MTKView.
final class EncoderRenderer: NSObject, MTKViewDelegate {
    // Settings (set from the main thread)
    var depthRange = SIMD2<Float>(0.1, 5)
    var recorder: VideoRecorder?
    var origin = SIMD3<Float>(repeating: 0)
    var zoom: Float = 1
    /// When set, frames come from the AI camera engine instead of ARKit.
    weak var aiEngine: AICaptureEngine?

    /// Call when switching cameras so stale front-camera depth isn't reused.
    func resetCameraState() {
        lastFrontDepth = nil
        aiFrame = nil
        encodedTexture = nil
        encodedTextureRef = nil
        lastTimestamp = -1
    }

    private let session: ARSession
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let encoderPipeline: MTLRenderPipelineState
    private let monitorPipeline: MTLRenderPipelineState
    private let blackTexture: MTLTexture
    private var textureCache: CVMetalTextureCache!
    private var bufferPool: CVPixelBufferPool!

    private var lastTimestamp: TimeInterval = -1
    private var lastFrontDepth: CVPixelBuffer?
    private var aiFrame: EncodedFrame?
    private var encodedTexture: MTLTexture?
    private var encodedTextureRef: CVMetalTexture?
    private let inFlight = DispatchSemaphore(value: 3)

    init?(session: ARSession, device: MTLDevice, viewFormat: MTLPixelFormat) {
        guard let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary() else { return nil }
        self.session = session
        self.device = device
        self.queue = queue

        func pipeline(_ v: String, _ f: String, _ format: MTLPixelFormat) -> MTLRenderPipelineState? {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = library.makeFunction(name: v)
            d.fragmentFunction = library.makeFunction(name: f)
            d.colorAttachments[0].pixelFormat = format
            return try? device.makeRenderPipelineState(descriptor: d)
        }
        guard let enc = pipeline("encoderVertex", "encoderFragment", .bgra8Unorm),
              let mon = pipeline("monitorVertex", "monitorFragment", viewFormat) else { return nil }
        encoderPipeline = enc
        monitorPipeline = mon

        // 1x1 black texture used when depth/stencil aren't available yet
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float,
                                                          width: 1, height: 1, mipmapped: false)
        td.usage = .shaderRead
        guard let black = device.makeTexture(descriptor: td) else { return nil }
        var zero: Float = 0
        black.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                      withBytes: &zero, bytesPerRow: 4)
        blackTexture = black

        super.init()

        CVMetalTextureCacheCreate(nil, nil, device, nil, &textureCache)

        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: 1920,
            kCVPixelBufferHeightKey as String: 1080,
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()
        ]
        CVPixelBufferPoolCreate(nil, nil, attrs as CFDictionary, &bufferPool)
    }

    // MARK: - Texture helpers

    private func texture(_ buffer: CVPixelBuffer, plane: Int,
                         format: MTLPixelFormat) -> (MTLTexture, CVMetalTexture)? {
        let w = CVPixelBufferGetWidthOfPlane(buffer, plane)
        let h = CVPixelBufferGetHeightOfPlane(buffer, plane)
        var ref: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(nil, textureCache, buffer, nil,
                                                  format, w, h, plane, &ref)
        guard let ref, let tex = CVMetalTextureGetTexture(ref) else { return nil }
        return (tex, ref)
    }

    private func texture(_ buffer: CVPixelBuffer,
                         format: MTLPixelFormat) -> (MTLTexture, CVMetalTexture)? {
        let w = CVPixelBufferGetWidth(buffer)
        let h = CVPixelBufferGetHeight(buffer)
        var ref: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(nil, textureCache, buffer, nil,
                                                  format, w, h, 0, &ref)
        guard let ref, let tex = CVMetalTextureGetTexture(ref) else { return nil }
        return (tex, ref)
    }

    /// Fallback for buffers that aren't IOSurface-backed: copy into a new texture.
    private func copyTexture(_ buffer: CVPixelBuffer, format: MTLPixelFormat,
                             bytesPerPixel: Int) -> MTLTexture? {
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w,
                                                          height: h, mipmapped: false)
        td.usage = .shaderRead
        guard let tex = device.makeTexture(descriptor: td) else { return nil }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        guard rowBytes >= w * bytesPerPixel else { return nil }
        tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0,
                    withBytes: base, bytesPerRow: rowBytes)
        return tex
    }

    // MARK: - Encoding

    private func encode(_ frame: ARFrame, into cmd: MTLCommandBuffer) {
        let image = frame.capturedImage
        guard CVPixelBufferGetPlaneCount(image) >= 2,
              let y = texture(image, plane: 0, format: .r8Unorm),
              let cbcr = texture(image, plane: 1, format: .rg8Unorm) else { return }

        // Depth: LiDAR (back camera) or TrueDepth (front camera, ~15 fps,
        // so the latest map is reused between depth frames).
        var depthMap = (frame.smoothedSceneDepth ?? frame.sceneDepth)?.depthMap
        if depthMap == nil, let dd = frame.capturedDepthData {
            let f32 = dd.depthDataType == kCVPixelFormatType_DepthFloat32
                ? dd : dd.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32)
            lastFrontDepth = f32.depthDataMap
        }
        if depthMap == nil { depthMap = lastFrontDepth }
        let depth = depthMap.flatMap { texture($0, format: .r32Float) }
        let depthTex = depth?.0 ?? depthMap.flatMap {
            copyTexture($0, format: .r32Float, bytesPerPixel: 4)
        }
        let stencil = frame.segmentationBuffer.flatMap { texture($0, format: .r8Unorm) }

        var outBuffer: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, bufferPool, &outBuffer)
        guard let outBuffer, let out = texture(outBuffer, format: .bgra8Unorm) else { return }

        // Parameters
        let range = depthRange
        let z = max(zoom, 1)

        // Frame uv -> camera image uv. displayTransform handles the 4:3 -> 16:9
        // crop and the front camera's orientation; zoom crops around the center.
        let toCamera = frame.displayTransform(for: .landscapeRight,
                                              viewportSize: MetavidoMetadata.frameSize).inverted()
        let iz = CGFloat(1 / z)
        let zoomT = CGAffineTransform(a: iz, b: 0, c: 0, d: iz,
                                      tx: 0.5 - 0.5 * iz, ty: 0.5 - 0.5 * iz)
        let t = zoomT.concatenating(toCamera)
        var params = EncoderParams(depthRange: range,
                                   row0: SIMD4(Float(t.a), Float(t.c), Float(t.tx), 0),
                                   row1: SIMD4(Float(t.b), Float(t.d), Float(t.ty), 0))
        var metadata = MetavidoMetadata.make(camera: frame.camera, origin: origin,
                                             zoom: z, depthRange: range)

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = out.0
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        guard let enc = cmd.makeRenderCommandEncoder(descriptor: pass) else { return }
        enc.setRenderPipelineState(encoderPipeline)
        enc.setFragmentTexture(y.0, index: 0)
        enc.setFragmentTexture(cbcr.0, index: 1)
        enc.setFragmentTexture(depthTex ?? blackTexture, index: 2)
        enc.setFragmentTexture(stencil?.0 ?? blackTexture, index: 3)
        enc.setFragmentBytes(&params, length: MemoryLayout<EncoderParams>.stride, index: 0)
        enc.setFragmentBytes(&metadata, length: MemoryLayout<Float>.size * MetavidoMetadata.count, index: 1)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()

        encodedTexture = out.0
        encodedTextureRef = out.1

        // Keep CoreVideo textures alive until the GPU is done, then record.
        let refs: [CVMetalTexture?] = [y.1, cbcr.1, depth?.1, stencil?.1, out.1]
        let rec = recorder
        let time = CMTime(value: CMTimeValue(frame.timestamp * 1_000_000), timescale: 1_000_000)
        cmd.addCompletedHandler { _ in
            _ = refs
            rec?.append(outBuffer, time: time)
        }
    }

    // MARK: - MTKViewDelegate

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        inFlight.wait()
        guard let cmd = queue.makeCommandBuffer() else { inFlight.signal(); return }
        cmd.addCompletedHandler { [inFlight] _ in inFlight.signal() }

        if let ai = aiEngine {
            // AI capture encodes on its own queue; just show its newest frame.
            aiFrame = ai.currentFrame // holds the texture's CoreVideo backing
            encodedTexture = aiFrame?.texture
            encodedTextureRef = nil
        } else if let frame = session.currentFrame, frame.timestamp != lastTimestamp {
            lastTimestamp = frame.timestamp
            encode(frame, into: cmd)
        }

        if let pass = view.currentRenderPassDescriptor, let drawable = view.currentDrawable {
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1)
            if let enc = cmd.makeRenderCommandEncoder(descriptor: pass) {
                if let encoded = encodedTexture {
                    // Aspect-fit the 16:9 frame
                    let viewAspect = Float(view.drawableSize.width / max(view.drawableSize.height, 1))
                    let frameAspect: Float = 16.0 / 9.0
                    let scale = viewAspect > frameAspect
                        ? SIMD2<Float>(frameAspect / viewAspect, 1)
                        : SIMD2<Float>(1, viewAspect / frameAspect)
                    var params = MonitorParams(scale: scale, depthRange: depthRange)
                    enc.setRenderPipelineState(monitorPipeline)
                    enc.setVertexBytes(&params, length: MemoryLayout<MonitorParams>.stride, index: 0)
                    enc.setFragmentBytes(&params, length: MemoryLayout<MonitorParams>.stride, index: 0)
                    enc.setFragmentTexture(encoded, index: 0)
                    enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
                }
                enc.endEncoding()
            }
            cmd.present(drawable)
        }
        cmd.commit()
    }
}
