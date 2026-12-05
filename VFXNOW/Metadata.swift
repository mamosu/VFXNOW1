import ARKit
import simd

/// The 12 floats burnt into every Metavido frame as a barcode.
///
/// Layout (matches the original Metavido `Metadata` struct):
///   0-2  camera position (Unity space)
///   3-5  camera rotation xyz (Unity space, w reconstructed, w >= 0)
///   6-7  projection center shift (m02, m12)
///   8    vertical field of view (radians, for a 16:9 frame)
///   9-10 depth range (near, far) in meters
///   11   random hash (lets decoders detect new frames)
///
/// ARKit uses a right-handed coordinate system; Unity (and therefore the
/// Metavido decoder) uses a left-handed one. We mirror the Z axis to convert.
enum MetavidoMetadata {
    static let count = 12

    static let frameSize = CGSize(width: 1920, height: 1080)

    /// Camera position converted to Unity space.
    static func unityPosition(_ t: simd_float4x4) -> SIMD3<Float> {
        let p = t.columns.3
        return SIMD3(p.x, p.y, -p.z)
    }

    /// Camera rotation converted to Unity space.
    static func unityRotation(_ t: simd_float4x4) -> simd_quatf {
        let m = simd_float3x3(SIMD3(t.columns.0.x, t.columns.0.y, t.columns.0.z),
                              SIMD3(t.columns.1.x, t.columns.1.y, t.columns.1.z),
                              SIMD3(t.columns.2.x, t.columns.2.y, t.columns.2.z))
        let q = simd_quatf(m)
        return simd_quatf(ix: -q.imag.x, iy: -q.imag.y, iz: q.imag.z, r: q.real)
    }

    /// Live capture: pose from ARKit, lens from the camera intrinsics.
    /// `zoom` is the digital zoom factor (1 = no zoom).
    static func make(camera: ARCamera,
                     origin: SIMD3<Float>,
                     zoom: Float,
                     depthRange: SIMD2<Float>) -> [Float] {
        // Projection for the encoded 16:9 frame (landscape, full width)
        let proj = camera.projectionMatrix(for: .landscapeRight,
                                           viewportSize: frameSize,
                                           zNear: 0.01, zFar: 100)
        return pack(position: unityPosition(camera.transform) - origin,
                    rotation: unityRotation(camera.transform),
                    m00: proj.columns.0.x * zoom,
                    m02: proj.columns.2.x * zoom,
                    m12: proj.columns.2.y * zoom,
                    depthRange: depthRange)
    }

    /// Imported footage: fixed camera at the origin with a given horizontal FOV.
    static func makeStatic(horizontalFOVDegrees: Float,
                           depthRange: SIMD2<Float>) -> [Float] {
        let hfov = horizontalFOVDegrees * .pi / 180
        return pack(position: .zero,
                    rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
                    m00: 1 / tan(hfov / 2),
                    m02: 0, m12: 0,
                    depthRange: depthRange)
    }

    private static func pack(position p: SIMD3<Float>,
                             rotation q: simd_quatf,
                             m00: Float, m02: Float, m12: Float,
                             depthRange: SIMD2<Float>) -> [Float] {
        // Rotation with a non-negative w, so w can be reconstructed
        let sign: Float = q.real < 0 ? -1 : 1
        let m11 = m00 * 16 / 9 // Y-factor for 16:9, same as the original
        let fov = atan(1 / m11) * 2
        return [p.x, p.y, p.z,
                q.imag.x * sign, q.imag.y * sign, q.imag.z * sign,
                m02, m12, fov,
                depthRange.x, depthRange.y,
                Float.random(in: 0..<1)]
    }
}
