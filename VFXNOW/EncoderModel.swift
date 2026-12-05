import ARKit
import MetalKit
import SwiftUI

enum CameraPosition { case back, front }

/// App state for the encoder screen: AR session, camera, zoom, depth range, recording.
@MainActor
final class EncoderModel: ObservableObject {
    let session = ARSession()
    let device = MTLCreateSystemDefaultDevice()
    private(set) var renderer: EncoderRenderer?
    weak var view: MTKView?

    /// Back camera needs LiDAR; front camera needs TrueDepth (Face ID devices).
    let backAvailable = ARWorldTrackingConfiguration.isSupported
        && ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth)
    let frontAvailable = ARFaceTrackingConfiguration.isSupported
    var canSwitchCamera: Bool { backAvailable && frontAvailable }

    @Published private(set) var camera: CameraPosition

    @Published var maxDepth: Float {
        didSet {
            UserDefaults.standard.set(maxDepth, forKey: "max_depth")
            renderer?.depthRange = SIMD2(minDepth, maxDepth)
        }
    }
    var minDepth: Float { maxDepth / 50 }

    /// Digital zoom, 1x...5x (metadata FOV follows it).
    @Published var zoom: Float = 1 {
        didSet { renderer?.zoom = zoom }
    }
    static let maxZoom: Float = 5

    @Published var capFrameRate: Bool {
        didSet {
            UserDefaults.standard.set(capFrameRate, forKey: "fps_cap_preference")
            if !isRecording { runSession() }
        }
    }

    @Published private(set) var isRecording = false
    @Published private(set) var recordingStart: Date?
    @Published var message: String?
    @Published private(set) var unsupported: String?
    @Published var showingImport = false

    private var recorder: VideoRecorder?
    private var sessionPausedForImport = false

    init() {
        let d = UserDefaults.standard
        maxDepth = d.object(forKey: "max_depth") != nil ? d.float(forKey: "max_depth") : 5
        capFrameRate = d.object(forKey: "fps_cap_preference") != nil
            ? d.bool(forKey: "fps_cap_preference") : true
        camera = ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) ? .back : .front
    }

    func makeView() -> MTKView {
        let v = MTKView(frame: .zero, device: device)
        v.colorPixelFormat = .bgra8Unorm
        v.framebufferOnly = true
        v.clearColor = MTLClearColorMake(0, 0, 0, 1)
        if let device, renderer == nil {
            renderer = EncoderRenderer(session: session, device: device,
                                       viewFormat: v.colorPixelFormat)
            renderer?.depthRange = SIMD2(minDepth, maxDepth)
            renderer?.zoom = zoom
        }
        v.delegate = renderer
        view = v
        runSession()
        return v
    }

    // MARK: - AR session

    func runSession() {
        guard !sessionPausedForImport else { return }
        guard renderer != nil else {
            unsupported = "Metal isn't available on this device."
            return
        }
        guard backAvailable || frontAvailable else {
            unsupported = "Live recording needs a LiDAR or Face ID device. You can still convert footage with Import."
            return
        }
        unsupported = nil

        let fps = capFrameRate ? 30 : 60
        let config: ARConfiguration

        switch camera {
        case .back:
            let c = ARWorldTrackingConfiguration()
            c.isAutoFocusEnabled = true
            var semantics: ARConfiguration.FrameSemantics = [.smoothedSceneDepth]
            if ARWorldTrackingConfiguration.supportsFrameSemantics([.smoothedSceneDepth, .personSegmentation]) {
                semantics.insert(.personSegmentation)
            }
            c.frameSemantics = semantics
            if let f = Self.pickFormat(ARWorldTrackingConfiguration.supportedVideoFormats, fps: fps) {
                c.videoFormat = f
            }
            config = c

        case .front:
            // TrueDepth gives depth (capturedDepthData); no world tracking,
            // so the camera pose stays (nearly) fixed.
            let c = ARFaceTrackingConfiguration()
            c.maximumNumberOfTrackedFaces = 1
            if ARFaceTrackingConfiguration.supportsFrameSemantics(.personSegmentation) {
                c.frameSemantics = [.personSegmentation]
            }
            if let f = Self.pickFormat(ARFaceTrackingConfiguration.supportedVideoFormats, fps: fps) {
                c.videoFormat = f
            }
            config = c
        }

        view?.preferredFramesPerSecond = fps
        view?.isPaused = false
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    /// Prefers a 4:3 format at the requested frame rate (matches the depth map aspect).
    private static func pickFormat(_ formats: [ARConfiguration.VideoFormat],
                                   fps: Int) -> ARConfiguration.VideoFormat? {
        let matching = formats.filter { $0.framesPerSecond == fps }
        return matching.first(where: {
            abs($0.imageResolution.width / $0.imageResolution.height - 4.0 / 3.0) < 0.01
        }) ?? matching.first ?? formats.first
    }

    func pauseSession() {
        if isRecording { stopRecording() }
        session.pause()
    }

    func switchCamera() {
        guard canSwitchCamera, !isRecording else { return }
        camera = camera == .back ? .front : .back
        zoom = 1
        renderer?.resetCameraState()
        runSession()
    }

    // MARK: - Import

    func openImport() {
        if isRecording { stopRecording() }
        sessionPausedForImport = true
        session.pause()
        view?.isPaused = true
        showingImport = true
    }

    func importClosed() {
        sessionPausedForImport = false
        runSession()
    }

    // MARK: - Recording

    func startRecording() {
        guard !isRecording, let renderer, unsupported == nil else { return }
        do {
            let rec = try VideoRecorder(frameRate: capFrameRate ? 30 : 60)
            // Camera position reset: recorded positions start at the origin.
            if let frame = session.currentFrame {
                renderer.origin = MetavidoMetadata.unityPosition(frame.camera.transform)
            }
            recorder = rec
            renderer.recorder = rec
            isRecording = true
            recordingStart = Date()
        } catch {
            message = "Couldn't start recording: \(error.localizedDescription)"
        }
    }

    func stopRecording() {
        guard isRecording, let rec = recorder else { return }
        renderer?.recorder = nil
        recorder = nil
        isRecording = false
        recordingStart = nil
        rec.finishAndSave { [weak self] error in
            Task { @MainActor in self?.message = error ?? "Saved to Photos" }
        }
    }
}
