import ARKit
import MetalKit
import SwiftUI

/// App state for the encoder screen: AR session, depth range, recording.
@MainActor
final class EncoderModel: ObservableObject {
    let session = ARSession()
    let device = MTLCreateSystemDefaultDevice()
    private(set) var renderer: EncoderRenderer?
    weak var view: MTKView?

    @Published var maxDepth: Float {
        didSet {
            UserDefaults.standard.set(maxDepth, forKey: "max_depth")
            renderer?.depthRange = SIMD2(minDepth, maxDepth)
        }
    }
    var minDepth: Float { maxDepth / 50 }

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

    private var recorder: VideoRecorder?

    init() {
        let d = UserDefaults.standard
        maxDepth = d.object(forKey: "max_depth") != nil ? d.float(forKey: "max_depth") : 5
        capFrameRate = d.object(forKey: "fps_cap_preference") != nil
            ? d.bool(forKey: "fps_cap_preference") : true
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
        }
        v.delegate = renderer
        view = v
        runSession()
        return v
    }

    // MARK: - AR session

    func runSession() {
        guard ARWorldTrackingConfiguration.isSupported,
              ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) else {
            unsupported = "VFXNOW needs an iPhone or iPad with a LiDAR scanner."
            return
        }
        if renderer == nil {
            unsupported = "Metal isn't available on this device."
            return
        }

        let config = ARWorldTrackingConfiguration()
        config.isAutoFocusEnabled = true

        var semantics: ARConfiguration.FrameSemantics = [.smoothedSceneDepth]
        if ARWorldTrackingConfiguration.supportsFrameSemantics([.smoothedSceneDepth, .personSegmentation]) {
            semantics.insert(.personSegmentation)
        }
        config.frameSemantics = semantics

        // 30 fps cap keeps the phone cool on long takes; 60 fps otherwise.
        let fps = capFrameRate ? 30 : 60
        let formats = ARWorldTrackingConfiguration.supportedVideoFormats
        if let f = formats.first(where: { $0.framesPerSecond == fps &&
                                          $0.imageResolution == CGSize(width: 1920, height: 1440) })
            ?? formats.first(where: { $0.framesPerSecond == fps }) {
            config.videoFormat = f
        }
        view?.preferredFramesPerSecond = fps

        session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    func pauseSession() {
        if isRecording { stopRecording() }
        session.pause()
    }

    // MARK: - Recording

    func startRecording() {
        guard !isRecording, let renderer else { return }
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
