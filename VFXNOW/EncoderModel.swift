import ARKit
import MetalKit
import SwiftUI

enum CameraPosition { case back, front }

/// Where depth comes from.
///  - lidar: ARKit + LiDAR (back camera, main lens): metric depth + camera tracking
///  - ai:    Depth Anything V2 on a regular camera feed: front camera or any back lens
enum DepthSource { case lidar, ai }

/// App state for the encoder screen: camera, depth source, zoom, depth range, recording.
@MainActor
final class EncoderModel: ObservableObject {
    let session = ARSession()
    let device = MTLCreateSystemDefaultDevice()
    let aiEngine = AICaptureEngine()
    private(set) var renderer: EncoderRenderer?
    weak var view: MTKView?

    let lidarAvailable = ARWorldTrackingConfiguration.isSupported
        && ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth)

    @Published private(set) var camera: CameraPosition = .back
    @Published private(set) var depthSource: DepthSource

    /// True when frames come from the AI engine rather than ARKit.
    var usingAI: Bool { camera == .front || depthSource == .ai || !lidarAvailable }

    @Published var maxDepth: Float {
        didSet {
            UserDefaults.standard.set(maxDepth, forKey: "max_depth")
            applyDepthRange()
        }
    }
    /// LiDAR keeps the original Metavido ratio (far / 50); AI depth is relative,
    /// so a closer near plane spreads it better.
    var minDepth: Float { usingAI ? maxDepth / 10 : maxDepth / 50 }

    /// Zoom in "display" units: 0.5 = ultra-wide, 1 = main lens, 2/3/5 = tele.
    @Published var zoom: Float = 1 {
        didSet {
            if usingAI { aiEngine?.setZoom(zoom) } else { renderer?.zoom = zoom }
        }
    }
    @Published private(set) var zoomPresets: [Float] = [1, 2, 3]
    @Published private(set) var zoomRange: ClosedRange<Float> = 1...5
    private var pendingZoom: Float?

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
    @Published private(set) var aiDepthFPS: Double = 0

    private var recorder: VideoRecorder?
    private var sessionPausedForImport = false
    private var fpsTimer: Timer?

    init() {
        let d = UserDefaults.standard
        maxDepth = d.object(forKey: "max_depth") != nil ? d.float(forKey: "max_depth") : 5
        capFrameRate = d.object(forKey: "fps_cap_preference") != nil
            ? d.bool(forKey: "fps_cap_preference") : true
        depthSource = ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) ? .lidar : .ai

        fpsTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                self.aiDepthFPS = self.usingAI ? (self.aiEngine?.depthFPS ?? 0) : 0
            }
        }
    }

    func makeView() -> MTKView {
        let v = MTKView(frame: .zero, device: device)
        v.colorPixelFormat = .bgra8Unorm
        v.framebufferOnly = true
        v.clearColor = MTLClearColorMake(0, 0, 0, 1)
        if let device, renderer == nil {
            renderer = EncoderRenderer(session: session, device: device,
                                       viewFormat: v.colorPixelFormat)
        }
        v.delegate = renderer
        view = v
        runSession()
        return v
    }

    private func applyDepthRange() {
        let range = SIMD2(minDepth, maxDepth)
        renderer?.depthRange = range
        aiEngine?.depthRange = range
    }

    // MARK: - Sessions

    func runSession() {
        guard !sessionPausedForImport else { return }
        guard let renderer else {
            unsupported = "Metal isn't available on this device."
            return
        }
        unsupported = nil
        applyDepthRange()
        let fps = capFrameRate ? 30 : 60
        view?.preferredFramesPerSecond = fps
        view?.isPaused = false

        if usingAI {
            session.pause()
            guard let aiEngine else {
                unsupported = "Couldn't start the AI camera."
                return
            }
            renderer.aiEngine = aiEngine
            let target = pendingZoom ?? 1
            pendingZoom = nil
            aiEngine.start(position: camera == .front ? .front : .back, fps: fps) { [weak self] error in
                Task { @MainActor in
                    guard let self else { return }
                    if let error { self.message = error; return }
                    self.zoomPresets = aiEngine.lensPresets
                    self.zoomRange = aiEngine.zoomRange
                    self.zoom = min(max(target, self.zoomRange.lowerBound), self.zoomRange.upperBound)
                    if let modelError = aiEngine.modelError { self.message = modelError }
                }
            }
        } else {
            aiEngine?.stop()
            renderer.aiEngine = nil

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
            session.run(c, options: [.resetTracking, .removeExistingAnchors])

            // ARKit only uses the main lens: digital zoom 1x-5x. The 0.5x button
            // switches to AI depth so the ultra-wide lens can be used.
            zoomPresets = (AICaptureEngine.hasUltraWide ? [0.5] : []) + [1, 2, 3]
            zoomRange = 1...5
            zoom = 1
        }
    }

    /// Prefers a 4:3 format at the requested frame rate (matches the LiDAR depth aspect).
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
        aiEngine?.stop()
    }

    func switchCamera() {
        guard !isRecording else { return }
        camera = camera == .back ? .front : .back
        pendingZoom = nil
        renderer?.resetCameraState()
        runSession()
    }

    func setDepthSource(_ source: DepthSource) {
        guard !isRecording, source != depthSource, camera == .back else { return }
        if source == .lidar && !lidarAvailable { return }
        depthSource = source
        pendingZoom = nil
        renderer?.resetCameraState()
        runSession()
    }

    /// Zoom button tapped. In LiDAR mode, 0.5x switches to AI depth (ultra-wide lens).
    func selectZoom(_ z: Float) {
        if !usingAI && z < 1 {
            guard !isRecording else { return }
            depthSource = .ai
            pendingZoom = z
            renderer?.resetCameraState()
            runSession()
        } else {
            zoom = min(max(z, zoomRange.lowerBound), zoomRange.upperBound)
        }
    }

    // MARK: - Import

    func openImport() {
        if isRecording { stopRecording() }
        sessionPausedForImport = true
        session.pause()
        aiEngine?.stop()
        view?.isPaused = true
        showingImport = true
    }

    func importClosed() {
        sessionPausedForImport = false
        renderer?.resetCameraState()
        runSession()
    }

    // MARK: - Recording

    func startRecording() {
        guard !isRecording, let renderer, unsupported == nil else { return }
        do {
            let rec = try VideoRecorder(frameRate: capFrameRate ? 30 : 60)
            // Camera position reset (LiDAR mode): recorded positions start at the origin.
            if !usingAI, let frame = session.currentFrame {
                renderer.origin = MetavidoMetadata.unityPosition(frame.camera.transform)
            }
            recorder = rec
            renderer.recorder = rec
            aiEngine?.recorder = rec
            isRecording = true
            recordingStart = Date()
        } catch {
            message = "Couldn't start recording: \(error.localizedDescription)"
        }
    }

    func stopRecording() {
        guard isRecording, let rec = recorder else { return }
        renderer?.recorder = nil
        aiEngine?.recorder = nil
        recorder = nil
        isRecording = false
        recordingStart = nil
        rec.finishAndSave { [weak self] error in
            Task { @MainActor in self?.message = error ?? "Saved to Photos" }
        }
    }
}
