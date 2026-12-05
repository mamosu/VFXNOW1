import AVFoundation
import Metal
import Vision

/// Live capture with AI depth (no ARKit):
///   - front camera, or back camera with every optical lens (0.5x / 1x / 2x / 3x-5x)
///   - Depth Anything V2 runs on its own queue as fast as the Neural Engine allows;
///     color is never held back — each frame uses the newest depth map.
///   - Vision person segmentation runs the same way for the stencil.
final class AICaptureEngine: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()

    private let sessionQueue = DispatchQueue(label: "vfxnow.ai.session")
    private let captureQueue = DispatchQueue(label: "vfxnow.ai.capture", qos: .userInitiated)
    private let depthQueue = DispatchQueue(label: "vfxnow.ai.depth", qos: .userInitiated)
    private let segQueue = DispatchQueue(label: "vfxnow.ai.seg", qos: .userInitiated)

    private let encoder: AIFrameEncoder
    private var estimator: DepthEstimator?
    private let segmentation: VNGeneratePersonSegmentationRequest = {
        let r = VNGeneratePersonSegmentationRequest()
        r.qualityLevel = .balanced
        r.outputPixelFormat = kCVPixelFormatType_OneComponent8
        return r
    }()

    // Shared state (guarded by `lock`)
    private let lock = NSLock()
    private var latestDisparity: CVPixelBuffer?
    private var normalizer = DisparityNormalizer()
    private var latestStencil: CVPixelBuffer?
    private var depthBusy = false
    private var segBusy = false
    private var latestFrame: EncodedFrame?
    private var depthTimestamps: [CFTimeInterval] = []
    private var _recorder: VideoRecorder?
    private var _depthRange = SIMD2<Float>(0.5, 5)

    private(set) var device: AVCaptureDevice?
    /// videoZoomFactor that corresponds to "1x" (2 on devices with an ultra-wide).
    private(set) var baseZoomFactor: CGFloat = 1
    private(set) var lensPresets: [Float] = [1]
    private(set) var zoomRange: ClosedRange<Float> = 1...1
    private(set) var modelError: String?

    init?(encoder: AIFrameEncoder? = AIFrameEncoder()) {
        guard let encoder else { return nil }
        self.encoder = encoder
        super.init()
        do { estimator = try DepthEstimator() }
        catch { modelError = error.localizedDescription }
    }

    // MARK: - Thread-safe accessors

    var recorder: VideoRecorder? {
        get { lock.lock(); defer { lock.unlock() }; return _recorder }
        set { lock.lock(); _recorder = newValue; lock.unlock() }
    }

    var depthRange: SIMD2<Float> {
        get { lock.lock(); defer { lock.unlock() }; return _depthRange }
        set { lock.lock(); _depthRange = newValue; lock.unlock() }
    }

    /// Newest encoded frame, for the on-screen monitor.
    var currentFrame: EncodedFrame? {
        lock.lock(); defer { lock.unlock() }
        return latestFrame
    }

    /// How many depth maps per second the model is producing.
    var depthFPS: Double {
        lock.lock(); defer { lock.unlock() }
        guard let first = depthTimestamps.first, let last = depthTimestamps.last,
              depthTimestamps.count > 1, last > first else { return 0 }
        return Double(depthTimestamps.count - 1) / (last - first)
    }

    // MARK: - Session control

    static var hasUltraWide: Bool {
        AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back) != nil
    }

    /// Starts the camera. `completion` runs on the main queue (nil = success).
    func start(position: AVCaptureDevice.Position, fps: Int,
               completion: @escaping (String?) -> Void) {
        sessionQueue.async { [self] in
            let error = configure(position: position, fps: fps)
            if error == nil { session.startRunning() }
            DispatchQueue.main.async { completion(error) }
        }
    }

    func stop() {
        sessionQueue.async { [self] in
            if session.isRunning { session.stopRunning() }
            lock.lock()
            latestFrame = nil
            latestDisparity = nil
            latestStencil = nil
            normalizer = DisparityNormalizer()
            depthTimestamps.removeAll()
            lock.unlock()
        }
    }

    private func configure(position: AVCaptureDevice.Position, fps: Int) -> String? {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        session.inputs.forEach { session.removeInput($0) }
        session.outputs.forEach { session.removeOutput($0) }

        // Back: a virtual multi-lens device so zoom switches lenses automatically.
        let types: [AVCaptureDevice.DeviceType] = position == .back
            ? [.builtInTripleCamera, .builtInDualWideCamera, .builtInDualCamera, .builtInWideAngleCamera]
            : [.builtInWideAngleCamera]
        let discovery = AVCaptureDevice.DiscoverySession(deviceTypes: types, mediaType: .video,
                                                         position: position)
        guard let device = types.lazy.compactMap({ t in discovery.devices.first { $0.deviceType == t } }).first
        else { return "No camera found." }

        guard let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input)
        else { return "Couldn't open the camera." }
        session.addInput(input)

        // 1920x1080 at the requested frame rate
        session.sessionPreset = .inputPriority
        let format = device.formats.first { f in
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            return d.width == 1920 && d.height == 1080
                && f.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= Double(fps) }
        } ?? device.formats.first { f in
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            return d.width == 1920 && d.height == 1080
        }
        do {
            try device.lockForConfiguration()
            if let format {
                device.activeFormat = format
                let maxFPS = format.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 30
                let rate = CMTime(value: 1, timescale: CMTimeScale(min(Double(fps), maxFPS)))
                device.activeVideoMinFrameDuration = rate
                device.activeVideoMaxFrameDuration = rate
            }
            device.unlockForConfiguration()
        } catch {}
        if format == nil, session.canSetSessionPreset(.hd1920x1080) {
            session.sessionPreset = .hd1920x1080
        }

        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: captureQueue)
        guard session.canAddOutput(output) else { return "Couldn't add video output." }
        session.addOutput(output)

        if let connection = output.connection(with: .video) {
            if connection.isVideoOrientationSupported { connection.videoOrientation = .landscapeRight }
            if position == .front, connection.isVideoMirroringSupported {
                connection.isVideoMirrored = true // selfie view
            }
        }

        // Lens presets
        self.device = device
        let switchOvers = device.virtualDeviceSwitchOverVideoZoomFactors.map { CGFloat(truncating: $0) }
        let uwTypes: [AVCaptureDevice.DeviceType] = [.builtInTripleCamera, .builtInDualWideCamera]
        let hasUW = uwTypes.contains(device.deviceType)
        baseZoomFactor = hasUW ? (switchOvers.first ?? 2) : 1
        var presets: [Float] = hasUW ? [0.5, 1] : [1]
        let teles = switchOvers.dropFirst(hasUW ? 1 : 0).map { Float($0 / baseZoomFactor) }
        if !teles.contains(where: { abs($0 - 2) < 0.1 }) { presets.append(2) } // 2x sensor crop
        presets.append(contentsOf: teles)
        lensPresets = Array(Set(presets.map { ($0 * 10).rounded() / 10 })).sorted()
        let minZ = Float(device.minAvailableVideoZoomFactor / baseZoomFactor)
        let maxZ = Float(min(device.maxAvailableVideoZoomFactor, baseZoomFactor * 10) / baseZoomFactor)
        zoomRange = minZ...max(maxZ, minZ)
        setZoom(1)
        return nil
    }

    /// Sets the zoom in "display" units (0.5 = ultra-wide, 1 = main lens, ...).
    func setZoom(_ display: Float) {
        guard let device else { return }
        let factor = CGFloat(display) * baseZoomFactor
        let clamped = min(max(factor, device.minAvailableVideoZoomFactor),
                          device.maxAvailableVideoZoomFactor)
        do {
            try device.lockForConfiguration()
            device.videoZoomFactor = clamped
            device.unlockForConfiguration()
        } catch {}
    }

    /// Effective horizontal field of view for the current zoom.
    private func currentFOV() -> Float {
        guard let device else { return 65 }
        let base = device.activeFormat.videoFieldOfView * .pi / 180 // at zoom factor 1
        let f = Float(device.videoZoomFactor)
        return 2 * atan(tan(base / 2) / f) * 180 / .pi
    }

    // MARK: - Frames

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pixels = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let time = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)

        // Kick off depth / segmentation if those queues are free.
        lock.lock()
        let runDepth = !depthBusy && estimator != nil
        if runDepth { depthBusy = true }
        let runSeg = !segBusy
        if runSeg { segBusy = true }
        lock.unlock()

        if runDepth, let estimator {
            depthQueue.async { [self] in
                let disparity = try? estimator.estimate(pixels)
                let r = disparity.map(DepthEstimator.range(of:))
                lock.lock()
                if let disparity, let r {
                    latestDisparity = disparity
                    normalizer.update(r, amount: 0.15)
                    depthTimestamps.append(CACurrentMediaTime())
                    if depthTimestamps.count > 30 { depthTimestamps.removeFirst() }
                }
                depthBusy = false
                lock.unlock()
            }
        }
        if runSeg {
            segQueue.async { [self] in
                let handler = VNImageRequestHandler(cvPixelBuffer: pixels, options: [:])
                try? handler.perform([segmentation])
                let mask = segmentation.results?.first?.pixelBuffer
                lock.lock()
                if let mask { latestStencil = mask }
                segBusy = false
                lock.unlock()
            }
        }

        // Encode with the newest depth/stencil available.
        lock.lock()
        let disparity = latestDisparity
        let stencil = latestStencil
        let dispRange = normalizer.range ?? (0, 1)
        let range = _depthRange
        let rec = _recorder
        lock.unlock()

        let metadata = MetavidoMetadata.makeStatic(horizontalFOVDegrees: currentFOV(),
                                                   depthRange: range)
        guard let frame = encoder.encode(color: pixels, disparity: disparity, stencil: stencil,
                                         dispRange: dispRange, depthRange: range,
                                         invert: false, metadata: metadata) else { return }
        lock.lock()
        latestFrame = frame
        lock.unlock()
        rec?.append(frame.buffer, time: time)
    }
}
