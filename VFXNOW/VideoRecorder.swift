import AVFoundation
import Photos

/// Writes encoded 1920x1080 BGRA frames to an H.264 .mov and saves it to Photos.
final class VideoRecorder {
    let url: URL
    private let writer: AVAssetWriter
    private let input: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private let queue = DispatchQueue(label: "vfxnow.recorder")
    private var started = false
    private var finished = false
    private var lastTime = CMTime.invalid

    init(frameRate: Int) throws {
        url = FileManager.default.temporaryDirectory
            .appendingPathComponent("VFXNOW_\(Int(Date().timeIntervalSince1970)).mov")
        try? FileManager.default.removeItem(at: url)

        writer = try AVAssetWriter(outputURL: url, fileType: .mov)

        let settings = Self.videoSettings(frameRate: frameRate)

        input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = true
        adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input,
                                                       sourcePixelBufferAttributes: nil)
        guard writer.canAdd(input) else {
            throw NSError(domain: "VFXNOW", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Can't add video input"])
        }
        writer.add(input)
    }

    /// H.264 1920x1080 settings shared by live recording and footage import.
    static func videoSettings(frameRate: Int) -> [String: Any] {
        return [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: 1920,
            AVVideoHeightKey: 1080,
            AVVideoCompressionPropertiesKey: [
                // High bitrate: depth is stored as hue, so compression
                // artifacts translate directly into depth noise.
                AVVideoAverageBitRateKey: 30_000_000,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                AVVideoExpectedSourceFrameRateKey: frameRate,
                AVVideoMaxKeyFrameIntervalKey: frameRate
            ],
            AVVideoColorPropertiesKey: [
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2
            ]
        ]
    }

    /// Thread-safe. Frames arriving while the encoder is busy are dropped.
    func append(_ buffer: CVPixelBuffer, time: CMTime) {
        queue.async { [self] in
            guard !finished else { return }
            if !started {
                guard writer.startWriting() else { return }
                writer.startSession(atSourceTime: time)
                started = true
            }
            guard writer.status == .writing,
                  input.isReadyForMoreMediaData,
                  !lastTime.isValid || time > lastTime else { return }
            if adaptor.append(buffer, withPresentationTime: time) { lastTime = time }
        }
    }

    /// Finishes the file and saves it to the photo library.
    /// `completion` is called on the main queue with nil on success or an error message.
    func finishAndSave(completion: @escaping (String?) -> Void) {
        queue.async { [self] in
            finished = true
            guard started, writer.status == .writing else {
                writer.cancelWriting()
                DispatchQueue.main.async { completion("Nothing was recorded.") }
                return
            }
            input.markAsFinished()
            writer.finishWriting { [self] in
                guard writer.status == .completed else {
                    let msg = writer.error?.localizedDescription ?? "Recording failed."
                    DispatchQueue.main.async { completion(msg) }
                    return
                }
                Self.saveToPhotos(url, completion: completion)
            }
        }
    }

    static func saveToPhotos(_ url: URL, completion: @escaping (String?) -> Void) {
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                DispatchQueue.main.async {
                    completion("No permission to save to Photos. Enable it in Settings › VFXNOW.")
                }
                return
            }
            PHPhotoLibrary.shared().performChanges({
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: url)
            }) { ok, error in
                try? FileManager.default.removeItem(at: url)
                DispatchQueue.main.async {
                    completion(ok ? nil : (error?.localizedDescription ?? "Couldn't save video."))
                }
            }
        }
    }
}
