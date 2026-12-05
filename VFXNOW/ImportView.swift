import SwiftUI
import PhotosUI
import CoreTransferable
import UniformTypeIdentifiers

/// A video picked from Photos, copied to a temporary file.
struct PickedMovie: Transferable {
    let url: URL
    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(contentType: .movie) { movie in
            SentTransferredFile(movie.url)
        } importing: { received in
            let dest = FileManager.default.temporaryDirectory
                .appendingPathComponent("source_\(UUID().uuidString).\(received.file.pathExtension)")
            try? FileManager.default.removeItem(at: dest)
            try FileManager.default.copyItem(at: received.file, to: dest)
            return PickedMovie(url: dest)
        }
    }
}

@MainActor
final class ImportModel: ObservableObject {
    @Published var settings = ClipConverter.Settings()
    @Published var sourceURL: URL?
    @Published var loading = false
    @Published var converting = false
    @Published var progress: Double = 0
    @Published var preview: UIImage?
    @Published var status: String?

    private var cancelFlag = CancelFlag()

    final class CancelFlag: @unchecked Sendable {
        private let lock = NSLock()
        private var value = false
        var isSet: Bool { lock.lock(); defer { lock.unlock() }; return value }
        func set() { lock.lock(); value = true; lock.unlock() }
    }

    func load(_ item: PhotosPickerItem?) {
        guard let item else { return }
        loading = true
        status = nil
        preview = nil
        Task {
            do {
                let movie = try await item.loadTransferable(type: PickedMovie.self)
                sourceURL = movie?.url
                if movie == nil { status = "Couldn't load that video." }
            } catch {
                status = "Couldn't load that video: \(error.localizedDescription)"
            }
            loading = false
        }
    }

    func convert() {
        guard let source = sourceURL, !converting else { return }
        converting = true
        progress = 0
        status = nil
        let flag = CancelFlag()
        cancelFlag = flag
        let settings = self.settings

        Task.detached(priority: .userInitiated) {
            do {
                let converter = try ClipConverter()
                let url = try converter.convert(source: source, settings: settings,
                                                isCancelled: { flag.isSet }) { p, image in
                    Task { @MainActor in
                        self.progress = p
                        if let image { self.preview = image }
                    }
                }
                await MainActor.run { self.status = "Saving to Photos…" }
                VideoRecorder.saveToPhotos(url) { error in
                    Task { @MainActor in
                        self.status = error ?? "Saved to Photos ✓"
                        self.converting = false
                    }
                }
            } catch {
                await MainActor.run {
                    self.status = error.localizedDescription
                    self.converting = false
                }
            }
        }
    }

    func cancel() { cancelFlag.set() }
}

struct ImportView: View {
    @StateObject private var model = ImportModel()
    @State private var pickerItem: PhotosPickerItem?
    @Environment(\.dismiss) private var dismiss

    private let accent = Color(red: 0, green: 133 / 255, blue: 1)

    var body: some View {
        NavigationStack {
            HStack(alignment: .top, spacing: 20) {
                // Left: preview
                VStack(spacing: 12) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 8).fill(Color(white: 0.12))
                        if let preview = model.preview {
                            Image(uiImage: preview).resizable().scaledToFit()
                        } else {
                            Text(model.sourceURL == nil ? "Choose a video to convert"
                                                        : "Preview appears while converting")
                                .font(.system(size: 13, weight: .light, design: .rounded))
                                .foregroundStyle(.secondary)
                        }
                    }
                    .aspectRatio(16 / 9, contentMode: .fit)

                    if model.converting {
                        ProgressView(value: model.progress).tint(accent)
                    }
                    if let status = model.status {
                        Text(status)
                            .font(.system(size: 12, weight: .light, design: .rounded))
                            .foregroundStyle(.secondary)
                    }
                }
                .frame(maxWidth: .infinity)

                // Right: settings
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        PhotosPicker(selection: $pickerItem, matching: .videos) {
                            Label(model.sourceURL == nil ? "Choose video" : "Choose another video",
                                  systemImage: "film")
                        }
                        .disabled(model.converting)
                        if model.loading { ProgressView() }

                        slider("Near", value: $model.settings.near, range: 0.05...3, unit: "m")
                        slider("Far", value: $model.settings.far, range: 1...30, unit: "m")
                        slider("Field of view", value: $model.settings.horizontalFOV,
                               range: 20...120, unit: "°", decimals: 0)

                        Toggle("Detect people (stencil)", isOn: $model.settings.detectPeople)
                        Toggle("Invert depth", isOn: $model.settings.invertDepth)

                        Text("Depth comes from the Depth Anything V2 AI model. It's relative, so Near/Far set the real-world scale. The camera is treated as fixed.")
                            .font(.system(size: 11, weight: .light, design: .rounded))
                            .foregroundStyle(.secondary)

                        if model.converting {
                            Button("Cancel", role: .destructive) { model.cancel() }
                        } else {
                            Button {
                                model.convert()
                            } label: {
                                Text("Convert").frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(accent)
                            .disabled(model.sourceURL == nil || model.loading)
                        }
                    }
                    .font(.system(size: 13, weight: .light, design: .rounded))
                }
                .frame(width: 300)
            }
            .padding()
            .navigationTitle("Convert footage")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Done") {
                        model.cancel()
                        dismiss()
                    }
                }
            }
        }
        .onChange(of: pickerItem) { item in model.load(item) }
        .interactiveDismissDisabled(model.converting)
    }

    private func slider(_ title: String, value: Binding<Float>, range: ClosedRange<Float>,
                        unit: String, decimals: Int = 2) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title)
                Spacer()
                Text(String(format: "%.\(decimals)f \(unit)", value.wrappedValue)).monospacedDigit()
            }
            Slider(value: value, in: range).tint(accent)
        }
        .disabled(model.converting)
    }
}
