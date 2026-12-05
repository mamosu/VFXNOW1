import SwiftUI
import MetalKit

struct MetalPreview: UIViewRepresentable {
    let model: EncoderModel
    func makeUIView(context: Context) -> MTKView { model.makeView() }
    func updateUIView(_ uiView: MTKView, context: Context) {}
}

struct ContentView: View {
    @StateObject private var model = EncoderModel()
    @Environment(\.scenePhase) private var scenePhase
    @State private var pinchBase: Float?

    private let panel = Color(red: 43 / 255, green: 43 / 255, blue: 43 / 255)
    private let accent = Color(red: 0, green: 133 / 255, blue: 1)

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            MetalPreview(model: model)
                .ignoresSafeArea()

            // Keep the UI inside the 16:9 frame area, like the original.
            GeometryReader { geo in
                let rect = fit16x9(in: geo.size)
                overlay
                    .frame(width: rect.width, height: rect.height)
                    .position(x: rect.midX, y: rect.midY)
            }
            .ignoresSafeArea()

            if let text = model.unsupported {
                Text(text)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 420)
                    .font(.system(size: 15, weight: .light, design: .rounded))
                    .foregroundStyle(.white)
                    .padding()
                    .background(panel, in: RoundedRectangle(cornerRadius: 8))
            }
        }
        .simultaneousGesture(
            MagnificationGesture()
                .onChanged { scale in
                    let base = pinchBase ?? model.zoom
                    pinchBase = base
                    model.zoom = min(max(base * Float(scale), 1), EncoderModel.maxZoom)
                }
                .onEnded { _ in pinchBase = nil }
        )
        .statusBarHidden()
        .persistentSystemOverlays(.hidden)
        .onChange(of: scenePhase) { phase in
            switch phase {
            case .active: model.runSession()
            case .background: model.pauseSession()
            default: if model.isRecording { model.stopRecording() }
            }
        }
        .onAppear { UIApplication.shared.isIdleTimerDisabled = true }
        .fullScreenCover(isPresented: $model.showingImport, onDismiss: { model.importClosed() }) {
            ImportView().preferredColorScheme(.dark)
        }
    }

    private var overlay: some View {
        ZStack {
            // Recording tally
            if model.isRecording {
                Rectangle().strokeBorder(Color.red, lineWidth: 2)
            }

            VStack(spacing: 0) {
                HStack(alignment: .top) {
                    configPanel
                    Spacer()
                    recordButton
                }
                Spacer()
                zoomBar
                    .padding(.bottom, 6)
                if let message = model.message {
                    Text(message)
                        .font(.system(size: 12, weight: .light, design: .rounded))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 12).padding(.vertical, 6)
                        .background(panel, in: Capsule())
                        .task(id: message) {
                            try? await Task.sleep(nanoseconds: 3_000_000_000)
                            if model.message == message { model.message = nil }
                        }
                }
            }
            .padding(12)
        }
    }

    private var configPanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Depth Range")
                Spacer()
                Text(String(format: "%.2f - %.2f m", model.minDepth, model.maxDepth))
                    .monospacedDigit()
            }
            .font(.system(size: 12, weight: .light, design: .rounded))
            .foregroundStyle(.white)

            Slider(value: $model.maxDepth, in: 0.1...10)
                .tint(accent)

            Toggle(isOn: $model.capFrameRate) {
                Text("Cap frame rate (30 fps)")
                    .font(.system(size: 12, weight: .light, design: .rounded))
                    .foregroundStyle(.white)
            }
            .toggleStyle(SwitchToggleStyle(tint: accent))
            .scaleEffect(0.85, anchor: .leading)
            .disabled(model.isRecording)
            .opacity(model.isRecording ? 0.4 : 1)
        }
        .frame(width: 300)
    }

    private var recordButton: some View {
        VStack(alignment: .trailing, spacing: 6) {
            Button {
                model.isRecording ? model.stopRecording() : model.startRecording()
            } label: {
                Text(model.isRecording ? "Stop" : "Record")
                    .font(.system(size: 12, weight: .light, design: .rounded))
                    .foregroundStyle(.white)
                    .frame(width: 80, height: 30)
                    .background(panel, in: RoundedRectangle(cornerRadius: 8))
            }
            .buttonStyle(.plain)
            .disabled(model.unsupported != nil)

            if !model.isRecording {
                if model.canSwitchCamera {
                    iconButton("arrow.triangle.2.circlepath.camera",
                               label: model.camera == .back ? "Front" : "Back") {
                        model.switchCamera()
                    }
                }
                iconButton("square.and.arrow.down.on.square", label: "Import") {
                    model.openImport()
                }
            }

            if let start = model.recordingStart {
                TimelineView(.periodic(from: start, by: 1)) { ctx in
                    let s = Int(ctx.date.timeIntervalSince(start))
                    Text(String(format: "● %02d:%02d", s / 60, s % 60))
                        .font(.system(size: 12, weight: .light, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(.red)
                }
            }
        }
    }

    private var zoomBar: some View {
        HStack(spacing: 6) {
            ForEach([Float(1), 2, 3], id: \.self) { z in
                let selected = abs(model.zoom - z) < 0.05
                Button {
                    withAnimation(.easeOut(duration: 0.15)) { model.zoom = z }
                } label: {
                    Text(selected ? String(format: "%.0f×", z)
                         : (model.zoom > z - 0.5 && model.zoom < z + 0.5
                            ? String(format: "%.1f×", model.zoom) : String(format: "%.0f", z)))
                        .font(.system(size: 12, weight: selected ? .semibold : .light, design: .rounded))
                        .foregroundStyle(selected ? Color.yellow : .white)
                        .frame(width: 36, height: 36)
                        .background(panel.opacity(0.85), in: Circle())
                }
                .buttonStyle(.plain)
            }
        }
        .opacity(model.unsupported == nil ? 1 : 0)
    }

    private func iconButton(_ symbol: String, label: String,
                            action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 4) {
                Image(systemName: symbol)
                Text(label)
            }
            .font(.system(size: 12, weight: .light, design: .rounded))
            .foregroundStyle(.white)
            .frame(width: 80, height: 30)
            .background(panel, in: RoundedRectangle(cornerRadius: 8))
        }
        .buttonStyle(.plain)
    }

    private func fit16x9(in size: CGSize) -> CGRect {
        let aspect: CGFloat = 16 / 9
        var w = size.width, h = size.height
        if w / h > aspect { w = h * aspect } else { h = w / aspect }
        return CGRect(x: (size.width - w) / 2, y: (size.height - h) / 2, width: w, height: h)
    }
}
