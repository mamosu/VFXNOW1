# VFXNOW — Encoder

VFXNOW is a native iOS app (Swift, ARKit and Metal) that rebuilds the **Encoder** scene from [keijiro/Metavido](https://github.com/keijiro/Metavido). Metavido is public domain (the Unlicense). You don't need Unity: the whole app builds in Xcode.

It records AR-ready video. Every 1920×1080 frame holds four things:

```
+-----+-----+  C: color (camera, 16:9 crop)
|  Z  |     |  Z: depth, encoded as hue
+-----+  C  |  S: human stencil (red channel)
| S/M |     |  M: camera pose + lens metadata barcode (blue channel)
+-----+-----+
```

The layout, depth encoding and metadata barcode match the original Metavido encoder byte for byte. That means clips should play in the Metavido **Decoder** scene and in any other Metavido tools.

## Features (same as the original Encoder scene)
- **Depth Range slider.** Sets the farthest depth (0.1–10 m). The nearest depth is always the farthest ÷ 50, as in the original. The app remembers your setting.
- **Record / Stop.** A red border shows while recording, plus a timer. Clips save to Photos automatically.
- **Camera position reset.** When you press Record, the current camera position becomes the origin (0, 0, 0).
- **Cap frame rate (30 fps).** On by default, to avoid overheating. The original kept this switch in the iOS Settings app; here it's on the main screen.
- **Live preview.** The preview is decoded from the encoded frame itself. Zebra stripes mark areas outside the depth range, blue lines are depth contours every 25 cm, and a yellow outline marks people.
- Recording stops by itself if the app goes into the background.

## New in 1.1
- **Convert existing footage (Import).** Pick any video from Photos. The **Depth Anything V2** AI model (Apple's Core ML build, on the Neural Engine) estimates depth for every frame, and Vision cuts out people. The result is saved to Photos as a Metavido clip.
  - Depth Anything gives *relative* depth. **Near** and **Far** set the real-world scale, and **Field of view** sets the lens. The camera is treated as fixed.
  - **Invert depth** is there in case near and far come out swapped.
  - This works on any iPhone; it doesn't need LiDAR.
- **Two depth modes** (back camera), switched with **LiDAR | AI**:
  - **LiDAR:** ARKit with the LiDAR scanner. Depth is in real meters and camera movement is tracked. It only works with the main lens, so zoom is digital (1×–5×).
  - **AI:** Depth Anything V2 runs live on a regular camera feed, so you can use **every real lens: 0.5× ultra-wide, 1×, 2×, and 3×/5× telephoto**, plus smooth zoom between them. Tapping **.5** in LiDAR mode switches to AI automatically. Depth is relative (set the scale with the slider) and camera movement isn't tracked.
- **Front camera.** Uses AI depth on every frame, so it isn't capped at TrueDepth's 15 fps, and it works on any iPhone. Color always records at full frame rate, and each frame uses the newest depth map (about 25–30 depth maps per second on recent iPhones; the live rate is shown on screen).
- **Zoom.** Pinch, or tap the lens buttons. The recorded field of view follows the lens and zoom, so 3D tools stay lined up.

The AI model (about 50 MB) isn't stored in the repo. `scripts/fetch_model.sh` downloads it from Hugging Face during each Codemagic build. If you build in Xcode, run that script once first.

## Requirements
- A Mac with **Xcode 16 or newer**
- For back-camera recording, an iPhone or iPad **with LiDAR** (iPhone 12 Pro or newer Pro models, or an iPad Pro from 2020 or later). The front camera needs Face ID. Import works on any device running iOS 16 or later.
- iOS 16 or newer
- An **Apple Developer Program** membership ($99/yr). TestFlight needs one.

## Run it on your phone
1. Open `VFXNOW.xcodeproj` in Xcode.
2. Click the **VFXNOW** project, open the **VFXNOW** target, then **Signing & Capabilities**.
   - **Team:** choose your developer team.
   - **Bundle Identifier:** change `com.yourname.vfxnow` to something unique, such as `com.yourcompany.vfxnow`.
3. Plug in your LiDAR iPhone, select it as the run destination, and press ▶︎ **Run**.

## Upload to TestFlight
1. In [App Store Connect](https://appstoreconnect.apple.com), open **Apps**, tap **+**, then **New App**. Choose platform iOS and name it **VFXNOW**. Pick the same bundle ID you set in Xcode.
2. In Xcode, set the run destination to **Any iOS Device (arm64)**.
3. Choose **Product › Archive**.
4. When the Organizer window opens, choose **Distribute App › App Store Connect › Upload**.
5. Wait about 5–30 minutes for the build to finish processing. Then open **TestFlight** in App Store Connect and add yourself or your testers.
   - The Info.plist already declares that the app uses no non-exempt encryption, so App Store Connect won't ask about export compliance.
6. Before each new upload, raise **Build** (`CURRENT_PROJECT_VERSION`) in the target's **General** tab.

## No Mac? Build in the cloud with Codemagic
Everything here can be done from a phone or a Windows PC in a web browser.

1. **Apple Developer Program.** Join at developer.apple.com/programs. It costs $99/yr, and there's no way around it for TestFlight.
2. **Register the app ID.** At developer.apple.com, go to **Certificates, IDs & Profiles › Identifiers › +**, choose **App IDs › App**, and enter a bundle ID such as `com.yourname.vfxnow`.
3. **Create the app.** In App Store Connect, go to **Apps › + › New App**. Use the name VFXNOW and pick the bundle ID from step 2. Afterwards, open **App Information** and copy the numeric **Apple ID**.
4. **Make an API key.** In App Store Connect, go to **Users and Access › Integrations › App Store Connect API › +**, give the key **App Manager** access, and download the `.p8` file. Write down the **Issuer ID** and **Key ID** too.
5. **Put the code on GitHub.** Create a repository and upload the contents of this folder, so that `codemagic.yaml` sits at the top level of the repository.
6. **Set up Codemagic.** Sign up at codemagic.io with your GitHub account. Under **Teams › Personal Account › Integrations › Developer Portal**, add the API key from step 4 and name it `VFXNOW Key`.
7. **Edit `codemagic.yaml`.** Fill in the three lines marked `EDIT ME`.
8. **Build.** In Codemagic, add the repository and click **Start new build**, choosing the `vfxnow-testflight` workflow. The build takes about 5–10 minutes. Apple then processes it, and it shows up in the TestFlight app on your iPhone.

The free plan gives 500 macOS build minutes a month, which is plenty for this app. If a build fails, open the build log in Codemagic and copy the error.

## Files
| File | What it does |
|---|---|
| `VFXNOW/Shaders.metal` | Encoder shader (frame layout, depth-to-hue, barcode) and the preview shader |
| `VFXNOW/Metadata.swift` | Builds the 12-float metadata: pose converted to Unity space, field of view, center shift, depth range, hash |
| `VFXNOW/EncoderRenderer.swift` | Turns ARKit frames into Metal textures, runs the encoder pass, feeds the recorder, draws the preview |
| `VFXNOW/VideoRecorder.swift` | H.264 1920×1080 at 30 Mbps through AVAssetWriter, then saves to Photos |
| `VFXNOW/EncoderModel.swift` | AR session settings (smoothed LiDAR depth and person segmentation), recording state |
| `VFXNOW/ContentView.swift` | The interface |

## Notes
- The bitrate is set high (30 Mbps) because compression artifacts in the hue channel become depth noise. You can change it in `VideoRecorder.swift`.
- If a device can't run person segmentation together with LiDAR depth, the app records depth only and leaves the stencil channel black.
- Credit: the Metavido format and the original Unity encoder are by Keijiro Takahashi.
