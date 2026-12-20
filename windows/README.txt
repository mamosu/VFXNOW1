VFXNOW Depth for Windows
========================

Converts any video into Metavido format (the same as the VFXNOW iPhone app):

  +-----+-----+  C: your video (color)
  |  Z  |     |  Z: AI depth (Depth Anything V2), hue-encoded
  +-----+  C  |  S: person cutout (red channel)
  | S/M |     |  M: camera/lens metadata barcode (blue channel)
  +-----+-----+

HOW TO USE
1. Unzip the whole folder somewhere (e.g. Documents). Keep all files together.
2. Double-click VFXNOW-Depth.exe.
   Windows may say "Windows protected your PC" because the app isn't signed:
   click "More info" -> "Run anyway".
3. Add videos, adjust Near / Far / Field of view, click Convert.
4. Results are saved as <name>_metavido.mp4 (next to the original, or in the
   folder you chose).

SETTINGS
- Near / Far: the real-world distance range the depth is mapped to. The AI only
  knows what is closer or farther, not exact meters, so these set the scale.
- Field of view: the horizontal angle of the camera that shot the video
  (phone main camera ~65-70, ultra-wide ~100-110, 2x zoom ~40).
- Invert depth: flip this if near and far come out reversed.
- Depth model: Small (fast, Apache-2.0 license, works for commercial work) or
  Base (sharper, ~400 MB download on first use, non-commercial license only).

The camera is treated as fixed (normal videos have no tracking data).
Uses your GPU (NVIDIA/AMD/Intel via DirectML); falls back to CPU if needed.

COMMAND LINE
  VFXNOW-Depth.exe --cli video.mp4 [more.mp4] -o outfolder --near 0.3 --far 6 --fov 65

Depth Anything V2: https://github.com/DepthAnything/Depth-Anything-V2
Metavido format: https://github.com/keijiro/Metavido
