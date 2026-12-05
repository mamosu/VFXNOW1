#!/bin/bash
# Downloads Apple's Core ML build of Depth Anything V2 Small (Float16, ~50 MB)
# into VFXNOW/, where Xcode compiles it into the app. Run from the repo root.
# Model: https://huggingface.co/apple/coreml-depth-anything-v2-small
set -euo pipefail

BASE="https://huggingface.co/apple/coreml-depth-anything-v2-small/resolve/main"
PKG="DepthAnythingV2SmallF16.mlpackage"
DEST="$(cd "$(dirname "$0")/.." && pwd)/VFXNOW/$PKG"

if [ -f "$DEST/Data/com.apple.CoreML/weights/weight.bin" ]; then
  echo "Model already present: $DEST"
  exit 0
fi

for f in "Manifest.json" \
         "Data/com.apple.CoreML/model.mlmodel" \
         "Data/com.apple.CoreML/weights/weight.bin"; do
  mkdir -p "$(dirname "$DEST/$f")"
  echo "Downloading $f"
  curl -fL --retry 3 -o "$DEST/$f" "$BASE/$PKG/$f"
done

echo "Model ready: $DEST"
du -sh "$DEST"
