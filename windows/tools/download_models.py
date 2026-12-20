"""Downloads the bundled models into windows/models (used by the build)."""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vfxnow_depth.depth import MODELS  # noqa: E402
from vfxnow_depth.stencil import MODEL_FILE, MODEL_URL  # noqa: E402

dest = Path(__file__).resolve().parent.parent / "models"
dest.mkdir(exist_ok=True)
for name, url in [(MODELS["small"][0], MODELS["small"][1]), (MODEL_FILE, MODEL_URL)]:
    path = dest / name
    if not path.exists():
        print("Downloading", url, flush=True)
        urllib.request.urlretrieve(url, path)
    print(f"{name}: {path.stat().st_size / 1e6:.1f} MB")
