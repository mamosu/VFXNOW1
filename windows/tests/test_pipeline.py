"""End-to-end test: synthetic video -> Metavido -> decode and verify.

    python -m tests.test_pipeline            # fake depth model (no download)
    VFXNOW_REAL_MODEL=1 python -m tests.test_pipeline   # real Depth Anything V2
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vfxnow_depth import convert as conv, metavido  # noqa: E402
from vfxnow_depth.paths import ffmpeg_exe  # noqa: E402


class FakeDepth:
    """Left = near (high disparity), right = far."""
    using_gpu = False

    def __init__(self, *a, **k):
        pass

    def estimate(self, frame):
        h, w = 392, 518
        return np.tile(np.linspace(1.0, 0.0, w, dtype=np.float32), (h, 1))


def make_video(path: Path, seconds: float = 2.0, size=(1280, 720)):
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", f"testsrc2=size={size[0]}x{size[1]}:rate=30:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
                   check=True)


def main() -> int:
    real = os.environ.get("VFXNOW_REAL_MODEL") == "1"
    if not real:
        conv.DepthEstimator = FakeDepth  # type: ignore

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "input.mp4"
        make_video(src)
        # Portrait clip too, to exercise cropping
        src_portrait = tmp / "portrait.mp4"
        make_video(src_portrait, 1.0, (720, 1280))

        settings = conv.Settings(near=0.5, far=8.0, hfov=70, people=real, smoothing=1.0)
        converter = conv.Converter(settings, status=lambda s: print("status:", s))
        log = lambda p, img, msg: None  # noqa: E731

        for s in (src, src_portrait):
            out = conv.output_path_for(s)
            converter.convert(s, out, log)
            assert out.exists() and out.stat().st_size > 10_000, "no output"

            cap = cv2.VideoCapture(str(out))
            ok, frame = cap.read()
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            assert ok and frame.shape == (1080, 1920, 3), frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            meta = metavido.read_metadata(rgb)
            print(f"{s.name}: {n} frames, metadata:", np.round(meta, 4))
            assert np.allclose(meta[:8], 0), meta
            assert abs(meta[9] - 0.5) < 1e-6 and abs(meta[10] - 8.0) < 1e-6, meta
            expected_vfov = metavido.static_metadata(70, 0.5, 8.0)[8]
            assert abs(meta[8] - expected_vfov) < 1e-6, meta
            assert 0 <= meta[11] < 1

            if not real:
                # Decode depth: left edge should be near, right edge far
                z = rgb[:540, :960].astype(np.float32) / 255
                row = metavido.decode_depth(z[270], 0.5, 8.0)
                # Expected: same mapping applied to the fake disparity
                disp = cv2.resize(FakeDepth().estimate(None), (960, 540))[270]
                lo, hi = np.percentile(FakeDepth().estimate(None)[::4, ::4], [0.5, 99.5])
                expect = metavido.disparity_to_depth(disp, lo, hi, 0.5, 8.0, False)
                err = np.abs(row - expect)[20:-20] / expect[20:-20]
                print(f"  depth near {row[30]:.2f} m (exp {expect[30]:.2f}), "
                      f"far {row[-30]:.2f} m (exp {expect[-30]:.2f}), "
                      f"median rel. error {np.median(err):.1%}, 95th {np.percentile(err, 95):.1%}")
                assert np.median(err) < 0.03 and np.percentile(err, 95) < 0.08, "depth mismatch"

            if s is src:
                probe = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(out)],
                                       capture_output=True, text=True).stderr
                assert "Audio:" in probe, "audio track missing"
                print("  audio kept")

    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
