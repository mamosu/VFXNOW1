"""Video -> Metavido conversion pipeline."""

from __future__ import annotations

import random
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from . import metavido
from .depth import DepthEstimator, RangeSmoother
from .paths import ffmpeg_exe


@dataclass
class Settings:
    near: float = 0.3            # meters
    far: float = 6.0             # meters
    hfov: float = 65.0           # horizontal field of view, degrees
    invert: bool = False         # flip near/far if the model output looks reversed
    people: bool = True          # person stencil (MediaPipe)
    model: str = "small"         # "small" (Apache-2.0) or "base" (non-commercial)
    smoothing: float = 0.15      # 0..1, lower = steadier depth scale between frames
    crf: int = 12                # H.264 quality (lower = better/larger)
    keep_audio: bool = True


ProgressFn = Callable[[float, Optional[np.ndarray], str], None]


def output_path_for(src: Path, out_dir: Optional[Path] = None) -> Path:
    return (out_dir or src.parent) / f"{src.stem}_metavido.mp4"


class Converter:
    """Reusable: loads the models once, converts many videos."""

    def __init__(self, settings: Settings, status: Callable[[str], None] = lambda s: None):
        self.settings = settings
        status("Loading depth model…")
        self.depth = DepthEstimator(settings.model,
                                    progress=lambda p: status(f"Downloading depth model… {p:.0%}"))
        self.segmenter = None
        if settings.people:
            try:
                from .stencil import PersonSegmenter
                status("Loading person model…")
                self.segmenter = PersonSegmenter()
            except Exception as e:  # stencil is optional
                status(f"Person cutout unavailable ({e}); continuing without it")
        status("Using GPU" if self.depth.using_gpu else "Using CPU (no compatible GPU found)")

    def convert(self, src: Path, dst: Path, progress: ProgressFn,
                cancel: Optional[threading.Event] = None) -> Path:
        s = self.settings
        near = max(0.01, min(s.near, s.far - 0.01))
        far = s.far

        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise RuntimeError(f"Couldn't open {src.name}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not (1 <= fps <= 240):
            fps = 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        dst.parent.mkdir(parents=True, exist_ok=True)
        cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{metavido.FRAME_W}x{metavido.FRAME_H}",
               "-r", f"{fps:.6f}", "-i", "-"]
        if s.keep_audio:
            cmd += ["-i", str(src), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k",
                    "-shortest"]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(s.crf),
                # Convert with the BT.709 matrix *and* tag it as BT.709. A mismatch
                # shifts hue, which is depth here (measured ~13 cm error).
                "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-movflags", "+faststart", str(dst)]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        ff = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                              creationflags=flags)

        smoother = RangeSmoother(s.smoothing)
        rng = random.Random()
        index = 0
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("Cancelled")
                ok, frame = cap.read()
                if not ok:
                    break

                color = metavido.fill_16x9(frame)
                disparity = self.depth.estimate(color)
                lo, hi = smoother.update(disparity)
                depth_m = metavido.disparity_to_depth(disparity, lo, hi, near, far, s.invert)
                stencil = self.segmenter.segment(color) if self.segmenter else None
                meta = metavido.static_metadata(s.hfov, near, far, rng)
                out = metavido.assemble(color, depth_m, stencil, meta, near, far)

                try:
                    ff.stdin.write(out.tobytes())
                except (BrokenPipeError, OSError):
                    break

                index += 1
                if index % 5 == 1 or (total and index >= total):
                    preview = cv2.resize(out, (480, 270), interpolation=cv2.INTER_AREA)
                    frac = index / total if total else 0.0
                    progress(min(frac, 1.0), preview, f"{src.name}: frame {index}" +
                             (f" / {total}" if total else ""))
        except BaseException:
            ff.kill()
            cap.release()
            try:
                dst.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        finally:
            cap.release()

        ff.stdin.close()
        err = ff.stderr.read().decode(errors="replace")
        if ff.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {err.strip()[-500:]}")
        if index == 0:
            raise RuntimeError(f"No frames could be read from {src.name}")
        progress(1.0, None, f"Saved {dst.name}")
        return dst
