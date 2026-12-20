"""Where models live.

1. Next to the app (bundled models in the release zip): <app>/models
2. Otherwise the per-user cache: %LOCALAPPDATA%/VFXNOW Depth/models
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def app_dir() -> Path:
    if getattr(sys, "frozen", False):          # PyInstaller build
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent.parent


def cache_models_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    return Path(base) / "VFXNOW Depth" / "models"


def locate_model(filename: str) -> Path:
    """Bundled copy if present, else the cache path (download target)."""
    bundled = app_dir() / "models" / filename
    if bundled.exists():
        return bundled
    return cache_models_dir() / filename


def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()
