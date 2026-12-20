"""Depth Anything V2 (ONNX) on ONNX Runtime — DirectML GPU (any DX12 card,
including NVIDIA) with automatic CPU fallback.

Output is relative inverse depth (disparity): larger = closer.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .paths import locate_model

MODELS = {
    # name: (filename, url, license note)
    "small": ("depth_anything_v2_small.onnx",
              "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx",
              "Apache-2.0"),
    "base": ("depth_anything_v2_base.onnx",
             "https://huggingface.co/onnx-community/depth-anything-v2-base/resolve/main/onnx/model.onnx",
             "CC-BY-NC-4.0 (non-commercial use only)"),
}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def model_path(name: str) -> Path:
    return locate_model(MODELS[name][0])


def ensure_model(name: str, progress=None) -> Path:
    """Returns the model file, downloading it first if needed."""
    path = model_path(name)
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    url = MODELS[name][1]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")

    def hook(blocks, block_size, total):
        if progress and total > 0:
            progress(min(blocks * block_size / total, 1.0))

    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    tmp.replace(path)
    return path


class DepthEstimator:
    def __init__(self, name: str = "small", input_height: int = 518, progress=None):
        import onnxruntime as ort

        path = ensure_model(name, progress)
        providers = ["CPUExecutionProvider"]
        if os.environ.get("VFXNOW_FORCE_CPU") != "1":
            available = ort.get_available_providers()
            for p in ("CUDAExecutionProvider", "DmlExecutionProvider"):
                if p in available:
                    providers.insert(0, p)
                    break

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if "DmlExecutionProvider" in providers:
            # Required by the DirectML provider
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            self.session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        except Exception:
            self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

        self.provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_height = input_height

    @property
    def using_gpu(self) -> bool:
        return self.provider != "CPUExecutionProvider"

    def _input_size(self, w: int, h: int) -> tuple[int, int]:
        # Keep the aspect ratio; both sides must be multiples of 14 (ViT patch size)
        th = self.input_height
        tw = max(14, round(th * w / h / 14) * 14)
        return tw, th

    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray:
        """BGR uint8 frame -> disparity (float32, model resolution)."""
        h, w = frame_bgr.shape[:2]
        tw, th = self._input_size(w, h)
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_CUBIC),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        out = self.session.run([self.output_name], {self.input_name: x})[0]
        return np.squeeze(out).astype(np.float32)


class RangeSmoother:
    """Smooths the per-frame disparity range to reduce flicker.

    Uses robust percentiles so a few outlier pixels don't squash the range.
    """

    def __init__(self, amount: float = 0.15):
        self.amount = amount
        self.lo = None
        self.hi = None

    def update(self, disparity: np.ndarray) -> tuple[float, float]:
        sample = disparity[::4, ::4]
        lo, hi = np.percentile(sample, [0.5, 99.5])
        if self.lo is None:
            self.lo, self.hi = float(lo), float(hi)
        else:
            a = self.amount
            self.lo += (float(lo) - self.lo) * a
            self.hi += (float(hi) - self.hi) * a
        return self.lo, self.hi
