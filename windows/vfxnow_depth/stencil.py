"""Person segmentation (MediaPipe selfie segmenter, landscape model)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .paths import locate_model

MODEL_FILE = "selfie_segmenter_landscape.tflite"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
             "selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite")


def ensure_model() -> Path:
    path = locate_model(MODEL_FILE)
    if not path.exists() or path.stat().st_size < 10_000:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    return path


class PersonSegmenter:
    def __init__(self):
        import mediapipe as mp

        vision = mp.tasks.vision
        options = vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.IMAGE,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._mp = mp
        self._segmenter = vision.ImageSegmenter.create_from_options(options)

    def segment(self, frame_bgr: np.ndarray) -> np.ndarray:
        """BGR uint8 -> person confidence mask (float32, 0..1)."""
        small = cv2.resize(frame_bgr, (512, 288), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._segmenter.segment(image)
        masks = result.confidence_masks or []
        if not masks:
            return np.zeros(small.shape[:2], dtype=np.float32)
        # Single-output model: confidence that the pixel is a person.
        mask = masks[-1].numpy_view().astype(np.float32)
        return np.squeeze(mask)

    def close(self):
        self._segmenter.close()
