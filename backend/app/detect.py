"""Runs the trained cube box detector."""

from __future__ import annotations

import threading
from pathlib import Path

from . import storage

MODEL_PATH = storage.ROOT.parent / "models" / "cube_box.pt"

_model = None
_model_mtime = 0.0
_lock = threading.Lock()


def model_available() -> bool:
    return MODEL_PATH.is_file()


def _get_model():
    """Load (or reload after retraining) the model."""
    global _model, _model_mtime
    mtime = MODEL_PATH.stat().st_mtime
    if _model is None or mtime != _model_mtime:
        from ultralytics import YOLO  # slow import; only when needed

        _model = YOLO(str(MODEL_PATH))
        _model_mtime = mtime
    return _model


def detect(image, min_conf: float = 0.25) -> dict | None:
    """Most confident cube in a BGR image (or image path): normalised [x0, y0, x1, y1] and confidence."""
    if not model_available():
        return None
    with _lock:
        model = _get_model()
        result = model.predict(str(image) if isinstance(image, Path) else image, verbose=False, conf=min_conf)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return None
    best = int(result.boxes.conf.argmax())
    box = [round(float(v), 6) for v in result.boxes.xyxyn[best]]
    return {"conf": round(float(result.boxes.conf[best]), 4), "box": box}
