"""Cube bounding-box labels.

A label is {"box": [x0, y0, x1, y1]} in normalised image coordinates (0..1),
or {"box": None} meaning "no cube in this frame" (a useful negative example).
"""

from __future__ import annotations

MIN_SIZE = 0.01  # boxes smaller than 1% of the frame are mistakes


def validate(label: dict | None) -> dict:
    if label is None or label.get("box") is None:
        return {"box": None}
    b = label["box"]
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        raise ValueError("box must be [x0, y0, x1, y1]")
    x0, y0, x1, y1 = (float(v) for v in b)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    x0, y0, x1, y1 = (min(1.0, max(0.0, v)) for v in (x0, y0, x1, y1))
    if x1 - x0 < MIN_SIZE or y1 - y0 < MIN_SIZE:
        raise ValueError("box is too small")
    return {"box": [round(x0, 6), round(y0, 6), round(x1, 6), round(y1, 6)]}


def yolo_line(box: list[float]) -> str:
    """Ultralytics detection label: class cx cy w h (normalised)."""
    x0, y0, x1, y1 = box
    return f"0 {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"
