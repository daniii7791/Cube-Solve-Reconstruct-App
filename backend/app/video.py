"""Reading frames from uploaded videos with OpenCV."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2

from . import storage

_lock = threading.Lock()


def probe(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("OpenCV can't open this video. Try exporting it as H.264 MP4.")
    try:
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0).to_bytes(4, "little").decode("ascii", "replace").strip("\x00 ").lower()
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, _ = cap.read()
        if not ok:
            raise ValueError("Couldn't decode the first frame. Try exporting it as H.264 MP4.")
    finally:
        cap.release()
    return {"fps": round(fps, 3), "frame_count": count, "width": w, "height": h, "codec": fourcc,
            "duration": round(count / fps, 3) if fps else None}


# Recording spec: 1080p, 50+ fps, under 200 MB.
MAX_BYTES = 200 * 1024 * 1024
MIN_FPS = 49.5  # "50 fps" phones report 49.9x


def spec_problems(info: dict, size_bytes: int) -> tuple[list[str], list[str]]:
    """(errors that block the upload, warnings to show)."""
    errors, warnings = [], []
    if size_bytes > MAX_BYTES:
        errors.append(f"Video is {size_bytes / 2**20:.0f} MB; the limit is 200 MB. Record at 1080p.")
    if info["fps"] < MIN_FPS:
        errors.append(f"Video is {info['fps']:.0f} fps; record at 50 fps or more so turns aren't a blur.")
    if min(info["width"], info["height"]) != 1080:
        warnings.append(f"Video is {info['width']}×{info['height']}; 1080p is recommended.")
    if info.get("codec") in ("hevc", "hvc1", "hev1"):
        warnings.append("Video is HEVC, which most browsers on Windows can't play in the turn labeler. "
                        "On iPhone: Settings → Camera → Formats → Most Compatible.")
    return errors, warnings


def frame_jpeg_path(solve_id: str, index: int) -> Path:
    """Decode one frame (cached as JPEG on disk)."""
    d = storage.solve_dir(solve_id) / "frames"
    p = d / f"{index:06d}.jpg"
    if p.is_file():
        return p
    meta = storage.read_meta(solve_id)
    if index < 0 or index >= meta.get("frame_count", 0):
        raise IndexError(index)
    with _lock:
        cap = cv2.VideoCapture(str(storage.video_path(solve_id)))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
        finally:
            cap.release()
    if not ok:
        raise IndexError(index)
    d.mkdir(exist_ok=True)
    cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return p


def iter_frames(solve_id: str, step: int = 1):
    """Yield (index, BGR frame) sequentially — much faster than seeking for full passes."""
    cap = cv2.VideoCapture(str(storage.video_path(solve_id)))
    try:
        i = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    yield i, frame
            i += 1
    finally:
        cap.release()
