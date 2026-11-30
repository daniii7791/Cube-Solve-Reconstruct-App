"""Per-frame cube crops + motion for the turn model.

For each solve, every frame is run through the box detector, the box track is
smoothed, and a square crop around the cube is cut out (grayscale, CROP px).
Dense optical flow between consecutive crops gives the motion. Everything is
cached in data/turncache/<solve>.npz so training runs don't redo it.
"""

from __future__ import annotations

import numpy as np
import cv2

from . import detect, storage, video

CROP = 96
MARGIN = 1.5          # crop side = MARGIN x the larger box side (keeps the fingers in view)
CACHE = storage.ROOT / "turncache"
VERSION = 1


def _smooth(track: np.ndarray, k: int = 7) -> np.ndarray:
    """Running median then mean over k frames, per column."""
    pad = k // 2
    p = np.pad(track, ((pad, pad), (0, 0)), mode="edge")
    med = np.stack([np.median(p[i:i + k], axis=0) for i in range(len(track))])
    p = np.pad(med, ((pad, pad), (0, 0)), mode="edge")
    return np.stack([p[i:i + k].mean(axis=0) for i in range(len(track))])


def cache_path(solve_id: str):
    return CACHE / f"{solve_id}.npz"


def load(solve_id: str) -> dict:
    p = cache_path(solve_id)
    if p.is_file():
        d = np.load(p)
        if int(d["version"]) == VERSION:
            return {k: d[k] for k in d.files}
    return build(solve_id)


def pts(solve_id: str) -> np.ndarray:
    """Presentation time (s) of every decoded frame. Phone videos have a variable frame
    rate, so decoded frame i is NOT at i / fps; the drift reaches 20+ frames."""
    p = CACHE / f"{solve_id}_pts.npy"
    if p.is_file():
        return np.load(p)
    cap = cv2.VideoCapture(str(storage.video_path(solve_id)))
    ts = []
    try:
        while cap.grab():
            ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    finally:
        cap.release()
    out = np.array(ts)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(p, out)
    return out


def label_to_index(solve_id: str, frames, fps: float | None = None) -> np.ndarray:
    """Labeller frame numbers (browser: floor(time * fps)) -> decoded frame index."""
    t = pts(solve_id)
    fps = fps or storage.read_meta(solve_id)["fps"]
    times = (np.asarray(frames, dtype=np.float64) + 0.5) / fps
    return np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(t) - 1)


def index_to_label(solve_id: str, indices, fps: float | None = None) -> np.ndarray:
    """Decoded frame index -> labeller frame number."""
    t = pts(solve_id)
    fps = fps or storage.read_meta(solve_id)["fps"]
    i = np.asarray(indices)
    nxt = np.append(t[1:], t[-1] + 1 / fps)
    mid = (t[i] + nxt[i]) / 2           # the middle of the time this frame is on screen
    return np.floor(mid * fps).astype(int)


RGB_CROP = 128
RGB_MARGIN = 1.25


def load_rgb(solve_id: str) -> np.ndarray:
    """Colour crops (n, RGB_CROP, RGB_CROP, 3) along the same smoothed box track."""
    p = CACHE / f"{solve_id}_rgb.npy"
    if p.is_file():
        return np.load(p)
    track = load(solve_id)["track"].astype(np.float64)
    out = np.empty((len(track), RGB_CROP, RGB_CROP, 3), np.uint8)
    dst = np.float32([[0, 0], [RGB_CROP, 0], [0, RGB_CROP]])
    for i, frame in video.iter_frames(solve_id):
        if i >= len(track):
            break
        x, y, s = track[i]
        half = s / MARGIN * RGB_MARGIN / 2
        src = np.float32([[x - half, y - half], [x + half, y - half], [x - half, y + half]])
        crop = cv2.warpAffine(frame, cv2.getAffineTransform(src, dst), (RGB_CROP, RGB_CROP),
                              flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        out[i] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    np.save(p, out)
    return out


def build(solve_id: str, log=print) -> dict:
    frames = []
    boxes = []
    found = []
    last = None
    for i, frame in video.iter_frames(solve_id):
        det = detect.detect(frame, min_conf=0.2)
        if det:
            last = det["box"]
        boxes.append(last if last is not None else [np.nan] * 4)
        found.append(det is not None)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if i % 200 == 0:
            log(f"  {solve_id}: frame {i}")
    if not frames:
        raise ValueError("no frames")
    h, w = frames[0].shape
    b = np.array(boxes, dtype=np.float64)
    # Frames before the first detection take the first box.
    first = np.argmax(~np.isnan(b[:, 0])) if (~np.isnan(b[:, 0])).any() else None
    if first is None:
        raise ValueError("cube never detected")
    b[:first] = b[first]
    cx = (b[:, 0] + b[:, 2]) / 2 * w
    cy = (b[:, 1] + b[:, 3]) / 2 * h
    side = np.maximum((b[:, 2] - b[:, 0]) * w, (b[:, 3] - b[:, 1]) * h) * MARGIN
    track = _smooth(np.stack([cx, cy, side], axis=1))

    crops = np.empty((len(frames), CROP, CROP), np.uint8)
    for i, (g, (x, y, s)) in enumerate(zip(frames, track)):
        half = s / 2
        src = np.float32([[x - half, y - half], [x + half, y - half], [x - half, y + half]])
        dst = np.float32([[0, 0], [CROP, 0], [0, CROP]])
        crops[i] = cv2.warpAffine(g, cv2.getAffineTransform(src, dst), (CROP, CROP),
                                  flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    flow = np.zeros((len(crops), 2, CROP, CROP), np.float16)
    for i in range(1, len(crops)):
        f = cv2.calcOpticalFlowFarneback(crops[i - 1], crops[i], None, 0.5, 3, 13, 3, 5, 1.1, 0)
        flow[i] = f.transpose(2, 0, 1)
    out = {"version": np.array(VERSION), "crops": crops, "flow": flow,
           "track": track.astype(np.float32), "found": np.array(found)}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path(solve_id), **out)
    return out
