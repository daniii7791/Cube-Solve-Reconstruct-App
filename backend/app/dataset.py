"""Export labelled frames as an Ultralytics YOLO detection dataset.

data/yolo/
    data.yaml
    images/{train,val}/<solve>_<frame>.jpg
    labels/{train,val}/<solve>_<frame>.txt
"""

from __future__ import annotations

import hashlib
import shutil

from . import boxes, storage, video

YOLO_DIR = storage.ROOT / "yolo"
VAL_FRACTION = 0.15
# Neighbouring frames look almost identical; split in blocks so val isn't just copies of train.
BLOCK = 30


def _is_val(solve_id: str, frame: int) -> bool:
    h = hashlib.sha1(f"{solve_id}:{frame // BLOCK}".encode()).digest()
    return h[0] / 256 < VAL_FRACTION


def export() -> dict:
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    for split in ("train", "val"):
        (YOLO_DIR / "images" / split).mkdir(parents=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True)

    counts = {"train": 0, "val": 0, "negatives": 0, "solves": 0, "skipped": 0}
    for meta in storage.list_solves():
        labels = storage.read_labels(meta["id"])
        if labels:
            counts["solves"] += 1
        for frame_str, label in labels.items():
            frame = int(frame_str)
            split = "val" if _is_val(meta["id"], frame) else "train"
            name = f"{meta['id']}_{frame:06d}"
            try:
                src = video.frame_jpeg_path(meta["id"], frame)
            except IndexError:
                # Phone videos sometimes claim a few more frames than actually decode.
                counts["skipped"] += 1
                continue
            shutil.copyfile(src, YOLO_DIR / "images" / split / f"{name}.jpg")
            if label.get("box") is None:
                counts["negatives"] += 1
                text = ""
            else:
                text = boxes.yolo_line(label["box"]) + "\n"
            (YOLO_DIR / "labels" / split / f"{name}.txt").write_text(text)
            counts[split] += 1

    if counts["val"] == 0 and counts["train"] > 1:
        # Tiny datasets: move one frame so validation has something to score.
        img = next((YOLO_DIR / "images" / "train").iterdir())
        for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
            src = YOLO_DIR / kind / "train" / (img.stem + ext)
            src.replace(YOLO_DIR / kind / "val" / src.name)
        counts["train"] -= 1
        counts["val"] += 1

    (YOLO_DIR / "data.yaml").write_text(
        f"path: {YOLO_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: cube\n"
    )
    return counts
