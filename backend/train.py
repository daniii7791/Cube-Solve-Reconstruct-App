"""Train the cube box detector on the exported dataset.

    .venv\\Scripts\\python train.py --epochs 60

Starts from Ultralytics' pretrained YOLO11n (downloaded on first run) and
writes the best weights to models/cube_box.pt, where the app picks them up.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import dataset  # noqa: E402

MODELS = dataset.storage.ROOT.parent / "models"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--base", default="yolo11n.pt", help="starting weights")
    ap.add_argument("--no-export", action="store_true", help="reuse data/yolo as is")
    args = ap.parse_args()

    if not args.no_export:
        print("Dataset:", dataset.export(), flush=True)

    from ultralytics import YOLO

    MODELS.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODELS / args.base) if (MODELS / args.base).is_file() else args.base)
    model.train(
        data=str(dataset.YOLO_DIR / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=8,
        device="cpu",
        workers=0,  # Windows-friendly
        project=str(MODELS / "runs"),
        name="cube_box",
        exist_ok=True,
        patience=20,
        # Fixed camera; the cube moves and tilts in your hands. Keep colour jitter mild.
        degrees=10, hsv_h=0.01, hsv_s=0.4, hsv_v=0.4, fliplr=0.5, mosaic=0.5,
        plots=False,
        verbose=True,
    )
    best = MODELS / "runs" / "cube_box" / "weights" / "best.pt"
    shutil.copyfile(best, MODELS / "cube_box.pt")
    print(f"Saved {MODELS / 'cube_box.pt'}", flush=True)


if __name__ == "__main__":
    main()
