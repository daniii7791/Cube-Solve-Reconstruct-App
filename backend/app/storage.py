"""Solve videos, metadata and labels on disk.

data/solves/<id>/
    video.<ext>     the uploaded recording
    meta.json       scramble, fps, size, frame count
    boxes.json      cube box labels for training frames
    turns.json      hand-labelled turns
    frames/         decoded frames cached as JPEG
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path

ROOT = Path(os.environ.get("CUBEAPP_DATA", Path(__file__).resolve().parents[2] / "data"))
SOLVES = ROOT / "solves"

_ID = re.compile(r"^[a-z0-9-]{6,40}$")


def solve_dir(solve_id: str) -> Path:
    if not _ID.match(solve_id):
        raise KeyError(solve_id)
    d = SOLVES / solve_id
    if not d.is_dir():
        raise KeyError(solve_id)
    return d


def _write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def create_solve(fileobj, filename: str, scramble: str) -> str:
    SOLVES.mkdir(parents=True, exist_ok=True)
    solve_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = SOLVES / solve_id
    d.mkdir()
    ext = Path(filename).suffix.lower() or ".mp4"
    if not re.match(r"^\.[a-z0-9]{1,5}$", ext):
        ext = ".mp4"
    with open(d / f"video{ext}", "wb") as out:
        shutil.copyfileobj(fileobj, out, length=1 << 20)
    _write_json(d / "meta.json", {
        "id": solve_id,
        "created": time.time(),
        "scramble": scramble,
        "original_name": filename,
        "video": f"video{ext}",
    })
    return solve_id


def read_meta(solve_id: str) -> dict:
    return json.loads((solve_dir(solve_id) / "meta.json").read_text())


def update_meta(solve_id: str, **fields) -> dict:
    meta = read_meta(solve_id)
    meta.update(fields)
    _write_json(solve_dir(solve_id) / "meta.json", meta)
    return meta


def list_solves() -> list[dict]:
    if not SOLVES.is_dir():
        return []
    out = []
    for d in sorted(SOLVES.iterdir(), reverse=True):
        if (d / "meta.json").is_file():
            meta = json.loads((d / "meta.json").read_text())
            meta["labeled"] = len(read_labels(d.name))
            turns_file = d / "turns.json"
            meta["turns_labelled"] = len(json.loads(turns_file.read_text())["moves"]) if turns_file.is_file() else 0
            out.append(meta)
    return out


def video_path(solve_id: str) -> Path:
    return solve_dir(solve_id) / read_meta(solve_id)["video"]


def read_labels(solve_id: str) -> dict[str, dict]:
    """frame index (str) -> {"box": [x0, y0, x1, y1] normalised, or None when no cube is in the frame}"""
    p = solve_dir(solve_id) / "boxes.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def write_labels(solve_id: str, labels: dict) -> None:
    _write_json(solve_dir(solve_id) / "boxes.json", labels)


def delete_solve(solve_id: str) -> None:
    shutil.rmtree(solve_dir(solve_id))
