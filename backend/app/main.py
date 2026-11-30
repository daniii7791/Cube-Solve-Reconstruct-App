"""CubeApp API + static frontend.

Run from backend/:  .venv\\Scripts\\python -m uvicorn app.main:app --reload
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import boxes, cube, dataset, detect, storage, turnmodel, turns, video

app = FastAPI(title="CubeApp")


@app.middleware("http")
async def no_stale_frontend(request, call_next):
    """Always revalidate the frontend files, so a code update shows up on a normal refresh."""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"
    return response
FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
BACKEND = Path(__file__).resolve().parents[1]
TRAIN_LOG = storage.ROOT / "train.log"
_train_proc: subprocess.Popen | None = None


def _solve_or_404(solve_id: str) -> dict:
    try:
        return storage.read_meta(solve_id)
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, "No such solve")


# ---------------------------------------------------------------- solves

@app.post("/api/solves")
def upload_solve(video_file: UploadFile = File(...), scramble: str = Form(...)):
    try:
        moves = cube.parse_alg(scramble)
    except ValueError as e:
        raise HTTPException(400, f"Scramble: {e}")
    if not moves:
        raise HTTPException(400, "Scramble is empty")
    solve_id = storage.create_solve(video_file.file, video_file.filename or "video.mp4", cube.alg_to_string(moves))
    path = storage.video_path(solve_id)
    try:
        info = video.probe(path)
    except ValueError as e:
        storage.delete_solve(solve_id)
        raise HTTPException(400, str(e))
    errors, warnings = video.spec_problems(info, path.stat().st_size)
    if errors:
        storage.delete_solve(solve_id)
        raise HTTPException(400, " ".join(errors))
    return storage.update_meta(solve_id, **info, warnings=warnings)


@app.get("/api/solves")
def list_solves():
    return storage.list_solves()


@app.get("/api/solves/{solve_id}")
def get_solve(solve_id: str):
    return _solve_or_404(solve_id)


@app.delete("/api/solves/{solve_id}")
def delete_solve(solve_id: str):
    _solve_or_404(solve_id)
    storage.delete_solve(solve_id)
    return {"ok": True}


@app.get("/api/solves/{solve_id}/video")
def get_video(solve_id: str):
    _solve_or_404(solve_id)
    return FileResponse(storage.video_path(solve_id))


@app.get("/api/solves/{solve_id}/frames/{index}.jpg")
def get_frame(solve_id: str, index: int):
    _solve_or_404(solve_id)
    try:
        return FileResponse(video.frame_jpeg_path(solve_id, index), media_type="image/jpeg")
    except IndexError:
        raise HTTPException(404, "No such frame")


# ---------------------------------------------------------------- labels

@app.get("/api/solves/{solve_id}/labels")
def get_labels(solve_id: str):
    _solve_or_404(solve_id)
    return storage.read_labels(solve_id)


class LabelBody(BaseModel):
    box: list[float] | None


@app.put("/api/solves/{solve_id}/labels/{index}")
def put_label(solve_id: str, index: int, body: LabelBody):
    meta = _solve_or_404(solve_id)
    if not 0 <= index < meta.get("frame_count", 0):
        raise HTTPException(400, "Frame out of range")
    try:
        label = boxes.validate(body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e))
    labels = storage.read_labels(solve_id)
    labels[str(index)] = label
    storage.write_labels(solve_id, labels)
    return label


@app.delete("/api/solves/{solve_id}/labels/{index}")
def delete_label(solve_id: str, index: int):
    _solve_or_404(solve_id)
    labels = storage.read_labels(solve_id)
    labels.pop(str(index), None)
    storage.write_labels(solve_id, labels)
    return {"ok": True}


# ---------------------------------------------------------------- model

@app.get("/api/model")
def model_status():
    running = _train_proc is not None and _train_proc.poll() is None
    log = _clean_log(TRAIN_LOG.read_text(encoding="utf-8", errors="replace")) if TRAIN_LOG.is_file() else ""
    return {
        "available": detect.model_available(),
        "training": running,
        "exit_code": None if running or _train_proc is None else _train_proc.returncode,
        "log": log,
        "total_labels": sum(s["labeled"] for s in storage.list_solves()),
    }


_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_PROGRESS = re.compile(r"\s(\d{1,3})%\s")


def _clean_log(text: str, keep: int = 4000) -> str:
    """Strip terminal codes and keep only the finished state of each progress bar."""
    lines = []
    for raw in _ANSI.sub("", text).replace("\r", "\n").split("\n"):
        line = raw.rstrip()
        if not line:
            continue
        m = _PROGRESS.search(line)
        if m and m.group(1) != "100":
            continue  # an in-between progress update
        lines.append(line)
    # The bar running right now (not yet at 100%) is still worth showing as the last line.
    tail = [l for l in _ANSI.sub("", text).replace("\r", "\n").split("\n") if l.strip()]
    if tail and _PROGRESS.search(tail[-1]) and tail[-1].rstrip() != (lines[-1] if lines else ""):
        lines.append(tail[-1].rstrip())
    return "\n".join(lines)[-keep:]


class TrainBody(BaseModel):
    epochs: int = 60


@app.post("/api/model/train")
def start_training(body: TrainBody):
    global _train_proc
    if _train_proc is not None and _train_proc.poll() is None:
        raise HTTPException(409, "Already training")
    counts = dataset.export()
    if counts["train"] - counts["negatives"] < 10:
        raise HTTPException(400, f"Label at least ~10 frames with the cube first (have {counts['train']} train frames).")
    storage.ROOT.mkdir(parents=True, exist_ok=True)
    log = open(TRAIN_LOG, "w")
    _train_proc = subprocess.Popen(
        [sys.executable, str(BACKEND / "train.py"), "--epochs", str(body.epochs)],
        cwd=BACKEND, stdout=log, stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    return {"started": True, "dataset": counts}


@app.get("/api/solves/{solve_id}/detect/{index}")
def detect_frame(solve_id: str, index: int):
    _solve_or_404(solve_id)
    if not detect.model_available():
        raise HTTPException(404, "No model trained yet")
    try:
        path = video.frame_jpeg_path(solve_id, index)
    except IndexError:
        raise HTTPException(404, "No such frame")
    return {"detection": detect.detect(path)}


# ---------------------------------------------------------------- turn labels

@app.get("/api/solves/{solve_id}/turns")
def get_turns(solve_id: str):
    _solve_or_404(solve_id)
    return turns.read(solve_id)


class TurnsBody(BaseModel):
    moves: list[dict]
    orientation: dict | None = None


@app.put("/api/solves/{solve_id}/turns")
def put_turns(solve_id: str, body: TurnsBody):
    _solve_or_404(solve_id)
    try:
        return turns.write(solve_id, body.moves, body.orientation)
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(400, str(e))


# ---------------------------------------------------------------- auto-timing

_autotime_jobs: dict[str, dict] = {}


@app.get("/api/turnmodel")
def turnmodel_status():
    return {"available": turnmodel.available()}


@app.post("/api/solves/{solve_id}/turns/autotime")
def start_autotime(solve_id: str):
    """Place the saved move list (in its order) on the frames where the turns happen."""
    _solve_or_404(solve_id)
    if not turnmodel.available():
        raise HTTPException(404, "No turn model trained yet")
    job = _autotime_jobs.get(solve_id)
    if job and job["state"] == "running":
        return job
    moves = [m["move"] for m in turns.read(solve_id)["moves"]]
    if not moves:
        raise HTTPException(400, "Type the moves first, then auto-time them")
    job = {"state": "running", "message": "Starting…", "result": None}
    _autotime_jobs[solve_id] = job

    def run():
        try:
            job["result"] = turnmodel.autotime(solve_id, moves, log=lambda msg: job.update(message=msg))
            job["state"], job["message"] = "done", "Done"
        except Exception as e:  # surfaced to the page
            job["state"], job["message"] = "error", f"{type(e).__name__}: {e}"

    threading.Thread(target=run, daemon=True).start()
    return job


@app.get("/api/solves/{solve_id}/turns/autotime")
def autotime_status(solve_id: str):
    _solve_or_404(solve_id)
    return _autotime_jobs.get(solve_id) or {"state": "idle", "message": "", "result": None}


# Frontend last so /api routes win.
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
