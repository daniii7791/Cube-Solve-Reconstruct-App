import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """API client with data stored in a temp folder."""
    monkeypatch.setenv("CUBEAPP_DATA", str(tmp_path / "data"))
    from app import dataset, detect, main, storage

    importlib.reload(storage)
    importlib.reload(dataset)
    importlib.reload(detect)
    importlib.reload(main)
    from fastapi.testclient import TestClient

    return TestClient(main.app)


def draw_cube_frame(i: int, w=320, h=240):
    """A synthetic first-person frame: a cube-ish shape drifting slowly."""
    img = np.full((h, w, 3), 40, np.uint8)
    dx = int(10 * np.sin(i / 10))
    top = np.array([[110 + dx, 60], [210 + dx, 60], [225 + dx, 120], [95 + dx, 120]], np.int32)
    front = np.array([[95 + dx, 120], [225 + dx, 120], [225 + dx, 200], [95 + dx, 200]], np.int32)
    cv2.fillConvexPoly(img, front, (60, 170, 40))
    cv2.fillConvexPoly(img, top, (30, 210, 230))
    return img, top, front


@pytest.fixture()
def video_file(tmp_path):
    path = tmp_path / "solve.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 60, (320, 240))
    for i in range(45):
        writer.write(draw_cube_frame(i)[0])
    writer.release()
    return path
