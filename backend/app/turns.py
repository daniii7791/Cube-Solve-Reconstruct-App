"""Hand-labelled turns for a solve video: the training data for the turn model.

turns.json:
    {"orientation": {"up": "white", "front": "green"},   how the cube is held when the video starts
     "moves": [{"frame": 412, "move": "R'"}, ...]}       sorted; `frame` = where the turn starts
"""

from __future__ import annotations

import json
import time

from . import cube, storage

DEFAULT_ORIENTATION = {"up": "white", "front": "green"}  # the scramble orientation


def _path(solve_id: str):
    return storage.solve_dir(solve_id) / "turns.json"


def validate_orientation(o: dict | None) -> dict:
    o = o or DEFAULT_ORIENTATION
    up, front = str(o.get("up", "")), str(o.get("front", ""))
    cube.orientation_rotation(up, front)  # raises if impossible
    return {"up": up, "front": front}


def check(solve_id: str, moves: list[dict], orientation: dict) -> dict:
    """Does scramble + labelled turns end solved? The best sanity check on a labelling."""
    scramble = storage.read_meta(solve_id)["scramble"]
    rotation = cube.orientation_rotation(orientation["up"], orientation["front"])
    state = cube.apply_moves(cube.solved_state(), cube.parse_alg(scramble) + rotation)
    parsed = [cube.parse_move(m["move"]) for m in moves]
    state = cube.apply_moves(state, parsed)
    return {
        "ends_solved": cube.is_solved(state),
        "turn_count": sum(1 for m in parsed if not m.is_rotation),
        "rotation": cube.alg_to_string(rotation),
    }


def read(solve_id: str) -> dict:
    p = _path(solve_id)
    data = json.loads(p.read_text()) if p.is_file() else {"moves": []}
    data["orientation"] = validate_orientation(data.get("orientation"))
    return {**data, **check(solve_id, data["moves"], data["orientation"])}


def validate(moves: list[dict], frame_count: int) -> list[dict]:
    out = []
    for m in moves:
        frame = int(m["frame"])
        if not 0 <= frame < frame_count:
            raise ValueError(f"frame {frame} is outside the video")
        out.append({"frame": frame, "move": str(cube.parse_move(str(m["move"])))})
    out.sort(key=lambda m: m["frame"])  # stable: same-frame moves keep their order
    return out


def write(solve_id: str, moves: list[dict], orientation: dict | None = None) -> dict:
    clean = validate(moves, storage.read_meta(solve_id).get("frame_count", 0))
    o = validate_orientation(orientation)
    data = {"orientation": o, "moves": clean, "updated": time.time()}
    tmp = _path(solve_id).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(_path(solve_id))
    return {**data, **check(solve_id, clean, o)}
