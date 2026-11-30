"""Facelet cube model.

54 stickers, faces in order U R F D L B, 9 each, row-major as seen from outside
using the standard net (U viewed with B at the top, D viewed with F at the top,
side faces upright). A sticker's value is the colour it carries, named by the
face that colour belongs to in WCA orientation: U white, F green, R red,
D yellow, L orange, B blue.

Move tables are generated from 3D geometry so every move (faces, slices,
wide turns, rotations) is consistent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

FACES = "URFDLB"
OPPOSITE = {"U": "D", "D": "U", "R": "L", "L": "R", "F": "B", "B": "F"}
COLOR_NAME = {"U": "white", "F": "green", "R": "red", "D": "yellow", "L": "orange", "B": "blue"}

NORMAL = {
    "U": (0, 1, 0), "R": (1, 0, 0), "F": (0, 0, 1),
    "D": (0, -1, 0), "L": (-1, 0, 0), "B": (0, 0, -1),
}


def face_of(i: int) -> str:
    return FACES[i // 9]


def center_index(face: str) -> int:
    return FACES.index(face) * 9 + 4


def _facelet_geom(i: int):
    face = face_of(i)
    k = i % 9
    row, col = divmod(k, 3)
    pos = {
        "U": (col - 1, 1, row - 1),
        "D": (col - 1, -1, 1 - row),
        "F": (col - 1, 1 - row, 1),
        "B": (1 - col, 1 - row, -1),
        "R": (1, 1 - row, 1 - col),
        "L": (-1, 1 - row, col - 1),
    }[face]
    return pos, NORMAL[face]


def _geom_to_facelet(pos, normal) -> int:
    face = next(f for f in FACES if NORMAL[f] == tuple(normal))
    x, y, z = pos
    row, col = {
        "U": (z + 1, x + 1),
        "D": (1 - z, x + 1),
        "F": (1 - y, x + 1),
        "B": (1 - y, 1 - x),
        "R": (1 - y, 1 - z),
        "L": (1 - y, z + 1),
    }[face]
    return FACES.index(face) * 9 + row * 3 + col


GEOMETRY = [_facelet_geom(i) for i in range(54)]


def _rotate_cw(v, axis: int):
    """-90° about an axis: clockwise when looking from its positive end."""
    x, y, z = v
    if axis == 0:
        return (x, z, -y)
    if axis == 1:
        return (-z, y, x)
    return (y, -x, z)


# base -> (axis, layers, quarter turns clockwise-from-+axis for one turn as written)
_ALL = (-1, 0, 1)
MOVE_DEFS = {
    "R": (0, (1,), 1), "L": (0, (-1,), 3),
    "U": (1, (1,), 1), "D": (1, (-1,), 3),
    "F": (2, (1,), 1), "B": (2, (-1,), 3),
    "M": (0, (0,), 3), "E": (1, (0,), 3), "S": (2, (0,), 1),
    "r": (0, (0, 1), 1), "l": (0, (-1, 0), 3),
    "u": (1, (0, 1), 1), "d": (1, (-1, 0), 3),
    "f": (2, (0, 1), 1), "b": (2, (-1, 0), 3),
    "x": (0, _ALL, 1), "y": (1, _ALL, 1), "z": (2, _ALL, 1),
}
ROTATIONS = {"x", "y", "z"}


def _quarter_perm(axis, layers):
    perm = []
    for i, (pos, normal) in enumerate(GEOMETRY):
        if pos[axis] in layers:
            perm.append(_geom_to_facelet(_rotate_cw(pos, axis), _rotate_cw(normal, axis)))
        else:
            perm.append(i)
    return perm


QUARTER_PERMS = {b: _quarter_perm(a, l) for b, (a, l, _) in MOVE_DEFS.items()}


@dataclass(frozen=True)
class Move:
    base: str
    amount: int  # 1 as written, 2 double, 3 prime

    def __str__(self) -> str:
        return self.base + {1: "", 2: "2", 3: "'"}[self.amount]

    @property
    def is_rotation(self) -> bool:
        return self.base in ROTATIONS

    def inverse(self) -> "Move":
        return Move(self.base, 4 - self.amount)


_TOKEN = re.compile(r"^([URFDLBMESxyz]w?|[urfdlb])(2'|2|'|)$")


def parse_move(token: str) -> Move:
    m = _TOKEN.match(token.strip().replace("’", "'"))
    if not m:
        raise ValueError(f'Bad move "{token}"')
    base = m.group(1)
    if base.endswith("w"):
        if base[0] in "xyzMES":
            raise ValueError(f'Bad move "{token}"')
        base = base[0].lower()
    suffix = m.group(2)
    amount = 3 if suffix == "'" else 2 if suffix.startswith("2") else 1
    return Move(base, amount)


def parse_alg(alg: str) -> list[Move]:
    alg = re.sub(r"//.*$", " ", alg, flags=re.M)
    return [parse_move(t) for t in alg.split()]


def alg_to_string(moves) -> str:
    return " ".join(str(m) for m in moves)


def solved_state() -> list[str]:
    return [f for f in FACES for _ in range(9)]


def apply_move(state, move: Move) -> list[str]:
    _, _, direction = MOVE_DEFS[move.base]
    perm = QUARTER_PERMS[move.base]
    s = list(state)
    for _ in range((direction * move.amount) % 4):
        out = [""] * 54
        for i in range(54):
            out[perm[i]] = s[i]
        s = out
    return s


def apply_moves(state, moves) -> list[str]:
    s = list(state)
    for m in moves:
        s = apply_move(s, m)
    return s


COLOR_FACE = {name: face for face, name in COLOR_NAME.items()}  # "white" -> "U"


def orientation_rotation(up: str, front: str) -> list[Move]:
    """Whole-cube rotation from the scramble orientation (white up, green front) to
    holding `up` colour on top and `front` colour facing you. Colours by name or face letter."""
    up, front = COLOR_FACE.get(up, up), COLOR_FACE.get(front, front)
    if up not in FACES or front not in FACES:
        raise ValueError("unknown colour")
    if front in (up, OPPOSITE[up]):
        raise ValueError("up and front colours must be on neighbouring faces")
    gens = [Move(b, a) for b in "xyz" for a in (1, 2, 3)]
    frontier: list[list[Move]] = [[]]
    seen = set()
    while frontier:
        nxt = []
        for seq in frontier:
            s = apply_moves(solved_state(), seq)
            key = (s[center_index("U")], s[center_index("F")])
            if key == (up, front):
                return seq
            if key in seen:
                continue
            seen.add(key)
            nxt += [seq + [g] for g in gens]
        frontier = nxt
    raise ValueError("no rotation found")  # unreachable for valid colours


def is_solved(state) -> bool:
    """Every face one colour (any orientation)."""
    return all(len(set(state[f * 9:f * 9 + 9])) == 1 for f in range(6))
