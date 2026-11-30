"""Turn model at use time: per-frame turn scores for a solve, and auto-timing
(placing a known, ordered move list onto the frames where the turns happen).

The model is trained by backend/train_turns_feat.py (saved to models/turns_feat.pt).
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np

from . import storage

BACKEND = Path(__file__).resolve().parents[1]
MODEL_PATH = storage.ROOT.parent / "models" / "turns_feat.pt"
MIN_GAP = 2          # frames between consecutive turns
MOVE_WEIGHT = 0.5    # how much "looks like this move" counts next to "a turn is happening"

_lock = threading.Lock()
_net = None
_mtime = 0.0
_meta = {}


def available() -> bool:
    return MODEL_PATH.is_file()


def _modules():
    if str(BACKEND) not in sys.path:
        sys.path.insert(0, str(BACKEND))
    import train_turns as tt
    import train_turns_feat as feat

    feat.install()
    return tt, feat


def _load():
    global _net, _mtime, _meta
    import torch

    tt, _ = _modules()
    m = MODEL_PATH.stat().st_mtime
    if _net is None or m != _mtime:
        ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        net = tt.Net()
        net.load_state_dict(ck["state"])
        net.eval()
        _net, _mtime, _meta = net, m, {"offset": ck.get("offset", 2), "classes": ck["classes"]}
    return _net, tt


def frame_scores(solve_id: str, log=lambda msg: None) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """(p_turn per frame, p_move per frame x class, class names, mark offset)."""
    with _lock:
        net, tt = _load()
        from . import turndata

        log("Finding the cube in every frame…")
        turndata.load(solve_id)
        log("Cutting colour close-ups…")
        turndata.load_rgb(solve_id)
        log("Reading the frames with the turn model…")
        s = {"id": solve_id, **{k: v for k, v in turndata.load(solve_id).items() if k in ("crops", "flow")}}
        s["n"] = len(s["crops"])
        probs = tt.frame_probs(net, s)
    p_turn = 1 - probs[:, 0]
    p_move = probs[:, 1:] / np.maximum(p_turn[:, None], 1e-6)
    return p_turn, p_move, list(tt.CLASSES[1:]), int(_meta["offset"])


def align(p_turn, p_move, classes, moves: list[str], min_gap=MIN_GAP, move_weight=MOVE_WEIGHT):
    """Best strictly increasing frames for an ordered move list (dynamic programming).

    Returns (centre frames, per-move confidence 0..1).
    """
    n, f_count = len(moves), len(p_turn)
    if n == 0:
        return [], []
    if n * min_gap > f_count:
        min_gap = 1
    idx = {c: i for i, c in enumerate(classes)}
    lt = np.log(np.clip(p_turn, 1e-4, 1))
    neg = -1e18
    dp = np.full((n, f_count), neg)
    back = np.zeros((n, f_count), np.int32)
    for i, m in enumerate(moves):
        k = idx.get(m)
        lm = np.log(np.clip(p_move[:, k], 1e-4, 1)) if k is not None else np.zeros(f_count)
        score = lt + move_weight * lm
        if i == 0:
            dp[0] = score
            continue
        # best previous position at least min_gap frames earlier
        prev = dp[i - 1]
        best = np.maximum.accumulate(prev)
        arg = np.zeros(f_count, np.int64)
        cur = 0
        for f in range(f_count):
            if prev[f] >= prev[cur]:
                cur = f
            arg[f] = cur
        shifted = np.full(f_count, neg)
        shifted[min_gap:] = best[:-min_gap]
        dp[i] = shifted + score
        back[i, min_gap:] = arg[:-min_gap]
    frames = [0] * n
    frames[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 1, 0, -1):
        frames[i - 1] = int(back[i, frames[i]])
    conf = []
    for i, (f, m) in enumerate(zip(frames, moves)):
        k = idx.get(m)
        conf.append(float(p_turn[f] * (p_move[f, k] if k is not None else 1.0)) ** 0.5)
    return frames, conf


def candidates(p_turn, p_move, thr=0.3, radius=2):
    """Separate turn moments: local peaks of the (lightly smoothed) turn score."""
    sm = np.convolve(p_turn, np.ones(3) / 3, mode="same")
    taken = np.zeros(len(sm), bool)
    events = []
    for c in np.argsort(-sm):
        if sm[c] < thr:
            break
        if taken[max(0, c - radius):c + radius + 1].any():
            continue
        taken[c] = True
        lo, hi = max(0, c - 1), min(len(sm), c + 2)
        pm = (p_move[lo:hi] * p_turn[lo:hi, None]).sum(0)
        events.append((int(c), float(sm[c]), pm / max(pm.sum(), 1e-9)))
    return sorted(events, key=lambda e: e[0])


def align_events(p_turn, p_move, classes, moves, thr=0.3, radius=2, extra_cost=1.5, miss_cost=3.0, move_weight=1.0):
    """Match the ordered move list to detected turn moments (edit-distance style).

    match: costs -log P(this move | moment); skipping a detected moment costs
    extra_cost x its strength; a move with no moment costs miss_cost and is placed
    between its neighbours. Returns (centre frames, confidence 0..1).
    """
    idx = {c: i for i, c in enumerate(classes)}
    ev = candidates(p_turn, p_move, thr, radius)
    n, k = len(moves), len(ev)
    INF = 1e18
    D = np.full((n + 1, k + 1), INF)
    B = np.zeros((n + 1, k + 1), np.int8)   # 1 match, 2 skip event, 3 miss move
    D[0, 0] = 0
    for j in range(1, k + 1):
        D[0, j] = D[0, j - 1] + extra_cost * ev[j - 1][1]
        B[0, j] = 2
    for i in range(1, n + 1):
        D[i, 0] = D[i - 1, 0] + miss_cost
        B[i, 0] = 3
        ci = idx.get(moves[i - 1])
        for j in range(1, k + 1):
            pm = ev[j - 1][2][ci] if ci is not None else 1.0 / len(classes)
            best, how = D[i - 1, j - 1] - move_weight * np.log(max(pm, 1e-4)), 1
            v = D[i, j - 1] + extra_cost * ev[j - 1][1]
            if v < best:
                best, how = v, 2
            v = D[i - 1, j] + miss_cost
            if v < best:
                best, how = v, 3
            D[i, j], B[i, j] = best, how
    frames = [None] * n
    conf = [0.0] * n
    i, j = n, k
    while i > 0:
        how = B[i, j]
        if how == 1:
            ci = idx.get(moves[i - 1])
            frames[i - 1] = ev[j - 1][0]
            conf[i - 1] = float(np.sqrt(ev[j - 1][1] * (ev[j - 1][2][ci] if ci is not None else 0.5)))
            i, j = i - 1, j - 1
        elif how == 2:
            j -= 1
        else:
            i -= 1
    # Moves with no detected moment: spread them between the neighbours that have one.
    known = [(i, f) for i, f in enumerate(frames) if f is not None]
    if not known:
        step = len(p_turn) / (n + 1)
        return [int((i + 1) * step) for i in range(n)], conf
    for i in range(n):
        if frames[i] is None:
            before = max(((a, f) for a, f in known if a < i), default=None)
            after = min(((a, f) for a, f in known if a > i), default=None)
            if before and after:
                frames[i] = int(round(before[1] + (after[1] - before[1]) * (i - before[0]) / (after[0] - before[0])))
            elif before:
                frames[i] = min(len(p_turn) - 1, before[1] + 4 * (i - before[0]))
            else:
                frames[i] = max(0, after[1] - 4 * (after[0] - i))
    return frames, conf


def align_segments(p_turn, p_move, classes, moves, min_len=2, move_weight=1.0, pause_bias=0.0):
    """Split the video into: pause, move 1, pause, move 2, ... (pauses may be empty).

    Each frame inside move i is scored by log P(turn) + w log P(move i); a pause
    frame by log P(no turn). Viterbi over a left-to-right state chain where every
    move lasts at least min_len frames. Returns (start frame of each move, confidence).
    """
    F_, n = len(p_turn), len(moves)
    idx = {c: i for i, c in enumerate(classes)}
    lt = np.log(np.clip(p_turn, 1e-4, 1))
    ln = np.log(np.clip(1 - p_turn, 1e-4, 1)) + pause_bias
    lm = np.stack([np.log(np.clip(p_move[:, idx[m]], 1e-4, 1)) if m in idx else np.full(F_, -np.log(len(classes)))
                   for m in moves], 1)                         # F x n
    # States: pause_0, [move_1 sub 1..min_len], pause_1, ..., [move_n ...], pause_n
    S = (n + 1) + n * min_len
    kind = np.zeros(S, np.int64)       # -1 pause, else move index
    sub = np.zeros(S, np.int64)
    s = 0
    order = []
    for i in range(n + 1):
        kind[s] = -1; order.append(s); s += 1
        if i < n:
            for k in range(min_len):
                kind[s] = i; sub[s] = k; s += 1
    emit = np.empty((F_, S))
    for st in range(S):
        emit[:, st] = ln if kind[st] < 0 else lt + move_weight * lm[:, kind[st]]
    # Allowed predecessors of state st: itself (pauses and the last sub-state of a move loop),
    # st-1 (chain), and for a move's first sub-state also the last sub-state of the previous move
    # (skipping an empty pause).
    NEG = -1e18
    V = np.full(S, NEG)
    V[0] = emit[0, 0]
    if S > 1:
        V[1] = emit[0, 1]
    back = np.zeros((F_, S), np.int32)
    self_ok = np.array([kind[st] < 0 or sub[st] == min_len - 1 for st in range(S)])
    first_sub = np.array([kind[st] >= 0 and sub[st] == 0 for st in range(S)])
    ar = np.arange(S)
    for f in range(1, F_):
        stay = np.where(self_ok, V, NEG)
        prev1 = np.concatenate([[NEG], V[:-1]])
        prev2 = np.where(first_sub, np.concatenate([[NEG, NEG], V[:-2]]), NEG)
        best = np.maximum(np.maximum(stay, prev1), prev2)
        arg = np.where(best == stay, ar, np.where(best == prev1, ar - 1, ar - 2))
        V = best + emit[f]
        back[f] = arg
    # End in the final pause or the last move's last sub-state.
    st = S - 1 if V[S - 1] >= V[S - 2] else S - 2
    path = np.zeros(F_, np.int64)
    for f in range(F_ - 1, -1, -1):
        path[f] = st
        st = back[f, st]
    starts, conf = [None] * n, [0.0] * n
    for f in range(F_):
        k = kind[path[f]]
        if k >= 0 and starts[k] is None:
            starts[k] = f
    for i in range(n):
        if starts[i] is None:
            starts[i] = starts[i - 1] if i else 0
        conf[i] = float(np.exp(np.mean(lm[starts[i]:starts[i] + min_len + 1, i])) ** 0.5)
    return starts, conf


def autotime(solve_id: str, moves: list[str], log=lambda msg: None) -> list[dict]:
    """Frames (in the labeller's convention: where the turn starts) for an ordered move list."""
    from . import cube

    from . import turndata

    norm = [str(cube.parse_move(m)) for m in moves]
    p_turn, p_move, classes, offset = frame_scores(solve_id, log)
    log("Placing the turns…")
    centres, conf = ALIGN(p_turn, p_move, classes, norm)
    idx = np.clip(np.array(centres) - (offset if ALIGN_GIVES_CENTRES else 0), 0, len(p_turn) - 1)
    labels = turndata.index_to_label(solve_id, idx)   # back to the labeller's frame numbers
    out, prev = [], 0
    for m, f, cf in zip(moves, labels, conf):
        f = max(prev, int(f))
        out.append({"move": m, "frame": f, "confidence": round(cf, 3)})
        prev = f
    return out


def _best_align(p_turn, p_move, classes, moves):
    # Chosen on held-out solves: 79% of turns within 4 frames of hand timing.
    return align_segments(p_turn, p_move, classes, moves, min_len=3, move_weight=2.0, pause_bias=1.0)


ALIGN = _best_align
ALIGN_GIVES_CENTRES = False   # align_segments returns turn starts (the labeller's convention)
