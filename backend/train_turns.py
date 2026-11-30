"""First turn model: classify "which move is happening right now" from a short
window of cube crops + optical flow around each frame.

    python train_turns.py --test <id> <id>      train on the rest, evaluate on these
    python train_turns.py --cv                  leave-one-solve-out over all labelled solves

Labels: only turns that have their own frame are used as timed training
examples. Several turns stamped on one frame (a typed-in algorithm) have no
per-turn timing, so that stretch of video is left out of training rather than
being taught as "no turn". Evaluation compares the whole predicted move
sequence with the labelled one, so it doesn't depend on timing.
"""

from __future__ import annotations

import argparse
import collections
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app import cube, storage, turndata, turns

T = 9                 # frames per window
HALF = T // 2
JITTER = 2            # positives: frames within +-JITTER of the turn centre
NEG_GAP = 7           # negatives: at least this far from any timed turn
DECODE_THR = 0.5      # turn score needed to count as a turn
BASES = list("URFDLBurfdlbMESxyz")
SUFFIX = ["", "2", "'"]
CLASSES = ["none"] + [b + s for b in BASES for s in SUFFIX]
CIDX = {c: i for i, c in enumerate(CLASSES)}
MIRROR_BASE = {"R": "L", "L": "R", "r": "l", "l": "r"}
# Seen in a left-right mirror: R becomes L', U becomes U', F becomes F', y becomes y'...
# Only x and M (which turn about the left-right axis and sit symmetric) keep their notation.
MIRROR_KEEPS_DIR = set("Mx")

torch.set_num_threads(max(1, torch.get_num_threads()))
REPORT = storage.ROOT / "turn_eval.txt"
MODEL_OUT = storage.ROOT.parent / "models" / "turns.pt"


def norm(move: str) -> str:
    return str(cube.parse_move(move))


def split(move: str) -> tuple[str, str]:
    return move[0], move[1:]


def invert(move: str) -> str:
    b, s = split(move)
    return b + {"": "'", "'": "", "2": "2"}[s]


def mirror(move: str) -> str:
    b, s = split(move)
    nb = MIRROR_BASE.get(b, b)
    return nb + s if b in MIRROR_KEEPS_DIR else invert(nb + s)


# ---------------------------------------------------------------- data

def load_solve(sid: str) -> dict:
    d = turndata.load(sid)
    t = turns.read(sid)
    # Labels are in the labeller's (time-based) frame numbers; crops are by decoded index.
    idx = turndata.label_to_index(sid, [m["frame"] for m in t["moves"]]) if t["moves"] else []
    mv = [(int(i), norm(m["move"])) for i, m in zip(idx, t["moves"])]
    energy = np.sqrt((d["flow"].astype(np.float32) ** 2).sum(1)).mean((1, 2))
    return {"id": sid, "crops": d["crops"], "flow": d["flow"], "moves": mv, "energy": energy,
            "n": len(d["crops"])}


def timing_profile(solves, lo=-12, hi=24):
    """Average motion around single-stamped turns -> where the user's mark sits relative to the motion."""
    prof = np.zeros(hi - lo)
    cnt = 0
    for s in solves:
        frames = collections.Counter(f for f, _ in s["moves"])
        for f, _ in s["moves"]:
            if frames[f] != 1 or f + lo < 0 or f + hi > s["n"]:
                continue
            e = s["energy"][f + lo:f + hi]
            prof += e / (e.mean() + 1e-6)
            cnt += 1
    return np.arange(lo, hi), prof / max(cnt, 1)


def annotate(s, offset: int):
    """Timed positives (centre, move) and the set of frames usable as negatives."""
    frames = collections.Counter(f for f, _ in s["moves"])
    n = s["n"]
    usable = np.ones(n, bool)
    pos = []
    distinct = sorted(frames)
    for f, m in s["moves"]:
        if frames[f] == 1:
            pos.append((f + offset, m))
    for f in distinct:
        if frames[f] > 1:
            nxt = next((g for g in distinct if g > f), n)
            usable[max(0, f - 10):min(n, max(f + 10, min(nxt - 3, f + 15 * frames[f])))] = False
    near = np.zeros(n, bool)
    for c, _ in pos:
        near[max(0, c - NEG_GAP):c + NEG_GAP + 1] = True
    neg = np.where(usable & ~near)[0]
    neg = neg[(neg >= HALF) & (neg < n - HALF)]
    pos = [(c, m) for c, m in pos if HALF <= c < n - HALF]
    return pos, neg


def window(s, c: int, flip=False, rev=False) -> np.ndarray:
    g = s["crops"][c - HALF:c + HALF + 1].astype(np.float32) / 255.0 - 0.5     # T
    fl = s["flow"][c - HALF + 1:c + HALF + 1].astype(np.float32) / 4.0        # T-1, 2
    if rev:
        g = g[::-1]
        fl = -fl[::-1]
    if flip:
        g = g[:, :, ::-1]
        fl = fl[:, :, :, ::-1].copy()
        fl[:, 0] *= -1
    fl = np.clip(fl, -3, 3).reshape(-1, fl.shape[-2], fl.shape[-1])
    return np.concatenate([g, fl], 0)


IN_CH = T + 2 * (T - 1)


class Net(nn.Module):
    def __init__(self, n_cls=len(CLASSES)):
        super().__init__()

        def blk(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.f = nn.Sequential(blk(IN_CH, 48, 1), blk(48, 48, 2), blk(48, 64, 1), blk(64, 96, 2),
                               blk(96, 96, 1), blk(96, 160, 2), blk(160, 160, 1), blk(160, 256, 2))
        # Two questions with very different amounts of data: "is a turn happening?" (every
        # frame is an example) and "which move?" (only turn frames).
        self.det = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, 2))
        self.move = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, n_cls - 1))

    def parts(self, x):
        z = self.f(x).mean((2, 3))
        return self.det(z), self.move(z)

    def forward(self, x):
        """Log-probabilities over CLASSES: none, or turn x which move."""
        d, m = self.parts(x)
        d = F.log_softmax(d, 1)
        return torch.cat([d[:, :1], d[:, 1:] + F.log_softmax(m, 1)], 1)


# ---------------------------------------------------------------- training

def make_batch(items, rng, augment=True):
    xs, ys = [], []
    for s, c, m in items:
        flip = augment and rng.random() < 0.5
        rev = augment and rng.random() < 0.5
        if m != "none" and augment:
            c = min(s["n"] - HALF - 1, max(HALF, c + int(rng.integers(-JITTER, JITTER + 1))))
        x = window(s, c, flip, rev)
        if augment:
            x[:T] = x[:T] * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05)
            dx, dy = rng.integers(-3, 4, 2)
            x = np.roll(x, (int(dy), int(dx)), (1, 2))
        y = m
        if m != "none":
            if rev:
                y = invert(y)
            if flip:
                y = mirror(y)
        xs.append(x)
        ys.append(CIDX[y])
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys)


def train(train_solves, offset, epochs, log, seed=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pos, neg = [], []
    for s in train_solves:
        p, n = annotate(s, offset)
        pos += [(s, c, m) for c, m in p]
        neg += [(s, int(c), "none") for c in n]
    log(f"  training on {len(pos)} timed turns, {len(neg)} no-turn frames available")
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train()
        items = pos * 3 + [neg[i] for i in rng.choice(len(neg), min(len(pos) * 3, len(neg)), replace=False)]
        order = rng.permutation(len(items))
        tot, seen, det_ok, mv_ok, mv_seen = 0.0, 0, 0, 0, 0
        t0 = time.time()
        for b in range(0, len(order), 32):
            batch = [items[i] for i in order[b:b + 32]]
            x, y = make_batch(batch, rng)
            d, m = net.parts(x)
            is_turn = y > 0
            loss = F.cross_entropy(d, is_turn.long())
            if is_turn.any():
                loss = loss + F.cross_entropy(m[is_turn], y[is_turn] - 1, label_smoothing=0.05)
                mv_ok += int((m[is_turn].argmax(1) == y[is_turn] - 1).sum())
                mv_seen += int(is_turn.sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(batch)
            det_ok += int((d.argmax(1) == is_turn.long()).sum())
            seen += len(batch)
        sched.step()
        log(f"  epoch {ep + 1}/{epochs} loss {tot / seen:.3f} turn/no-turn {det_ok / seen:.2f} "
            f"move {mv_ok / max(1, mv_seen):.2f} ({time.time() - t0:.0f}s)")
    return net


# ---------------------------------------------------------------- decoding / evaluation

@torch.no_grad()
def frame_probs(net, s, batch=64):
    net.eval()
    n = s["n"]
    out = np.zeros((n, len(CLASSES)), np.float32)
    out[:, 0] = 1
    cs = list(range(HALF, n - HALF))
    for b in range(0, len(cs), batch):
        chunk = cs[b:b + batch]
        x = torch.from_numpy(np.stack([window(s, c) for c in chunk]))
        p = F.softmax(net(x), 1)
        # Test-time augmentation: mirrored input, mapped back.
        xm = torch.from_numpy(np.stack([window(s, c, flip=True) for c in chunk]))
        pm = F.softmax(net(xm), 1).numpy()
        pm_back = np.zeros_like(pm)
        for i, cname in enumerate(CLASSES):
            pm_back[:, CIDX[cname if cname == "none" else mirror(cname)]] += pm[:, i]
        out[chunk] = (p.numpy() + pm_back) / 2
    return out


def decode(probs, thr=0.5, radius=3):
    score = 1 - probs[:, 0]
    sm = np.convolve(score, np.ones(3) / 3, mode="same")
    events = []
    order = np.argsort(-sm)
    taken = np.zeros(len(sm), bool)
    for c in order:
        if sm[c] < thr:
            break
        if taken[max(0, c - radius):c + radius + 1].any():
            continue
        taken[c] = True
        lo, hi = max(0, c - 2), min(len(sm), c + 3)
        cls = probs[lo:hi, 1:].sum(0)
        k = int(cls.argmax()) + 1
        events.append((int(c), CLASSES[k], float(sm[c])))
    return sorted(events)


def edit_ops(a, b):
    """Levenshtein distance + alignment between token lists."""
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0] = range(n + 1)
    d[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    i, j, ops = n, m, collections.Counter()
    subs = collections.Counter()
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]:
                ops["sub"] += 1
                subs[(a[i - 1], b[j - 1])] += 1
            else:
                ops["ok"] += 1
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            ops["missed"] += 1
            i -= 1
        else:
            ops["extra"] += 1
            j -= 1
    return int(d[n, m]), ops, subs


def evaluate(net, s, offset, log):
    probs = frame_probs(net, s)
    truth_seq = [m for _, m in s["moves"]]
    sweep = []
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
        p = [m for _, m, _ in decode(probs, thr)]
        _, o, _ = edit_ops(truth_seq, p)
        sweep.append(f"thr {thr}: {o['ok']} right, {o['sub']} wrong, {o['missed']} missed, {o['extra']} extra")
    log("    threshold sweep: " + " | ".join(sweep))
    events = decode(probs, DECODE_THR)
    pred = [m for _, m, _ in events]
    truth = [m for _, m in s["moves"]]
    dist, ops, subs = edit_ops(truth, pred)
    # Timed check on single-stamped turns.
    pos, _ = annotate(s, offset)
    hit = right = 0
    used = set()
    for c, m in pos:
        best = None
        for k, (f, pm, _) in enumerate(events):
            if k not in used and abs(f - c) <= 6 and (best is None or abs(f - c) < abs(events[best][0] - c)):
                best = k
        if best is not None:
            used.add(best)
            hit += 1
            right += events[best][1] == m
    meta = storage.read_meta(s["id"])
    rot = turns.check(s["id"], [], turns.read(s["id"])["orientation"])["rotation"]
    state = cube.apply_moves(cube.solved_state(), cube.parse_alg(f"{meta['scramble']} {rot} {' '.join(pred)}"))
    res = {
        "id": s["id"], "truth_moves": len(truth), "predicted_moves": len(pred), "edit_distance": dist,
        "correct_in_sequence": ops["ok"], "wrong_move": ops["sub"], "missed": ops["missed"], "extra": ops["extra"],
        "timed_turns": len(pos), "timed_found": hit, "timed_right_move": right,
        "ends_solved": cube.is_solved(state),
        "top_confusions": [f"{a}->{b} x{n}" for (a, b), n in subs.most_common(8)],
        "truth": " ".join(truth), "predicted": " ".join(pred),
    }
    log(f"  {s['id']}: {ops['ok']}/{len(truth)} moves right in sequence · {ops['sub']} wrong · "
        f"{ops['missed']} missed · {ops['extra']} extra | timed turns found {hit}/{len(pos)}, "
        f"right move {right}/{hit}")
    return res


def main():
    global JITTER, DECODE_THR
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", nargs="*", default=None)
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--all", action="store_true", help="train the app's model on every labelled solve")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--offset", type=int, default=2, help="turn centre, in frames after the mark")
    ap.add_argument("--jitter", type=int, default=JITTER, help="random +- frames on turn centres while training")
    ap.add_argument("--thr", type=float, default=DECODE_THR, help="turn score needed to count as a turn")
    args = ap.parse_args()
    JITTER, DECODE_THR = args.jitter, args.thr

    lines = []

    def log(msg=""):
        print(msg, flush=True)
        lines.append(msg)
        REPORT.write_text("\n".join(lines), encoding="utf-8")

    ids = [m["id"] for m in sorted(storage.list_solves(), key=lambda m: m["id"])
           if m.get("turns_labelled") and turns.read(m["id"])["ends_solved"]]
    log(f"Labelled solves: {len(ids)}")
    solves = {i: load_solve(i) for i in ids}

    offs, prof = timing_profile(solves.values())
    offset = args.offset
    log("Motion around your single-stamped turn marks (frame offset: relative motion):")
    log("  " + " ".join(f"{o:+d}:{p:.2f}" for o, p in zip(offs, prof) if o % 2 == 0))
    log(f"  (whole-crop motion is too flat to time turns; using a fixed centre {offset:+d} frames after the mark,"
        f" from looking at the crops)")
    counts = collections.Counter()
    for s in solves.values():
        counts.update(m for _, m in annotate(s, offset)[0])
    log(f"Timed turns per move: {dict(counts.most_common())}")

    if args.all:
        # The model the app uses: every labelled solve, nothing held out.
        log(f"\n=== Training on all {len(ids)} solves")
        net = train([solves[i] for i in ids], offset, args.epochs, log)
        MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": net.state_dict(), "classes": CLASSES, "offset": offset, "T": T,
                    "solves": ids}, MODEL_OUT)
        log(f"Saved {MODEL_OUT}")
        return
    if args.cv:
        folds = [[i] for i in ids]
    else:
        folds = [args.test or ids[-2:]]
    results = []
    for k, test_ids in enumerate(folds):
        log(f"\n=== Fold {k + 1}/{len(folds)}: test on {', '.join(test_ids)}")
        net = train([solves[i] for i in ids if i not in test_ids], offset, args.epochs, log, seed=k)
        for t in test_ids:
            results.append(evaluate(net, solves[t], offset, log))
        if not args.cv:
            MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": net.state_dict(), "classes": CLASSES, "offset": offset, "T": T}, MODEL_OUT)

    tot = {k: sum(r[k] for r in results) for k in
           ("truth_moves", "predicted_moves", "correct_in_sequence", "wrong_move", "missed", "extra",
            "timed_turns", "timed_found", "timed_right_move")}
    log("\n=== Summary over test solves")
    log(f"  moves right in sequence: {tot['correct_in_sequence']}/{tot['truth_moves']} "
        f"({tot['correct_in_sequence'] / tot['truth_moves']:.0%})")
    log(f"  wrong move: {tot['wrong_move']} · missed: {tot['missed']} · extra: {tot['extra']}")
    log(f"  timed turns: found {tot['timed_found']}/{tot['timed_turns']}, "
        f"right move when found {tot['timed_right_move']}/{max(1, tot['timed_found'])} "
        f"({tot['timed_right_move'] / max(1, tot['timed_found']):.0%})")
    log(f"  ends solved: {sum(r['ends_solved'] for r in results)}/{len(results)}")
    subs = collections.Counter()
    for r in results:
        for c in r["top_confusions"]:
            a, n = c.rsplit(" x", 1)
            subs[a] += int(n)
    log(f"  most common mix-ups (truth->predicted): {', '.join(f'{a} x{n}' for a, n in subs.most_common(10))}")
    out = REPORT.with_name(REPORT.stem + ("_cv" if args.cv else "") + ".json")
    out.write_text(json.dumps({"offset": offset, "results": results, "totals": tot}, indent=1))


if __name__ == "__main__":
    main()
