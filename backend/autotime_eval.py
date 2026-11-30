"""How close auto-timing gets to hand re-timed frames, on solves the model didn't train on.
Compares the alignment methods; errors are in decoded-frame units.

    python autotime_eval.py <solve id> [...]
"""

import itertools
import sys

import numpy as np

from app import turndata, turnmodel, turns

data = {}
for sid in sys.argv[1:]:
    truth = turns.read(sid)["moves"]
    true_idx = turndata.label_to_index(sid, [m["frame"] for m in truth])
    data[sid] = ([m["move"] for m in truth], np.array(true_idx), turnmodel.frame_scores(sid))


def run(name, fn, centres_shift):
    errs, low_ok, low_n = [], 0, 0
    for moves, tf, (p_turn, p_move, classes, offset) in data.values():
        pos, conf = fn(p_turn, p_move, classes, moves)
        e = np.array(pos) - (offset if centres_shift else 0) - tf
        conf = np.array(conf)
        low = conf < np.quantile(conf, 0.25)
        errs += list(e)
        low_ok += (np.abs(e[low]) <= 4).sum(); low_n += low.sum()
    e = np.abs(np.array(errs))
    return (np.mean(e <= 4), np.mean(e <= 2), np.median(errs), low_ok / max(low_n, 1), name)


rows = []
for thr, extra, miss, mw in itertools.product((0.3, 0.5), (0.5, 1.5, 3.0), (2.0, 4.0), (0.5, 1.0)):
    rows.append(run(f"events thr {thr} extra {extra} miss {miss} mw {mw}",
                    lambda a, b, c, d: turnmodel.align_events(a, b, c, d, thr=thr, extra_cost=extra,
                                                              miss_cost=miss, move_weight=mw), True))
for ml, mw, pb in itertools.product((2, 3), (0.5, 1.0, 2.0), (0.0, 1.0)):
    rows.append(run(f"segments min_len {ml} mw {mw} pause {pb}",
                    lambda a, b, c, d: turnmodel.align_segments(a, b, c, d, ml, mw, pb), False))
for r in sorted(rows, reverse=True)[:8]:
    print(f"within 4 frames {r[0]:.0%} · within 2 {r[1]:.0%} · median signed {r[2]:+.0f} · "
          f"least-confident quarter within 4 {r[3]:.0%} | {r[4]}")
