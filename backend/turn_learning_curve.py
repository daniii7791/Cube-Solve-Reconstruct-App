"""How turn-model accuracy grows with the number of training solves.

Tests on the last two labelled solves; trains on the first 1, 3, 5... others.
"""

import numpy as np

import train_turns as tt
import train_turns_feat as feat
from app import storage, turns

feat.install()
tt.JITTER = 0
OFFSET, THR, EPOCHS = 2, 0.7, 40

ids = [m["id"] for m in sorted(storage.list_solves(), key=lambda m: m["id"])
       if m.get("turns_labelled") and turns.read(m["id"])["ends_solved"]]
S = {i: tt.load_solve(i) for i in ids}
test, pool = ids[-2:], ids[:-2]
lines = []
for n in sorted({1, 3, len(pool)}):
    net = tt.train([S[i] for i in pool[:n]], OFFSET, EPOCHS, lambda *_: None, seed=n)
    ok = sub = miss = extra = total = 0
    for t in test:
        pred = [m for _, m, _ in tt.decode(tt.frame_probs(net, S[t]), THR)]
        truth = [m for _, m in S[t]["moves"]]
        _, o, _ = tt.edit_ops(truth, pred)
        ok += o["ok"]; sub += o["sub"]; miss += o["missed"]; extra += o["extra"]; total += len(truth)
    turns_n = sum(len(tt.annotate(S[i], OFFSET)[0]) for i in pool[:n])
    line = (f"train solves {n} ({turns_n} turns): {ok}/{total} right in sequence ({ok / total:.0%}), "
            f"{sub} wrong, {miss} missed, {extra} extra")
    print(line, flush=True)
    lines.append(line)
(storage.ROOT / "turn_learning_curve.txt").write_text("\n".join(lines))
