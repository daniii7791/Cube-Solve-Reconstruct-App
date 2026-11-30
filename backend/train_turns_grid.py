"""Variant of train_turns.py for small data: instead of full-resolution crops, each
frame is summarised as its optical flow averaged on a GRID x GRID grid over the
cube crop, and the model looks at a longer window of those summaries.

    python train_turns_grid.py [--test ids...] [--cv] [--epochs N]
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_turns as tt

GRID = 8
T = 15
HALF = T // 2


def grid_features(s):
    if "grid" not in s:
        fl = s["flow"].astype(np.float32)
        n, _, h, w = fl.shape
        g = fl.reshape(n, 2, GRID, h // GRID, GRID, w // GRID).mean((3, 5))
        s["grid"] = np.clip(g / 2.0, -4, 4).astype(np.float32)
    return s["grid"]


def window(s, c, flip=False, rev=False):
    g = grid_features(s)[c - HALF:c + HALF + 1].copy()      # T, 2, G, G
    if rev:
        g = -g[::-1]
    if flip:
        g = g[:, :, :, ::-1].copy()
        g[:, 0] *= -1
    return np.ascontiguousarray(g.reshape(T * 2, GRID, GRID))


class Net(nn.Module):
    def __init__(self, n_cls=len(tt.CLASSES)):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.f = nn.Sequential(blk(2 * T, 64), blk(64, 64), nn.MaxPool2d(2), blk(64, 128), nn.MaxPool2d(2),
                               nn.Flatten(), nn.Linear(128 * 4, 256), nn.ReLU(inplace=True))
        self.det = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 2))
        self.move = nn.Sequential(nn.Dropout(0.4), nn.Linear(256, n_cls - 1))

    def parts(self, x):
        z = self.f(x)
        return self.det(z), self.move(z)

    forward = tt.Net.forward


def install():
    """Point the shared training/eval code at this feature set."""
    tt.T, tt.HALF, tt.window, tt.Net = T, HALF, window, Net
    tt.REPORT = tt.storage.ROOT / "turn_eval_grid.txt"
    tt.MODEL_OUT = tt.storage.ROOT.parent / "models" / "turns_grid.pt"


if __name__ == "__main__":
    install()
    tt.main()
