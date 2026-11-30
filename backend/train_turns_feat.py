"""Turn model on pretrained image features.

Each colour crop goes through an ImageNet-pretrained ResNet-18 (frozen, up to
layer3, pooled to a 4x4 grid), plus the 8x8 optical-flow grid. A small temporal
network over a window of frames learns turns from those. The pretrained part
already knows edges, colours and shapes, so far less labelled data is needed.

    python train_turns_feat.py [--test ids...] [--cv] [--epochs N] [--offset N]
"""

import numpy as np
import torch
import torch.nn as nn

import train_turns as tt
import train_turns_grid as grid
from app import turndata

T = 9
HALF = T // 2
POOL = 4
_backbone = None


def backbone():
    global _backbone
    if _backbone is None:
        import torchvision
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
        _backbone = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3,
                                  nn.AdaptiveAvgPool2d(POOL))
    return _backbone


@torch.no_grad()
def image_features(rgb: np.ndarray) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    for b in range(0, len(rgb), 64):
        x = torch.from_numpy(rgb[b:b + 64]).permute(0, 3, 1, 2).float() / 255
        out.append(backbone()((x - mean) / std).flatten(1).half().numpy())
    return np.concatenate(out)


def features(s):
    if "feat" not in s:
        p = turndata.CACHE / f"{s['id']}_feat.npz"
        if p.is_file():
            d = np.load(p)
            s["feat"], s["feat_flip"] = d["feat"], d["feat_flip"]
        else:
            rgb = turndata.load_rgb(s["id"])
            s["feat"] = image_features(rgb)
            s["feat_flip"] = image_features(np.ascontiguousarray(rgb[:, :, ::-1]))
            np.savez(p, feat=s["feat"], feat_flip=s["feat_flip"])
    return s


def window(s, c, flip=False, rev=False):
    features(s)
    f = (s["feat_flip"] if flip else s["feat"])[c - HALF:c + HALF + 1].astype(np.float32)
    g = grid.grid_features(s)[c - HALF:c + HALF + 1].copy()
    if flip:
        g = g[:, :, :, ::-1].copy()
        g[:, 0] *= -1
    if rev:
        f = f[::-1]
        g = -g[::-1]
    return np.ascontiguousarray(np.concatenate([f, g.reshape(T, -1)], 1))


class Net(nn.Module):
    def __init__(self, n_cls=len(tt.CLASSES), d_in=256 * POOL * POOL + 2 * grid.GRID ** 2):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(0.3), nn.Linear(d_in, 192), nn.GELU())
        self.temporal = nn.Sequential(
            nn.Conv1d(192 * 2, 192, 3, padding=1), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(192, 192, 3, padding=1), nn.GELU())
        self.out = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(192 * T, 256), nn.GELU())
        self.det = nn.Linear(256, 2)
        self.move = nn.Linear(256, n_cls - 1)

    def parts(self, x):                       # x: B, T, D
        z = self.proj(x)
        dz = torch.cat([torch.zeros_like(z[:, :1]), z[:, 1:] - z[:, :-1]], 1)   # change between frames
        h = self.temporal(torch.cat([z, dz], 2).transpose(1, 2))
        h = self.out(h)
        return self.det(h), self.move(h)

    forward = tt.Net.forward


def make_batch(items, rng, augment=True):
    xs, ys = [], []
    for s, c, m in items:
        flip = augment and rng.random() < 0.5
        rev = augment and rng.random() < 0.5
        if m != "none" and augment:
            c = min(s["n"] - HALF - 1, max(HALF, c + int(rng.integers(-tt.JITTER, tt.JITTER + 1))))
        xs.append(window(s, c, flip, rev))
        y = m
        if m != "none":
            y = tt.invert(y) if rev else y
            y = tt.mirror(y) if flip else y
        ys.append(tt.CIDX[y])
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys)


def install():
    tt.T, tt.HALF, tt.window, tt.Net, tt.make_batch = T, HALF, window, Net, make_batch
    tt.REPORT = tt.storage.ROOT / "turn_eval_feat.txt"
    tt.MODEL_OUT = tt.storage.ROOT.parent / "models" / "turns_feat.pt"


if __name__ == "__main__":
    install()
    tt.main()
