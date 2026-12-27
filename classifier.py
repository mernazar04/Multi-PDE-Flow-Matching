import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NAMES = ["ace", "ns_gauss", "ns_sines", "ce_rp", "ce_gauss"]
FRAMES = [0, 6, 12, 19]
MODES = ["cond", "cfg", "cfg_pcfm"]


def prepare(x, size):
    """(N, 4, H, W) -> уменьшение до size и стандартизация каждого sample."""
    n, t, h, _ = x.shape
    f = h // size
    x = x.reshape(n, t, size, f, size, f).mean((3, 5))
    x = x - x.mean((1, 2, 3), keepdims=True)
    x = x / (x.std((1, 2, 3), keepdims=True) + 1e-8)
    return torch.from_numpy(x.astype(np.float32))


def load_real(split, size, limit):
    xs, ys = [], []
    for k, name in enumerate(NAMES):
        files = sorted(Path("data/npy", split).glob(f"{name}*.npy"))
        if not files:
            raise FileNotFoundError(f"Нет {name}*.npy в data/npy/{split}")
        parts = []
        for f in files:
            a = np.load(f, mmap_mode="r")
            ids = np.linspace(0, len(a) - 1,
                              min(limit // len(files), len(a))).astype(int)
            a = a[ids][:, FRAMES]
            parts.append(np.array(a if a.ndim == 4 else a[:, :, 0], np.float32))
        x = np.concatenate(parts)
        xs.append(prepare(x, size))
        ys += [k] * len(x)
    return torch.cat(xs), torch.tensor(ys)


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c = [], len(FRAMES)
        for out in (32, 64, 128):
            layers += [nn.Conv2d(c, out, 3, 2, 1, padding_mode="circular"),
                       nn.GroupNorm(8, out), nn.SiLU()]
            c = out
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(2 * c, len(NAMES))

    def forward(self, x):
        h = self.body(x)
        return self.head(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1))


@torch.no_grad()
def predict(model, x, device):
    model.eval()
    return torch.cat([model(b.to(device)).softmax(1).cpu() for b in x.split(32)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=15)
    args = p.parse_args()
    sfx = "" if args.size == 64 else f"_{args.size}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    xtr, ytr = load_real("train", args.size, 400)
    xva, yva = load_real("val", args.size, 100)
    xte, yte = load_real("test", args.size, 100)

    model = Classifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    best, state = 0.0, None
    for epoch in range(args.epochs):
        model.train()
        for ids in torch.randperm(len(xtr)).split(32):
            x = xtr[ids].to(device)
            shift = torch.randint(0, args.size, (2,)).tolist()
            x = torch.roll(x, shift, (2, 3))      # периодический сдвиг
            loss = F.cross_entropy(model(x), ytr[ids].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = (predict(model, xva, device).argmax(1) == yva).float().mean().item()
        print(f"epoch {epoch}: val accuracy {acc:.3f}")
        if acc >= best:
            best = acc
            state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(state, f"checkpoints/classifier{sfx}.pt")

    rows = []

    def report(title, x, y):
        prob = predict(model, x, device)
        pred = prob.argmax(1)
        acc = (pred == y).float().mean().item()
        print(f"\n{title}: accuracy {acc:.3f}")
        for k, name in enumerate(NAMES):
            sel = y == k
            if not sel.any():
                continue
            counts = torch.bincount(pred[sel], minlength=len(NAMES)).tolist()
            share = counts[k] / sum(counts)
            print(f"  {name:9s} верно {share:.2f}  предсказания {counts}")
            rows.append([title, name, sum(counts), round(share, 3), *counts])

    print(f"\nпорядок столбцов: {NAMES}")
    report("test (настоящие)", xte, yte)
    for mode in MODES:
        xs, ys = [], []
        for k, name in enumerate(NAMES):
            f = Path("results/samples", f"gen{sfx}_{name}_{mode}.npy")
            if f.exists():
                x = np.load(f)[:, FRAMES, 0]
                xs.append(prepare(x, x.shape[-1]))
                ys += [k] * len(x)
        if xs:
            report(mode, torch.cat(xs), torch.tensor(ys))

    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    with open(f"results/metrics/classifier{sfx}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["set", "class", "n", "accuracy", *[f"pred_{n}" for n in NAMES]])
        w.writerows(rows)


if __name__ == "__main__":
    main()
