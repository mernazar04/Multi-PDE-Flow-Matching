"""
python train.py --overfit     # проверка на одном батче
python train.py               # обучение
python train.py --resume      # продолжить с last.pt
"""
import argparse
import copy
from pathlib import Path

import torch
from tqdm import tqdm
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torch.utils.checkpoint import checkpoint

from dataset import CLASSES, PDEDataset, suffix
from flow_matching import conditional_flow_matching_loss as cfm_loss
from model import SpatioTemporalUNet, SpatioTemporalBlock

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--batch", type=int, default=1)
p.add_argument("--accum", type=int, default=4)       
p.add_argument("--per-epoch", type=int, default=1000)
p.add_argument("--val-per-class", type=int, default=20)
p.add_argument("--no-amp", action="store_true")
p.add_argument("--size", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--workers", type=int, default=0)
p.add_argument("--overfit", action="store_true")
p.add_argument("--resume", action="store_true")
p.add_argument("--low-mem", action="store_true")


def enable_low_mem():
    forward = SpatioTemporalBlock.forward

    def patched(self, x, condition):
        if torch.is_grad_enabled():
            return checkpoint(forward, self, x, condition, use_reentrant=False)
        return forward(self, x, condition)

    SpatioTemporalBlock.forward = patched


@torch.no_grad()
def validate(model, loaders, device):
    model.eval()
    result = {}
    with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
        torch.manual_seed(123)
        for name, loader in loaders.items():
            total, n = 0.0, 0
            for x, c in tqdm(loader, desc=f"val {name}", leave=False):
                x, c = x.to(device), c.to(device)
                total += cfm_loss(model, x, c, p_uncond=0).item() * len(c)
                n += len(c)
            result[name] = total / n
    return result


def main():
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and not args.no_amp
    torch.manual_seed(42)

    if args.low_mem:
        enable_low_mem()
    Path("checkpoints").mkdir(exist_ok=True)
    last_path = f"checkpoints/last{suffix(args.size)}.pt"
    best_path = f"checkpoints/best{suffix(args.size)}.pt"

    model = SpatioTemporalUNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def step(batches, p_uncond=0.1):
        """Один шаг оптимизатора с накоплением градиента по батчам"""
        model.train()
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for x, c in batches:
            x, c = x.to(device), c.to(device)
            with torch.autocast(device, enabled=amp):
                loss = cfm_loss(model, x, c, p_uncond)
            scaler.scale(loss / len(batches)).backward()
            total += loss.item() / len(batches)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        return total

    train_ds = PDEDataset("train", size=args.size)

    if args.overfit:
        fixed = []
        for k in CLASSES.values():
            x, c = train_ds[train_ds.labels.index(k)]
            fixed.append((x[None], c[None]))
        for i in (bar := tqdm(range(1, 1501), desc="overfit")):
            loss = step([fixed[i % 5]], p_uncond=0)
            bar.set_postfix(loss=f"{loss:.4f}")
            if i % 50 < 5:
                tqdm.write(f"step {i} class {fixed[i % 5][1].item()}: loss {loss:.4f}")
        return

    counts = {k: train_ds.labels.count(k) for k in CLASSES.values()}
    sampler = WeightedRandomSampler(
        [1 / counts[k] for k in train_ds.labels], args.per_epoch)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, sampler=sampler,
        num_workers=args.workers, pin_memory=amp, drop_last=True)

    val_ds = PDEDataset("val", size=args.size)
    val_loaders = {
        name: DataLoader(
            Subset(val_ds, [i for i, l in enumerate(val_ds.labels)
                            if l == k][:args.val_per_class]),
            batch_size=args.batch, num_workers=args.workers)
        for name, k in CLASSES.items()
    }

    ema = copy.deepcopy(model).eval().requires_grad_(False)
    start, updates, best = 0, 0, float("inf")
    if args.resume:
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start, updates, best = ck["epoch"] + 1, ck["updates"], ck["best"]

    for epoch in range(start, args.epochs):
        total, steps, batches = 0.0, 0, []
        bar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs - 1}")
        for n, batch in enumerate(bar, 1):
            batches.append(batch)
            if len(batches) < args.accum and n < len(train_loader):
                continue
            loss = step(batches)
            total += loss
            bar.set_postfix(loss=f"{loss:.3f}", avg=f"{total / (steps + 1):.3f}")
            batches = []
            steps += 1
            updates += 1
            decay = min(0.999, updates / (updates + 10))
            with torch.no_grad():
                for e, m in zip(ema.parameters(), model.parameters()):
                    e.lerp_(m, 1 - decay)

        val = validate(ema, val_loaders, device)
        mean = sum(val.values()) / len(val)
        print(f"epoch {epoch}: train {total / steps:.4f} "
              f"val {mean:.4f} "
              + " ".join(f"{n}={v:.4f}" for n, v in val.items()), flush=True)

        is_best = mean < best
        best = min(best, mean)
        ck = {"model": model.state_dict(), "ema": ema.state_dict(),
              "opt": opt.state_dict(), "scaler": scaler.state_dict(),
              "epoch": epoch, "updates": updates, "best": best,
              "size": args.size}
        torch.save(ck, last_path)
        if is_best:
            torch.save(ck, best_path)


if __name__ == "__main__":
    main()