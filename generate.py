import argparse
from pathlib import Path

import numpy as np
import torch

from dataset import CLASSES, load_stats, suffix
from flow_matching import sample
from model import SpatioTemporalUNet
from pcfm import project, sample_pcfm

STEPS, N = 50, 16 # шагов интегрирования и образцов на класс

p = argparse.ArgumentParser()
p.add_argument("--size", type=int, default=64)
sfx = suffix(p.parse_args().size)

device = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(f"checkpoints/best{sfx}.pt", map_location=device)
size = ck["size"]
stats = load_stats(size)
model = SpatioTemporalUNet().to(device).eval()
model.load_state_dict(ck["ema"])
out = Path("results/samples")
out.mkdir(parents=True, exist_ok=True)

modes = {
    "cond": lambda c: sample(model, c, size=size, steps=STEPS, cfg_scale=0.0),
    "cfg": lambda c: sample(model, c, size=size, steps=STEPS, cfg_scale=1.0),
    "cfg_pcfm": lambda c: sample_pcfm(model, c, stats, size=size,
                                      steps=STEPS, cfg_scale=1.0),
}

for name, k in CLASSES.items():
    c = torch.tensor([k], device=device)
    for mode, run in modes.items():
        torch.manual_seed(0)  
        x = torch.cat([run(c) for _ in range(N)])
        msg = f"{name:9s} {mode:9s}"
        r = [((project(s, k, stats) - s).norm() / s.norm()).item() for s in x]
        msg += f" нарушение {np.mean(r):.5f}"
        print(msg, flush=True)

        mean, std = (np.array(v, np.float32)[:, None, None] for v in stats[k])
        np.save(out / f"gen{sfx}_{name}_{mode}.npy", x.cpu().numpy() * std + mean)