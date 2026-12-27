import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CLASSES = {"ace": 1, "ns_gauss": 2, "ns_sines": 3, "ce_rp": 4, "ce_gauss": 5}
T = 20


def suffix(size):
    """64 — имена без суффикса (как сейчас), остальные: _128 и т.п."""
    return "" if size == 64 else f"_{size}"


def load_stats(size=64):
    """{class_id: (mean, std)} — тот же формат, что ждёт pcfm.py."""
    with open(f"stats{suffix(size)}.json") as f:
        return {int(k): tuple(v) for k, v in json.load(f).items()}


class PDEDataset(Dataset):
    def __init__(self, split="train", root="data/npy", size=64, normalize=True):
        self.size = size
        self.stats = load_stats(size) if normalize else None
        self.arrays, self.index, self.labels = [], [], []
        for name, class_id in CLASSES.items():
            # подходит и ce_rp.npy, и ce_rp_1.npy + ce_rp_2.npy
            files = sorted((Path(root) / split).glob(f"{name}*.npy"))
            if not files:
                raise FileNotFoundError(f"Нет {name}*.npy в {root}/{split}")
            for f in files:
                a = np.load(f, mmap_mode="r")
                k = len(self.arrays)
                self.arrays.append(a)
                self.index += [(k, i) for i in range(len(a))]
                self.labels += [class_id] * len(a)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        k, i = self.index[idx]
        s = np.array(self.arrays[k][i], dtype=np.float32)
        if s.ndim == 3:                       # ACE: (T, H, W)
            s = s[:, None]
        s = s[:T]
        frames, ch, H, W = s.shape
        assert frames == T and H == W and H % self.size == 0, s.shape
        f = H // self.size
        s = s.reshape(T, ch, self.size, f, self.size, f).mean((3, 5))

        x = np.zeros((T, 5, self.size, self.size), np.float32)
        if self.stats is not None:
            mean, std = (np.array(v, np.float32)[:ch, None, None]
                         for v in self.stats[self.labels[idx]])
            s = (s - mean) / std
        x[:, :ch] = s
        return torch.from_numpy(x), torch.tensor(self.labels[idx])
