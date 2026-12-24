import numpy as np
import torch
from torch.utils.data import Dataset


class ExpandedPDE_Dataset(Dataset):
    def __init__(self, split="train"):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")

        self.ace = np.load(
            f"data/expanded/ace_{split}.npy",
            mmap_mode="r"
        )

        self.wg = np.load(
            f"data/expanded/wg_{split}.npy",
            mmap_mode="r"
        )

        self.ace_len = len(self.ace)
        self.wg_len = len(self.wg)

        self.total_len = self.ace_len + self.wg_len

        print(f"Dataset: {split}")
        print("ACE:", self.ace.shape)
        print("WG:", self.wg.shape)
        print("Total:", self.total_len)

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        if idx < self.ace_len:
            sample = np.array(
                self.ace[idx],
                dtype=np.float32,
                copy=True
            )
            label = 1
        else:
            wg_idx = idx - self.ace_len

            sample = np.array(
                self.wg[wg_idx],
                dtype=np.float32,
                copy=True
            )
            label = 2

        return (
            torch.from_numpy(sample),
            torch.tensor(label, dtype=torch.long)
        )