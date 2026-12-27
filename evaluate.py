"""Сравнивает gen_{класс}_{режим}.npy с test: python evaluate.py

Всё считается на CPU в физических величинах. -> metrics.csv, fig_{класс}.png
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CHANNELS = {"ace": 1, "ns_gauss": 3, "ns_sines": 3, "ce_rp": 5, "ce_gauss": 5}
MODES = ["cond", "cfg", "cfg_pcfm"]
N_REF = 64  # сколько test samples брать для эталонной статистики


def load_real(name, size):
    """(N, T, C, size, size) из data/npy/test."""
    out = []
    for f in sorted(Path("data/npy/test").glob(f"{name}*.npy")):
        a = np.load(f, mmap_mode="r")
        ids = np.linspace(0, len(a) - 1, min(N_REF, len(a))).astype(int)
        x = np.array(a[ids], np.float32)
        if x.ndim == 4:                       # ACE: (N, T, H, W)
            x = x[:, :, None]
        x = x[:, :20]
        n, t, c, h, _ = x.shape
        f_ = h // size
        out.append(x.reshape(n, t, c, size, f_, size, f_).mean((4, 6)))
    return np.concatenate(out)


def violation(name, x):
    """NS: RMS дивергенции / RMS градиента. CE: дрейф средних / |кадр 0|."""
    if name.startswith("ns"):
        h = x.shape[-1]
        k = np.fft.fftfreq(h, 1 / h)
        k[h // 2] = 0
        u, v = np.fft.fft2(x[:, :, 0]), np.fft.fft2(x[:, :, 1])
        kx, ky = k[:, None], k[None, :]
        div = kx * u + ky * v
        grad = sum(np.abs(a * b) ** 2 for a in (kx, ky) for b in (u, v))
        return float(np.sqrt((np.abs(div) ** 2).sum() / grad.sum()))
    if name.startswith("ce"):
        r, vx, vy, E = (x[:, :, i] for i in (0, 1, 2, 4))
        q = np.stack([r, r * vx, r * vy, E], 2).mean((-2, -1))   # (N, T, 4)
        scale = np.abs(q[:, :1, [0, 3]]).mean()
        return float(np.sqrt(((q - q[:, :1]) ** 2).mean()) / scale)
    a = x[:, :, 0]                            # ACE: |u|<=1 и спад энергии
    k = 2 * np.pi * np.fft.fftfreq(a.shape[-1], 1 / a.shape[-1])
    f = np.fft.fft2(a)
    lap = np.fft.ifft2(-(k[:, None] ** 2 + k[None, :] ** 2) * f).real
    E = (-0.5 * a * lap + 220.0**2 / 4 * (a**2 - 1) ** 2).mean((-2, -1))
    rise = np.maximum(np.diff(E, axis=1), 0).mean() / np.abs(E).mean()
    return float(rise + np.maximum(np.abs(a) - 1, 0).mean())


def spectrum(x):
    """Средний радиальный энергетический спектр по каждому каналу."""
    h = x.shape[-1]
    p = (np.abs(np.fft.fft2(x) / h**2) ** 2).mean((0, 1))        # (C, H, W)
    k = np.fft.fftfreq(h, 1 / h)
    r = np.rint(np.hypot(k[:, None], k[None, :])).astype(int).ravel()
    return np.stack([np.bincount(r, c.ravel())[1:h // 2] for c in p])


def metrics(name, x, real):
    std = real.std((0, 1, 3, 4)) + 1e-8
    # поля средних и разбросов по ансамблю samples: (T, C, H, W)
    mean_err = np.sqrt(((x.mean(0) - real.mean(0)) ** 2).mean((0, 2, 3))) / std
    std_err = np.sqrt(((x.std(0) - real.std(0)) ** 2).mean((0, 2, 3))) / std
    s, s_real = spectrum(x), spectrum(real)
    spec = np.abs(np.log10(s + 1e-12) - np.log10(s_real + 1e-12))
    return {
        "violation": violation(name, x),
        "mean_err": float(mean_err.mean()),
        "std_err": float(std_err.mean()),
        "spectrum_err": float(spec.mean()),
        "diversity": float((x.std(0).mean((0, 2, 3)) / std).mean()),
    }


def figure(name, fields):
    titles = list(fields)
    frames = [0, 10, 19]
    ref = fields["test"][0, :, 0]
    fig, ax = plt.subplots(len(titles), 3, figsize=(8, 2.5 * len(titles)),
                           squeeze=False)
    for row, title in enumerate(titles):
        for col, t in enumerate(frames):
            ax[row, col].imshow(fields[title][0, t, 0], vmin=ref.min(),
                                vmax=ref.max(), cmap="viridis")
            ax[row, col].set_title(f"{title}, кадр {t}", fontsize=9)
            ax[row, col].axis("off")
    fig.suptitle(f"{name}, канал 0")
    fig.tight_layout()
    fig.savefig(f"fig_{name}.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=64)
    size = p.parse_args().size
    sfx = "" if size == 64 else f"_{size}"
    rows = []
    for name, ch in CHANNELS.items():
        gen = {m: np.load(f"gen{sfx}_{name}_{m}.npy")[:, :, :ch]
               for m in MODES if Path(f"gen{sfx}_{name}_{m}.npy").exists()}
        if not gen:
            continue
        real = load_real(name, next(iter(gen.values())).shape[-1])
        rows.append({"class": name, "mode": "test (эталон)", "n": len(real),
                     "violation": violation(name, real)})
        for mode, x in gen.items():
            rows.append({"class": name, "mode": mode, "n": len(x),
                         **metrics(name, x, real)})
        figure(name + sfx, {"test": real, **gen})

    if not rows:
        raise SystemExit("Нет файлов gen_*.npy, сначала запустите generate.py")
    keys = ["class", "mode", "n", "violation", "mean_err", "std_err",
            "spectrum_err", "diversity"]
    with open(f"metrics{sfx}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("  ".join(f"{k}={r[k]:.4g}" if isinstance(r.get(k), float)
                        else f"{r.get(k, '')}" for k in keys if k in r))


if __name__ == "__main__":
    main()
