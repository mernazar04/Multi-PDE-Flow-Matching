import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path



OUT = Path("pcfm_sample_v02")
OUT.mkdir(exist_ok=True)

PCFM_FILE = OUT / "ace_pcfm_sample.npy"
REAL_FILE = Path("data/expanded/ace_test.npy")

A = -0.395643
B = -0.00928903

FRAMES = [0, 5, 10, 15]
COMPARE_FRAME = 8

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "figure.titlesize": 20,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})



pcfm = np.load(PCFM_FILE)
real = np.load(REAL_FILE)

if pcfm.ndim == 4:
    pcfm = pcfm[0]

if real.ndim == 4:
    real = real[0]

assert pcfm.shape == (16, 128, 128), pcfm.shape
assert real.shape == (16, 128, 128), real.shape



def laplacian(u):
    p = np.pad(u, 1, mode="edge")
    return (
        p[1:-1, 2:] + p[1:-1, :-2]
        + p[2:, 1:-1] + p[:-2, 1:-1]
        - 4 * u
    )

def ace_rhs(u):
    return A * laplacian(u) + B * (u - u**3)

def temporal_derivative(u):
    ut = np.zeros_like(u)
    ut[1:-1] = (u[2:] - u[:-2]) / 2
    ut[0] = u[1] - u[0]
    ut[-1] = u[-1] - u[-2]
    return ut

def pde_residual(u):
    return temporal_derivative(u) - np.array([
        ace_rhs(frame) for frame in u
    ])

residual = pde_residual(pcfm)



vmin = min(pcfm.min(), real.min())
vmax = max(pcfm.max(), real.max())

fig, axes = plt.subplots(
    2, 4,
    figsize=(17, 8),
    constrained_layout=True
)

for j, frame in enumerate(FRAMES):

    im1 = axes[0, j].imshow(
        pcfm[frame],
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        origin="lower"
    )

    axes[0, j].set_title(f"PCFM  t = {frame}")
    axes[0, j].set_xticks([])
    axes[0, j].set_yticks([])

    axes[1, j].imshow(
        real[frame],
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        origin="lower"
    )

    axes[1, j].set_title(f"Real data  t = {frame}")
    axes[1, j].set_xticks([])
    axes[1, j].set_yticks([])

axes[0, 0].set_ylabel(
    "Generated",
    fontsize=15,
    fontweight="bold"
)

axes[1, 0].set_ylabel(
    "Real",
    fontsize=15,
    fontweight="bold"
)

fig.colorbar(
    im1,
    ax=axes,
    shrink=0.75,
    label="Field amplitude u"
)

fig.savefig(
    OUT / "01_temporal_evolution.png",
    dpi=250,
    bbox_inches="tight"
)

plt.close(fig)




print("\nPCFM / ACE VISUALIZATION")
print("=" * 50)
print(f"PCFM field mean:      {pcfm.mean():.6f}")
print(f"PCFM field std:       {pcfm.std():.6f}")
print(f"Real field mean:      {real.mean():.6f}")
print(f"Real field std:       {real.std():.6f}")
print(f"PDE residual RMS:      {np.sqrt(np.mean(residual**2)):.6f}")
print(f"PDE residual P99 abs:  {np.percentile(np.abs(residual), 99):.6f}")

print("\nSaved:")
print(OUT / "01_temporal_evolution.png")