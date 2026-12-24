
import os
import numpy as np
import torch

from model_v02 import SpatioTemporalUNet
from pcfm_algorithm_v02 import PCFMConfig, pcfm_sample


# ============================================================
# SETTINGS
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CHECKPOINT = "checkpoints_v03/best_v03.pth"

# Choose: "ACE" or "WG"
PHYSICS = "ACE"

OUT_DIR = "pcfm_sample_v02"
os.makedirs(OUT_DIR, exist_ok=True)

# ACE provisional coefficients
ACE_A = -0.395643
ACE_B = -0.00928903

# WG provisional coefficient
WG_C2 = 9.721916

# Initial smoke test configuration.
# Increase after confirming the script runs.
CFG = PCFMConfig(
    steps=2,
    shooting_steps=2,
    cg_iterations=3,
    cg_tolerance=1e-4,
    gn_damping=1e-4,
    relaxed_lambda=0.0,
    relaxed_iterations=0,
    final_projection_iterations=3,
    constraint_tolerance=0.5,
)


def load_model():
    model = SpatioTemporalUNet().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            weights = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            weights = checkpoint["state_dict"]
        else:
            weights = checkpoint
    else:
        weights = checkpoint

    model.load_state_dict(weights)
    model.eval()

    print("Model loaded:", CHECKPOINT)
    print("Device:", DEVICE)

    return model


def laplacian_neumann(u):

    B, T, H, W = u.shape

    z = u.reshape(B * T, 1, H, W)

    z = torch.nn.functional.pad(
        z,
        (1, 1, 1, 1),
        mode="replicate"
    )

    lap = (
        z[:, :, 1:-1, 2:]
        + z[:, :, 1:-1, :-2]
        + z[:, :, 2:, 1:-1]
        + z[:, :, :-2, 1:-1]
        - 4.0 * z[:, :, 1:-1, 1:-1]
    )

    return lap.reshape(B, T, H, W)


def normalize_residual(r):
    return r / np.sqrt(r.numel())



def ace_constraint(u):

    ut = (u[:, 2:] - u[:, :-2]) / 2.0

    uc = u[:, 1:-1]

    lap = laplacian_neumann(uc)

    # rhs = ACE_A * lap + ACE_B * (uc - uc**3)
    rhs = 0.05026 * lap + 0.17778 * uc - 0.07264 * uc**3

    pde_residual = ut - rhs

    top = u[:, :, 1, :] - u[:, :, 0, :]
    bottom = u[:, :, -1, :] - u[:, :, -2, :]
    left = u[:, :, :, 1] - u[:, :, :, 0]
    right = u[:, :, :, -1] - u[:, :, :, -2]

    # return torch.cat([
    #     normalize_residual(pde_residual).reshape(-1),
    #     normalize_residual(top).reshape(-1),
    #     normalize_residual(bottom).reshape(-1),
    #     normalize_residual(left).reshape(-1),
    #     normalize_residual(right).reshape(-1),
    # ])
    return normalize_residual(pde_residual).reshape(-1)



def wg_constraint(u):

    utt = (
        u[:, 2:]
        - 2.0 * u[:, 1:-1]
        + u[:, :-2]
    )

    uc = u[:, 1:-1]

    lap = laplacian_neumann(uc)

    residual = utt - WG_C2 * lap

    return normalize_residual(residual).reshape(-1)



def make_velocity_fn(model, class_id):

    def velocity_fn(x, t):

        c = torch.full(
            (x.shape[0],),
            class_id,
            dtype=torch.long,
            device=x.device
        )

        return model(x, t, c)

    return velocity_fn




def main():

    torch.manual_seed(1234)

    model = load_model()

    if PHYSICS == "ACE":
        class_id = 1
        constraint_fn = ace_constraint

    elif PHYSICS == "WG":
        class_id = 2
        constraint_fn = wg_constraint

    else:
        raise ValueError("PHYSICS must be ACE or WG")

    x0 = torch.randn(
        1, 16, 128, 128,
        device=DEVICE
    )

    velocity_fn = make_velocity_fn(model, class_id)

    print("\n===================================")
    print("PCFM SAMPLE")
    print("Physics:", PHYSICS)
    print("Shape:", tuple(x0.shape))
    print("===================================")

    with torch.enable_grad():

        sample = pcfm_sample(
            x0=x0,
            velocity_fn=velocity_fn,
            constraint_fn=constraint_fn,
            config=CFG
        )

    sample = sample.detach().cpu().numpy()[0]

    residual_tensor = constraint_fn(
        torch.from_numpy(sample).unsqueeze(0)
    )

    residual_norm = torch.linalg.vector_norm(
        residual_tensor
    ).item()

    output_path = os.path.join(
        OUT_DIR,
        f"{PHYSICS.lower()}_pcfm_sample.npy"
    )

    np.save(output_path, sample)

    print("\nSaved:", output_path)
    print("Shape:", sample.shape)
    print("Mean:", float(sample.mean()))
    print("Std:", float(sample.std()))
    print("Physical residual norm:", residual_norm)

    print("\nPCFM finished.")


if __name__ == "__main__":
    main()