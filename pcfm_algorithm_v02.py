from dataclasses import dataclass
from typing import Callable, Optional
import torch

Tensor = torch.Tensor
VelocityFn = Callable[[Tensor, Tensor], Tensor]
ConstraintFn = Callable[[Tensor], Tensor]

@dataclass
class PCFMConfig:
    steps: int = 20
    shooting_steps: int = 20
    cg_iterations: int = 50
    cg_tolerance: float = 1e-5
    gn_damping: float = 1e-6
    relaxed_lambda: float = 0.0
    relaxed_iterations: int = 0
    relaxed_lr: float = 1e-2
    final_projection_iterations: int = 20
    constraint_tolerance: float = 1e-5

def _time(x: Tensor, t: float) -> Tensor:
    return torch.full((x.shape[0],), float(t), device=x.device, dtype=x.dtype)

@torch.no_grad()
def euler_solve(x: Tensor, velocity_fn: VelocityFn, t_start: float,
                t_end: float, steps: int) -> Tensor:
    if steps < 1:
        raise ValueError("steps must be >= 1")
    dt = (t_end - t_start) / steps
    state, t = x.clone(), float(t_start)
    for _ in range(steps):
        v = velocity_fn(state, _time(state, t))
        if v.shape != state.shape:
            raise ValueError(f"velocity shape {v.shape} != state shape {state.shape}")
        state = state + dt * v
        t += dt
    return state

def _jvp(h_fn: ConstraintFn, x: Tensor, tangent: Tensor) -> Tensor:
    from torch.func import jvp
    return jvp(h_fn, (x,), (tangent,))[1]

def _vjp(h_fn: ConstraintFn, x: Tensor, cotangent: Tensor) -> Tensor:
    xr = x.detach().requires_grad_(True)
    h = h_fn(xr)
    return torch.autograd.grad(h, xr, grad_outputs=cotangent)[0].detach()

def _cg(matvec, rhs: Tensor, iterations: int, tol: float) -> Tensor:
    x = torch.zeros_like(rhs)
    r = rhs - matvec(x)
    p = r.clone()
    rr = torch.sum(r*r)
    rhs_norm = torch.sqrt(torch.sum(rhs*rhs)).clamp_min(1e-12)
    for _ in range(iterations):
        Ap = matvec(p)
        denom = torch.sum(p*Ap).clamp_min(1e-20)
        alpha = rr / denom
        x = x + alpha*p
        r = r - alpha*Ap
        rr_new = torch.sum(r*r)
        if torch.sqrt(rr_new) <= tol*rhs_norm:
            break
        beta = rr_new / rr.clamp_min(1e-20)
        p = r + beta*p
        rr = rr_new
    return x

def gauss_newton_projection(x: Tensor, constraint_fn: ConstraintFn,
                            cg_iterations: int = 50, cg_tolerance: float = 1e-5,
                            damping: float = 1e-6) -> Tensor:
    x = x.detach()
    h = constraint_fn(x).detach()
    def normal(y):
        return _jvp(constraint_fn, x, _vjp(constraint_fn, x, y)) + damping*y
    y = _cg(normal, h, cg_iterations, cg_tolerance)
    return (x - _vjp(constraint_fn, x, y)).detach()

def relaxed_correction(u_hat: Tensor, velocity_fn: VelocityFn,
                       constraint_fn: ConstraintFn, tau_next: float,
                       penalty: float, iterations: int, learning_rate: float) -> Tensor:
    """Numerically minimize the paper's relaxed correction objective."""
    if penalty <= 0 or iterations <= 0:
        return u_hat.detach()
    u = u_hat.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=learning_rate)
    for _ in range(iterations):
        opt.zero_grad(set_to_none=True)
        v = velocity_fn(u, _time(u, tau_next))
        h = constraint_fn(u + (1.0-tau_next)*v)
        loss = ((u-u_hat)**2).mean() + penalty*(h**2).mean()
        loss.backward()
        opt.step()
    return u.detach()

def final_nonlinear_projection(x: Tensor, constraint_fn: ConstraintFn,
                               config: PCFMConfig) -> Tensor:
    state = x.detach()
    for _ in range(config.final_projection_iterations):
        if torch.linalg.vector_norm(constraint_fn(state)).item() <= config.constraint_tolerance:
            return state
        state = gauss_newton_projection(
            state, constraint_fn, config.cg_iterations,
            config.cg_tolerance, config.gn_damping)
    norm = torch.linalg.vector_norm(constraint_fn(state)).item()
    if norm > config.constraint_tolerance:
        raise RuntimeError(f"Final projection failed: ||h||={norm:.6e}")
    return state

def pcfm_sample(x0: Tensor, velocity_fn: VelocityFn, constraint_fn: ConstraintFn,
                config: Optional[PCFMConfig] = None) -> Tensor:
    cfg = config or PCFMConfig()
    if cfg.steps < 1:
        raise ValueError("steps must be >= 1")
    u0, u = x0.detach().clone(), x0.detach().clone()
    dt = 1.0/cfg.steps
    for k in range(cfg.steps):
        tau_next = (k+1)*dt
        u1 = euler_solve(u, velocity_fn, k*dt, 1.0, cfg.shooting_steps)
        u_proj = gauss_newton_projection(
            u1, constraint_fn, cfg.cg_iterations, cfg.cg_tolerance, cfg.gn_damping)
        # ODESolve(u_proj, -(u_proj-u0), 1, tau_next)
        # u_hat = u_proj + (tau_next-1.0)*(-(u_proj-u0))
        u_hat = u0 + tau_next * (u_proj - u0)
        u = relaxed_correction(u_hat, velocity_fn, constraint_fn, tau_next,
                               cfg.relaxed_lambda, cfg.relaxed_iterations, cfg.relaxed_lr)
    return final_nonlinear_projection(u, constraint_fn, cfg)