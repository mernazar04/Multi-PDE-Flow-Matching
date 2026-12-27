"""PCFM (lambda = 0) поверх CFG.

stats = {class_id: (mean, std)}, списки из 5 чисел (для пустых каналов 0 и 1):
x_физ = x_норм * std + mean
"""
import torch

from flow_matching import channel_mask
from model import cfg_velocity

ACE, NS, CE = (1,), (2, 3), (4, 5)
EPS = 220.0  # коэффициент реакции Аллена–Кана в PDEGym ACE


def project_ace(u, eps=EPS, iters=3):
    """u: (T, 5, H, W). |u| <= 1 и энергия не растёт по времени."""
    u = u.clone()
    u[:, 0] = u[:, 0].clamp(-1, 1)           # принцип максимума
    H, W = u.shape[-2:]                      # периодический квадрат [0,1]^2
    kx = 2 * torch.pi * torch.fft.fftfreq(H, 1 / H, device=u.device)[:, None]
    ky = 2 * torch.pi * torch.fft.fftfreq(W, 1 / W, device=u.device)[None, :]

    def energy_and_grad(a):
        f = torch.fft.fft2(a)
        lap = torch.fft.ifft2(-(kx**2 + ky**2) * f).real
        energy = -0.5 * (a * lap).mean() + eps**2 / 4 * ((a**2 - 1) ** 2).mean()
        return energy, -lap + eps**2 * a * (a**2 - 1)

    prev, _ = energy_and_grad(u[0, 0])
    for t in range(1, len(u)):
        a = u[t, 0]
        for _ in range(iters):               # шаги Ньютона, только если E выросла
            E, g = energy_and_grad(a)
            if E <= prev:
                break
            a = (a - (E - prev) * g / (g**2).mean()).clamp(-1, 1)
        u[t, 0] = a
        prev = torch.minimum(prev, energy_and_grad(a)[0])
    return u


def project_ns(u):
    """u: (T, 5, H, W), физ. величины. div(u,v)=0, средние как в кадре 0."""
    u = u.clone()
    H, W = u.shape[-2:]
    kx = torch.fft.fftfreq(H, 1 / H, device=u.device)
    ky = torch.fft.fftfreq(W, 1 / W, device=u.device)
    kx[H // 2] = 0
    ky[W // 2] = 0
    kx, ky = kx[:, None], ky[None, :]
    k2 = kx**2 + ky**2
    k2 = torch.where(k2 == 0, torch.ones_like(k2), k2)
    a, b = torch.fft.fft2(u[:, 0]), torch.fft.fft2(u[:, 1])
    d = (kx * a + ky * b) / k2
    u[:, 0] = torch.fft.ifft2(a - kx * d).real
    u[:, 1] = torch.fft.ifft2(b - ky * d).real
    m = u[:, :3].mean((-2, -1), keepdim=True)
    u[:, :3] -= m - m[:1]
    return u


def project_ce(u):
    """Средние rho, rho*u, rho*v, E в каждом кадре как в кадре 0."""
    u = u.clone()
    u[:, 0] = u[:, 0].clamp_min(1e-3)        # плотность положительна
    mean = lambda a: a.mean((-2, -1), keepdim=True)
    rho0, E0 = mean(u[:1, 0]), mean(u[:1, 4])
    mom0 = [mean(u[:1, 0] * u[:1, i]) for i in (1, 2)]
    u[:, 0] *= rho0 / mean(u[:, 0])          # масса
    for i, q in zip((1, 2), mom0):           # импульс
        u[:, i] += (q - mean(u[:, 0] * u[:, i])) / mean(u[:, 0])
    u[:, 4] += E0 - mean(u[:, 4])            # энергия
    u[:, 3] = u[:, 3].clamp_min(1e-3)        # давление положительно
    return u


def project(x, class_id, stats):
    """x: (T, 5, H, W) в нормированных величинах."""
    mean, std = (torch.tensor(s, device=x.device, dtype=x.dtype)[:, None, None]
                 for s in stats[class_id])
    phys = x * std + mean
    fn = {**dict.fromkeys(ACE, project_ace), **dict.fromkeys(NS, project_ns),
          **dict.fromkeys(CE, project_ce)}[class_id]
    phys = fn(phys)
    return (phys - mean) / std * channel_mask(
        torch.tensor([class_id], device=x.device), x[None])[0]


@torch.no_grad()
def sample_pcfm(model, c, stats, T=20, size=64, steps=50, cfg_scale=1.0):
    """c: (B,) ID классов. Возвращает нормированные поля."""
    model.eval()
    u0 = torch.randn(len(c), T, 5, size, size, device=c.device)
    mask = channel_mask(c, u0)
    u0 = u0 * mask
    u = u0
    for k in range(steps):
        tau, tau_next = k / steps, (k + 1) / steps
        t = torch.full((len(c),), tau, device=c.device)
        v = cfg_velocity(model, u, t, c, cfg_scale) * mask
        u1 = u + (1 - tau) * v               # прогноз конца одним шагом
        u1 = torch.stack([project(x, int(k_), stats) for x, k_ in zip(u1, c)])
        # шаг к спроецированному прогнозу; без проекции это обычный Эйлер
        u = u + (tau_next - tau) / (1 - tau) * (u1 - u)
    return u