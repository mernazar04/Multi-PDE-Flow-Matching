import torch

from model import cfg_velocity

ACTIVE_CHANNELS = (0, 1, 3, 3, 5, 5)


def channel_mask(c, like):
    n = torch.tensor(ACTIVE_CHANNELS, device=like.device)[c]
    mask = torch.arange(5, device=like.device)[None, :] < n[:, None]
    return mask[:, None, :, None, None].to(like.dtype)


def conditional_flow_matching_loss(model, x1, c, p_uncond=0.1):
    B, T, _, H, W = x1.shape
    mask = channel_mask(c, x1)

    x1 = x1 * mask
    x0 = torch.randn_like(x1) * mask
    t = torch.rand(B, device=x1.device)
    t_view = t.view(B, 1, 1, 1, 1)
    xt = (1 - t_view) * x0 + t_view * x1
    target = x1 - x0

    drop = torch.rand(B, device=c.device) < p_uncond
    c_in = torch.where(drop, torch.zeros_like(c), c)

    pred = model(xt, t, c_in)

    error = ((pred - target) ** 2 * mask).sum(dim=(1, 2, 3, 4))
    count = mask.sum(dim=(1, 2, 3, 4)) * T * H * W
    return (error / count).mean()


@torch.no_grad()
def sample(model, c, T=20, size=64, steps=50, cfg_scale=1.0):
    model.eval()
    x = torch.randn(len(c), T, 5, size, size, device=c.device)
    mask = channel_mask(c, x)
    x = x * mask
    for k in range(steps):
        t = torch.full((len(c),), k / steps, device=c.device)
        x = x + cfg_velocity(model, x, t, c, cfg_scale) * mask / steps
    return x


if __name__ == "__main__":
    from model import SpatioTemporalUNet

    model = SpatioTemporalUNet()
    x1 = torch.randn(2, 20, 5, 32, 32)
    c = torch.tensor([1, 4])

    loss = conditional_flow_matching_loss(model, x1, c)
    loss.backward()
    print("CFM loss:", loss.item())
    print("sample:", sample(model, c, size=32, steps=2).shape)