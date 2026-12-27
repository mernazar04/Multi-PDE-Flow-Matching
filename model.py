import math

import torch
import torch.nn as nn


# ============================================================
# TIME EMBEDDING
# ============================================================

class TimeEmbedding(nn.Module):
    def __init__(self, dim=128):
        super().__init__()

        self.dim = dim

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t):
        half_dim = self.dim // 2

        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(
                half_dim,
                device=t.device,
                dtype=t.dtype,
            )
            / half_dim
        )

        # Corrected time embedding
        angles = 1000.0 * t[:, None] * frequencies[None, :]

        embedding = torch.cat(
            [
                torch.sin(angles),
                torch.cos(angles),
            ],
            dim=1,
        )

        return self.mlp(embedding)


# ============================================================
# CLASS EMBEDDING
# ============================================================

class ClassEmbedding(nn.Module):
    """
    Class IDs:
        0 = null / unconditional
        1 = ace
        2 = ns_gauss
        3 = ns_sines
        4 = ce_rp
        5 = ce_gauss
    """

    def __init__(self, num_classes=5, dim=128):
        super().__init__()

        self.embedding = nn.Embedding(
            num_classes + 1,
            dim,
        )

    def forward(self, c):
        return self.embedding(c)


# ============================================================
# CONDITION INJECTION
# ============================================================

def inject_condition(x, condition, projection):
    """
    x:         (B, T, C, H, W)
    condition: (B, D)

    Condition is projected to feature channels and
    broadcast over time and space.
    """

    condition = projection(condition)

    condition = condition[:, None, :, None, None]

    return x + condition


# ============================================================
# SPATIAL BLOCK
# ============================================================

class SpatialBlock(nn.Module):
    def __init__(self, in_channels, out_channels, cond_dim=128):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

        self.condition = nn.Linear(
            cond_dim,
            out_channels,
        )

        self.norm = nn.GroupNorm(8, out_channels)

        self.activation = nn.SiLU()

    def forward(self, x, condition):
        B, T, C, H, W = x.shape

        x = x.reshape(B * T, C, H, W)

        x = self.conv(x)

        cond = self.condition(condition)

        cond = cond[:, None, :].expand(B, T, -1)

        cond = cond.reshape(B * T, -1, 1, 1)

        x = x + cond

        x = self.norm(x)
        x = self.activation(x)

        _, C_out, H, W = x.shape

        x = x.reshape(B, T, C_out, H, W)

        return x


# ============================================================
# TEMPORAL BLOCK
# ============================================================

class TemporalBlock(nn.Module):
    def __init__(self, channels, cond_dim=128):
        super().__init__()

        self.conv = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            padding=1,
        )

        self.condition = nn.Linear(
            cond_dim,
            channels,
        )

        self.norm = nn.GroupNorm(8, channels)

        self.activation = nn.SiLU()

    def forward(self, x, condition):
        B, T, C, H, W = x.shape

        x = x.permute(0, 3, 4, 2, 1)

        x = x.reshape(B * H * W, C, T)

        x = self.conv(x)

        cond = self.condition(condition)  # (B, C)

        cond = cond[:, None, None, :].expand(B, H, W, C)

        cond = cond.reshape(B * H * W, C, 1)

        x = x + cond

        x = self.norm(x)

        x = self.activation(x)

        x = x.reshape(B, H, W, C, T)

        x = x.permute(0, 4, 3, 1, 2)

        return x


# ============================================================
# SPATIOTEMPORAL BLOCK
# ============================================================

class SpatioTemporalBlock(nn.Module):
    def __init__(self, channels, cond_dim=128):
        super().__init__()

        self.spatial = SpatialBlock(
            channels,
            channels,
            cond_dim,
        )

        self.temporal = TemporalBlock(
            channels,
            cond_dim,
        )

    def forward(self, x, condition):
        residual = x

        x = self.spatial(x, condition)

        x = self.temporal(x, condition)

        return x + residual


# ============================================================
# DOWNSAMPLING
# ============================================================

class DownsamplingBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        cond_dim=128,
    ):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=4,
            stride=2,
            padding=1,
        )

        self.condition = nn.Linear(
            cond_dim,
            out_channels,
        )

        self.norm = nn.GroupNorm(8, out_channels)

        self.activation = nn.SiLU()

    def forward(self, x, condition):
        B, T, C, H, W = x.shape

        x = x.reshape(B * T, C, H, W)

        x = self.conv(x)

        _, C_out, H_out, W_out = x.shape

        cond = self.condition(condition)

        cond = cond[:, None, :].expand(B, T, -1)

        cond = cond.reshape(B * T, C_out, 1, 1)

        x = x + cond

        x = self.norm(x)

        x = self.activation(x)

        x = x.reshape(B, T, C_out, H_out, W_out)

        return x


# ============================================================
# UPSAMPLING
# ============================================================

class UpsamplingBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        cond_dim=128,
    ):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=4,
            stride=2,
            padding=1,
        )

        self.fuse = nn.Conv2d(
            out_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

        self.condition = nn.Linear(
            cond_dim,
            out_channels,
        )

        self.norm = nn.GroupNorm(8, out_channels)

        self.activation = nn.SiLU()

    def forward(self, x, skip, condition):
        B, T, C, H, W = x.shape

        x = x.reshape(B * T, C, H, W)

        x = self.up(x)

        _, C_out, H_out, W_out = x.shape

        x = x.reshape(B, T, C_out, H_out, W_out)

        x = torch.cat(
            [x, skip],
            dim=2,
        )

        _, _, C_fused, H, W = x.shape

        x = x.reshape(B * T, C_fused, H, W)

        x = self.fuse(x)

        cond = self.condition(condition)

        cond = cond[:, None, :].expand(B, T, -1)

        cond = cond.reshape(B * T, C_out, 1, 1)

        x = x + cond

        x = self.norm(x)

        x = self.activation(x)

        x = x.reshape(B, T, C_out, H, W)

        return x


# ============================================================
# ENCODER
# ============================================================

class Encoder(nn.Module):
    def __init__(self, in_channels=5, cond_dim=128):
        super().__init__()

        self.stem = nn.Conv2d(
            in_channels,
            32,
            kernel_size=3,
            padding=1,
        )

        self.stem_condition = nn.Linear(
            cond_dim,
            32,
        )

        self.stem_norm = nn.GroupNorm(8, 32)

        self.stem_act = nn.SiLU()

        self.block1 = SpatioTemporalBlock(32, cond_dim)

        self.down1 = DownsamplingBlock(
            32,
            64,
            cond_dim,
        )

        self.block2 = SpatioTemporalBlock(64, cond_dim)

        self.down2 = DownsamplingBlock(
            64,
            128,
            cond_dim,
        )

        self.block3 = SpatioTemporalBlock(128, cond_dim)

    def forward(self, x, condition):
        B, T, C, H, W = x.shape

        x = x.reshape(B * T, C, H, W)

        x = self.stem(x)

        cond = self.stem_condition(condition)

        cond = cond[:, None, :].expand(B, T, -1)

        cond = cond.reshape(B * T, 32, 1, 1)

        x = x + cond

        x = self.stem_norm(x)

        x = self.stem_act(x)

        x = x.reshape(B, T, 32, H, W)

        # Encoder sees time + class condition from the first layer
        x1 = self.block1(x, condition)

        x = self.down1(x1, condition)

        x2 = self.block2(x, condition)

        x = self.down2(x2, condition)

        x3 = self.block3(x, condition)

        return x1, x2, x3


# ============================================================
# BOTTLENECK
# ============================================================

class Bottleneck(nn.Module):
    def __init__(self, channels=128, cond_dim=128):
        super().__init__()

        self.block1 = SpatioTemporalBlock(
            channels,
            cond_dim,
        )

        self.block2 = SpatioTemporalBlock(
            channels,
            cond_dim,
        )

    def forward(self, x, condition):
        x = self.block1(x, condition)

        x = self.block2(x, condition)

        return x


# ============================================================
# DECODER
# ============================================================

class Decoder(nn.Module):
    def __init__(self, cond_dim=128):
        super().__init__()

        self.up1 = UpsamplingBlock(
            in_channels=128,
            skip_channels=64,
            out_channels=64,
            cond_dim=cond_dim,
        )

        self.block1 = SpatioTemporalBlock(
            64,
            cond_dim,
        )

        self.up2 = UpsamplingBlock(
            in_channels=64,
            skip_channels=32,
            out_channels=32,
            cond_dim=cond_dim,
        )

        self.block2 = SpatioTemporalBlock(
            32,
            cond_dim,
        )

    def forward(self, x, x1, x2, condition):
        x = self.up1(x, x2, condition)

        x = self.block1(x, condition)

        x = self.up2(x, x1, condition)

        x = self.block2(x, condition)

        return x


# ============================================================
# SPATIOTEMPORAL U-NET
# ============================================================

class SpatioTemporalUNet(nn.Module):
    """
    PCFM + CFG model.

    Input:
        x: (B, T, 5, H, W)
        t: (B,)
        c: (B,) class IDs 0..5

    Output:
        velocity: (B, T, 5, H, W)
    """

    def __init__(
        self,
        num_classes=5,
        in_channels=5,
        out_channels=5,
        embedding_dim=128,
    ):
        super().__init__()

        self.num_classes = num_classes

        self.time_embedding = TimeEmbedding(
            embedding_dim,
        )

        self.class_embedding = ClassEmbedding(
            num_classes,
            embedding_dim,
        )

        self.encoder = Encoder(
            in_channels,
            embedding_dim,
        )

        self.bottleneck = Bottleneck(
            128,
            embedding_dim,
        )

        self.decoder = Decoder(
            embedding_dim,
        )

        self.output = nn.Conv2d(
            in_channels=32,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x, t, c):
        B, T, C, H, W = x.shape

        if C != 5:
            raise ValueError(
                f"Expected 5 input channels, got {C}"
            )

        if t.ndim == 0:
            t = t.expand(B)

        if c.ndim == 0:
            c = c.expand(B)

        c = c.long()

        e_t = self.time_embedding(t)

        e_c = self.class_embedding(c)

        condition = e_t + e_c

        # Condition enters encoder at the stem and all stages
        x1, x2, x3 = self.encoder(
            x,
            condition,
        )

        h = self.bottleneck(
            x3,
            condition,
        )

        h = self.decoder(
            h,
            x1,
            x2,
            condition,
        )

        h = h.reshape(B * T, 32, H, W)

        velocity = self.output(h)

        velocity = velocity.reshape(
            B,
            T,
            -1,
            H,
            W,
        )

        return velocity


# ============================================================
# CLASSIFIER-FREE GUIDANCE
# ============================================================

def cfg_velocity(
    model,
    x,
    t,
    class_id,
    cfg_scale=1.0,
):
    """
    CFG convention:

    cfg_scale = 0:
        ordinary conditional prediction

    cfg_scale = 1:
        standard CFG, equivalent to
        2 * conditional - unconditional
    """

    class_id = torch.as_tensor(
        class_id,
        device=x.device,
        dtype=torch.long,
    )

    if class_id.ndim == 0:
        class_id = class_id.expand(x.shape[0])

    null_class = torch.zeros_like(class_id)

    v_cond = model(
        x,
        t,
        class_id,
    )

    v_uncond = model(
        x,
        t,
        null_class,
    )

    v_cfg = (
        v_cond
        + cfg_scale * (v_cond - v_uncond)
    )

    return v_cfg