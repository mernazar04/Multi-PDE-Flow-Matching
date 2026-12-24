import torch
import torch.nn as nn
import math
import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, dim=128):
        super().__init__()

        self.dim = dim

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )

    def forward(self, t):  
        half_dim = self.dim // 2

        frequencies = torch.exp(
            -math.log(10000) *
            torch.arange(
                half_dim,
                device=t.device,
                dtype=t.dtype
            ) / half_dim
        )

        # angles = t[:, None] * frequencies[None, :]
        angles = 1000.0 * t[:, None] * frequencies[None, :]

        embedding = torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=1
        )

        return self.mlp(embedding)


class ClassEmbedding(nn.Module):
    def __init__(self, num_classes=2, dim=128):
        super().__init__()

        # Индексы классов: 1 и 2
        self.embedding = nn.Embedding(
            num_classes + 1,
            dim
        )

    def forward(self, c):
        return self.embedding(c)




class SpatialBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.GroupNorm(8, out_channels),
            nn.SiLU()
        )

    def forward(self, x):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape

        x = x.reshape(B * T, C, H, W)

        x = self.conv(x)

        _, C_out, H, W = x.shape
        x = x.reshape(B, T, C_out, H, W)

        return x


class TemporalBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=3,
                padding=1
            ),
            nn.GroupNorm(8, channels),
            nn.SiLU()
        )

    def forward(self, x):
        B, T, C, H, W = x.shape

        x = x.permute(0, 3, 4, 2, 1)

        x = x.reshape(B * H * W, C, T)

        x = self.conv(x)

        x = x.reshape(B, H, W, C, T)

        x = x.permute(0, 4, 3, 1, 2)

        return x



class SpatioTemporalBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.spatial = SpatialBlock(channels, channels)
        self.temporal = TemporalBlock(channels)

    def forward(self, x):
        residual = x

        x = self.spatial(x)
        x = self.temporal(x)

        x = x + residual

        return x



class DownsamplingBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=4,
            stride=2,
            padding=1
        )

        self.norm = nn.GroupNorm(8, out_channels)
        self.activation = nn.SiLU()

    def forward(self, x):
        B, T, C, H, W = x.shape

        x = x.reshape(B * T, C, H, W)

        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)

        _, C_out, H_out, W_out = x.shape

        x = x.reshape(B, T, C_out, H_out, W_out)

        return x



class UpsamplingBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=4,
            stride=2,
            padding=1
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(
                out_channels + skip_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.GroupNorm(8, out_channels),
            nn.SiLU()
        )

    def forward(self, x, skip):
        B, T, C, H, W = x.shape

        x = x.reshape(B * T, C, H, W)
        x = self.up(x)

        _, C_out, H_out, W_out = x.shape

        x = x.reshape(B, T, C_out, H_out, W_out)

        x = torch.cat([x, skip], dim=2)

        _, _, C_fused, H, W = x.shape
        x = x.reshape(B * T, C_fused, H, W)

        x = self.fuse(x)

        x = x.reshape(B, T, -1, H, W)

        return x



class Encoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.stem = nn.Conv2d(
            1, 32,
            kernel_size=3,
            padding=1
        )

        self.stem_norm = nn.GroupNorm(8, 32)
        self.stem_act = nn.SiLU()

        self.block1 = SpatioTemporalBlock(32)

        self.down1 = DownsamplingBlock(32, 64)
        self.block2 = SpatioTemporalBlock(64)

        self.down2 = DownsamplingBlock(64, 128)
        self.block3 = SpatioTemporalBlock(128)

    def forward(self, x):
        B, T, C, H, W = x.shape

        x = x.reshape(B * T, C, H, W)

        x = self.stem(x)
        x = self.stem_norm(x)
        x = self.stem_act(x)

        x = x.reshape(B, T, 32, H, W)

        x1 = self.block1(x)

        x = self.down1(x1)
        x2 = self.block2(x)

        x = self.down2(x2)
        x3 = self.block3(x)

        return x1, x2, x3



class Bottleneck(nn.Module):
    def __init__(self, channels=128):
        super().__init__()

        self.block1 = SpatioTemporalBlock(channels)
        self.block2 = SpatioTemporalBlock(channels)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)

        return x



class Decoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.up1 = UpsamplingBlock(
            in_channels=128,
            skip_channels=64,
            out_channels=64
        )

        self.block1 = SpatioTemporalBlock(64)

        self.up2 = UpsamplingBlock(
            in_channels=64,
            skip_channels=32,
            out_channels=32
        )

        self.block2 = SpatioTemporalBlock(32)

    def forward(self, x, x1, x2):
        x = self.up1(x, x2)
        x = self.block1(x)

        x = self.up2(x, x1)
        x = self.block2(x)

        return x



class SpatioTemporalUNet(nn.Module):
    def __init__(self, num_classes=2, embedding_dim=128):
        super().__init__()

        self.encoder = Encoder()
        self.bottleneck = Bottleneck(channels=128)
        self.decoder = Decoder()

        self.time_embedding = TimeEmbedding(embedding_dim)
        self.class_embedding = ClassEmbedding(
            num_classes,
            embedding_dim
        )

        self.condition_32 = nn.Linear(embedding_dim, 32)
        self.condition_64 = nn.Linear(embedding_dim, 64)
        self.condition_128 = nn.Linear(embedding_dim, 128)

        self.output = nn.Conv2d(
            in_channels=32,
            out_channels=1,
            kernel_size=3,
            padding=1
        )

    def add_condition(self, x, condition):
        condition = condition[:, None, :, None, None]

        return x + condition

    def forward(self, x, t, c):
        B, T, H, W = x.shape

        e_t = self.time_embedding(t)
        e_c = self.class_embedding(c)

        e = e_t + e_c

        e32 = self.condition_32(e)
        e64 = self.condition_64(e)
        e128 = self.condition_128(e)

        x = x.unsqueeze(2)

        x1, x2, x3 = self.encoder(x)

        x1 = self.add_condition(x1, e32)
        x2 = self.add_condition(x2, e64)
        x3 = self.add_condition(x3, e128)

        h = self.bottleneck(x3)
        h = self.add_condition(h, e128)

        h = self.decoder(h, x1, x2)

        h = self.add_condition(h, e32)

        h = h.reshape(B * T, 32, H, W)
        h = self.output(h)
        h = h.reshape(B, T, H, W)

        return h