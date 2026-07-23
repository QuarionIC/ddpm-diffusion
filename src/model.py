"""A small UNet noise-predictor epsilon_theta(x_t, t) for DDPM.

Follows the general shape of the architecture used in Ho, Jain & Abbeel
(2020) -- a UNet built from residual blocks with sinusoidal timestep
embeddings injected into every block, downsampling/upsampling with skip
connections, and a self-attention block at the lowest (most compressed)
resolution -- but scaled down considerably (fewer channels, fewer
resolution levels, one residual block per level) so it trains in minutes
rather than hours on a CPU-only machine.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Transformer-style sinusoidal embedding of integer diffusion timesteps.

    This is the same construction used for positional embeddings in
    "Attention Is All You Need", repurposed by the DDPM paper (Sec. 3.2) to
    give the network a continuous, smoothly-varying representation of the
    scalar timestep t.

    Args:
        timesteps: (B,) tensor of (integer) timestep indices.
        dim: output embedding dimension.

    Returns:
        (B, dim) tensor.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    args = timesteps.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:  # pad if dim is odd
        emb = F.pad(emb, (0, 1))
    return emb


class TimeEmbedding(nn.Module):
    """Sinusoidal embedding followed by a small MLP, as in the DDPM paper
    (a 2-layer MLP with a nonlinearity turns the fixed sinusoidal features
    into a learned embedding that is added into every residual block).
    """

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(sinusoidal_embedding(t, self.dim))


class ResidualBlock(nn.Module):
    """GroupNorm -> SiLU -> Conv, twice, with the timestep embedding added
    in between (broadcast over spatial dimensions) and a skip connection
    (with a 1x1 conv projection when the channel count changes).
    """

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, groups: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.time_proj = nn.Linear(time_dim, out_ch)

        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Standard (non-causal, single-head) spatial self-attention block,
    applied at the lowest resolution of the UNet. Every spatial location
    attends to every other spatial location, which lets the model reason
    about global structure (e.g. digit shape) rather than only local
    texture.
    """

    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.scale = channels ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, c, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # each (B, C, HW)

        attn = torch.softmax(torch.bmm(q.transpose(1, 2), k) * self.scale, dim=-1)  # (B, HW, HW)
        out = torch.bmm(v, attn.transpose(1, 2)).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.up(x))


class UNet(nn.Module):
    """Small UNet that predicts the noise epsilon_theta(x_t, t) added to a
    clean image x0 to produce the noisy image x_t.

    Sized for 28x28 single-channel (MNIST) images:

        28x28 @ base_ch     -- ResBlock ------------------------------+
          | downsample                                                |
        14x14 @ 2*base_ch   -- ResBlock ---------------------------+  |
          | downsample                                             |  |
         7x7  @ 4*base_ch   -- ResBlock -> SelfAttn -> ResBlock    |  |
          | upsample                                                |  |
        14x14 @ 2*base_ch   -- concat skip -> ResBlock <------------+  |
          | upsample                                                   |
        28x28 @ base_ch     -- concat skip -> ResBlock <----------------+
          |
        28x28 @ 1           -- GroupNorm -> SiLU -> Conv (output)
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        time_dim: int = 128,
        groups: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        time_embed_dim = time_dim * 4
        self.time_embedding = TimeEmbedding(time_dim, time_embed_dim)

        ch1, ch2, ch3 = base_channels, base_channels * 2, base_channels * 4

        self.in_conv = nn.Conv2d(in_channels, ch1, kernel_size=3, padding=1)

        # --- down path ---
        self.down1 = ResidualBlock(ch1, ch1, time_embed_dim, groups, dropout)
        self.downsample1 = Downsample(ch1)
        self.down2 = ResidualBlock(ch1, ch2, time_embed_dim, groups, dropout)
        self.downsample2 = Downsample(ch2)

        # --- bottleneck (lowest resolution: 7x7) ---
        self.bottleneck1 = ResidualBlock(ch2, ch3, time_embed_dim, groups, dropout)
        self.attn = SelfAttention(ch3, groups)
        self.bottleneck2 = ResidualBlock(ch3, ch3, time_embed_dim, groups, dropout)

        # --- up path (with skip connections from the down path) ---
        self.upsample1 = Upsample(ch3)
        self.up1 = ResidualBlock(ch3 + ch2, ch2, time_embed_dim, groups, dropout)
        self.upsample2 = Upsample(ch2)
        self.up2 = ResidualBlock(ch2 + ch1, ch1, time_embed_dim, groups, dropout)

        self.out_norm = nn.GroupNorm(groups, ch1)
        self.out_conv = nn.Conv2d(ch1, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embedding(t)

        h1 = self.in_conv(x)
        h1 = self.down1(h1, t_emb)          # ch1 @ 28x28 (skip)
        h2 = self.downsample1(h1)           # ch1 @ 14x14
        h2 = self.down2(h2, t_emb)          # ch2 @ 14x14 (skip)
        h3 = self.downsample2(h2)           # ch2 @ 7x7

        h3 = self.bottleneck1(h3, t_emb)    # ch3 @ 7x7
        h3 = self.attn(h3)
        h3 = self.bottleneck2(h3, t_emb)    # ch3 @ 7x7

        u1 = self.upsample1(h3)             # ch3 @ 14x14
        u1 = self.up1(torch.cat([u1, h2], dim=1), t_emb)   # ch2 @ 14x14
        u2 = self.upsample2(u1)             # ch2 @ 28x28
        u2 = self.up2(torch.cat([u2, h1], dim=1), t_emb)   # ch1 @ 28x28

        return self.out_conv(F.silu(self.out_norm(u2)))
