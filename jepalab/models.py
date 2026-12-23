"""Networks: per-frame CNN encoder, latent predictor, small heads, frozen random 'receptor'."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from .world import CHANNELS

Tensor = torch.Tensor


class MLP(nn.Module):
    def __init__(self, din: int, dout: int, hidden: int = 512, depth: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(depth):
            layers += [nn.Linear(din if i == 0 else hidden, hidden), nn.LayerNorm(hidden), nn.GELU()]
        layers.append(nn.Linear(hidden, dout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ConvBlock(nn.Module):
    """Two 3x3 convolutions. GroupNorm rather than BatchNorm: batch statistics would themselves
    work against collapse and blur what the tested regularisers contribute."""

    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1),
            nn.GroupNorm(8, cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, 1, 1),
            nn.GroupNorm(8, cout),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Encoder(nn.Module):
    """Per-frame CNN with three levels (1/2, 1/4 and 1/8 of the input resolution).

    The embedding is a linear read-out of the flattened last feature map. There is no global
    pooling, because pooling would throw away where things are. With frames > 1 the input is that
    many consecutive frames, stacked as channels.
    """

    def __init__(self, dim: int = 64, width: int = 32, size: int = 32, head: bool = True, frames: int = 1):
        super().__init__()
        if size % 8:
            raise ValueError("image size must be divisible by 8")
        if width % 8:
            raise ValueError("width must be divisible by 8 (GroupNorm uses 8 groups)")
        self.stem = ConvBlock(CHANNELS * frames, width, 1)
        self.blocks = nn.ModuleList(
            [ConvBlock(width, 2 * width, 2), ConvBlock(2 * width, 4 * width, 2), ConvBlock(4 * width, 8 * width, 2)]
        )
        self.level_channels = (2 * width, 4 * width, 8 * width)
        # flattened size of each level's feature map
        self.level_dims = tuple(c * (size // s) ** 2 for c, s in zip(self.level_channels, (2, 4, 8)))
        self.head = nn.Linear(self.level_dims[-1], dim) if head else None

    def features(self, x: Tensor, detach_between: bool = False) -> list[Tensor]:
        """Feature maps of the three levels. With detach_between, no gradient passes from one
        level into the level below, so each level learns only from a loss attached to it."""
        h = self.stem(x)
        feats = []
        for i, block in enumerate(self.blocks):
            if detach_between and i > 0:
                h = h.detach()
            h = block(h)
            feats.append(h)
        return feats

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.features(x)[-1].flatten(1))


class Decoder(nn.Module):
    """Mirror image of the encoder, embedding -> frame. Only the autoencoder control uses it."""

    def __init__(self, dim: int = 64, width: int = 32, size: int = 32):
        super().__init__()
        self.shape = (8 * width, size // 8, size // 8)
        self.fc = nn.Linear(dim, 8 * width * (size // 8) ** 2)
        self.blocks = nn.ModuleList(
            [ConvBlock(8 * width, 4 * width, 1), ConvBlock(4 * width, 2 * width, 1), ConvBlock(2 * width, width, 1)]
        )
        self.out = nn.Conv2d(width, CHANNELS, 3, 1, 1)

    def forward(self, z: Tensor) -> Tensor:
        h = self.fc(z).view(-1, *self.shape)
        for block in self.blocks:
            h = block(F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.out(h)


class PredOut(NamedTuple):
    mean: Tensor
    logvar: Tensor | None  # per-dimension log variance (heteroscedastic predictor only)
    kl: Tensor | None  # KL(posterior || prior) per sample (latent-variable predictor only)


class Predictor(nn.Module):
    """Predicts the next embedding from the current one and, if act_dim > 0, the action.

    kind:
      det     point prediction, trained with squared error
      hetero  mean and per-dimension variance, trained with the Gaussian negative log-likelihood;
              errors on dimensions the model expects to be unpredictable weigh less
      latent  an extra variable u, inferred from the true next embedding during training, carries
              what cannot be predicted; a KL term keeps it small, and u = 0 at test time
    """

    def __init__(self, dim: int, act_dim: int, kind: str = "det", hidden: int = 512, latent_dim: int = 8,
                 residual: bool = True):
        super().__init__()
        if kind not in ("det", "hetero", "latent"):
            raise ValueError(f"unknown predictor kind {kind!r}")
        self.kind, self.act_dim, self.latent_dim, self.residual = kind, act_dim, latent_dim, residual
        extra = latent_dim if kind == "latent" else 0
        self.net = MLP(dim + act_dim + extra, 2 * dim if kind == "hetero" else dim, hidden)
        self.posterior = MLP(2 * dim + act_dim, 2 * latent_dim, hidden, depth=1) if kind == "latent" else None

    def forward(self, z: Tensor, action: Tensor | None = None, z_next: Tensor | None = None) -> PredOut:
        parts = [z, action] if self.act_dim else [z]
        kl = None
        if self.kind == "latent":
            if z_next is None:
                u = z.new_zeros(*z.shape[:-1], self.latent_dim)
            else:
                mu, logvar_u = self.posterior(torch.cat([*parts, z_next], dim=-1)).chunk(2, dim=-1)
                logvar_u = logvar_u.clamp(-8.0, 4.0)
                u = mu + torch.randn_like(mu) * (0.5 * logvar_u).exp()
                kl = 0.5 * (mu.square() + logvar_u.exp() - 1.0 - logvar_u).sum(dim=-1)
            parts = [*parts, u]
        out = self.net(torch.cat(parts, dim=-1))
        logvar = None
        if self.kind == "hetero":
            out, logvar = out.chunk(2, dim=-1)
            logvar = logvar.clamp(-8.0, 4.0)
        return PredOut(z + out if self.residual else out, logvar, kl)


class Receptor(nn.Module):
    """A frozen random 'retina': a fixed, untrained map from the image to a few numbers.

    Regressing onto its output anchors the embedding to something learning cannot rewrite,
    without saying which part of the image matters.
    """

    OUT_DIM = 16

    def __init__(self, size: int = 32, seed: int = 7):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.register_buffer("w1", torch.randn(8, CHANNELS, 5, 5, generator=gen) / (CHANNELS * 25) ** 0.5)
        feat = 8 * (size // 4) ** 2
        self.register_buffer("w2", torch.randn(feat, self.OUT_DIM, generator=gen) / feat**0.5)
        self.register_buffer("mean", torch.zeros(self.OUT_DIM))
        self.register_buffer("std", torch.ones(self.OUT_DIM))

    @torch.no_grad()
    def _raw(self, x: Tensor) -> Tensor:
        return torch.tanh(F.conv2d(x, self.w1, stride=4, padding=2)).flatten(1) @ self.w2

    @torch.no_grad()
    def calibrate(self, x: Tensor) -> None:
        """Fix the output scale from a sample of frames, so that the regression target is O(1)."""
        raw = self._raw(x)
        self.mean.copy_(raw.mean(0))
        self.std.copy_(raw.std(0).clamp_min(1e-6))

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        return (self._raw(x) - self.mean) / self.std
