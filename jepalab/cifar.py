"""Experiment 5: should the anti-collapse pressure act on the output only, or on every stage?

LeJEPA-style self-supervised training of a ResNet-18 on CIFAR-10. Each image is augmented into
several views. A projector on top of a stage's pooled features is trained so that the views of
one image agree (invariance) while the projections of the batch look like an isotropic Gaussian
(SIGReg). The arms differ in where that loss is attached:

    final      after the last stage only (plain LeJEPA)
    per_block  after each of the four stages, with gradients flowing through the whole network
    blockwise  after each stage, with no gradient between stages: every stage learns from its
               own loss alone, as the layers of the cortical model of Halvagal & Zenke (2023) do
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from . import ROOT
from .device import DeviceInfo, seed_everything
from .losses import SIGReg
from .metrics import RidgeProbe, rank_stats

Tensor = torch.Tensor

ARMS = ("final", "per_block", "blockwise")
STAGE_CHANNELS = (64, 128, 256, 512)
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


@dataclass(frozen=True)
class CifarCfg:
    arm: str = "final"  # final | per_block | blockwise
    views: int = 2
    proj_dim: int = 64
    proj_hidden: int = 1024
    lamb: float = 0.02  # weight of SIGReg; the invariance term gets 1 - lamb (as in LeJEPA)
    epochs: int = 50
    warmup_epochs: int = 2
    batch: int = 256
    lr: float = 2e-3
    weight_decay: float = 5e-2
    data_dir: str = "data"  # a relative path is taken from the project directory
    train_subset: int = 0  # use only the first n training images; 0 = all 50 000
    test_subset: int = 0  # likewise for the 10 000 test images
    seed: int = 0


# ---------------------------------------------------------------------- data


def load_cifar(cfg: CifarCfg, device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """CIFAR-10, downloaded on first use. Images go to the device whole, as uint8 [N, 3, 32, 32]
    (about 180 MB); labels stay on the CPU."""
    from torchvision.datasets import CIFAR10

    root = Path(cfg.data_dir)
    if not root.is_absolute():
        root = ROOT / root
    out: list[Tensor] = []
    for train, limit in ((True, cfg.train_subset), (False, cfg.test_subset)):
        data = CIFAR10(str(root), train=train, download=True)
        images = torch.from_numpy(data.data).permute(0, 3, 1, 2).contiguous()
        labels = torch.tensor(data.targets, dtype=torch.long)
        if limit > 0:
            images, labels = images[:limit], labels[:limit]
        out += [images.to(device), labels]
    return out[0], out[1], out[2], out[3]


def _gray(x: Tensor) -> Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def augment(images: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """One random view of each image: uint8 [N, 3, H, W] on the device -> normalised float.

    Random resized crop (nearest neighbour), horizontal flip, colour jitter and occasional
    grey-scale, written with index arithmetic so that everything stays on the GPU, the Apple
    one included.
    """
    n, c, h, w = images.shape
    device = images.device
    x = images.float() / 255.0

    def rand() -> Tensor:
        return torch.rand(n, device=device)

    # Crop: 25-100 % of the area, aspect ratio between 3:4 and 4:3, stretched back to full size.
    area = 0.25 + 0.75 * rand()
    ratio = torch.exp((2.0 * rand() - 1.0) * math.log(4.0 / 3.0))
    crop_w = (area * ratio).sqrt().clamp(max=1.0)
    crop_h = (area / ratio).sqrt().clamp(max=1.0)
    left, top = rand() * (1.0 - crop_w), rand() * (1.0 - crop_h)
    across = ((torch.arange(w, device=device) + 0.5) / w).unsqueeze(0)  # [1, W], pixel centres in (0, 1)
    down = ((torch.arange(h, device=device) + 0.5) / h).unsqueeze(0)
    flip = (rand() < 0.5).unsqueeze(1)
    across = torch.where(flip, 1.0 - across, across)  # [N, W]
    ix = ((left.unsqueeze(1) + across * crop_w.unsqueeze(1)) * w).long().clamp(0, w - 1)  # [N, W]
    iy = ((top.unsqueeze(1) + down * crop_h.unsqueeze(1)) * h).long().clamp(0, h - 1)  # [N, H]
    # The index is repeated per channel as a real copy: gathering through a view of repeated
    # memory is something the Apple GPU backend has not always handled.
    index = (iy.unsqueeze(2) * w + ix.unsqueeze(1)).view(n, 1, h * w).expand(n, c, h * w).contiguous()
    x = x.flatten(2).gather(2, index).view(n, c, h, w)

    def factor(strength: float) -> Tensor:
        return (1.0 + strength * (2.0 * rand() - 1.0)).view(n, 1, 1, 1)

    jittered = x * factor(0.4)  # brightness
    level = _gray(jittered).mean(dim=(1, 2, 3), keepdim=True)
    jittered = (jittered - level) * factor(0.4) + level  # contrast
    gray = _gray(jittered)
    jittered = ((jittered - gray) * factor(0.4) + gray).clamp(0.0, 1.0)  # saturation
    x = torch.where((rand() < 0.8).view(n, 1, 1, 1), jittered, x)
    x = torch.where((rand() < 0.2).view(n, 1, 1, 1), _gray(x).expand(n, c, h, w), x)
    return (x - mean) / std


# ---------------------------------------------------------------------- model


class TappedResNet(nn.Module):
    """ResNet-18 for 32-pixel images (3x3 stem, no max-pooling) that returns the globally
    averaged output of each of its four stages."""

    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18

        net = resnet18(weights=None)
        conv = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
        self.stem = nn.Sequential(conv, nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])

    def forward(self, x: Tensor, detach_between: bool = False) -> list[Tensor]:
        h = self.stem(x)
        taps = []
        for i, stage in enumerate(self.stages):
            if detach_between and i > 0:
                h = h.detach()
            h = stage(h)
            taps.append(h.mean(dim=(2, 3)))
        return taps


def _projector(din: int, hidden: int, dout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(din, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
        nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
        nn.Linear(hidden, dout),
    )


class CifarModel(nn.Module):
    def __init__(self, cfg: CifarCfg, dev: DeviceInfo):
        super().__init__()
        if cfg.arm not in ARMS:
            raise ValueError(f"unknown arm {cfg.arm!r}")
        self.cfg, self.dev = cfg, dev
        self.backbone = TappedResNet()
        self.taps = (3,) if cfg.arm == "final" else (0, 1, 2, 3)
        self.proj = nn.ModuleDict(
            {str(i): _projector(STAGE_CHANNELS[i], cfg.proj_hidden, cfg.proj_dim) for i in self.taps}
        )
        self.sigreg = SIGReg()

    def loss(self, views: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """views: [V, N, 3, H, W], V augmentations of the same N images."""
        cfg = self.cfg
        v, n = views.shape[:2]
        x = views.flatten(0, 1)
        if self.dev.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with self.dev.autocast():
            taps = self.backbone(x, detach_between=cfg.arm == "blockwise")
            projections = [self.proj[str(i)](taps[i]) for i in self.taps]
        total = views.new_zeros(())
        parts: dict[str, Tensor] = {}
        for i, p in zip(self.taps, projections):
            p = p.float().view(v, n, -1)
            invariance = (p.mean(dim=0, keepdim=True) - p).square().mean()
            sigreg = self.sigreg(p)
            parts[f"inv{i + 1}"], parts[f"sigreg{i + 1}"] = invariance, sigreg
            total = total + cfg.lamb * sigreg + (1.0 - cfg.lamb) * invariance
        return total, parts


# ---------------------------------------------------------------------- evaluation


@torch.no_grad()
def _features(model: CifarModel, images: Tensor, mean: Tensor, std: Tensor, chunk: int = 1000) -> list[Tensor]:
    """Pooled features of every stage for unaugmented images, on the CPU."""
    model.eval()
    dev = model.dev
    outs: list[list[Tensor]] = [[] for _ in STAGE_CHANNELS]
    for start in range(0, images.shape[0], chunk):
        x = (images[start : start + chunk].float() / 255.0 - mean) / std
        if dev.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with dev.autocast():
            taps = model.backbone(x)
        for i, tap in enumerate(taps):
            outs[i].append(tap.float().cpu())
    return [torch.cat(o) for o in outs]


@torch.no_grad()
def evaluate_cifar(model: CifarModel, data: tuple[Tensor, Tensor, Tensor, Tensor], mean: Tensor,
                   std: Tensor) -> dict:
    """Linear read-out of the class from each stage (ridge regression onto one-hot labels, a
    cheap stand-in for logistic regression) and how many dimensions each stage uses."""
    x_tr, y_tr, x_te, y_te = data
    f_tr, f_te = _features(model, x_tr, mean, std), _features(model, x_te, mean, std)
    onehot = F.one_hot(y_tr, 10).double()
    sets = {f"stage{i + 1}": (f_tr[i], f_te[i]) for i in range(len(STAGE_CHANNELS))}
    sets["concat"] = (torch.cat(f_tr, dim=1), torch.cat(f_te, dim=1))
    out: dict = {"acc": {}, "rankme": {}, "part_ratio": {}}
    for name, (train, test) in sets.items():
        probe = RidgeProbe().fit(train, {"label": onehot})
        guess = probe.predict(test, "label").argmax(dim=1)
        out["acc"][name] = float((guess == y_te).double().mean())
        if name != "concat":
            stats = rank_stats(test)
            out["rankme"][name], out["part_ratio"][name] = stats["rankme"], stats["part_ratio"]
    return out


# ---------------------------------------------------------------------- one run


def run_cifar(cfg: CifarCfg, dev: DeviceInfo, log: Callable[[str], None] | None = None) -> dict:
    seed_everything(cfg.seed)
    x_tr, y_tr, x_te, y_te = load_cifar(cfg, dev.device)
    mean = torch.tensor(MEAN, device=dev.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev.device).view(1, 3, 1, 1)
    model = CifarModel(cfg, dev).to(dev.device)
    if dev.channels_last:
        model = model.to(memory_format=torch.channels_last)

    n = x_tr.shape[0]
    if n < cfg.batch:
        raise ValueError("fewer training images than one batch")
    steps_per_epoch = n // cfg.batch  # the incomplete last batch of an epoch is dropped
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = cfg.warmup_epochs * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_scale(step: int) -> float:
        warm = min(1.0, (step + 1) / max(1, warmup_steps))
        return warm * (0.01 + 0.495 * (1.0 + math.cos(math.pi * step / max(1, total_steps))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    history: list[dict] = []
    diverged = False
    started = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        order = torch.randperm(n).to(dev.device)  # drawn on the CPU, then moved
        sums: dict[str, Tensor] = {}
        for i in range(steps_per_epoch):
            images = x_tr[order[i * cfg.batch : (i + 1) * cfg.batch]]
            views = torch.stack([augment(images, mean, std) for _ in range(cfg.views)])
            loss, parts = model.loss(views)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            for key, value in {"loss": loss, **parts}.items():
                sums[key] = sums[key] + value.detach() if key in sums else value.detach()
        row = {key: float(value) / steps_per_epoch for key, value in sums.items()}
        history.append({"epoch": epoch + 1, **row})
        if log is not None:
            shown = "  ".join(f"{key} {value:.4g}" for key, value in row.items())
            log(f"epoch {epoch + 1}/{cfg.epochs}  {shown}  ({time.time() - started:.0f} s)")
        if not math.isfinite(row["loss"]):
            diverged = True
            break
    dev.synchronize()
    train_seconds = time.time() - started
    metrics: dict = {}
    if not diverged:
        if log is not None:
            log(f"training took {train_seconds:.0f} s; evaluating")
        with dev.exact() as exact:  # measurements never use reduced precision
            model.dev = exact
            metrics = evaluate_cifar(model, (x_tr, y_tr, x_te, y_te), mean, std)

    return {
        "kind": "cifar",
        "config": asdict(cfg),
        "device": dev.describe(),
        "train_seconds": train_seconds,
        "diverged": diverged,
        "metrics": metrics,
        "history": history,
    }
