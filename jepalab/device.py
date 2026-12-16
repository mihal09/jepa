"""Device selection: NVIDIA GPU first, then the Apple GPU, then the CPU."""

from __future__ import annotations

import contextlib
import platform
import random
import warnings
from dataclasses import dataclass, replace

import numpy as np
import torch

Tensor = torch.Tensor


@dataclass(frozen=True)
class DeviceInfo:
    device: torch.device
    kind: str  # "cuda" | "mps" | "cpu"
    name: str
    amp_dtype: torch.dtype | None  # autocast dtype for the convolutional encoder; None = float32
    channels_last: bool
    tf32: bool = False  # CUDA only: float32 products computed with a 10-bit mantissa

    def autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.kind, dtype=self.amp_dtype)

    @contextlib.contextmanager
    def exact(self):
        """Full float32 arithmetic for the duration of the block, which yields the DeviceInfo
        to use inside it. Measurements are taken this way even when training ran with reduced
        precision; without reduced precision this changes nothing."""
        if self.amp_dtype is None and not self.tf32:
            yield self
            return
        if self.kind == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        try:
            yield replace(self, amp_dtype=None, tf32=False)
        finally:
            if self.kind == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = self.tf32
                torch.backends.cudnn.allow_tf32 = self.tf32

    def synchronize(self) -> None:
        """Wait for queued GPU work, so that wall-clock timings are honest."""
        if self.kind == "cuda":
            torch.cuda.synchronize()
        elif self.kind == "mps":
            torch.mps.synchronize()

    def release(self) -> None:
        """Hand cached GPU memory back between the runs of a grid."""
        if self.kind == "cuda":
            torch.cuda.empty_cache()
        elif self.kind == "mps":
            torch.mps.empty_cache()

    def describe(self) -> str:
        precision = "float32" if self.amp_dtype is None else str(self.amp_dtype).replace("torch.", "")
        return f"{self.kind} ({self.name}), convolutions in {precision}" + (" with TF32" if self.tf32 else "")


def _mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return backend is not None and backend.is_available()


def pick_device(prefer: str = "auto", amp: bool = False) -> DeviceInfo:
    """Choose the device and switch on what is known to help on it.

    prefer: "auto" (CUDA, else MPS, else CPU) or an explicit "cuda" | "mps" | "cpu".
    amp:    reduced precision for speed: bfloat16 autocast and TF32 on CUDA, float16 autocast on
            MPS. Off by default on every device, because these experiments measure how close a
            representation is to collapse, and coarse arithmetic blurs exactly the small
            differences between embeddings that this is about. Full float32 also keeps the
            results of different devices comparable.
    """
    kind = prefer.lower()
    if kind not in ("auto", "cuda", "mps", "cpu"):
        raise ValueError(f"unknown device {prefer!r}")
    if kind == "auto":
        kind = "cuda" if torch.cuda.is_available() else "mps" if _mps_available() else "cpu"

    if kind == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no NVIDIA GPU is visible to PyTorch")
        torch.backends.cudnn.benchmark = True  # input shapes are fixed, so autotuning pays off
        # PyTorch lets cuDNN use TF32 unless told otherwise, so both switches are set explicitly.
        torch.backends.cuda.matmul.allow_tf32 = amp
        torch.backends.cudnn.allow_tf32 = amp
        # Cards older than Ampere (compute capability 8) only emulate bfloat16; there the
        # convolutions stay in float32.
        native_bf16 = amp and torch.cuda.get_device_capability()[0] >= 8
        amp_dtype = torch.bfloat16 if native_bf16 else None
        return DeviceInfo(torch.device("cuda"), "cuda", torch.cuda.get_device_name(0), amp_dtype, True, amp)

    if kind == "mps":
        if not _mps_available():
            raise RuntimeError("MPS was requested but the Apple GPU backend is not available")
        # Apple GPU: float32 (float64 does not exist there, so all float64 linear algebra in
        # metrics.py runs on the CPU). channels_last is left off because its gain on small
        # convolutions is uncertain there.
        amp_dtype = None
        if amp:
            try:
                with torch.autocast(device_type="mps", dtype=torch.float16):
                    pass
                amp_dtype = torch.float16
            except (RuntimeError, ValueError) as err:
                warnings.warn(f"autocast is not supported on this MPS build, using float32 ({err})")
        return DeviceInfo(torch.device("mps"), "mps", "Apple GPU (Metal)", amp_dtype, False)

    return DeviceInfo(torch.device("cpu"), "cpu", platform.processor() or platform.machine(), None, False)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)  # seeds the CPU, CUDA and MPS generators


class Rng:
    """Seeded sampler that draws on the target device when the backend offers device
    generators, and otherwise draws on the CPU and moves the result."""

    def __init__(self, device: torch.device | str, seed: int):
        self.device = torch.device(device)
        try:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(seed)
            torch.rand(1, generator=gen, device=self.device)
            self._gen, self._draw_on = gen, self.device
        except (RuntimeError, TypeError, NotImplementedError):
            gen = torch.Generator()
            gen.manual_seed(seed)
            self._gen, self._draw_on = gen, torch.device("cpu")

    def rand(self, *shape: int) -> Tensor:
        return torch.rand(*shape, generator=self._gen, device=self._draw_on).to(self.device)

    def randn(self, *shape: int) -> Tensor:
        return torch.randn(*shape, generator=self._gen, device=self._draw_on).to(self.device)
