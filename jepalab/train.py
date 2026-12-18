"""Optimisation loop shared by the flat and the hierarchical models."""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import torch

Tensor = torch.Tensor


def ema_momentum(start: float, step: int, steps: int) -> float:
    """Cosine ramp of the target-network momentum from `start` to 1 (the BYOL / I-JEPA schedule)."""
    return 1.0 - (1.0 - start) * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps)))


def fit(model, world, params: list[Tensor], steps: int, cfg, loss_fn: Callable,
        tracker: Callable[[int], None] | None = None,
        log: Callable[[str], None] | None = None) -> tuple[list[dict], bool]:
    """AdamW with warm-up and cosine decay.

    model   needs update_target(momentum); if it has set_step(step), it is told the number of
            the step before that step's loss is computed (for losses that follow a schedule)
    cfg     needs batch, lr, weight_decay, warmup, grad_clip, ema_start, log_every, track_every
    loss_fn maps a batch to (loss, dict of named parts)
    tracker is called with the step number every cfg.track_every steps, before the update,
            and once more after the last step (track_every = 0: only then)
    log     receives one progress line per cfg.log_every steps
    Returns the averaged loss history and whether the loss stopped being finite.
    """
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_scale(step: int) -> float:
        warm = min(1.0, (step + 1) / max(1, cfg.warmup))
        return warm * (0.1 + 0.45 * (1.0 + math.cos(math.pi * step / max(1, steps))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    set_step = getattr(model, "set_step", None)
    history: list[dict] = []
    sums: dict[str, Tensor] = {}
    count = 0
    started = time.time()
    for step in range(steps):
        if tracker is not None and cfg.track_every > 0 and step % cfg.track_every == 0:
            tracker(step)
        if set_step is not None:
            set_step(step)
        loss, parts = loss_fn(world.sample(cfg.batch))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        sched.step()
        model.update_target(ema_momentum(cfg.ema_start, step, steps))

        # The running sums stay on the device. Reading a number makes the GPU finish its queue
        # first, which is slow on Apple GPUs, so that happens once per logging interval only.
        for key, value in {"loss": loss, **parts}.items():
            sums[key] = sums[key] + value.detach() if key in sums else value.detach()
        count += 1
        if count == cfg.log_every or step == steps - 1:
            row = {key: float(value) / count for key, value in sums.items()}
            history.append({"step": step + 1, **row})
            sums, count = {}, 0
            if log is not None:
                shown = "  ".join(f"{key} {value:.4g}" for key, value in row.items())
                log(f"step {step + 1}/{steps}  {shown}  ({time.time() - started:.0f} s)")
            if not math.isfinite(row["loss"]):
                return history, True
    if tracker is not None:
        tracker(steps)
    return history, False
