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


def lr_scale(step: int, steps: int, warmup: int, since: int = 0) -> float:
    """Multiplier of the learning rate at `step` of a run of `steps` steps: a cosine decay to a
    tenth over the whole run, times a linear warm-up over `warmup` steps that begins at step
    `since` (0, or the step at which the optimiser started afresh)."""
    warm = min(1.0, (step - since + 1) / max(1, warmup))
    return warm * (0.1 + 0.45 * (1.0 + math.cos(math.pi * step / max(1, steps))))


def fit(model, world, params: list[Tensor], steps: int, cfg, loss_fn: Callable,
        tracker: Callable[[int], None] | None = None,
        log: Callable[[str], None] | None = None, restart_at: int = 0) -> tuple[list[dict], bool]:
    """AdamW with warm-up and cosine decay.

    model   needs update_target(momentum); if it has set_step(step), it is told the number of
            the step before that step's loss is computed (for losses that change during a run)
    cfg     needs batch, lr, weight_decay, warmup, grad_clip, ema_start, log_every, track_every
    loss_fn maps a batch to (loss, dict of named parts)
    tracker is called with the step number every cfg.track_every steps, before the update,
            and once more after the last step (track_every = 0: only then)
    log     receives one progress line per cfg.log_every steps
    restart_at  a step > 0 at which the optimiser starts afresh: empty moment estimates and a
            new warm-up, on the cosine decay of the run as a whole. For a loss that gains a term
            at that step: Adam's estimates would otherwise be tuned to the loss without it.
    Returns the averaged loss history and whether the loss stopped being finite.
    """

    def start_optimiser(since: int):
        optimiser = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        # The scheduler counts from 0 again, hence the shift by `since`.
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimiser, lambda i: lr_scale(since + i, steps, cfg.warmup, since)
        )
        return optimiser, schedule

    opt, sched = start_optimiser(0)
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
        if step == restart_at and step > 0:
            opt, sched = start_optimiser(step)
            if log is not None:
                log(f"step {step}: the optimiser starts afresh")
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
