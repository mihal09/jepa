"""Planning in latent space: steer the agent to a goal image with the learned predictor."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from .world import DotWorld

Tensor = torch.Tensor


@torch.no_grad()
def plan_cem(step_fn: Callable[[Tensor, Tensor], Tensor], z0: Tensor, z_goal: Tensor, max_step: float,
             horizon: int = 6, population: int = 256, iterations: int = 3, elites: int = 25) -> Tensor:
    """Cross-entropy method, batched over E episodes.

    step_fn(z [M, D], action [M, 2]) -> next z. Returns the first action of the best plan, [E, 2].
    The cost is the latent distance to the goal summed over the horizon, which pays for getting
    there early and staying.
    """
    e, d = z0.shape
    mean = z0.new_zeros(e, horizon, 2)
    std = z0.new_full((e, horizon, 2), 0.6 * max_step)
    goal = z_goal.unsqueeze(1)
    rows = torch.arange(e, device=z0.device).unsqueeze(1)
    for _ in range(iterations):
        noise = torch.randn(e, population, horizon, 2, device=z0.device)
        plans = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-max_step, max_step)
        z = z0.unsqueeze(1).expand(e, population, d).reshape(e * population, d)
        cost = z0.new_zeros(e, population)
        for h in range(horizon):
            z = step_fn(z, plans[:, :, h].reshape(e * population, 2))
            cost = cost + (z.view(e, population, d) - goal).square().sum(dim=-1)
        best = cost.topk(elites, dim=1, largest=False).indices  # [E, elites]
        chosen = plans[rows, best]  # [E, elites, horizon, 2]
        mean, std = chosen.mean(dim=1), chosen.std(dim=1).clamp_min(1e-3 * max_step)
    return mean[:, 0]


@torch.no_grad()
def evaluate_planning(world: DotWorld, embed: Callable[[Tensor], Tensor],
                      step_fn: Callable[[Tensor, Tensor], Tensor], episodes: int = 64,
                      success_radius: float = 0.06) -> dict[str, float]:
    """Closed-loop control in the true world: replan at every step, act, observe the new frame.

    The goal is given as an image: the first frame of the episode with the agent moved to the
    goal position, so the background and the other objects are the ones the agent actually sees.
    Goals lie 0.15 to 0.35 from the start. Near a border, clipping to the arena can pull a goal
    back to within the success radius of the start; of several candidates per episode the
    first that stays at least 0.15 away is used (or, failing that, the farthest).
    """
    cfg = world.cfg
    batch = world.sample(episodes)
    pos = batch.factors["agent"][:, 0]
    candidates, min_reach = 8, 0.15
    angle = 2 * math.pi * torch.rand(episodes, candidates, device=pos.device)
    reach = min_reach + 0.20 * torch.rand(episodes, candidates, device=pos.device)
    offset = reach.unsqueeze(-1) * torch.stack([angle.cos(), angle.sin()], dim=-1)
    options = (pos.unsqueeze(1) + offset).clamp(cfg.margin, 1.0 - cfg.margin)  # [E, candidates, 2]
    apart = (options - pos.unsqueeze(1)).norm(dim=-1)
    far_enough = apart >= min_reach - 1e-6
    pick = torch.where(far_enough.any(dim=1), far_enough.float().argmax(dim=1), apart.argmax(dim=1))
    goal = options[torch.arange(episodes, device=pos.device), pick]
    z_goal = embed(world.frame(batch, 0, goal))
    start = (pos - goal).norm(dim=1)
    for t in range(cfg.T - 1):
        action = plan_cem(step_fn, embed(world.frame(batch, t, pos)), z_goal, cfg.agent_step)
        pos = world.step_agent(pos, action, batch.wall)
    final = (pos - goal).norm(dim=1)
    return {
        "plan_success": float((final < success_radius).float().mean()),
        "plan_final_dist": float(final.mean()),
        "plan_start_dist": float(start.mean()),
    }
