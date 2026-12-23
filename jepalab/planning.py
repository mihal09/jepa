"""Planning in latent space: steer the agent to a goal image with the learned predictor.

    python -m jepalab.planning      # what the planner reaches when the model is not the limit
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable

import torch

from .world import Batch, DotWorld, WorldCfg

Tensor = torch.Tensor


@torch.no_grad()
def plan_cem(step_fn: Callable[[Tensor, Tensor], Tensor], z0: Tensor, z_goal: Tensor, max_step: float,
             horizon: int = 6, population: int = 256, iterations: int = 3, elites: int = 25,
             readout: Callable[[Tensor], Tensor] | None = None) -> Tensor:
    """Cross-entropy method, batched over E episodes.

    step_fn(z [M, D], action [M, 2]) -> next z. Returns the first action of the best plan, [E, 2].
    The cost is the latent distance to the goal summed over the horizon, which pays for getting
    there early and staying. With `readout`, the distance is measured on what that function
    extracts from an embedding ([M, D] -> [M, d]) and not on the whole embedding.
    """
    e, d = z0.shape
    mean = z0.new_zeros(e, horizon, 2)
    std = z0.new_full((e, horizon, 2), 0.6 * max_step)
    goal = (z_goal if readout is None else readout(z_goal)).unsqueeze(1)
    rows = torch.arange(e, device=z0.device).unsqueeze(1)
    for _ in range(iterations):
        noise = torch.randn(e, population, horizon, 2, device=z0.device)
        plans = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-max_step, max_step)
        z = z0.unsqueeze(1).expand(e, population, d).reshape(e * population, d)
        cost = z0.new_zeros(e, population)
        for h in range(horizon):
            z = step_fn(z, plans[:, :, h].reshape(e * population, 2))
            seen = z if readout is None else readout(z)
            cost = cost + (seen.view(e, population, -1) - goal).square().sum(dim=-1)
        best = cost.topk(elites, dim=1, largest=False).indices  # [E, elites]
        chosen = plans[rows, best]  # [E, elites, horizon, 2]
        mean, std = chosen.mean(dim=1), chosen.std(dim=1).clamp_min(1e-3 * max_step)
    return mean[:, 0]


def _share(hit: Tensor, among: Tensor) -> float:
    """Mean of `hit` over the episodes selected by `among`; NaN when there are none."""
    return float(hit[among].float().mean()) if bool(among.any()) else float("nan")


def _view(world: DotWorld, batch: Batch, t: int, agent: Tensor, before: Tensor, context: int) -> Tensor:
    """What the encoder sees at time t with the agent at `agent`: frame t, and with context = 2
    also the frame before it, in which the agent was at `before`."""
    now = world.frame(batch, t, agent)
    return now if context == 1 else torch.cat([world.frame(batch, t - 1, before), now], dim=1)


def _rank_correlation(a: Tensor, b: Tensor) -> Tensor:
    """Spearman's correlation of a and b [E, P] over their second axis; one value per row."""
    ranks = [x.argsort(dim=1).argsort(dim=1).float() for x in (a, b)]
    ranks = [r - r.mean(dim=1, keepdim=True) for r in ranks]
    return (ranks[0] * ranks[1]).sum(1) / (ranks[0].square().sum(1) * ranks[1].square().sum(1)).sqrt()


@torch.no_grad()
def plan_ranking(world: DotWorld, embed: Callable[[Tensor], Tensor], step_fn: Callable[[Tensor, Tensor], Tensor],
                 episodes: int = 128, plans: int = 32, horizon: int = 6, context: int = 1) -> dict[str, float]:
    """Does the planner's cost put plans in the right order?

    From one state, `plans` random action sequences are compared by their true cost (the squared
    distance between agent and goal, summed over the horizon) and by the cost the planner uses,
    the same sum over embeddings. The rank correlation of the two within a state, averaged over
    states, is given twice:
      plan_rank_encoded    the embeddings are those of the true frames that each plan leads to:
                           is distance in the code a good stand-in for distance in the world?
      plan_rank_predicted  the embeddings are the ones the predictor rolls out: the cost that
                           planning really works with. What it lacks to the first is the
                           predictor's doing.
    1: the right order, 0: no relation. Unlike the success rate it is not a yes or no per episode,
    so it separates models of which all, or none, reach the goal.
    All random numbers come from the world's own generator.
    """
    cfg, rng = world.cfg, world.rng
    batch = world.sample(episodes)
    first = context - 1
    start, before = batch.factors["agent"][:, first], batch.factors["agent"][:, 0]
    angle, reach = 2 * math.pi * rng.rand(episodes), 0.15 + 0.20 * rng.rand(episodes)
    offset = reach.unsqueeze(1) * torch.stack([angle.cos(), angle.sin()], dim=1)
    goal = (start + offset).clamp(cfg.margin, 1.0 - cfg.margin)
    z_goal = embed(_view(world, batch, first, goal, goal, context))
    z_start = embed(_view(world, batch, first, start, before, context))
    actions = (2 * rng.rand(plans, episodes, horizon, 2) - 1) * cfg.agent_step
    true, encoded, predicted = (torch.zeros(episodes, plans, device=start.device) for _ in range(3))
    for p in range(plans):
        pos, last, z = start, before, z_start
        for h in range(horizon):
            last, pos = pos, world.step_agent(pos, actions[p, :, h], batch.wall)
            z = step_fn(z, actions[p, :, h])
            seen = embed(_view(world, batch, first + h + 1, pos, last, context))
            true[:, p] += (pos - goal).square().sum(1)
            encoded[:, p] += (seen - z_goal).square().sum(1)
            predicted[:, p] += (z - z_goal).square().sum(1)
    return {
        "plan_rank_encoded": float(_rank_correlation(encoded, true).mean()),
        "plan_rank_predicted": float(_rank_correlation(predicted, true).mean()),
    }


@torch.no_grad()
def evaluate_planning(world: DotWorld, embed: Callable[[Tensor], Tensor],
                      step_fn: Callable[[Tensor, Tensor], Tensor], episodes: int = 64,
                      success_radius: float = 0.06, readout: Callable[[Tensor], Tensor] | None = None,
                      prefix: str = "plan", context: int = 1) -> dict[str, float]:
    """Closed-loop control in the true world: replan at every step, act, observe the new frame.

    The goal is given as an image: the first frame of the episode with the agent moved to the
    goal position, so the background and the other objects are the ones the agent actually sees.
    Goals lie 0.15 to 0.35 from the start. Near a border, clipping to the arena can pull a goal
    back to within the success radius of the start; of several candidates per episode the
    first that stays at least 0.15 away is used (or, failing that, the farthest).

    `readout` restricts the planner's cost to a part of the embedding (see `plan_cem`), and
    `prefix` names the results. In a world with a wall the success rate is also given separately
    for the episodes in which the wall stands in the straight line from start to goal
    (`_success_wall`; their share is `_wall_frac`) and for the others (`_success_open`).

    With context = 2, `embed` takes pairs of consecutive frames, so the task starts at the second
    frame of the episode and is one move shorter. The goal is then an agent that has been
    standing at the goal position for two frames.
    """
    cfg = world.cfg
    batch = world.sample(episodes)
    first = context - 1
    pos = batch.factors["agent"][:, first]
    candidates, min_reach = 8, 0.15
    angle = 2 * math.pi * torch.rand(episodes, candidates, device=pos.device)
    reach = min_reach + 0.20 * torch.rand(episodes, candidates, device=pos.device)
    offset = reach.unsqueeze(-1) * torch.stack([angle.cos(), angle.sin()], dim=-1)
    options = (pos.unsqueeze(1) + offset).clamp(cfg.margin, 1.0 - cfg.margin)  # [E, candidates, 2]
    apart = (options - pos.unsqueeze(1)).norm(dim=-1)
    far_enough = apart >= min_reach - 1e-6
    pick = torch.where(far_enough.any(dim=1), far_enough.float().argmax(dim=1), apart.argmax(dim=1))
    goal = options[torch.arange(episodes, device=pos.device), pick]
    z_goal = embed(_view(world, batch, first, goal, goal, context))
    origin, before = pos, batch.factors["agent"][:, 0]
    start = (pos - goal).norm(dim=1)
    for t in range(first, cfg.T - 1):
        z = embed(_view(world, batch, t, pos, before, context))
        action = plan_cem(step_fn, z, z_goal, cfg.agent_step, readout=readout)
        before, pos = pos, world.step_agent(pos, action, batch.wall)
    final = (pos - goal).norm(dim=1)
    hit = final < success_radius
    out = {
        f"{prefix}_success": float(hit.float().mean()),
        f"{prefix}_final_dist": float(final.mean()),
        f"{prefix}_start_dist": float(start.mean()),
    }
    if batch.wall is not None:
        # Does the straight line from start to goal meet the wall outside the door?
        wall_x, door_y = batch.wall[:, 0], batch.wall[:, 1]
        before, beyond = origin[:, 0] - wall_x, goal[:, 0] - wall_x
        crosses = before * beyond < 0
        along = torch.where(crosses, before / (before - beyond), torch.zeros_like(before))
        height = origin[:, 1] + along * (goal[:, 1] - origin[:, 1])
        in_the_way = crosses & ((height - door_y).abs() >= cfg.door_half)
        out[f"{prefix}_wall_frac"] = float(in_the_way.float().mean())
        out[f"{prefix}_success_wall"] = _share(hit, in_the_way)
        out[f"{prefix}_success_open"] = _share(hit, ~in_the_way)
    return out


# ---------------------------------------------------------------------- the planner's own limit


class _StateWorld(DotWorld):
    """A world whose "frame" is the true state (the agent's position and the wall), for models
    that need no encoder."""

    def frame(self, batch, t: int, agent: Tensor) -> Tensor:
        return torch.cat([agent, batch.wall], dim=-1)


@torch.no_grad()
def planner_ceiling(episodes: int = 1024, seed: int = 0) -> dict[str, dict[str, float]]:
    """What `evaluate_planning` reports in the world with a wall when the model is perfect.

    Two stand-ins for a learnt model work on the true state instead of an embedding: `knows`
    predicts with the world's own step, `blind` with the same step minus the wall (it walks
    through walls in its plans and nowhere else). Both face the same episodes and goals. The
    first is the ceiling for any learnt model under this planner and episode length; the
    difference between the two is all that knowing the wall can be worth.
    """
    out = {}
    for name in ("knows", "blind"):
        world = _StateWorld(WorldCfg(walls=True), "cpu", seed + 3_000_003)

        def step(z: Tensor, action: Tensor, world=world, wall=name == "knows") -> Tensor:
            return torch.cat([world.step_agent(z[:, :2], action, z[:, 2:] if wall else None), z[:, 2:]], dim=-1)

        torch.manual_seed(seed)  # the goals and the planner's samples: the same for both
        out[name] = evaluate_planning(world, lambda state: state, step, episodes)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m jepalab.planning",
        description="Planning in the world with a wall with a perfect model, and with one that ignores the wall.",
    )
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    result = planner_ceiling(args.episodes, args.seed)
    share = result["knows"]["plan_wall_frac"]
    print(f"{args.episodes} episodes on the CPU; the wall is in the way in {share:.1%} of them")
    print(f"{'model':<8}{'plan_success':>14}{'plan_success_wall':>20}{'plan_success_open':>20}")
    for name, row in result.items():
        cells = (row["plan_success"], row["plan_success_wall"], row["plan_success_open"])
        print(f"{name:<8}{cells[0]:>14.3f}{cells[1]:>20.3f}{cells[2]:>20.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
