"""The conditions of every experiment. A condition is a name and a complete configuration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from .cifar import ARMS, CifarCfg
from .flat import FlatCfg
from .hier import OU_TAUS, HierCfg
from .world import WorldCfg


@dataclass(frozen=True)
class Condition:
    name: str
    kind: str  # flat | hier | cifar
    cfg: FlatCfg | HierCfg | CifarCfg
    core: bool = True  # False: runs only with --extras, or when --only names it exactly


def _controls(prefix: str, world: WorldCfg, **common) -> list[Condition]:
    """Floor, ceiling and reconstruction reference for one world (see FlatCfg.objective)."""
    labels = {"random": "ctrl_random", "supervised": "ctrl_supervised", "autoencoder": "ctrl_autoenc"}
    return [
        Condition(f"{prefix}-{label}", "flat", FlatCfg(world=world, objective=objective, **common))
        for objective, label in labels.items()
    ]


def exp1() -> list[Condition]:
    """Anchors versus the regulariser: does a signal from outside decide what is kept in the
    representation, while the regulariser only decides that something is kept?"""
    worlds = {"clean": WorldCfg(), "static": WorldCfg(background="static")}
    anchors = {"none": {}, "idm": {"idm_w": 1.0}, "reward": {"reward_w": 1.0}, "receptor": {"receptor_w": 1.0}}
    out: list[Condition] = []
    for wname, world in worlds.items():
        for reg in ("none", "sigreg"):
            for aname, anchor in anchors.items():
                out.append(Condition(f"{wname}-{reg}-{aname}", "flat", FlatCfg(world=world, reg_kind=reg, **anchor)))
        # Reference: the classic heuristic (EMA target with stop-gradient, no regulariser).
        out.append(Condition(f"{wname}-ema", "flat", FlatCfg(world=world, reg_kind="none", target="ema")))
        # Encoder learnt from passive video and frozen, action predictor fitted afterwards.
        out.append(Condition(f"{wname}-posthoc", "flat", FlatCfg(world=world, posthoc=True)))
        out += _controls(wname, world)
    return out


def exp2() -> list[Condition]:
    """Adaptation: does a regulariser computed on embeddings centred within each trajectory
    escape the static-background trap without an anchor built on actions (inverse dynamics) and
    without pixel differences? The predictor is given the action in every condition."""
    worlds = {
        "static": WorldCfg(background="static"),  # static nuisance
        "moving": WorldCfg(distractor=True),  # moving, predictable nuisance
        "walls": WorldCfg(walls=True),  # static content that matters
    }
    methods = {
        "baseline": {},  # LeWM-style: SIGReg over the batch at each time step
        "time": {"reg_mode": "time"},  # SIGReg along time within each episode
        "flat": {"reg_mode": "flat"},  # SIGReg over all embeddings pooled
        "centered": {"reg_mode": "centered"},  # the proposal
        # Adaptation applied to the representation itself: the same regulariser as in "centered",
        # but the prediction loss sees centred embeddings too.
        "adapt": {"reg_mode": "centered", "adapt_repr": True},
        "idm": {"idm_w": 1.0},
        "tdisc": {"tdisc_w": 1.0},
    }
    in_walls = ("baseline", "centered", "adapt", "idm")
    out: list[Condition] = []
    for wname, world in worlds.items():
        for mname, method in methods.items():
            if wname == "walls" and mname not in in_walls:
                continue
            out.append(Condition(f"{wname}-{mname}", "flat", FlatCfg(world=world, **method)))
        out += _controls(wname, world)
    return out


def exp3() -> list[Condition]:
    """Uncertainty: does a deterministic predictor push a random but important factor out of
    the representation?"""
    noise = {"low": 0.02, "mid": 0.06, "high": 0.15}
    out: list[Condition] = []
    for nname, sigma in noise.items():
        world = WorldCfg(stochastic=True, stoch_sigma=sigma, reward="chase")
        common = {"rollout_w": 0.0, "plan": False}
        for kind in ("det", "hetero", "latent"):
            for reward in (False, True):
                cfg = FlatCfg(world=world, pred_kind=kind, reward_w=1.0 if reward else 0.0, **common)
                out.append(Condition(f"{nname}-{kind}" + ("-reward" if reward else ""), "flat", cfg))
        out += _controls(nname, world, **common)  # the controls' predictors are trained the same way
    return out


def exp4() -> list[Condition]:
    """Hierarchical prediction: is a level's content set by its prediction horizon or by its
    depth?"""
    ou = WorldCfg(agent=False, T=24, ou_taus=OU_TAUS)
    worlds = {"ou": ou, "ou_static": replace(ou, background="static")}
    deep_far = ((1, 1), (2, 5), (3, 10))  # variant B: the deeper the level, the longer the horizon
    deep_near = ((1, 10), (2, 5), (3, 1))  # the same horizons, assigned the other way round
    core = {
        "base_final": {"heads": ((3, 1),)},  # plain JEPA: one loss on the last level
        "A_k1": {"heads": ((1, 1), (2, 1), (3, 1))},  # variant A: every level, same horizon
        "B": {"heads": deep_far},
        "B_rev": {"heads": deep_near},
        "final_multi": {"heads": ((3, 1), (3, 5), (3, 10))},  # all horizons from the last level
        "B_ctx": {"heads": deep_far, "context": 4},  # variant D: the top level sees four frames
        "B_sigreg": {"heads": deep_far, "anticollapse": "sigreg"},
        "random": {"heads": deep_far, "steps": 0},  # untrained network: the floor
    }
    extras = {
        "A_k5": {"heads": ((1, 5), (2, 5), (3, 5))},
        "B_rev_sigreg": {"heads": deep_near, "anticollapse": "sigreg"},
        "base_final_sigreg": {"heads": ((3, 1),), "anticollapse": "sigreg"},
        "B_local": {"heads": deep_far, "local": True},  # no gradient between levels
    }
    out: list[Condition] = []
    for wname, world in worlds.items():
        for vname, variant in core.items():
            out.append(Condition(f"{wname}-{vname}", "hier", HierCfg(world=world, **variant)))
        for vname, variant in extras.items():
            out.append(Condition(f"{wname}-{vname}", "hier", HierCfg(world=world, **variant), core=False))
    # Variant C: a controllable object among the passive ones, predictors with and without the
    # complete action sequence.
    agent = WorldCfg(agent=True, T=24, ou_taus=OU_TAUS)
    for vname, heads in (("B", deep_far), ("B_rev", deep_near)):
        out.append(Condition(f"agent-{vname}", "hier", HierCfg(world=agent, heads=heads)))
        out.append(Condition(f"agent-{vname}_act", "hier", HierCfg(world=agent, heads=heads, use_actions=True)))
    return out


def exp5() -> list[Condition]:
    """Per-stage regularisation on CIFAR-10: output only, every stage, or every stage locally."""
    return [Condition(arm, "cifar", CifarCfg(arm=arm)) for arm in ARMS]


EXPERIMENTS: dict[str, tuple[str, Callable[[], list[Condition]]]] = {
    "exp1": ("anchors versus the regulariser", exp1),
    "exp2": ("adaptation: regularising what changes within a trajectory", exp2),
    "exp3": ("uncertainty: deterministic, heteroscedastic and latent-variable predictors", exp3),
    "exp4": ("hierarchical prediction: levels and horizons", exp4),
    "exp5": ("per-stage regularisation on CIFAR-10", exp5),
}


def shrink(kind: str, cfg):
    """A few-step version of a configuration: it checks that the code runs and measures nothing."""
    if kind == "cifar":
        return replace(cfg, epochs=1, warmup_epochs=0, batch=64, train_subset=512, test_subset=256)
    small = {
        "steps": min(cfg.steps, 20),
        "batch": 8,
        "warmup": 2,
        "probe_train_eps": 25,
        "probe_test_eps": 15,
        "mlp_probe_steps": 20,
        "log_every": 10,
        "track_every": 10,
    }
    if kind == "flat":
        small.update(posthoc_steps=10, plan_episodes=4)
    return replace(cfg, **small)
