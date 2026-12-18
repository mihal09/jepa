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


def exp6() -> list[Condition]:
    """The early race. With an agent and a bouncing distractor on screen, exp2's baseline keeps
    one of the two, and which one depends on the seed. Which part of the seed decides: the
    initial weights, the order of the training episodes, or the regulariser's random directions?
    The seed given on the command line draws the initial weights in every condition here."""
    # The split is over within a few hundred steps, hence the dense tracking.
    common = {"world": WorldCfg(distractor=True), "log_every": 50, "track_every": 10}
    # exp2's moving-baseline once more: does the same seed give the same winner twice?
    out = [Condition("moving-repeat", "flat", FlatCfg(**common))]
    # A cross around (episodes 0, directions 0): one arm changes the episodes, the other the
    # directions, and both hold everything else fixed.
    out += [Condition(f"moving-data{k}", "flat", FlatCfg(data_seed=k, noise_seed=0, **common)) for k in range(4)]
    out += [Condition(f"moving-noise{k}", "flat", FlatCfg(data_seed=0, noise_seed=k, **common)) for k in range(1, 4)]
    return out


def exp7() -> list[Condition]:
    """Anchor timing. In exp1 and exp2 the inverse-dynamics loss, added with weight 1 from the
    first step, stayed at its trivial value wherever the regulariser found something else to
    hold. Is that a matter of when the anchor acts, of how strong it is, or is a code that has
    settled closed to it for good?"""
    worlds = {"static": WorldCfg(background="static"), "moving": WorldCfg(distractor=True)}
    variants = {
        # Priming: 1000 steps of the anchor alone, then the baseline run without any anchor. It
        # differs from exp2's baseline in the encoder it starts from and in nothing else.
        "idm-prime": {"idm_w": 1.0, "prime_steps": 1000, "prime_only": True},
        # Head start: the same priming, and the anchor stays on in the run proper.
        "idm-first": {"idm_w": 1.0, "prime_steps": 1000},
        # Strength: weight 100 from the first step.
        "idm100": {"idm_w": 100.0},
        # Strength, late: up to step 1000 this is the baseline run, and by then the code has
        # settled. There the anchor joins at weight 100 and the optimiser starts afresh, so the
        # anchor meets what it meets at the start of idm100, with a settled network in place of
        # a random one.
        "idm100-at1000": {"idm_w": 100.0, "anchor_start": 1000},
        # The control for it: the same restart of the optimiser at step 1000 and no anchor.
        "restart-at1000": {"anchor_start": 1000},
    }
    return [
        Condition(f"{wname}-{vname}", "flat", FlatCfg(world=world, log_every=50, track_every=50, **variant))
        for wname, world in worlds.items()
        for vname, variant in variants.items()
    ]


def exp8() -> list[Condition]:
    """Partial adaptation. In exp2 the regulariser over the batch keeps what is static (the
    background, the wall) and loses the agent; computed within the episode it keeps the agent
    and loses everything static, the wall included. Does a mixture of the two keep both, or does
    one side still take the whole code? The ends of the scale are exp2's `baseline` (all of the
    weight on the batch term) and `centered` (all of it on the term within the episode)."""
    worlds = {"static": WorldCfg(background="static"), "walls": WorldCfg(walls=True)}
    return [
        Condition(
            f"{wname}-mixed{percent}",
            "flat",
            FlatCfg(world=world, reg_mode="mixed", reg_mix=percent / 100, track_every=100),
        )
        for wname, world in worlds.items()
        for percent in (10, 50, 90)  # share of the weight on the term within the episode
    ]


def exp9() -> list[Condition]:
    """The horizon as a filter. One prediction head on the last level, one horizon per run, and
    four objects whose decorrelation times double from one to the next. Does an object stay in
    the code according to how predictable it is at that horizon (then its share depends on
    horizon / decorrelation time alone, whichever object it is), or according to its rank among
    the objects (then removing the slowest object lets the next one back in)?"""
    taus = (6.0, 12.0, 24.0, 48.0)
    full = WorldCfg(agent=False, T=24, ou_taus=taus)
    no_slow = WorldCfg(agent=False, T=24, ou_taus=taus[:-1])
    # With these horizons each of the ratios horizon / decorrelation time 1/6, 1/4, 1/3, 1/2 and
    # 2/3 occurs for at least three of the four objects.
    out = [
        Condition(f"full-k{k}", "hier", HierCfg(world=full, heads=((3, k),))) for k in (1, 2, 3, 4, 6, 8, 12, 16, 20)
    ]
    out += [Condition(f"noslow-k{k}", "hier", HierCfg(world=no_slow, heads=((3, k),))) for k in (8, 12, 16)]
    return out


EXPERIMENTS: dict[str, tuple[str, Callable[[], list[Condition]]]] = {
    "exp1": ("anchors versus the regulariser", exp1),
    "exp2": ("adaptation: regularising what changes within a trajectory", exp2),
    "exp3": ("uncertainty: deterministic, heteroscedastic and latent-variable predictors", exp3),
    "exp4": ("hierarchical prediction: levels and horizons", exp4),
    "exp5": ("per-stage regularisation on CIFAR-10", exp5),
    "exp6": ("the early race: initial weights, episode order or the regulariser's directions", exp6),
    "exp7": ("anchor timing: priming, head start, strength, a late start and its control", exp7),
    "exp8": ("partial adaptation: a regulariser across episodes and within them", exp8),
    "exp9": ("the horizon as a filter: one head, one horizon per run", exp9),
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
        # The timing of the anchors has to fit into the few steps that are left.
        small.update(prime_steps=min(cfg.prime_steps, 8), anchor_start=min(cfg.anchor_start, 8))
    return replace(cfg, **small)
