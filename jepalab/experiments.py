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


def exp10() -> list[Condition]:
    """The shape of the regulariser. SIGReg asks for an isotropic Gaussian: every direction of
    the 64-dimensional code has to vary, and independently of the others. Is it this demand for
    content, and not prediction as such, that hands the code to the static background, leaves
    an anchor of weight 1 without effect (exp1, exp7) and lets the first few hundred steps
    choose between two moving objects (exp2, exp6)?
    `var` keeps nothing but a floor under each dimension's standard deviation (VICReg without
    its covariance term): it guards the scale, and a code that repeats one number 64 times
    satisfies it. `vicreg` adds the covariance term, which asks for 64 uncorrelated dimensions,
    that is for content again. The rows with SIGReg exist: exp1's static-sigreg-none, -idm and
    -reward, exp2's moving-baseline and moving-idm."""
    shapes = {"var": {"reg_kind": "vicreg", "cov_w": 0.0}, "vicreg": {"reg_kind": "vicreg"}}
    action, value = {"idm": {"idm_w": 1.0}}, {"reward": {"reward_w": 1.0}}
    worlds = {
        "static": (WorldCfg(background="static"), {"none": {}, **action, **value}),
        "moving": (WorldCfg(distractor=True), {"none": {}, **action}),
    }
    return [
        Condition(
            f"{wname}-{sname}-{aname}",
            "flat",
            FlatCfg(world=world, log_every=50, track_every=50, **shape, **anchor),
        )
        for wname, (world, anchors) in worlds.items()
        for sname, shape in shapes.items()
        for aname, anchor in anchors.items()
    ]


def exp11() -> list[Condition]:
    """Static content that matters. A wall stands still, so the regulariser within the episode
    (exp2's `centered`) leaves it out of the code, and the model plans as if the agent could walk
    through it. The regulariser across episodes keeps the wall and loses the agent, and a
    weighted mixture of the two keeps one or the other (exp8). Two other routes to a code that
    holds both:
      split   two codes side by side, one regulariser each (losses.split_parts)
      value   a reward head whose target cannot be predicted without the wall: minus the
              distance from the agent to the door. `value-centre` is its control, a reward that
              needs the agent alone, and `value-door-at1000` adds the same head to a code that
              has had 1000 steps to settle (as exp7 did with the action anchor).
    The world `wallsbg` adds a static background, which stands still too and matters to
    nothing: does the code take the wall and leave the background?"""
    walls = WorldCfg(walls=True)
    wallsbg = replace(walls, background="static")
    # Many planning episodes: the wall is in the way in about one of seven, and those decide.
    common = {"plan_episodes": 1024, "log_every": 50, "track_every": 50}
    centred = {"reg_mode": "centered"}
    door = {"reward_w": 1.0, **centred}

    def arm(name: str, world: WorldCfg, **fields) -> Condition:
        return Condition(name, "flat", FlatCfg(world=world, **common, **fields))

    return [
        arm("walls-centered", walls, **centred),  # the reference: exp2's arm, measured again
        arm("walls-ctrl_supervised", walls, objective="supervised"),  # the ceiling
        arm("walls-split", walls, reg_mode="split"),
        arm("walls-value-door", replace(walls, reward="door"), **door),
        arm("walls-value-centre", walls, **door),
        arm("walls-value-door-at1000", replace(walls, reward="door"), anchor_start=1000, **door),
        arm("wallsbg-centered", wallsbg, **centred),
        arm("wallsbg-ctrl_supervised", wallsbg, objective="supervised"),
        arm("wallsbg-split", wallsbg, reg_mode="split"),
        arm("wallsbg-value-door", replace(wallsbg, reward="door"), **door),
    ]


def exp12() -> list[Condition]:
    """A sensor that moves. In every experiment so far the camera is fixed to the arena, so what
    stands still in the world stands still in the picture, and the two ways of regularising
    split over it: across episodes the code holds only that (the background, the wall), within
    the episode it holds none of it. Here the camera follows the agent (WorldCfg.egocentric).
    Nothing in the picture stands still any more: background and wall shift against every move
    the agent makes, and the agent's own blob never leaves the middle, so its position shows
    only in where everything else is.
    Does the plain method (`baseline`: SIGReg across episodes, no anchor) now keep the agent's
    position, and does the wall get into the code as something that changes when the agent
    moves? The same worlds under the fixed camera are exp2's static-* and walls-*."""
    worlds = {
        "staticego": WorldCfg(background="static", egocentric=True),
        "wallsego": WorldCfg(walls=True, egocentric=True),
    }
    methods = {"baseline": {}, "centered": {"reg_mode": "centered"}, "ctrl_supervised": {"objective": "supervised"}}
    return [
        Condition(f"{wname}-{mname}", "flat", FlatCfg(world=world, plan_episodes=1024, track_every=100, **method))
        for wname, world in worlds.items()
        for mname, method in methods.items()
    ]


def exp13() -> list[Condition]:
    """Every trap at once, and what each ingredient removes. One world holds the agent, a static
    background (exp1's trap), a bouncing distractor (exp2's) and a wall (static, but it stops the
    agent). The arms add one ingredient at a time:
      baseline         SIGReg across episodes, the predictor is given the action
      centered         the regulariser acts within the episode
      centered-idm     and the action anchor (inverse dynamics) trains the encoder alone for
                       1000 steps, then stays on at weight 1
      recipe           and a value anchor does the same: a reward head for minus the distance
                       from the agent to the door
      recipe-noprime   the recipe without the head start: both anchors from step 0
      recipe-batch     the recipe with the regulariser across episodes
    The last two leave out one ingredient each. What should come out of the recipe is a code
    with the agent and the wall in it, and neither the background nor the distractor."""
    world = WorldCfg(background="static", distractor=True, walls=True, reward="door")
    first = {"prime_steps": 1000}  # the anchors alone for 1000 steps; they stay on afterwards
    anchors = {"idm_w": 1.0, "reward_w": 1.0}
    arms = {
        "baseline": {},
        "centered": {"reg_mode": "centered"},
        "centered-idm": {"reg_mode": "centered", "idm_w": 1.0, **first},
        "recipe": {"reg_mode": "centered", **anchors, **first},
        "recipe-noprime": {"reg_mode": "centered", **anchors},
        "recipe-batch": {**anchors, **first},
        "ctrl_supervised": {"objective": "supervised"},
    }
    return [
        Condition(
            f"traps-{name}",
            "flat",
            FlatCfg(world=world, plan_episodes=1024, log_every=50, track_every=50, **fields),
        )
        for name, fields in arms.items()
    ]


def exp14() -> list[Condition]:
    """The early race, by intervention. In exp2 and exp6 the distractor took the code on the
    seeds whose untrained network responded to the agent less than about two thirds as strongly
    as to the distractor (the ratio of the two shares at step 0; 12 seeds of 12). That is a
    correlation over seeds. Here the response is set by hand, through the size of the blobs.
    With the usual sizes (agent 1.3 pixels, distractor 2.0) the ratio on seeds 0-3 is 0.93,
    0.60, 0.88 and 0.48, and the agent won on 0 and 2, the distractor on 1 and 3.
      agentbig       agent 2.0, distractor 1.3: ratios 2.1, 2.3, 2.1, 1.0
      distractorbig  agent 1.0, distractor 3.0: ratios 0.43, 0.25, 0.51, 0.31
    If the start decides, the agent wins on every seed of the first and the distractor on every
    seed of the second. The row of step 0 in `track` holds each run's own ratio."""
    sizes = {
        "agentbig": {"agent_radius": 2.0, "distractor_radius": 1.3},
        "distractorbig": {"agent_radius": 1.0, "distractor_radius": 3.0},
    }
    return [
        Condition(
            f"moving-{name}",
            "flat",
            FlatCfg(world=WorldCfg(distractor=True, **radii), log_every=50, track_every=10),
        )
        for name, radii in sizes.items()
    ]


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
    "exp10": ("the shape of the regulariser: a floor under the scale, or a demand for content", exp10),
    "exp11": ("static content that matters: two codes, or a value signal", exp11),
    "exp12": ("a sensor that moves with the agent", exp12),
    "exp13": ("every trap at once: what each ingredient of the recipe removes", exp13),
    "exp14": ("the early race, by intervention on the size of the blobs", exp14),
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
