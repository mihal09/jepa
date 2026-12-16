"""Hierarchical representation prediction (experiment 4).

Several prediction heads read codes from chosen levels of one encoder. Each head has its own
linear read-out of a level, its own horizon and its own predictor, and is trained to predict
its own code `horizon` frames ahead. Giving every head a code of the same width keeps levels
comparable: a wider code would be easier to probe for reasons unrelated to what was learned.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from .device import DeviceInfo, seed_everything
from .losses import SIGReg
from .metrics import RidgeProbe, centred, linear_cka, mlp_probe_r2, rank_stats, sensitivity, static_fraction
from .models import MLP, Encoder
from .train import fit
from .world import Batch, DotWorld, WorldCfg, ingredient_names

Tensor = torch.Tensor

OU_TAUS = (3.0, 12.0, 48.0)  # decorrelation times of the three objects: fast, medium, slow


def _passive_world() -> WorldCfg:
    return WorldCfg(agent=False, T=24, ou_taus=OU_TAUS)


@dataclass(frozen=True)
class HierCfg:
    world: WorldCfg = field(default_factory=_passive_world)
    heads: tuple[tuple[int, int], ...] = ((3, 1),)  # (level 1..3, horizon in frames) per head
    head_weights: tuple[float, ...] = ()  # the lambda_i of the loss; empty = all ones
    dim: int = 64
    width: int = 32
    pred_hidden: int = 256
    anticollapse: str = "ema"  # ema: EMA target encoder with stop-gradient | sigreg: no EMA
    reg_w: float = 0.1
    ema_start: float = 0.99
    use_actions: bool = False  # give each predictor the whole action sequence up to its horizon
    local: bool = False  # no gradient between levels: each level learns from its own heads only
    context: int = 1  # level-3 heads read this many consecutive frames (temporal context)
    # optimisation; steps = 0 leaves the network untrained (the floor)
    steps: int = 6000
    batch: int = 48
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup: int = 300
    grad_clip: float = 1.0
    # evaluation
    probe_train_eps: int = 500  # a multiple of five keeps whole episodes in the probes' held-out part
    probe_test_eps: int = 250
    mlp_probe_steps: int = 1000  # 0 switches the MLP probes off
    raw_probes: bool = True  # also probe the pooled feature maps of each level
    raw_stride: int = 3  # raw probes use every raw_stride-th frame to bound memory
    log_every: int = 200
    track_every: int = 500
    seed: int = 0


def head_names(cfg: HierCfg) -> list[str]:
    return [f"h{i}_L{level}_k{k}" for i, (level, k) in enumerate(cfg.heads)]


class HierModel(nn.Module):
    def __init__(self, cfg: HierCfg, dev: DeviceInfo):
        super().__init__()
        world = cfg.world
        if cfg.anticollapse not in ("ema", "sigreg"):
            raise ValueError(f"unknown anticollapse {cfg.anticollapse!r}")
        if cfg.use_actions and not world.agent:
            raise ValueError("action-conditioned heads need a world with an agent")
        if not cfg.heads or any(level not in (1, 2, 3) or k < 1 for level, k in cfg.heads):
            raise ValueError("heads must be a non-empty tuple of (level in 1..3, horizon >= 1)")
        if cfg.head_weights and len(cfg.head_weights) != len(cfg.heads):
            raise ValueError("head_weights must have one entry per head")
        if cfg.context < 1:
            raise ValueError("context must be at least 1")
        self.cfg, self.dev = cfg, dev
        self.encoder = Encoder(cfg.dim, cfg.width, world.size, head=False)
        # First frame at which each head has a code: a head with temporal context needs
        # context - 1 earlier frames.
        self.t0 = [cfg.context - 1 if level == 3 else 0 for level, _ in cfg.heads]
        if any(world.T - t0 - k < 1 for t0, (_, k) in zip(self.t0, cfg.heads)):
            raise ValueError("episodes are too short for the requested horizons")
        self.proj = nn.ModuleList(
            [
                nn.Linear(self.encoder.level_dims[level - 1] * (cfg.context if level == 3 else 1), cfg.dim)
                for level, _ in cfg.heads
            ]
        )
        self.pred = nn.ModuleList(
            [MLP(cfg.dim + (2 * k if cfg.use_actions else 0), cfg.dim, cfg.pred_hidden) for _, k in cfg.heads]
        )
        self.sigreg = SIGReg() if cfg.anticollapse == "sigreg" else None
        self.t_encoder = self.t_proj = None
        if cfg.anticollapse == "ema":
            self.t_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
            self.t_proj = copy.deepcopy(self.proj).requires_grad_(False)

    # ------------------------------------------------------------------ forward passes

    def codes(self, obs: Tensor, target: bool = False) -> tuple[list[Tensor], list[Tensor]]:
        """obs [B, T, 3, S, S] -> (code of each head [B, T - t0, D], flattened feature maps of
        the three levels [B, T, F_level])."""
        encoder = self.t_encoder if target else self.encoder
        projs = self.t_proj if target else self.proj
        b, t = obs.shape[:2]
        with self.dev.autocast():
            maps = encoder.features(obs.flatten(0, 1), detach_between=self.cfg.local and not target)
        feats = [m.float().flatten(1).view(b, t, -1) for m in maps]
        out = []
        for h, (level, _) in enumerate(self.cfg.heads):
            f = feats[level - 1]
            if self.t0[h]:
                n = self.cfg.context
                f = torch.cat([f[:, i : t - n + 1 + i] for i in range(n)], dim=-1)  # frames j .. j+n-1
            out.append(projs[h](f))
        return out, feats

    def targets(self, obs: Tensor, online: list[Tensor]) -> list[Tensor]:
        """What each head has to predict. With an EMA target the codes come from the slow copy
        of the network and are standardised per sample (as in I-JEPA and data2vec), which puts
        the loss of every level on one scale. Without it, the online codes are their own targets
        and gradients flow into both sides (as in LeWM)."""
        if self.t_encoder is None:
            return online
        with torch.no_grad():
            slow, _ = self.codes(obs, target=True)
        return [F.layer_norm(v, (v.shape[-1],)) for v in slow]

    def predict_head(self, h: int, code: Tensor, actions: Tensor | None) -> Tensor:
        """Predictions from every frame that still has a target `horizon` frames later."""
        k = self.cfg.heads[h][1]
        n = code.shape[1] - k
        inp = code[:, :n]
        if self.cfg.use_actions:
            # Code j belongs to frame t0 + j; reaching frame t0 + j + k takes the k actions
            # t0 + j .. t0 + j + k - 1.
            t0 = self.t0[h]
            window = torch.cat([actions[:, t0 + i : t0 + i + n] for i in range(k)], dim=-1)
            inp = torch.cat([inp, window / self.cfg.world.agent_step], dim=-1)
        return self.pred[h](inp)

    def loss(self, batch: Batch) -> tuple[Tensor, dict[str, Tensor]]:
        cfg = self.cfg
        online, _ = self.codes(batch.obs)
        target = self.targets(batch.obs, online)
        weights = cfg.head_weights or (1.0,) * len(cfg.heads)
        total = online[0].new_zeros(())
        parts: dict[str, Tensor] = {}
        for h, (_, k) in enumerate(cfg.heads):
            head_loss = F.mse_loss(self.predict_head(h, online[h], batch.actions), target[h][:, k:])
            parts[f"pred{h}"] = head_loss
            if self.sigreg is not None:
                parts[f"reg{h}"] = self.sigreg(online[h].transpose(0, 1))
                head_loss = head_loss + cfg.reg_w * parts[f"reg{h}"]
            total = total + weights[h] * head_loss
        return total, parts

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        if self.t_encoder is None:
            return
        pairs = ((self.t_encoder, self.encoder), (self.t_proj, self.proj))
        for slow_net, fast_net in pairs:
            for slow, fast in zip(slow_net.parameters(), fast_net.parameters()):
                slow.lerp_(fast, 1.0 - momentum)

    def pooled(self, feats: list[Tensor]) -> list[Tensor]:
        """Feature maps average-pooled to 4x4 and flattened: a manageable view of a whole level."""
        out = []
        size = self.cfg.world.size
        for f, channels, stride in zip(feats, self.encoder.level_channels, (2, 4, 8)):
            b, t, _ = f.shape
            side = size // stride
            maps = f.reshape(b * t, channels, side, side)
            if side > 4:
                maps = F.avg_pool2d(maps, side // 4)
            out.append(maps.flatten(1).view(b, t, -1))
        return out


# ---------------------------------------------------------------------- evaluation


@torch.no_grad()
def _collect(model: HierModel, world: DotWorld, episodes: int, chunk: int = 64) -> dict:
    cfg = model.cfg
    n_heads = len(cfg.heads)
    codes: list[list[Tensor]] = [[] for _ in range(n_heads)]
    targets: list[list[Tensor]] = [[] for _ in range(n_heads)]
    preds: list[list[Tensor]] = [[] for _ in range(n_heads)]
    raw: list[list[Tensor]] = [[] for _ in range(3)]
    bgs: list[Tensor] = []
    factors: dict[str, list[Tensor]] = {}
    for start in range(0, episodes, chunk):
        batch = world.sample(min(chunk, episodes - start))
        online, feats = model.codes(batch.obs)
        target = model.targets(batch.obs, online)
        for h in range(n_heads):
            codes[h].append(online[h].cpu())
            targets[h].append(target[h].cpu())
            preds[h].append(model.predict_head(h, online[h], batch.actions).cpu())
        if cfg.raw_probes:
            for level, f in enumerate(model.pooled(feats)):
                raw[level].append(f[:, :: cfg.raw_stride].cpu())
        if batch.bg_code is not None:
            bgs.append(batch.bg_code.cpu())
        for name, value in batch.factors.items():
            factors.setdefault(name, []).append(value.cpu())
    return {
        "codes": [torch.cat(c) for c in codes],
        "targets": [torch.cat(c) for c in targets],
        "preds": [torch.cat(c) for c in preds],
        "raw": [torch.cat(r) for r in raw] if cfg.raw_probes else None,
        "bg_code": torch.cat(bgs) if bgs else None,
        "factors": {name: torch.cat(values) for name, values in factors.items()},
    }


def _flat(tensors: dict[str, Tensor]) -> dict[str, Tensor]:
    return {name: value.flatten(0, 1) for name, value in tensors.items()}


@torch.no_grad()
def _sensitivity(model: HierModel, world: DotWorld, episodes: int, chunk: int = 64) -> list[dict[str, float]]:
    """For every head, the share of its code's variance owed to each ingredient of the frame:
    encode fresh episodes as they are and with one ingredient exchanged between episodes
    (metrics.sensitivity)."""
    names = ingredient_names(world.cfg)
    n_heads = len(model.cfg.heads)
    plain: list[list[Tensor]] = [[] for _ in range(n_heads)]
    moved: dict[str, list[list[Tensor]]] = {name: [[] for _ in range(n_heads)] for name in names}
    for start in range(0, episodes, chunk):
        n = min(chunk, episodes - start)
        if n < 2:  # an exchange needs a neighbouring episode
            break
        batch = world.sample(n)
        for h, code in enumerate(model.codes(batch.obs)[0]):
            plain[h].append(code.cpu())
        for name in names:
            for h, code in enumerate(model.codes(world.swapped(batch, name))[0]):
                moved[name][h].append(code.cpu())
    if not plain[0]:
        return [{} for _ in range(n_heads)]
    return [
        {name: sensitivity(torch.cat(plain[h]), torch.cat(moved[name][h])) for name in names} for h in range(n_heads)
    ]


@torch.no_grad()
def evaluate_hier(model: HierModel, cfg: HierCfg, dev: DeviceInfo) -> dict:
    tr = _collect(model, DotWorld(cfg.world, dev.device, cfg.seed + 1_000_003), cfg.probe_train_eps)
    te = _collect(model, DotWorld(cfg.world, dev.device, cfg.seed + 2_000_003), cfg.probe_test_eps)
    sens_world = DotWorld(cfg.world, dev.device, cfg.seed + 4_000_003)
    sens = _sensitivity(model, sens_world, min(cfg.probe_test_eps, 256))
    names = head_names(cfg)
    out: dict = {"heads": {}}

    for h, (_, k) in enumerate(cfg.heads):
        t0 = model.t0[h]
        u_tr, u_te = tr["codes"][h], te["codes"][h]  # [E, T - t0, D]
        v_tr, v_te = tr["targets"][h], te["targets"][h]
        p_te = te["preds"][h]  # [E, n, D]: predictions of the code k frames after each anchor
        n = p_te.shape[1]
        f_tr = {name: f[:, t0:] for name, f in tr["factors"].items()}
        f_te = {name: f[:, t0:] for name, f in te["factors"].items()}
        x_tr, x_te = u_tr.flatten(0, 1), u_te.flatten(0, 1)

        res: dict = dict(rank_stats(x_te))
        res["static_frac"] = static_fraction(u_te)
        res["sens"] = sens[h]
        res["lin_r2"] = RidgeProbe().fit(x_tr, _flat(f_tr)).r2(x_te, _flat(f_te))
        # The same read-out for movement within an episode: codes and positions both have their
        # episode means removed. A slow object hardly moves within an episode, so lin_r2 mostly
        # says where it is in the episode as a whole; this one says whether its motion is followed.
        moving = [name for name in f_tr if name != "wall"]
        within = RidgeProbe().fit(centred(u_tr).flatten(0, 1), _flat({name: centred(f_tr[name]) for name in moving}))
        res["within_r2"] = within.r2(centred(u_te).flatten(0, 1), _flat({name: centred(f_te[name]) for name in moving}))
        if cfg.mlp_probe_steps > 0:
            res["mlp_r2"] = {
                name: mlp_probe_r2(x_tr, f_tr[name].flatten(0, 1), x_te, f_te[name].flatten(0, 1), dev.device,
                                   cfg.mlp_probe_steps)
                for name in f_tr
            }

        # Is the predictor better than assuming that nothing changes? Low layers barely change
        # over a short horizon, so a small error alone says little.
        pred_err = float((p_te - v_te[:, k:]).square().mean())
        copy_err = float((v_te[:, :n] - v_te[:, k:]).square().mean())
        res["pred_err"], res["copy_err"] = pred_err, copy_err
        res["copy_skill"] = 1.0 - pred_err / copy_err if copy_err > 1e-12 else float("nan")

        # Prediction quality in a space shared by all models: read the true factors off the
        # predicted codes with a probe fitted on real target codes, and score against the truth
        # k frames later. Latent error itself is not comparable (a collapsed model scores zero).
        t_probe = RidgeProbe().fit(v_tr.flatten(0, 1), _flat(f_tr))
        future = {name: f[:, k:].flatten(0, 1) for name, f in f_te.items()}
        res["future_r2"] = t_probe.r2(p_te.flatten(0, 1), future)
        res["future_r2_copy"] = t_probe.r2(v_te[:, :n].flatten(0, 1), future)

        if tr["bg_code"] is not None:
            bg_probe = RidgeProbe().fit(tr["bg_code"], {"z": u_tr.mean(1)})
            res["bg_explains_z"] = bg_probe.r2(te["bg_code"], {"z": u_te.mean(1)})["z"]
        out["heads"][names[h]] = res

    # How different are the heads' codes from one another (1 = the same up to a rotation)?
    first = max(model.t0)
    aligned = [te["codes"][h][:, first - model.t0[h] :].flatten(0, 1) for h in range(len(names))]
    out["cka"] = {
        f"{names[a]}_vs_{names[b]}": linear_cka(aligned[a], aligned[b])
        for a in range(len(names))
        for b in range(a + 1, len(names))
    }

    if cfg.raw_probes:
        # What each level of the backbone holds regardless of the heads. The levels differ in
        # width (pooled to 4x4: 16 x channels), so compare one level across conditions rather
        # than levels with each other.
        f_tr = _flat({name: f[:, :: cfg.raw_stride] for name, f in tr["factors"].items()})
        f_te = _flat({name: f[:, :: cfg.raw_stride] for name, f in te["factors"].items()})
        out["levels"] = {}
        for level in range(3):
            x_tr, x_te = tr["raw"][level].flatten(0, 1), te["raw"][level].flatten(0, 1)
            res = dict(rank_stats(x_te))
            res["lin_r2"] = RidgeProbe().fit(x_tr, f_tr).r2(x_te, f_te)
            out["levels"][f"L{level + 1}"] = res
    return out


# ---------------------------------------------------------------------- one run


def run_hier(cfg: HierCfg, dev: DeviceInfo, log: Callable[[str], None] | None = None) -> dict:
    seed_everything(cfg.seed)
    # The data stream gets a seed of its own: seeded like the global generator, it would repeat
    # the random numbers that initialise the network.
    world = DotWorld(cfg.world, dev.device, cfg.seed + 5_000_003)
    model = HierModel(cfg, dev).to(dev.device)

    track_batch = DotWorld(cfg.world, dev.device, cfg.seed + 7_000_003).sample(64)
    names = head_names(cfg)
    track: list[dict] = []

    def tracker(step: int) -> None:
        with torch.no_grad():
            codes, _ = model.codes(track_batch.obs)
        row = {name: rank_stats(code.flatten(0, 1))["rankme"] for name, code in zip(names, codes)}
        track.append({"step": step, **row})
        if log is not None:
            log(f"step {step}: rankme " + ", ".join(f"{name} {value:.2f}" for name, value in row.items()))

    started = time.time()
    params = [p for p in model.parameters() if p.requires_grad]
    history, diverged = fit(model, world, params, cfg.steps, cfg, model.loss, tracker, log)
    dev.synchronize()
    train_seconds = time.time() - started
    metrics: dict = {}
    if not diverged:
        if log is not None:
            log(f"training took {train_seconds:.0f} s; evaluating")
        with dev.exact() as exact:  # measurements never use reduced precision
            model.dev = exact
            metrics = evaluate_hier(model, cfg, exact)

    return {
        "kind": "hier",
        "config": asdict(cfg),
        "device": dev.describe(),
        "train_seconds": train_seconds,
        "diverged": diverged,
        "metrics": metrics,
        "track": track,
        "history": history,
    }
