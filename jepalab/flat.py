"""Flat JEPA world model (every experiment but 4, 5 and 9) and its controls.

One embedding per frame (or, with `context`, per pair of consecutive frames); a predictor maps
the embedding of frame t (and, if given, the action) to the embedding of frame t+1.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .compat import LATER_FIELDS
from .device import DeviceInfo, seed_everything
from .losses import Regularizer, gaussian_nll, ridge_residual, split_parts, temporal_discrimination
from .metrics import RidgeProbe, centred, mlp_probe_r2, rank_stats, sensitivity, settled_step, static_fraction
from .models import MLP, Decoder, Encoder, Predictor, PredOut, Receptor
from .planning import evaluate_planning, plan_ranking
from .replay import Replay, StoredEpisodes
from .train import fit
from .world import Batch, DotWorld, WorldCfg, factor_names, ingredient_names

Tensor = torch.Tensor

OBJECTIVES = ("jepa", "supervised", "autoencoder", "random")
SUPERVISED_SCALE = 4.0  # positions lie in [0, 1]; this brings the regression targets to O(1)


@dataclass(frozen=True)
class FlatCfg:
    world: WorldCfg = field(default_factory=WorldCfg)
    # "jepa" is the method under test. The other objectives are controls, in which the encoder is
    # shaped by its own loss and the predictor learns on top of it without sending gradients
    # back: "supervised" regresses the true positions (the ceiling), "autoencoder" reconstructs
    # the frame, "random" leaves the encoder untrained (the floor). Controls ignore the
    # regulariser, the anchors and their timing, the target network, adapt_repr and the
    # post-hoc phase.
    objective: str = "jepa"
    # model
    dim: int = 64
    width: int = 32
    pred_kind: str = "det"  # det | hetero | latent
    pred_hidden: int = 512
    pred_residual: bool = True
    latent_dim: int = 8
    use_actions: bool = True
    # How many frames the encoder sees at once. With 2, the code of time t is computed from frames
    # t-1 and t, so it can hold velocities. An episode of T frames then has T-1 codes, from t = 1.
    context: int = 1
    # prediction loss
    onestep_w: float = 1.0  # one step ahead from every true embedding
    rollout_w: float = 1.0  # open-loop rollout from the first frame over the whole episode
    nll_beta: float = 0.0  # beta-NLL exponent of the heteroscedastic predictor; 0 = plain NLL
    kl_w: float = 0.01  # weight of the KL term of the latent-variable predictor
    # anti-collapse
    reg_kind: str = "sigreg"  # none | sigreg | vicreg | visreg
    reg_mode: str = "batch"  # batch | flat | time | centered | mixed | split
    reg_mix: float = 0.5  # mixed only: weight of the centered term; the batch term gets the rest
    reg_w: float = 0.1
    # The regulariser's weight grows linearly from 0 to reg_w over this many steps; 0 = reg_w at once.
    reg_ramp: int = 0
    # VICReg: weight of its variance term. VISReg: weight of the whole term; times reg_w that is 1.6
    # against a prediction loss of weight 1, close to the ratio 0.6 : 0.4 its authors start from.
    var_w: float = 16.0
    cov_w: float = 8.0  # VICReg only
    adapt_repr: bool = False  # subtract each episode's temporal mean from the representation itself
    target: str = "online"  # online (gradients on both sides) | stopgrad | ema
    ema_start: float = 0.99
    # anchors: losses whose targets the encoder cannot rewrite
    idm_w: float = 0.0  # inverse dynamics: the action from two consecutive embeddings
    # How the action is read:
    #   pair   a small network sees both embeddings side by side
    #   delta  a small network sees their difference only (Delta-JEPA, arXiv 2606.31232)
    #   ridge  no network: the best linear read-out of the difference, solved anew for every batch
    #          (losses.ridge_residual); idm_noise is the noise it has to read through
    idm_kind: str = "pair"
    idm_span: int = 1  # the embeddings lie this many steps apart; every action in between is read
    idm_noise: float = 0.1
    reward_w: float = 0.0
    # Touch: from the embedding and the action, will the wall stop the agent? Stops are rare (3-4 %
    # of the steps), so stops and free steps count half each.
    touch_w: float = 0.0
    receptor_w: float = 0.0  # regression onto a frozen random projection of the frame
    tdisc_w: float = 0.0  # temporal discrimination (adjacent or distant frames)
    tdisc_gap: int = 4
    reward_scale: float = 5.0
    # when the anchors act. prime_steps > 0 puts a priming phase before the run proper, in which
    # the anchors alone train the encoder. The run proper then starts from that encoder with a
    # fresh optimiser and schedule, so it is an ordinary run from another starting point.
    prime_steps: int = 0
    prime_only: bool = False  # the anchors act in the priming phase and not in the run proper
    # The background of the world that priming takes place in: same | none | static | changing.
    prime_background: str = "same"
    # A phase of this many steps, after any priming and before the run proper, in which the
    # predictor alone learns, on the embeddings of an encoder that stands still.
    pred_first: int = 0
    # Step of the run proper at which the anchors join, at full weight. The optimiser starts
    # afresh there (empty moment estimates, a new warm-up), so the anchors meet what they meet at
    # the start of a run, only with a network that has settled. Up to that step the run is the
    # run without anchors. Without any anchor only the restart is left, which makes a control.
    anchor_start: int = 0
    # post-hoc arm: learn the encoder from passive video, freeze it, then fit an action predictor
    posthoc: bool = False
    posthoc_steps: int = 3000
    # training data
    train_episodes: int = 0  # 0: every episode is new; N > 0: N episodes, used again and again
    # The share of each batch taken from recent episodes that the model predicted badly: from the
    # `replay_top` share, by largest one-step error, of the last `replay_pool` episodes.
    replay: float = 0.0
    replay_pool: int = 2048
    replay_top: float = 0.25
    # optimisation
    steps: int = 6000
    batch: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup: int = 300
    grad_clip: float = 1.0
    # evaluation
    probe_train_eps: int = 1000  # a multiple of five keeps whole episodes in the probes' held-out part
    probe_test_eps: int = 500
    mlp_probe_steps: int = 1500  # 0 switches the MLP probes off
    plan: bool = True
    plan_episodes: int = 64
    log_every: int = 200
    track_every: int = 500
    # randomness. `seed` draws the initial weights and, unless the two below say otherwise,
    # everything else that is random in a run. -1 leaves a stream tied to `seed`.
    seed: int = 0
    data_seed: int = -1  # the stream of training episodes
    # What training draws from the global generator once the network exists: SIGReg's directions
    # above all, also a latent predictor's noise and a post-hoc predictor's initial weights.
    noise_seed: int = -1


# Results made before these fields existed are read as if they held the defaults (see compat.py).
_drift = {name: value for name, value in LATER_FIELDS["flat"].items() if getattr(FlatCfg, name) != value}
if _drift:
    raise RuntimeError(f"compat.LATER_FIELDS and the defaults of FlatCfg disagree on {sorted(_drift)}")


class FlatModel(nn.Module):
    def __init__(self, cfg: FlatCfg, dev: DeviceInfo):
        super().__init__()
        if cfg.objective not in OBJECTIVES:
            raise ValueError(f"unknown objective {cfg.objective!r}")
        if cfg.target not in ("online", "stopgrad", "ema"):
            raise ValueError(f"unknown target {cfg.target!r}")
        world = cfg.world
        if (cfg.use_actions or cfg.posthoc or cfg.idm_w > 0 or cfg.reward_w > 0) and not world.agent:
            raise ValueError("actions, inverse dynamics and the reward head need a world with an agent")
        if cfg.touch_w > 0 and not world.walls:
            raise ValueError("touch needs a wall")
        if cfg.context not in (1, 2) or world.T <= cfg.context:
            raise ValueError("the encoder sees 1 or 2 frames, and an episode has to be longer than that")
        if cfg.idm_kind not in ("pair", "delta", "ridge"):
            raise ValueError(f"unknown kind of inverse dynamics {cfg.idm_kind!r}")
        if not 1 <= cfg.idm_span <= world.T - cfg.context:
            raise ValueError("idm_span must be at least 1 and fit into an episode")
        if cfg.idm_kind == "ridge" and cfg.idm_noise <= 0:
            raise ValueError("the ridge read-out needs idm_noise > 0")
        if cfg.onestep_w <= 0 and cfg.rollout_w <= 0:
            raise ValueError("onestep_w and rollout_w cannot both be zero: the predictor would have no loss")
        self.cfg, self.dev = cfg, dev
        jepa = cfg.objective == "jepa"
        if jepa:
            if min(cfg.prime_steps, cfg.anchor_start, cfg.pred_first, cfg.reg_ramp) < 0:
                raise ValueError("prime_steps, anchor_start, pred_first and reg_ramp cannot be negative")
            if cfg.pred_first > 0 and cfg.pred_kind != "det":
                raise ValueError("pred_first is written for the deterministic predictor")
            if cfg.prime_background != "same" and cfg.prime_steps <= 0:
                raise ValueError("prime_background needs a priming phase (prime_steps > 0)")
            if cfg.replay > 0 and cfg.onestep_w <= 0:
                raise ValueError("replay ranks episodes by the one-step error, so onestep_w must be positive")
            anchors = (cfg.idm_w, cfg.reward_w, cfg.receptor_w, cfg.tdisc_w, cfg.touch_w)
            if cfg.prime_steps > 0 and max(anchors) <= 0:
                raise ValueError("a priming phase needs an anchor: nothing else trains in it")
            if cfg.prime_only and cfg.prime_steps <= 0:
                raise ValueError("prime_only needs a priming phase (prime_steps > 0)")
            if 0 < cfg.steps <= cfg.anchor_start:
                raise ValueError("anchor_start must be smaller than the number of training steps")
        self.prime_steps = cfg.prime_steps if jepa else 0
        self.anchor_start = cfg.anchor_start if jepa else 0
        self.pred_first = cfg.pred_first if jepa else 0
        self.replay = cfg.replay if jepa else 0.0
        self.surprise: Tensor | None = None  # with replay: the last batch's largest one-step errors, [B]
        self.step = 0  # the training step whose loss is being computed; `fit` keeps it current
        self.posthoc = jepa and cfg.posthoc
        self.adapt = jepa and cfg.adapt_repr
        self.normalise = jepa and cfg.target == "ema"
        # In the post-hoc arm the encoder first learns from passive video.
        self.use_actions = cfg.use_actions and not self.posthoc
        self.factor_names = factor_names(world)

        self.encoder = Encoder(cfg.dim, cfg.width, world.size, frames=cfg.context)
        if cfg.objective == "random":
            self.encoder.requires_grad_(False)
        self.predictor = self._new_predictor(cfg.pred_kind if jepa else "det")
        self.reg = Regularizer(cfg.reg_kind if jepa else "none", cfg.reg_mode, cfg.var_w, cfg.cov_w, cfg.reg_mix)
        self.has_idm = jepa and cfg.idm_w > 0
        idm_in = cfg.dim * (2 if cfg.idm_kind == "pair" else 1)
        self.idm = MLP(idm_in, 2 * cfg.idm_span, 256) if self.has_idm and cfg.idm_kind != "ridge" else None
        self.reward_head = MLP(cfg.dim, 1, 256) if jepa and cfg.reward_w > 0 else None
        self.receptor = Receptor(world.size) if jepa and cfg.receptor_w > 0 else None
        self.receptor_head = MLP(cfg.dim, Receptor.OUT_DIM, 256) if jepa and cfg.receptor_w > 0 else None
        self.tdisc = MLP(2 * cfg.dim, 1, 256) if jepa and cfg.tdisc_w > 0 else None
        self.touch = MLP(cfg.dim + 2, 1, 256) if jepa and cfg.touch_w > 0 else None
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False) if self.normalise else None
        self.sup_head = nn.Linear(cfg.dim, 2 * len(self.factor_names)) if cfg.objective == "supervised" else None
        self.decoder = Decoder(cfg.dim, cfg.width, world.size) if cfg.objective == "autoencoder" else None

    def _new_predictor(self, kind: str) -> Predictor:
        cfg = self.cfg
        act_dim = 2 if self.use_actions else 0
        return Predictor(cfg.dim, act_dim, kind, cfg.pred_hidden, cfg.latent_dim, cfg.pred_residual)

    # ------------------------------------------------------------------ forward passes

    def embed(self, frames: Tensor, encoder: nn.Module | None = None) -> Tensor:
        """frames [N, 3 * context, S, S] -> embeddings [N, D] in float32."""
        net = self.encoder if encoder is None else encoder
        with self.dev.autocast():
            top = net.features(frames)[-1]
        # The linear read-out always runs in float32: a half-precision output could not resolve
        # the small differences between the embeddings of a nearly collapsed model.
        z = net.head(top.float().flatten(1))
        if self.normalise:
            # EMA targets are layer-normalised as in I-JEPA. Normalising the online side as well
            # keeps predictions and inputs in one space, so that rollouts remain meaningful.
            z = F.layer_norm(z, (z.shape[-1],))
        return z

    def encode(self, obs: Tensor, encoder: nn.Module | None = None) -> Tensor:
        """obs [B, T, 3, S, S] -> [B, T - context + 1, D], one embedding per time from
        t = context - 1 on (see `aligned`)."""
        if self.cfg.context == 2:
            obs = torch.cat([obs[:, :-1], obs[:, 1:]], dim=2)  # the earlier frame first
        b, t = obs.shape[:2]
        z = self.embed(obs.flatten(0, 1), encoder).view(b, t, -1)
        if self.adapt:
            z = z - z.mean(dim=1, keepdim=True)
        return z

    def aligned(self, batch: Batch) -> Batch:
        """The batch from the first time that has an embedding. With one frame of context that is
        the batch as it is."""
        skip = self.cfg.context - 1
        if skip == 0:
            return batch

        def cut(x: Tensor | None) -> Tensor | None:
            return None if x is None else x[:, skip:]

        return replace(
            batch, obs=cut(batch.obs), actions=cut(batch.actions), reward=cut(batch.reward), bg=cut(batch.bg),
            stopped=cut(batch.stopped), factors={name: cut(value) for name, value in batch.factors.items()},
        )

    def predict(self, z: Tensor, actions: Tensor | None = None, z_next: Tensor | None = None) -> PredOut:
        """One latent step. `actions` are in world units; a passive predictor ignores them."""
        a = actions / self.cfg.world.agent_step if self.use_actions else None
        return self.predictor(z, a, z_next)

    def step_latent(self, z: Tensor, actions: Tensor) -> Tensor:
        return self.predict(z, actions).mean

    def set_step(self, step: int) -> None:
        self.step = step

    def _reg_weight(self) -> float:
        ramp = self.cfg.reg_ramp
        return self.cfg.reg_w * (min(1.0, self.step / ramp) if ramp > 0 else 1.0)

    def _anchors_active(self) -> bool:
        """Whether the anchors count at the current step of the run proper: not if they act in
        the priming phase only, and not before anchor_start."""
        return not self.cfg.prime_only and self.step >= self.anchor_start

    # ------------------------------------------------------------------ losses

    def _rollout_loss(self, z0: Tensor, actions: Tensor | None, target: Tensor) -> Tensor:
        z, total = z0, z0.new_zeros(())
        steps = target.shape[1] - 1
        for t in range(steps):
            z = self.predict(z, None if actions is None else actions[:, t]).mean
            total = total + F.mse_loss(z, target[:, t + 1])
        return total / steps

    def loss(self, batch: Batch) -> tuple[Tensor, dict[str, Tensor]]:
        cfg = self.cfg
        obs = batch.obs
        z, batch = self.encode(obs), self.aligned(batch)
        if cfg.objective != "jepa":
            return self._control_loss(batch, z)
        if cfg.target == "online":
            target = z
        elif cfg.target == "stopgrad":
            target = z.detach()
        else:
            with torch.no_grad():
                target = self.encode(obs, self.target_encoder)
        actions = batch.actions if self.use_actions else None
        parts: dict[str, Tensor] = {}
        total = z.new_zeros(())

        if cfg.onestep_w > 0:
            out = self.predict(z[:, :-1], actions, target[:, 1:] if cfg.pred_kind == "latent" else None)
            if out.logvar is None:
                parts["pred"] = F.mse_loss(out.mean, target[:, 1:])
            else:
                parts["pred"] = gaussian_nll(out.mean, out.logvar, target[:, 1:], cfg.nll_beta)
            total = total + cfg.onestep_w * parts["pred"]
            if self.replay > 0:
                self.surprise = (out.mean - target[:, 1:]).detach().square().mean(dim=-1).amax(dim=1)
            if out.kl is not None:
                parts["kl"] = out.kl.mean()
                total = total + cfg.kl_w * parts["kl"]
        if cfg.rollout_w > 0:
            parts["rollout"] = self._rollout_loss(z[:, 0], actions, target)
            total = total + cfg.rollout_w * parts["rollout"]
        if self.reg.kind != "none":
            parts["reg"] = self.reg(z)
            total = total + self._reg_weight() * parts["reg"]
        total = self._add_anchors(batch, z, total, parts, self._anchors_active())
        return total, parts

    def _add_anchors(self, batch: Batch, z: Tensor, total: Tensor, parts: dict[str, Tensor], active: bool) -> Tensor:
        """`total` plus every anchor times its weight, if the anchors are active. Their values go
        into `parts` either way, so the history shows them for every step of a run. Inactive
        anchors are left out of the loss altogether: their heads then get no gradient at all,
        and the optimiser leaves them alone (no update, no weight decay)."""
        cfg = self.cfg
        if self.has_idm:
            parts["idm"] = self._idm_loss(z, batch.actions / cfg.world.agent_step)
            if active:
                total = total + cfg.idm_w * parts["idm"]
        if self.reward_head is not None:
            parts["reward"] = F.mse_loss(self.reward_head(z).squeeze(-1), cfg.reward_scale * batch.reward)
            if active:
                total = total + cfg.reward_w * parts["reward"]
        if self.receptor is not None:
            seen = self.receptor(batch.obs.flatten(0, 1)).view(z.shape[0], z.shape[1], -1)
            parts["receptor"] = F.mse_loss(self.receptor_head(z), seen)
            if active:
                total = total + cfg.receptor_w * parts["receptor"]
        if self.tdisc is not None:
            parts["tdisc"] = temporal_discrimination(self.tdisc, z, cfg.tdisc_gap)
            if active:
                total = total + cfg.tdisc_w * parts["tdisc"]
        if self.touch is not None:
            guess = self.touch(torch.cat([z[:, :-1], batch.actions / cfg.world.agent_step], dim=-1)).squeeze(-1)
            stopped = batch.stopped.float()
            each = F.binary_cross_entropy_with_logits(guess, stopped, reduction="none")
            on_stops = (each * stopped).sum() / stopped.sum().clamp_min(1.0)
            on_free = (each * (1.0 - stopped)).sum() / (1.0 - stopped).sum().clamp_min(1.0)
            parts["touch"] = 0.5 * (on_stops + on_free)
            if active:
                total = total + cfg.touch_w * parts["touch"]
        return total

    def _idm_loss(self, z: Tensor, actions: Tensor) -> Tensor:
        """Inverse dynamics: mean squared error of the actions between two embeddings `idm_span`
        steps apart, in units in which an action component lies in [-1, 1]. 1/3 is the value for
        an embedding that says nothing about them."""
        span = self.cfg.idm_span
        steps = z.shape[1] - span
        before, after = z[:, :steps], z[:, span:]
        between = torch.cat([actions[:, i : i + steps] for i in range(span)], dim=-1)  # [B, steps, 2 * span]
        if self.cfg.idm_kind == "pair":
            return F.mse_loss(self.idm(torch.cat([before, after], dim=-1)), between)
        if self.cfg.idm_kind == "delta":
            return F.mse_loss(self.idm(after - before), between)
        return ridge_residual((after - before).flatten(0, 1), between.flatten(0, 1), self.cfg.idm_noise)

    def prime_loss(self, batch: Batch) -> tuple[Tensor, dict[str, Tensor]]:
        """The priming phase: the anchors alone, at their weights, shape the encoder."""
        z, batch = self.encode(batch.obs), self.aligned(batch)
        parts: dict[str, Tensor] = {}
        total = self._add_anchors(batch, z, z.new_zeros(()), parts, True)
        return total, parts

    def pred_first_loss(self, batch: Batch) -> tuple[Tensor, dict[str, Tensor]]:
        """The phase before the run proper in which only the predictor learns."""
        with torch.no_grad():
            z = self.encode(batch.obs)
        return self._predictor_loss(z, self.aligned(batch).actions if self.use_actions else None)

    def _predictor_loss(self, z: Tensor, actions: Tensor | None) -> tuple[Tensor, dict[str, Tensor]]:
        """The prediction losses, weighted as in the main objective, for a predictor that learns
        on embeddings it cannot change."""
        cfg = self.cfg
        parts: dict[str, Tensor] = {}
        total = z.new_zeros(())
        if cfg.onestep_w > 0:
            parts["pred"] = F.mse_loss(self.predict(z[:, :-1], actions).mean, z[:, 1:])
            total = total + cfg.onestep_w * parts["pred"]
        if cfg.rollout_w > 0:
            parts["rollout"] = self._rollout_loss(z[:, 0], actions, z)
            total = total + cfg.rollout_w * parts["rollout"]
        return total, parts

    def _control_loss(self, batch: Batch, z: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Controls: the encoder's own objective, plus a predictor fitted on detached embeddings."""
        parts: dict[str, Tensor] = {}
        total = z.new_zeros(())
        if self.sup_head is not None:
            truth = torch.cat([batch.factors[name] for name in self.factor_names], dim=-1)
            parts["supervised"] = F.mse_loss(self.sup_head(z), SUPERVISED_SCALE * (truth - 0.5))
            total = total + parts["supervised"]
        if self.decoder is not None:
            with self.dev.autocast():
                recon = self.decoder(z.flatten(0, 1))
            parts["recon"] = F.mse_loss(recon.float(), batch.obs.flatten(0, 1))
            total = total + parts["recon"]
        pred_total, pred_parts = self._predictor_loss(z.detach(), batch.actions if self.use_actions else None)
        return total + pred_total, {**parts, **pred_parts}

    def start_posthoc(self) -> list[Tensor]:
        """Freeze the encoder and attach a fresh action-conditioned predictor (the V-JEPA 2-AC
        recipe). Returns the parameters that remain trainable."""
        self.encoder.requires_grad_(False)
        self.use_actions = True
        self.predictor = self._new_predictor("det").to(self.dev.device)
        return list(self.predictor.parameters())

    def posthoc_loss(self, batch: Batch) -> tuple[Tensor, dict[str, Tensor]]:
        with torch.no_grad():
            z = self.encode(batch.obs)
        return self._predictor_loss(z, self.aligned(batch).actions)

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        if self.target_encoder is None:
            return
        for slow, fast in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            slow.lerp_(fast, 1.0 - momentum)

    @torch.no_grad()
    def sync_target(self) -> None:
        """Make the target network a copy of the encoder, which is what it is when a run starts."""
        if self.target_encoder is not None:
            self.target_encoder.load_state_dict(self.encoder.state_dict())


# ---------------------------------------------------------------------- evaluation


def code_parts(cfg: FlatCfg) -> dict[str, slice]:
    """The codes that a run regularises separately inside one embedding (reg_mode "split"),
    by name; empty for every other run."""
    if cfg.objective == "jepa" and cfg.reg_kind != "none" and cfg.reg_mode == "split":
        return split_parts(cfg.dim)
    return {}


@torch.no_grad()
def _collect(model: FlatModel, world: DotWorld, episodes: int, chunk: int = 128) -> dict:
    """Embeddings and ground truth of freshly sampled episodes, on the CPU."""
    zs, acts, bgs = [], [], []
    factors: dict[str, list[Tensor]] = {}
    for start in range(0, episodes, chunk):
        batch = world.sample(min(chunk, episodes - start))
        zs.append(model.encode(batch.obs).cpu())
        batch = model.aligned(batch)
        if batch.actions is not None:
            acts.append(batch.actions.cpu())
        if batch.bg_code is not None:
            bgs.append(batch.bg_code.cpu())
        for name, value in batch.factors.items():
            factors.setdefault(name, []).append(value.cpu())
    return {
        "z": torch.cat(zs),
        "actions": torch.cat(acts) if acts else None,
        "bg_code": torch.cat(bgs) if bgs else None,
        "factors": {name: torch.cat(values) for name, values in factors.items()},
    }


@torch.no_grad()
def _sensitivity(model: FlatModel, world: DotWorld, episodes: int, chunk: int = 128,
                 parts: dict[str, slice] | None = None) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Share of the embedding's variance owed to each ingredient of the frame: embed fresh
    episodes as they are and with one ingredient exchanged between episodes (metrics.sensitivity).
    Returns the shares for the whole embedding and, for each of `parts`, the shares within it."""
    names = ingredient_names(world.cfg)
    plain: list[Tensor] = []
    moved: dict[str, list[Tensor]] = {name: [] for name in names}
    for start in range(0, episodes, chunk):
        n = min(chunk, episodes - start)
        if n < 2:  # an exchange needs a neighbouring episode
            break
        batch = world.sample(n)
        plain.append(model.encode(batch.obs).cpu())
        for name in names:
            moved[name].append(model.encode(world.swapped(batch, name)).cpu())
    if not plain:
        return {}, {}
    z = torch.cat(plain)
    swapped = {name: torch.cat(chunks) for name, chunks in moved.items()}
    whole = {name: sensitivity(z, other) for name, other in swapped.items()}
    within = {
        part: {name: sensitivity(z[..., dims], other[..., dims]) for name, other in swapped.items()}
        for part, dims in (parts or {}).items()
    }
    return whole, within


@torch.no_grad()
def _wall_skill(step_fn: Callable[[Tensor, Tensor], Tensor], reader: RidgeProbe, data: dict, margin: float,
                device: torch.device) -> dict[str, float]:
    """Does the predictor know that the wall stops the agent?

    For every step of the test episodes, the next embedding is predicted from the true one and
    the action, and the agent's x position is read off both with the linear probe. The
    difference of the two read-outs is the move the model expects. It is compared with the move
    the action asks for (the border of the arena taken into account, the wall not):

      free_pass   over the steps the wall did not stop: the share of the asked-for move that the
                  model expects (a regression slope). 1 when prediction and read-out are right.
      wall_pass   the same share over the steps at which the wall stopped the agent, where the
                  true move is zero: 1 for a model that walks through walls, 0 for one that
                  sees every stop coming.
      wall_skill  1 - wall_pass / free_pass. NaN when the expected moves do not follow the
                  agent in the first place (free_pass below 0.5): then there is nothing to stop.

    `wall_blocked_frac` is the share of steps that the wall stopped.
    """
    agent, actions = data["factors"]["agent"], data["actions"]  # [E, T, 2], [E, T-1, 2], on the CPU
    here, after = agent[:, :-1, 0], agent[:, 1:, 0]
    free = (here + actions[..., 0]).clamp(margin, 1.0 - margin)  # where the agent would be without the wall
    stopped = (after - free).abs() > 1e-6
    out = {"wall_blocked_frac": float(stopped.float().mean())}
    if not bool(stopped.any()) or bool(stopped.all()):
        return out
    z = data["z"][:, :-1].flatten(0, 1).to(device)
    ahead = step_fn(z, actions.flatten(0, 1).to(device))
    expected = (reader.predict(ahead, "agent")[:, 0] - reader.predict(z, "agent")[:, 0]).view(stopped.shape)
    asked = (free - here).double()

    def share(where: Tensor) -> float:
        return float((expected[where] * asked[where]).sum() / asked[where].square().sum())

    out["free_pass"], out["wall_pass"] = share(~stopped), share(stopped)
    out["wall_skill"] = 1.0 - out["wall_pass"] / out["free_pass"] if out["free_pass"] > 0.5 else float("nan")
    return out


@torch.no_grad()
def evaluate_flat(model: FlatModel, cfg: FlatCfg, dev: DeviceInfo) -> dict:
    """Probe the trained model on episodes it has never seen. The probes are fitted on one set
    of episodes and scored on another."""
    tr = _collect(model, DotWorld(cfg.world, dev.device, cfg.seed + 1_000_003), cfg.probe_train_eps)
    te = _collect(model, DotWorld(cfg.world, dev.device, cfg.seed + 2_000_003), cfg.probe_test_eps)
    z_tr, z_te = tr["z"].flatten(0, 1), te["z"].flatten(0, 1)
    f_tr = {name: f.flatten(0, 1) for name, f in tr["factors"].items()}
    f_te = {name: f.flatten(0, 1) for name, f in te["factors"].items()}

    out: dict = dict(rank_stats(z_te))
    out["static_frac"] = static_fraction(te["z"])
    # For reference: the value static_frac would take for a code that held exactly one object's
    # position. Positions change slowly, so even such a code is mostly "static".
    out["static_frac_truth"] = {name: static_fraction(f) for name, f in te["factors"].items() if name != "wall"}
    parts = code_parts(cfg)
    sens_world = DotWorld(cfg.world, dev.device, cfg.seed + 4_000_003)
    out["sens"], part_sens = _sensitivity(model, sens_world, min(cfg.probe_test_eps, 256), parts=parts)

    probe = RidgeProbe().fit(z_tr, f_tr)
    out["lin_r2"] = probe.r2(z_te, f_te)
    # The same read-out for movement within an episode: embeddings and positions both have their
    # episode means removed. lin_r2 is dominated by where an object is in the episode as a whole;
    # this one asks whether its motion is followed. It is also the only fair read-out for the
    # adapted representation, which cannot hold absolute positions by construction.
    moving = [name for name in tr["factors"] if name != "wall"]  # a wandering camera moves too
    within = RidgeProbe().fit(
        centred(tr["z"]).flatten(0, 1), {name: centred(tr["factors"][name]).flatten(0, 1) for name in moving}
    )
    out["within_r2"] = within.r2(
        centred(te["z"]).flatten(0, 1), {name: centred(te["factors"][name]).flatten(0, 1) for name in moving}
    )
    if parts:
        # The same questions asked of each separately regularised code on its own: what it holds
        # (shares and linear read-outs), how large it is, and how much of it is static.
        out["part_sens"] = part_sens
        out["part_lin_r2"], out["part_std"], out["part_rankme"], out["part_static_frac"] = {}, {}, {}, {}
        for part, dims in parts.items():
            out["part_lin_r2"][part] = RidgeProbe().fit(z_tr[:, dims], f_tr).r2(z_te[:, dims], f_te)
            stats = rank_stats(z_te[:, dims])
            out["part_std"][part], out["part_rankme"][part] = stats["total_std"], stats["rankme"]
            out["part_static_frac"][part] = static_fraction(te["z"][..., dims])
    if cfg.mlp_probe_steps > 0:
        out["mlp_r2"] = {
            name: mlp_probe_r2(z_tr, f_tr[name], z_te, f_te[name], dev.device, cfg.mlp_probe_steps) for name in f_tr
        }
    if tr["bg_code"] is not None and not model.adapt:
        # The background is too high-dimensional to be read out of 64 numbers, so the question is
        # asked the other way round: how much of each episode's mean embedding does it explain?
        # (The adapted representation has no episode mean to explain.)
        bg_probe = RidgeProbe().fit(tr["bg_code"], {"z": tr["z"].mean(1)})
        out["bg_explains_z"] = bg_probe.r2(te["bg_code"], {"z": te["z"].mean(1)})["z"]

    if model.use_actions and "agent" in f_tr:
        # Roll the predictor forward from the first frame with the true actions and read the
        # agent's position off the predicted embeddings. "copy" is the same read-out applied to
        # the first embedding: what one gets by assuming that nothing moves. "skill" is the share
        # of the copy's error that the rollout removes (1: perfect, 0: no better than copying).
        # In the adapted arm positions are taken relative to the episode mean and read with the
        # within-episode probe.
        reader = within if model.adapt else probe
        agent = centred(te["factors"]["agent"]) if model.adapt else te["factors"]["agent"]
        z_all, actions = te["z"].to(dev.device), te["actions"].to(dev.device)
        z, steps = z_all[:, 0], z_all.shape[1] - 1
        out["rollout_r2"], out["copy_r2"], out["rollout_skill"] = {}, {}, {}
        for t in range(steps):
            z = model.step_latent(z, actions[:, t])
            if t + 1 in (1, 4, steps):
                key, truth = f"agent@{t + 1}", {"agent": agent[:, t + 1]}
                rolled, copied = reader.r2(z, truth)["agent"], reader.r2(z_all[:, 0], truth)["agent"]
                out["rollout_r2"][key], out["copy_r2"][key] = rolled, copied
                out["rollout_skill"][key] = (rolled - copied) / (1.0 - copied) if copied < 1.0 - 1e-9 else float("nan")

    if model.use_actions and "agent" in f_tr and "wall" in f_tr and not model.adapt:
        out.update(_wall_skill(model.step_latent, probe, te, cfg.world.margin, dev.device))

    # Planning needs single frames to be embeddable, which the adapted representation is not.
    if cfg.plan and model.use_actions and not model.adapt:
        plan_world = DotWorld(cfg.world, dev.device, cfg.seed + 3_000_003)
        view = {"context": cfg.context}
        out.update(evaluate_planning(plan_world, model.embed, model.step_latent, cfg.plan_episodes, **view))
        if "agent" in f_tr:
            # The same task with the goal stated on the agent alone: the planner's cost is the
            # distance between the agent's positions as the linear probe reads them off the
            # predicted embedding and off the goal's, and not the distance between the whole
            # embeddings. A diagnostic, since the probe was fitted on true positions: it shows
            # what the model could do if the rest of its code did not count towards the goal.
            # (Same episodes as above, other goals; it runs last, so nothing else changes.)
            plan_world = DotWorld(cfg.world, dev.device, cfg.seed + 3_000_003)
            out.update(evaluate_planning(plan_world, model.embed, model.step_latent, cfg.plan_episodes,
                                         readout=probe.reader("agent", dev.device), prefix="plan_agent", **view))
            rank_world = DotWorld(cfg.world, dev.device, cfg.seed + 11_000_003)
            episodes = min(128, cfg.probe_test_eps)
            out.update(plan_ranking(rank_world, model.embed, model.step_latent, episodes, **view))
    return out


# ---------------------------------------------------------------------- one run


def run_flat(cfg: FlatCfg, dev: DeviceInfo, log: Callable[[str], None] | None = None) -> dict:
    seed_everything(cfg.seed)
    # The data stream gets a seed of its own: seeded like the global generator, it would repeat
    # the random numbers that initialise the network.
    data_seed = cfg.seed if cfg.data_seed < 0 else cfg.data_seed
    world = DotWorld(cfg.world, dev.device, data_seed + 5_000_003)
    model = FlatModel(cfg, dev).to(dev.device)
    if model.receptor is not None:
        model.receptor.calibrate(world.sample(64).obs.flatten(0, 1))
    # Where training episodes come from. Phases before the run proper have streams of their own
    # and leave this one untouched; with a finite data set they shuffle the same episodes.
    stored = StoredEpisodes(world, cfg.train_episodes, data_seed + 12_000_003) if cfg.train_episodes > 0 else None

    def episodes_from(offset: int, world_cfg: WorldCfg = cfg.world) -> DotWorld | StoredEpisodes:
        if stored is not None and world_cfg == cfg.world:
            return stored.shuffled(data_seed + offset)
        return DotWorld(world_cfg, dev.device, data_seed + offset)

    source: DotWorld | StoredEpisodes | Replay = world if stored is None else stored
    loss_fn = model.loss
    if model.replay > 0:
        source = Replay(source, cfg.replay, cfg.replay_pool, cfg.replay_top, data_seed + 13_000_003)

        def loss_fn(batch: Batch) -> tuple[Tensor, dict[str, Tensor]]:
            result = model.loss(batch)
            source.feedback(model.surprise)
            return result

    # One fixed set of episodes is embedded again and again during training, as it is and with
    # one ingredient at a time exchanged between episodes: which ingredient the embedding holds,
    # step by step. None of this draws from the generators that training uses.
    track_world = DotWorld(cfg.world, dev.device, cfg.seed + 7_000_003)
    track_batch = track_world.sample(64)
    track_swapped = {name: track_world.swapped(track_batch, name) for name in ingredient_names(cfg.world)}
    track: list[dict] = []
    parts = code_parts(cfg)

    def tracker(step: int) -> None:
        with torch.no_grad():
            z = model.encode(track_batch.obs)
            swapped = {name: model.encode(obs) for name, obs in track_swapped.items()}
        sens = {name: sensitivity(z, other) for name, other in swapped.items()}
        stats = rank_stats(z.flatten(0, 1))
        row = {"step": step, **stats, "sens": sens}
        if parts:  # separately regularised codes: the shares within each of them as well
            row["part_sens"] = {
                part: {name: sensitivity(z[..., dims], other[..., dims]) for name, other in swapped.items()}
                for part, dims in parts.items()
            }
        track.append(row)
        # The result file keeps every row. The log shows one at most as often as it shows the
        # losses, so that dense tracking does not drown everything else.
        if log is not None and (step % max(cfg.log_every, cfg.track_every, 1) == 0 or step == cfg.steps):
            shares = "".join(f", sens[{name}] {value:.2f}" for name, value in sens.items())
            for part, within in row.get("part_sens", {}).items():
                shares += "".join(f", {part}[{name}] {value:.2f}" for name, value in within.items())
            log(f"step {step}: rankme {stats['rankme']:.2f}, total_std {stats['total_std']:.3g}{shares}")

    def prime_tracker(step: int) -> None:
        # Priming steps are numbered up to 0, where the run proper begins. The network after the
        # last priming step is the one the run proper tracks as its step 0, so it is left out here.
        if step < model.prime_steps:
            tracker(step - model.prime_steps)

    if cfg.noise_seed >= 0:
        # The initial weights are drawn; from here on the global generator follows its own seed.
        seed_everything(cfg.noise_seed + 9_000_003)
    started = time.time()
    params = [p for p in model.parameters() if p.requires_grad]
    prime_history: list[dict] = []
    history: list[dict] = []
    diverged = False
    if model.prime_steps > 0:
        if log is not None:
            log(f"priming: {model.prime_steps} steps on the anchors alone")
        # Priming draws its episodes from a stream of its own and leaves the training stream
        # untouched. The run proper therefore sees the episodes that a run of the same seed
        # without priming sees. The anchors draw no random numbers (temporal discrimination
        # apart), so the regulariser's directions are the same too, and the two runs differ in
        # the encoder they start from.
        prime_cfg = cfg.world
        if cfg.prime_background != "same":
            prime_cfg = replace(cfg.world, background=cfg.prime_background)
        prime_world = episodes_from(6_000_003, prime_cfg)
        prime_history, diverged = fit(
            model, prime_world, params, model.prime_steps, cfg, model.prime_loss, prime_tracker, log
        )
        model.sync_target()  # an EMA target starts the run proper as a copy of the primed encoder
        if log is not None and not diverged:
            log("primed; the run proper starts with a fresh optimiser")
    pred_history: list[dict] = []
    if model.pred_first > 0 and not diverged:
        if log is not None:
            log(f"{model.pred_first} steps on the predictor alone; the encoder stands still")
        # A short phase with a short warm-up. It draws no random numbers from the global
        # generator, so the run proper differs from a run without it only in its predictor.
        short = replace(cfg, warmup=min(cfg.warmup, max(1, model.pred_first // 10)))
        pred_history, diverged = fit(
            model, episodes_from(10_000_003), list(model.predictor.parameters()), model.pred_first, short,
            model.pred_first_loss, None, log
        )
        if log is not None and not diverged:
            log("the encoder joins; the run proper starts with a fresh optimiser")
    if not diverged:
        history, diverged = fit(
            model, source, params, cfg.steps, cfg, loss_fn, tracker, log, restart_at=model.anchor_start
        )
    posthoc_history: list[dict] = []
    if model.posthoc and not diverged:
        if log is not None:
            log("encoder frozen; fitting the action-conditioned predictor")
        posthoc_history, diverged = fit(
            model, source, model.start_posthoc(), cfg.posthoc_steps, cfg, model.posthoc_loss, None, log
        )
    dev.synchronize()
    train_seconds = time.time() - started
    metrics: dict = {}
    if not diverged:
        if log is not None:
            log(f"training took {train_seconds:.0f} s; evaluating")
        if cfg.noise_seed >= 0:
            # The measurements draw random numbers too (the goals and samples of planning, the
            # MLP probes). They return to the run's own seed, so that runs which differ in
            # noise_seed alone are measured with the same draws.
            seed_everything(cfg.seed + 8_000_003)
        with dev.exact() as exact:  # measurements never use reduced precision
            model.dev = exact
            metrics = evaluate_flat(model, cfg, exact)
        metrics["settled_at"] = settled_step(track)

    return {
        "kind": "flat",
        "config": asdict(cfg),
        "device": dev.describe(),
        "train_seconds": train_seconds,
        "diverged": diverged,
        "metrics": metrics,
        "track": track,
        "history": history,
        "prime_history": prime_history,
        "pred_history": pred_history,
        "posthoc_history": posthoc_history,
        # Not for the JSON file: the runner stores the weights in a file of their own.
        "weights": {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }


def load_flat(path: str | Path, dev: DeviceInfo) -> tuple[FlatModel, FlatCfg]:
    """The trained model of a finished run, from the weights file that the runner stored, ready
    to be measured: `evaluate_flat(model, cfg, dev)` gives the metrics of the result file."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    stored = dict(saved["config"])

    def known(cls, values: dict) -> dict:  # a file from later code may hold fields this code lacks
        extra = set(values) - {f.name for f in fields(cls)}
        if extra:
            raise ValueError(f"{path} was made with unknown {cls.__name__} fields {sorted(extra)}")
        return values

    # Fields that are newer than the file take their defaults, which change nothing (compat.py).
    cfg = FlatCfg(**known(FlatCfg, {**stored, "world": WorldCfg(**known(WorldCfg, stored["world"]))}))
    model = FlatModel(cfg, dev)
    if model.posthoc:
        model.start_posthoc()  # the predictor of a post-hoc run is the one fitted afterwards
    model.load_state_dict(saved["state"])
    return model.to(dev.device), cfg
