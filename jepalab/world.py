"""DotWorld: a procedurally generated video world whose true factors are known.

Every frame is a 3-channel image holding a few coloured blobs:

    agent       white; moved by the 2-D action (the controllable factor)
    distractor  cyan; bounces around at constant speed (predictable, not controllable)
    stoch       magenta; random walk (partly unpredictable)
    ou<i>       red / green / blue / yellow; mean-reverting random walks whose
                decorrelation times are set by ``ou_taus``

plus optional background noise (fresh in every frame, or one pattern per episode, which is
the slow-feature trap of Sobal et al. 2022) and an optional wall with a door that blocks the
agent. Episodes are generated directly on the training device.

The camera normally looks at the whole arena from a fixed place. With ``egocentric`` it follows
the agent instead: every frame shows the arena as seen from where the agent is, so nothing that
stands still in the arena stands still in the picture. The camera can also follow the agent only
part of the way (``camera_gain``), or wander about on its own (``camera="wander"``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from .compat import LATER_WORLD_FIELDS
from .device import Rng

Tensor = torch.Tensor

CHANNELS = 3

# name -> (colour, blob radius in pixels of a 32-pixel image). The radii of the agent and of
# the distractor are fields of the configuration; the ones here are their defaults.
_STYLES = {
    "agent": ((1.0, 1.0, 1.0), 1.3),
    "distractor": ((0.0, 1.0, 1.0), 2.0),
    "stoch": ((1.0, 0.0, 1.0), 2.0),
}
_OU_COLOURS = ((1.0, 0.1, 0.1), (0.1, 1.0, 0.1), (0.2, 0.3, 1.0), (1.0, 1.0, 0.1))
_OU_RADIUS = 2.0
# Egocentric view: the arena is this much brighter than what lies outside it, so its edges are
# landmarks and the agent's place in the arena can always be read off the frame.
_EGO_FLOOR = 0.25


@dataclass(frozen=True)
class WorldCfg:
    size: int = 32  # image side in pixels, divisible by 8
    T: int = 16  # frames per episode
    agent: bool = True
    agent_step: float = 0.08  # largest move per axis and step, in arena units (the arena is [0, 1]^2)
    background: str = "none"  # none | static | changing
    bg_strength: float = 0.5  # std of the background noise; blobs peak at 1
    bg_res: int = 8  # the noise is drawn on a bg_res x bg_res grid and upsampled
    distractor: bool = False
    distractor_speed: float = 0.06
    stochastic: bool = False
    stoch_sigma: float = 0.06  # step std of the random-walk object
    walls: bool = False
    door_half: float = 0.12  # half-height of the door in the wall
    ou_taus: tuple[float, ...] = ()  # decorrelation time, in frames, of each OU object
    ou_std: float = 0.2  # stationary std of the OU objects' positions
    # goal: -distance(agent, centre) | chase: -distance(agent, stoch) | door: -distance(agent, door)
    reward: str = "goal"
    margin: float = 0.08  # objects stay this far from the border
    agent_radius: float = 1.3  # blob radius of the agent, in pixels of a 32-pixel image
    distractor_radius: float = 2.0  # the same for the distractor
    # The camera follows the agent: pixel (x, y) of a frame shows the arena point (x, y) + agent
    # - 0.5. The agent then sits in the middle of every frame, and the rest of the arena shifts
    # against its movement. The arena is drawn slightly brighter than its surroundings.
    egocentric: bool = False
    # What the moving camera does (read only with `egocentric`).
    #   agent   it follows the agent, by the share `camera_gain` of every move: 1 keeps the agent in
    #           the middle of the picture, 0 is a camera that stands still
    #   wander  it moves by itself, in steps drawn like the agent's own actions but independent of
    #           them. The picture then shifts as much as under a camera that follows the agent,
    #           and the shift says nothing about what the agent does
    camera: str = "agent"
    camera_gain: float = 1.0
    # door reward only: 0 pays minus the distance to the door everywhere. A value > 0 pays only
    # within that distance of the door, from 0 at its edge to 1 in the door, and nothing elsewhere.
    reward_reach: float = 0.0


# Results made before these fields existed are read as if they held the defaults (see compat.py).
_drift = {name: value for name, value in LATER_WORLD_FIELDS.items() if getattr(WorldCfg, name) != value}
if _drift:
    raise RuntimeError(f"compat.LATER_WORLD_FIELDS and the defaults of WorldCfg disagree on {sorted(_drift)}")
for _name in ("agent", "distractor"):
    if getattr(WorldCfg, f"{_name}_radius") != _STYLES[_name][1]:
        raise RuntimeError(f"the default radius of the {_name} differs between WorldCfg and _STYLES")


def factor_names(cfg: WorldCfg) -> tuple[str, ...]:
    """Names of a world's ground-truth factors, in the order in which `DotWorld.sample` lists them."""
    names = []
    if cfg.agent:
        names.append("agent")
    if cfg.distractor:
        names.append("distractor")
    if cfg.stochastic:
        names.append("stoch")
    names += [f"ou{i}" for i in range(len(cfg.ou_taus))]
    if cfg.walls:
        names.append("wall")
    if camera_wanders(cfg):
        names.append("camera")
    return tuple(names)


def camera_wanders(cfg: WorldCfg) -> bool:
    """Whether the camera has a path of its own, which is then a factor of the world."""
    return cfg.egocentric and cfg.camera == "wander"


def ingredient_names(cfg: WorldCfg) -> tuple[str, ...]:
    """What a frame is drawn from: the objects, then "background" and "wall" where the world has
    them. `DotWorld.swapped` can exchange each of these between episodes."""
    names = [name for name in factor_names(cfg) if name not in ("wall", "camera")]
    if cfg.background != "none":
        names.append("background")
    if cfg.walls:
        names.append("wall")
    if camera_wanders(cfg):
        names.append("camera")
    return tuple(names)


@dataclass
class Batch:
    obs: Tensor | None  # [B, T, 3, S, S]; None in stored episodes, which keep what frames are drawn from
    actions: Tensor | None  # [B, T-1, 2]; present when the world has an agent
    factors: dict[str, Tensor]  # name -> [B, T, d], the ground truth that probes try to read out
    reward: Tensor | None  # [B, T]
    bg_code: Tensor | None  # [B, 3*r*r], unit variance; only for a static background
    bg: Tensor | None  # [B, T, 3, r, r], the low-resolution background that was drawn
    wall: Tensor | None  # [B, 2] = (x of the wall, y of the door)
    stopped: Tensor | None = None  # [B, T-1], bool: the wall stopped the agent; in worlds with a wall


def _reflect(x: Tensor, lo: float, hi: float) -> Tensor:
    x = torch.where(x < lo, 2 * lo - x, x)
    x = torch.where(x > hi, 2 * hi - x, x)
    return x.clamp(lo, hi)


class DotWorld:
    def __init__(self, cfg: WorldCfg, device: torch.device | str, seed: int):
        if cfg.size < 8 or cfg.size % 8:
            raise ValueError("image size must be a positive multiple of 8")
        if cfg.T < 2:
            raise ValueError("an episode needs at least two frames")
        if cfg.background not in ("none", "static", "changing"):
            raise ValueError(f"unknown background {cfg.background!r}")
        if cfg.reward not in ("goal", "chase", "door"):
            raise ValueError(f"unknown reward {cfg.reward!r}")
        if cfg.reward == "chase" and not (cfg.agent and cfg.stochastic):
            raise ValueError("the chase reward needs both the agent and the stochastic object")
        if cfg.reward == "door" and not (cfg.agent and cfg.walls):
            raise ValueError("the door reward needs both the agent and the wall")
        if cfg.egocentric and not cfg.agent:
            raise ValueError("an egocentric view needs an agent to follow")
        if cfg.camera not in ("agent", "wander"):
            raise ValueError(f"unknown camera {cfg.camera!r}")
        if not 0.0 <= cfg.camera_gain <= 1.0:
            raise ValueError("the camera follows the agent by a share between 0 and 1")
        if not cfg.egocentric and (cfg.camera != "agent" or cfg.camera_gain != 1.0):
            raise ValueError("camera and camera_gain describe a moving camera: set egocentric as well")
        if cfg.camera == "wander" and cfg.camera_gain != 1.0:
            raise ValueError("a wandering camera follows nobody, so camera_gain has no meaning for it")
        if cfg.reward_reach < 0 or (cfg.reward_reach > 0 and cfg.reward != "door"):
            raise ValueError("reward_reach is a distance and applies to the door reward only")
        if min(cfg.agent_radius, cfg.distractor_radius) <= 0:
            raise ValueError("blob radii must be positive")
        if cfg.walls and not cfg.agent:
            raise ValueError("walls only make sense with an agent")
        if not (cfg.agent or cfg.distractor or cfg.stochastic or cfg.ou_taus):
            raise ValueError("the world needs at least one object")
        self.cfg = cfg
        self.device = torch.device(device)
        self.rng = Rng(self.device, seed)
        self.grid = ((torch.arange(cfg.size, dtype=torch.float32) + 0.5) / cfg.size).to(self.device)
        self._styles: dict[str, tuple[Tensor, float]] = {}
        radii = {"agent": cfg.agent_radius, "distractor": cfg.distractor_radius}
        for name, (colour, radius) in _STYLES.items():
            self._styles[name] = (torch.tensor(colour, device=self.device), radii.get(name, radius) / 32.0)
        for i in range(len(cfg.ou_taus)):
            colour = _OU_COLOURS[i % len(_OU_COLOURS)]
            self._styles[f"ou{i}"] = (torch.tensor(colour, device=self.device), _OU_RADIUS / 32.0)

    def style(self, name: str) -> tuple[tuple[float, ...], float]:
        """Colour (RGB in 0..1) and blob radius (in arena units) of an object; for viewers."""
        colour, radius = self._styles[name]
        return tuple(float(c) for c in colour), radius

    # ------------------------------------------------------------------ dynamics and rendering

    def step_agent(self, pos: Tensor, action: Tensor, wall: Tensor | None) -> Tensor:
        """One step of the agent's true dynamics. pos, action: [N, 2]; wall: [N, 2] or None."""
        return self._move(pos, action, wall)[0]

    def _move(self, pos: Tensor, action: Tensor, wall: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """The agent's next position and, in a world with a wall, whether the wall stopped it."""
        cfg = self.cfg
        new = (pos + action).clamp(cfg.margin, 1.0 - cfg.margin)
        if wall is None:
            return new, None
        wall_x, door_y = wall[:, 0], wall[:, 1]
        crosses = (pos[:, 0] - wall_x) * (new[:, 0] - wall_x) < 0
        in_door = (pos[:, 1] - door_y).abs() < cfg.door_half
        blocked = crosses & ~in_door
        return torch.stack([torch.where(blocked, pos[:, 0], new[:, 0]), new[:, 1]], dim=1), blocked

    def eye(self, agent: Tensor, camera: Tensor | None) -> Tensor:
        """The arena point in the middle of the picture of a moving camera. agent: [N, 2];
        camera: [N, 2], the place of a camera that wanders, else None."""
        if camera is not None:
            return camera
        gain = self.cfg.camera_gain
        return agent if gain == 1.0 else 0.5 + gain * (agent - 0.5)

    def render(self, pos: dict[str, Tensor], bg: Tensor | None, wall: Tensor | None,
               camera: Tensor | None = None) -> Tensor:
        """pos: name -> [N, 2] as (x, y); bg: [N, 3, r, r] or None; wall: [N, 2] or None;
        camera: [N, 2], given only where the camera wanders. Returns images [N, 3, S, S]."""
        size = self.cfg.size
        n = next(iter(pos.values())).shape[0]
        # The arena coordinates that each pixel of the frame shows.
        gx = self.grid.view(1, 1, size)
        gy = self.grid.view(1, size, 1)
        inside = None
        if self.cfg.egocentric:
            eye = self.eye(pos["agent"], camera)
            gx = gx + (eye[:, 0].view(n, 1, 1) - 0.5)  # [N, 1, S]
            gy = gy + (eye[:, 1].view(n, 1, 1) - 0.5)  # [N, S, 1]
            inside = (gx >= 0.0) & (gx < 1.0) & (gy >= 0.0) & (gy < 1.0)  # [N, S, S]: the arena
        img = torch.zeros(n, CHANNELS, size, size, device=self.device)
        for name, p in pos.items():
            colour, radius = self._styles[name]
            dist2 = (gx - p[:, 0].view(n, 1, 1)).square() + (gy - p[:, 1].view(n, 1, 1)).square()
            blob = torch.exp(-dist2 / (2 * radius * radius))
            img = img + colour.view(1, CHANNELS, 1, 1) * blob.unsqueeze(1)
        if wall is not None:
            on_wall = (gx - wall[:, 0].view(n, 1, 1)).abs() < 0.75 / size
            off_door = (gy - wall[:, 1].view(n, 1, 1)).abs() >= self.cfg.door_half
            drawn = on_wall & off_door
            if inside is not None:
                drawn = drawn & inside  # the wall ends where the arena ends
            img = img + 0.6 * drawn.float().unsqueeze(1)
        if inside is None:
            if bg is not None:
                img = img + F.interpolate(bg, size=(size, size), mode="nearest")
            return img
        lit = inside.float().unsqueeze(1)
        img = img + _EGO_FLOOR * lit
        if bg is not None:
            # The cell of the low-resolution pattern that each pixel falls into: at an agent in
            # the middle of the arena this is the nearest-neighbour upsampling of the fixed view.
            r = bg.shape[-1]
            ix = torch.floor(gx * r).long().clamp(0, r - 1).expand(n, size, size)
            iy = torch.floor(gy * r).long().clamp(0, r - 1).expand(n, size, size)
            cell = (iy * r + ix).view(n, 1, size * size).expand(n, CHANNELS, size * size)
            img = img + bg.flatten(2).gather(2, cell).view(n, CHANNELS, size, size) * lit
        return img

    def frame(self, batch: Batch, t: int, agent: Tensor) -> Tensor:
        """Frame t of a sampled batch, redrawn with the agent moved to `agent` ([B, 2])."""
        pos = {"agent": agent}
        for name, traj in batch.factors.items():
            if name not in ("agent", "wall", "camera"):
                pos[name] = traj[:, t]
        bg = None if batch.bg is None else batch.bg[:, t]
        camera = batch.factors["camera"][:, t] if "camera" in batch.factors else None
        return self.render(pos, bg, batch.wall, camera)

    def _render_episodes(self, factors: dict[str, Tensor], bg: Tensor | None, wall: Tensor | None) -> Tensor:
        """`render` for whole episodes. factors: name -> [B, T, 2], the wall's entry is not read;
        bg: [B, T, 3, r, r] or None; wall: [B, 2] or None. Returns [B, T, 3, S, S]."""
        pos = {name: p.reshape(-1, 2) for name, p in factors.items() if name not in ("wall", "camera")}
        b, t = next(iter(factors.values())).shape[:2]
        return self.render(
            pos,
            None if bg is None else bg.reshape(b * t, *bg.shape[2:]),
            None if wall is None else wall.repeat_interleave(t, dim=0),
            factors["camera"].reshape(b * t, 2) if "camera" in factors else None,
        ).view(b, t, CHANNELS, self.cfg.size, self.cfg.size)

    def swapped(self, batch: Batch, name: str) -> Tensor:
        """The observations of `batch`, [B, T, 3, S, S], redrawn with one ingredient taken from
        the neighbouring episode of the batch: an object (by its factor name), "background",
        "wall" or the path of a wandering "camera" (see `ingredient_names`). Everything else
        stays as it was, so the change in a model's embeddings shows how much they depend on
        that one ingredient. Only the picture changes: with another wall drawn, the agent still
        follows the path it actually took.
        Needs at least two episodes."""
        pos = {key: value for key, value in batch.factors.items() if key != "wall"}
        bg, wall = batch.bg, batch.wall
        if name == "background":
            bg = bg.roll(1, dims=0)
        elif name == "wall":
            wall = wall.roll(1, dims=0)
        else:
            pos[name] = pos[name].roll(1, dims=0)
        return self._render_episodes(pos, bg, wall)

    def redrawn(self, batch: Batch) -> Batch:
        """A batch stored without its frames, with the frames drawn again: the same pictures as
        when it was sampled, since everything that is random in a frame is stored."""
        return replace(batch, obs=self._render_episodes(batch.factors, batch.bg, batch.wall))

    # ------------------------------------------------------------------ sampling

    def sample(self, n_episodes: int) -> Batch:
        cfg, rng = self.cfg, self.rng
        b, t = n_episodes, cfg.T
        lo, hi = cfg.margin, 1.0 - cfg.margin
        span = hi - lo
        pos: dict[str, Tensor] = {}

        wall = None
        if cfg.walls:
            wall = torch.stack([0.3 + 0.4 * rng.rand(b), 0.25 + 0.5 * rng.rand(b)], dim=1)

        actions = stopped = None
        if cfg.agent:
            actions = (2 * rng.rand(b, t - 1, 2) - 1) * cfg.agent_step
            p = lo + span * rng.rand(b, 2)
            traj, stops = [p], []
            for i in range(t - 1):
                p, stop = self._move(p, actions[:, i], wall)
                traj.append(p)
                stops.append(stop)
            pos["agent"] = torch.stack(traj, dim=1)
            if wall is not None:
                stopped = torch.stack(stops, dim=1)

        if cfg.distractor:
            q = lo + span * rng.rand(b, 2)
            angle = 2 * math.pi * rng.rand(b)
            vel = cfg.distractor_speed * torch.stack([angle.cos(), angle.sin()], dim=1)
            traj = [q]
            for _ in range(t - 1):
                q = q + vel
                below, above = q < lo, q > hi
                q = torch.where(below, 2 * lo - q, q)
                q = torch.where(above, 2 * hi - q, q)
                vel = torch.where(below | above, -vel, vel)
                traj.append(q)
            pos["distractor"] = torch.stack(traj, dim=1)

        if cfg.stochastic:
            s = lo + span * rng.rand(b, 2)
            traj = [s]
            for _ in range(t - 1):
                s = _reflect(s + cfg.stoch_sigma * rng.randn(b, 2), lo, hi)
                traj.append(s)
            pos["stoch"] = torch.stack(traj, dim=1)

        if cfg.ou_taus:
            k = len(cfg.ou_taus)
            taus = torch.tensor(cfg.ou_taus, dtype=torch.float32, device=self.device)
            rho = torch.exp(-1.0 / taus).view(1, k, 1)  # lag-1 autocorrelation of each object
            kick = (1 - rho * rho).sqrt() * cfg.ou_std
            x = (0.5 + cfg.ou_std * rng.randn(b, k, 2)).clamp(lo, hi)
            traj = [x]
            for _ in range(t - 1):
                x = (0.5 + rho * (x - 0.5) + kick * rng.randn(b, k, 2)).clamp(lo, hi)
                traj.append(x)
            ou = torch.stack(traj, dim=1)  # [B, T, K, 2]
            for i in range(k):
                pos[f"ou{i}"] = ou[:, :, i]

        bg = bg_code = None
        r = cfg.bg_res
        if cfg.background == "static":
            code = rng.randn(b, CHANNELS, r, r)
            # Repeated along time as a real copy: views of repeated memory are a known source of
            # trouble on the Apple GPU, and the copy is tiny.
            bg = (cfg.bg_strength * code).unsqueeze(1).expand(b, t, CHANNELS, r, r).contiguous()
            bg_code = code.flatten(1)
        elif cfg.background == "changing":
            bg = cfg.bg_strength * rng.randn(b, t, CHANNELS, r, r)

        camera = None
        if camera_wanders(cfg):  # drawn last, so that everything else is what it is without it
            shifts = (2 * rng.rand(b, t - 1, 2) - 1) * cfg.agent_step
            c = lo + span * rng.rand(b, 2)
            traj = [c]
            for i in range(t - 1):
                c = (c + shifts[:, i]).clamp(lo, hi)
                traj.append(c)
            camera = torch.stack(traj, dim=1)

        reward = None
        if cfg.agent and cfg.reward == "goal":
            reward = -(pos["agent"] - 0.5).norm(dim=-1)
        elif cfg.reward == "chase":
            reward = -(pos["agent"] - pos["stoch"]).norm(dim=-1)
        elif cfg.reward == "door":
            distance = (pos["agent"] - wall.unsqueeze(1)).norm(dim=-1)  # to the middle of the door
            reward = -distance if cfg.reward_reach == 0 else (1.0 - distance / cfg.reward_reach).clamp_min(0.0)

        factors = dict(pos)
        if wall is not None:
            factors["wall"] = wall.unsqueeze(1).expand(b, t, 2).contiguous()
        if camera is not None:
            factors["camera"] = camera
        return self.redrawn(Batch(None, actions, factors, reward, bg_code, bg, wall, stopped))
