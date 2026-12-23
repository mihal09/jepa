"""Play DotWorld by hand: see exactly what a model is shown and steer the agent yourself.

    uv run --group play python -m jepalab.play                         # the clean world of experiment 1
    uv run --group play python -m jepalab.play --list                  # the worlds and their keys
    uv run --group play python -m jepalab.play --world exp2/walls --set door_half=0.2
    uv run --group play python -m jepalab.play --world exp3/high --episode 0   # episodes as short as in training

The left panel is the observation, pixel for pixel what the encoder receives, enlarged. The
right panel is the true state behind it, labelled. The worlds on the number keys are read from
the experiment definitions, so they are exactly the worlds the models train on. Everything you
do not control follows a trajectory drawn up front by the code that makes the training data
(DotWorld.sample); your agent moves by the world's own step function and the picture comes from
the world's own renderer.

Keys: arrows or WASD move (Shift: small steps); a held mouse button steers toward the pointer;
Space pauses, and then an arrow key, a click or N advances one step; R starts a new episode; +
and - change the speed; 1-9, 0 and Tab switch worlds; B, M, X, L, O, G change the background,
the moving distractor, the random object, the wall, the OU objects and the reward; E switches
between the fixed camera and the one that follows the agent; V switches the brightness range;
P saves a screenshot; H hides the help; Esc quits.

Needs a display and pygame, which the experiments themselves do not use: hence --group play.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import sys

import torch

from . import ROOT
from .experiments import EXPERIMENTS
from .hier import OU_TAUS
from .overrides import apply_overrides
from .world import DotWorld, WorldCfg

try:
    import pygame
except ImportError:  # the viewer is optional; main() says how to get it
    pygame = None

Tensor = torch.Tensor

BACKGROUNDS = ("none", "static", "changing")
DIGITS = "1234567890"  # the keys of the first ten worlds
GAP = 16  # pixels between the parts of the window
MIN_ROWS = 16  # text rows below the panels; the window grows when a world needs more
BACKDROP, PANEL, FRAME, WALL = (18, 18, 22), (30, 30, 36), (62, 62, 74), (160, 160, 170)
INK, DIM, NOTE = (215, 215, 225), (140, 140, 155), (255, 210, 90)


def experiment_worlds() -> dict[str, WorldCfg]:
    """Every distinct world the experiments train on, in their order, named <experiment>/<world>
    after the first condition that uses it (a condition's name starts with its world's name).
    A world whose name is taken already, because it differs from an earlier one only in the
    reward or in a blob's size, is called by the whole name of its condition instead, so that
    the part after the slash stays enough to pick a world."""
    names: dict[WorldCfg, str] = {}
    taken: set[str] = set()
    for exp, (_, make) in EXPERIMENTS.items():
        for cond in make():
            world = getattr(cond.cfg, "world", None)  # the CIFAR experiment has no world
            if world is None or world in names:
                continue
            short = cond.name.split("-")[0]
            if short in taken:
                short = cond.name
            taken.add(short)
            names[world] = f"{exp}/{short}"
    return {name: world for world, name in names.items()}


def find_world(worlds: dict[str, WorldCfg], wanted: str) -> str:
    """The full name of the world called `wanted`; the experiment prefix may be left out."""
    if wanted in worlds:
        return wanted
    hits = [name for name in worlds if name.split("/", 1)[-1] == wanted]
    if len(hits) != 1:
        raise KeyError(f"no single world is called {wanted!r}; choose from: {', '.join(worlds)}")
    return hits[0]


def differences(cfg: WorldCfg) -> str:
    """How a world differs from the plain one (a lone agent on black), episode length aside."""
    changed = [
        f"{f.name}={getattr(cfg, f.name)!r}"
        for f in dataclasses.fields(cfg)
        if f.name != "T" and getattr(cfg, f.name) != f.default
    ]
    return " ".join(changed) or "plain (a lone agent on black)"


def help_lines(worlds: dict[str, WorldCfg]) -> list[str]:
    return [
        "arrows or WASD: move (Shift: small steps)",
        "mouse button held: steer toward the pointer",
        "Space: pause; then an arrow, a click or N",
        "    advances one step",
        "R: new episode     + and -: speed",
        "Tab: next world     " + "  ".join(f"{key}:{name}" for key, name in zip(DIGITS, worlds)),
        "B background     M moving distractor",
        "X random object     L wall     O OU objects",
        "E camera: fixed, following the agent, half-way, wandering",
        "G reward: the centre, the random object or the door",
        "V brightness range     P screenshot",
        "H hide this help     Esc quit",
    ]


class Session:
    """One episode played by hand. What the human does not control follows a trajectory that
    DotWorld.sample drew up front; the agent obeys the human through DotWorld.step_agent."""

    def __init__(self, cfg: WorldCfg, seed: int):
        self.cfg = cfg
        self.world = DotWorld(cfg, "cpu", seed)  # one small frame at a time is fastest on the CPU
        self.episode = 0
        self.reset()

    def reset(self) -> None:
        self.batch = self.world.sample(1)
        self.episode += 1
        self.t = 0
        self.total = 0.0
        self.action = (0.0, 0.0)
        self.agent = self.batch.factors["agent"][:, 0].clone() if self.cfg.agent else None

    def step(self, action: tuple[float, float]) -> None:
        if self.t >= self.cfg.T - 1:  # the trajectories drawn up front are used up
            self.reset()
            return
        self.action = action
        if self.agent is not None:
            move = torch.tensor([action], dtype=torch.float32)
            self.agent = self.world.step_agent(self.agent, move, self.batch.wall)
        self.t += 1
        reward = self.reward()
        if reward is not None:
            self.total += reward

    def reward(self) -> float | None:
        """The world's reward in the current state: minus the distance to the target, or, with
        `reward_reach`, a reward paid only close to the door."""
        if self.agent is None:
            return None
        if self.cfg.reward == "chase":
            return -float((self.agent - self.batch.factors["stoch"][:, self.t]).norm())
        if self.cfg.reward == "door":
            distance, reach = float((self.agent - self.batch.wall).norm()), self.cfg.reward_reach
            return -distance if reach == 0 else max(0.0, 1.0 - distance / reach)
        return -float((self.agent - 0.5).norm())

    def positions(self) -> dict[str, tuple[float, float]]:
        out = {}
        for name, track in self.batch.factors.items():
            if name in ("wall", "camera"):
                continue
            x, y = (self.agent[0] if name == "agent" else track[0, self.t]).tolist()
            out[name] = (x, y)
        return out

    def agent_in_picture(self) -> tuple[float, float]:
        """Where the agent's blob sits in the current frame, in picture coordinates (0 to 1)."""
        if not self.cfg.egocentric:
            return tuple(self.agent[0].tolist())
        camera = self.batch.factors["camera"][:, self.t] if "camera" in self.batch.factors else None
        return tuple((self.agent - self.world.eye(self.agent, camera) + 0.5)[0].tolist())

    def observation(self) -> Tensor:
        """The current frame, [3, S, S], drawn by the world's own renderer."""
        if self.agent is None:
            return self.batch.obs[0, self.t]
        return self.world.frame(self.batch, self.t, self.agent)[0]


def to_surface(obs: Tensor, full_range: bool, side: int):
    """obs [3, S, S] -> a side x side surface with every pixel enlarged and nothing smoothed.
    Frames with background noise go below 0 and above 1; `full_range` shows -1 .. 2 as black ..
    white instead of cutting at 0 and 1."""
    shown = (obs + 1.0) / 3.0 if full_range else obs
    pixels = (shown.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    array = pixels.permute(2, 1, 0).contiguous().numpy()  # pygame indexes surfaces as [x, y, channel]
    return pygame.transform.scale(pygame.surfarray.make_surface(array), (side, side))


class Viewer:
    def __init__(self, worlds: dict[str, WorldCfg], session: Session, name: str, args: argparse.Namespace):
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption("jepalab: DotWorld")
        self.worlds = worlds
        self.panel = args.panel
        self.episode_len = args.episode
        self.rate = min(60.0, max(1.0, args.rate))
        self.seed = args.seed
        self.font = pygame.font.Font(None, 20)
        self.row = self.font.get_linesize()
        self.rows = MIN_ROWS
        self.screen = None
        self.paused = False
        self.show_help = True
        self.running = True
        self.note, self.note_until = "", 0
        self.key_dirs = {
            pygame.K_LEFT: (-1, 0), pygame.K_a: (-1, 0), pygame.K_RIGHT: (1, 0), pygame.K_d: (1, 0),
            pygame.K_UP: (0, -1), pygame.K_w: (0, -1), pygame.K_DOWN: (0, 1), pygame.K_s: (0, 1),
        }
        digits = (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5,
                  pygame.K_6, pygame.K_7, pygame.K_8, pygame.K_9, pygame.K_0)
        self.world_keys = dict(zip(digits, worlds))
        self.adopt(session, name)

    # ------------------------------------------------------------------ changing the world

    def say(self, text: str) -> None:
        self.note, self.note_until = text, pygame.time.get_ticks() + 4000

    def adopt(self, session: Session, name: str) -> None:
        self.session, self.name = session, name
        self.picture = None  # the enlarged observation; redrawn only when the state changes
        self.full_range = session.cfg.background != "none"
        self.tap, self.click = (0, 0), None  # input that arrived between two steps of the world
        self.fit()

    def fit(self) -> None:
        """Lay the window out for the current world. The text area only ever grows."""
        size = self.session.cfg.size
        self.side = max(1, round(self.panel / size)) * size  # every image pixel becomes a whole square
        top = GAP + self.row + 6
        self.left, self.right = (GAP, top), (2 * GAP + self.side, top)
        self.text_top = top + self.side + GAP
        self.help = self.wrapped(help_lines(self.worlds))
        self.rows = max(self.rows, len(self.wrapped(self.state_lines())) + 1, len(self.help))
        wanted = (2 * self.side + 3 * GAP, self.text_top + (self.rows + 1) * self.row + GAP)
        if self.screen is None or self.screen.get_size() != wanted:
            self.screen = pygame.display.set_mode(wanted)

    def load(self, cfg: WorldCfg, name: str) -> None:
        if self.episode_len:
            cfg = dataclasses.replace(cfg, T=self.episode_len)
        try:
            session = Session(cfg, self.seed + 1)
        except ValueError as err:  # DotWorld refuses combinations that make no sense
            self.say(f"not possible: {err}")
            return
        self.seed += 1
        self.adopt(session, name)
        self.say(f"world: {name}")

    def change(self, **fields) -> None:
        """Rebuild the current world with some of its settings replaced."""
        cfg = dataclasses.replace(self.session.cfg, **fields)
        if cfg.reward == "chase" and not (cfg.agent and cfg.stochastic):
            cfg = dataclasses.replace(cfg, reward="goal")  # nothing is left to chase
        if cfg.reward == "door" and not (cfg.agent and cfg.walls):
            cfg = dataclasses.replace(cfg, reward="goal")  # no door is left to go to
        self.load(cfg, "custom")

    # ------------------------------------------------------------------ input

    def keyboard_action(self) -> tuple[float, float]:
        keys = pygame.key.get_pressed()
        dx = int(keys[pygame.K_RIGHT] or keys[pygame.K_d]) - int(keys[pygame.K_LEFT] or keys[pygame.K_a])
        dy = int(keys[pygame.K_DOWN] or keys[pygame.K_s]) - int(keys[pygame.K_UP] or keys[pygame.K_w])
        dx, dy = dx or self.tap[0], dy or self.tap[1]  # a key tapped between two steps still counts
        self.tap = (0, 0)
        small = pygame.key.get_mods() & pygame.KMOD_SHIFT
        step = self.session.cfg.agent_step * (0.25 if small else 1.0)
        return (dx * step, dy * step)

    def mouse_action(self) -> tuple[float, float] | None:
        """The largest allowed step toward the pointer, if the button is held over a panel or was
        clicked there since the last step."""
        point, self.click = self.click, None
        if pygame.mouse.get_pressed()[0]:
            point = pygame.mouse.get_pos()
        agent = self.session.agent
        if agent is None or point is None:
            return None
        for left, top in (self.left, self.right):
            if left <= point[0] < left + self.side and top <= point[1] < top + self.side:
                ax, ay = agent[0].tolist()
                if (left, top) == self.left:
                    ax, ay = self.session.agent_in_picture()
                reach = self.session.cfg.agent_step
                dx = (point[0] - left) / self.side - ax
                dy = (point[1] - top) / self.side - ay
                return (max(-reach, min(reach, dx)), max(-reach, min(reach, dy)))
        return None

    def on_key(self, key: int) -> bool:
        """React to one key press. True: the key asks for a single step (only while paused)."""
        cfg = self.session.cfg
        if key in (pygame.K_ESCAPE, pygame.K_q):
            self.running = False
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key in self.key_dirs:
            dx, dy = self.key_dirs[key]
            self.tap = (dx or self.tap[0], dy or self.tap[1])
            return self.paused
        elif key in (pygame.K_n, pygame.K_PERIOD):
            return self.paused
        elif key == pygame.K_r:
            self.session.reset()
            self.picture = None
        elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.rate = min(60.0, self.rate * 1.25)
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.rate = max(1.0, self.rate / 1.25)
        elif key in self.world_keys:
            name = self.world_keys[key]
            self.load(self.worlds[name], name)
        elif key == pygame.K_TAB:
            names = list(self.worlds)
            name = names[(names.index(self.name) + 1) % len(names)] if self.name in names else names[0]
            self.load(self.worlds[name], name)
        elif key == pygame.K_b:
            self.change(background=BACKGROUNDS[(BACKGROUNDS.index(cfg.background) + 1) % len(BACKGROUNDS)])
        elif key == pygame.K_m:
            self.change(distractor=not cfg.distractor)
        elif key == pygame.K_x:
            self.change(stochastic=not cfg.stochastic)
        elif key == pygame.K_l:
            self.change(walls=not cfg.walls)
        elif key == pygame.K_o:
            self.change(ou_taus=() if cfg.ou_taus else OU_TAUS)
        elif key == pygame.K_e:
            if not cfg.agent:
                self.say("this world has no agent, so there is nobody for the camera to follow")
            else:
                # fixed -> follows the agent -> follows half of every move -> wanders by itself
                order = [(False, "agent", 1.0), (True, "agent", 1.0), (True, "agent", 0.5), (True, "wander", 1.0)]
                now = (cfg.egocentric, cfg.camera, cfg.camera_gain)
                moving, camera, gain = order[(order.index(now) + 1) % len(order) if now in order else 0]
                self.change(egocentric=moving, camera=camera, camera_gain=gain)
        elif key == pygame.K_g:
            if not cfg.agent:
                self.say("this world has no agent, so it has no reward")
            elif cfg.reward == "goal":
                self.change(reward="chase", stochastic=True)
            elif cfg.reward == "chase":
                self.change(reward="door", walls=True)
            else:
                self.change(reward="goal")
        elif key == pygame.K_v:
            self.full_range = not self.full_range
            self.picture = None
        elif key == pygame.K_h:
            self.show_help = not self.show_help
        elif key == pygame.K_p:
            self.screenshot()
        return False

    def events(self) -> bool:
        """Handle what happened since the last frame. True: advance one step although paused."""
        once = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                once = self.on_key(event.key) or once
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self.click = event.pos
                once = once or self.paused
        return once

    # ------------------------------------------------------------------ drawing

    def wrap(self, line: str) -> list[str]:
        """Break a line that is wider than a panel at its spaces."""
        if self.font.size(line)[0] <= self.side:
            return [line]
        out, current = [], ""
        for word in line.split(" "):
            longer = f"{current} {word}" if current else word
            if current.strip() and self.font.size(longer)[0] > self.side:
                out.append(current)
                current = "    " + word
            else:
                current = longer
        return [*out, current]

    def wrapped(self, lines: list[str]) -> list[str]:
        return [piece for line in lines for piece in self.wrap(line)]

    def text(self, lines: list[str], x: int, y: int, colour: tuple[int, int, int]) -> None:
        for i, line in enumerate(lines):
            if line.strip():
                self.screen.blit(self.font.render(line, True, colour), (x, y + i * self.row))

    def state_lines(self) -> list[str]:
        s, cfg = self.session, self.session.cfg
        pace = "paused" if self.paused else f"{self.rate:.3g} steps/s"
        lines = [
            f"world {self.name}: {differences(cfg)}",
            f"episode {s.episode}, frame {s.t + 1} of {cfg.T}, {pace}",
            f"brightness shown: {'-1 to 2' if self.full_range else '0 to 1'} (V switches)",
        ]
        if s.agent is None:
            lines.append("no agent here: you can only watch")
        else:
            target = {"chase": "stoch", "door": "the door"}.get(cfg.reward, "the centre")
            meaning = f"minus the distance to {target}"
            if cfg.reward_reach > 0:
                meaning = f"1 in the door, falling to 0 at a distance of {cfg.reward_reach:g}"
            lines.append(f"action ({s.action[0]:+.3f}, {s.action[1]:+.3f}), at most {cfg.agent_step:g} per axis")
            lines.append(f"reward {s.reward():+.3f} = {meaning}")
            lines.append(f"reward summed over the episode {s.total:+.2f}")
        for name, (x, y) in s.positions().items():
            line = f"{name} ({x:.3f}, {y:.3f})"
            if name.startswith("ou"):
                line += f", decorrelates in {cfg.ou_taus[int(name[2:])]:g} frames"
            lines.append(line)
        if s.batch.wall is not None:
            wall_x, door_y = s.batch.wall[0].tolist()
            lines.append(f"wall at x = {wall_x:.3f}, door at y = {door_y:.3f} +- {cfg.door_half:g}")
        return lines

    def draw_truth(self) -> None:
        s, cfg, side = self.session, self.session.cfg, self.side
        ox, oy = self.right

        def at(x: float, y: float) -> tuple[int, int]:
            return (round(ox + x * side), round(oy + y * side))

        self.screen.set_clip(pygame.Rect(ox, oy, side, side))
        self.screen.fill(PANEL)
        inset = round(cfg.margin * side)  # the objects never leave this frame
        pygame.draw.rect(self.screen, FRAME, pygame.Rect(ox + inset, oy + inset, side - 2 * inset, side - 2 * inset), 1)
        if s.batch.wall is not None:
            wall_x, door_y = s.batch.wall[0].tolist()
            x = at(wall_x, 0.0)[0]
            pygame.draw.line(self.screen, WALL, (x, oy), (x, at(0.0, max(0.0, door_y - cfg.door_half))[1]), 3)
            pygame.draw.line(self.screen, WALL, (x, at(0.0, min(1.0, door_y + cfg.door_half))[1]), (x, oy + side), 3)
        places = s.positions()
        if "agent" in places:
            # The reward is minus the length of this line.
            if cfg.reward == "chase":
                spot = places["stoch"]
            elif cfg.reward == "door":
                spot = tuple(s.batch.wall[0].tolist())
            else:
                spot = (0.5, 0.5)
            target = at(*spot)
            pygame.draw.line(self.screen, NOTE, at(*places["agent"]), target, 1)
            pygame.draw.line(self.screen, NOTE, (target[0] - 7, target[1]), (target[0] + 7, target[1]), 1)
            pygame.draw.line(self.screen, NOTE, (target[0], target[1] - 7), (target[0], target[1] + 7), 1)
        for name, (x, y) in places.items():
            colour, radius = s.world.style(name)
            rgb = tuple(round(255 * c) for c in colour)
            centre = at(x, y)
            reach = max(6, round(2 * radius * side))  # here the blob has faded to 14 % of its peak
            pygame.draw.circle(self.screen, rgb, centre, reach, 1)
            pygame.draw.circle(self.screen, rgb, centre, 5)
            label = self.font.render(name, True, INK)
            lx = centre[0] + reach + 5
            if lx + label.get_width() > ox + side:
                lx = centre[0] - reach - 5 - label.get_width()
            self.screen.blit(label, (lx, centre[1] - label.get_height() // 2))
        self.screen.set_clip(None)

    def draw(self) -> None:
        s = self.session
        self.screen.fill(BACKDROP)
        self.text([f"What the model sees ({s.cfg.size} x {s.cfg.size} pixels)"], self.left[0], GAP, DIM)
        self.text(["The true state behind it"], self.right[0], GAP, DIM)
        if self.picture is None:
            self.picture = to_surface(s.observation(), self.full_range, self.side)
        self.screen.blit(self.picture, self.left)
        self.draw_truth()
        self.text(self.wrapped(self.state_lines())[: self.rows], GAP, self.text_top, INK)
        if self.show_help:
            self.text(self.help[: self.rows], self.right[0], self.text_top, DIM)
        if self.note and pygame.time.get_ticks() < self.note_until:
            self.text([self.note], GAP, self.text_top + self.rows * self.row, NOTE)

    def screenshot(self) -> None:
        s = self.session
        folder = ROOT / "results" / "play"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        path = folder / f"dotworld-{stamp}-episode{s.episode}-frame{s.t + 1}.png"
        pygame.image.save(self.screen, str(path))
        self.say(f"saved {path.relative_to(ROOT)}")

    # ------------------------------------------------------------------ main loop

    def run(self) -> None:
        clock = pygame.time.Clock()
        owed = 0.0  # seconds since the last step of the world
        try:
            while self.running:
                elapsed = clock.tick(60) / 1000.0
                once = self.events()
                period = 1.0 / self.rate
                if self.paused:
                    owed, due = 0.0, once
                else:
                    owed += elapsed
                    due = owed >= period
                    if due:
                        owed = min(owed - period, period)  # never more than one step behind
                if due:
                    keyboard, mouse = self.keyboard_action(), self.mouse_action()
                    self.session.step(keyboard if mouse is None else mouse)
                    self.picture = None
                self.draw()
                pygame.display.flip()
        finally:
            pygame.quit()


def main(argv: list[str] | None = None) -> int:
    worlds = experiment_worlds()
    parser = argparse.ArgumentParser(prog="python -m jepalab.play", description="Play DotWorld by hand.")
    parser.add_argument("--world", default=next(iter(worlds)), metavar="NAME",
                        help="the world to start in, e.g. exp2/walls or just walls (--list shows them all)")
    parser.add_argument("--list", action="store_true", help="print the worlds and their keys, then exit")
    parser.add_argument("--set", dest="overrides", nargs="+", action="extend", default=[], metavar="KEY=VALUE",
                        help="change settings of the starting world, e.g. bg_strength=0.3 stoch_sigma=0.15 size=64")
    parser.add_argument("--episode", type=int, default=400,
                        help="frames per episode; 0 keeps the short episodes the experiments train on")
    parser.add_argument("--rate", type=float, default=8.0, help="steps of the world per second (1 to 60)")
    parser.add_argument("--panel", type=int, default=384, help="approximate side of each panel in pixels")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.list:
        print("key  world              frames  differs from the plain world in")
        for key, (name, cfg) in zip(DIGITS + " " * len(worlds), worlds.items()):
            print(f"{key:<5}{name:<19}{cfg.T:<8}{differences(cfg)}")
        return 0
    if args.episode < 0 or args.episode == 1:
        parser.error("--episode takes 0 or a length of at least 2")
    if args.panel < 64:
        parser.error("--panel must be at least 64")

    torch.set_num_threads(1)  # one tiny frame at a time: more threads would only add jitter
    try:
        name = find_world(worlds, args.world)
        cfg = apply_overrides(worlds[name], args.overrides)
        if args.episode:
            cfg = dataclasses.replace(cfg, T=args.episode)
        session = Session(cfg, args.seed)
    except (KeyError, TypeError, ValueError) as err:
        parser.error(str(err.args[0]))
    if pygame is None:
        print("pygame is not installed. Start the viewer with:\n"
              "    uv run --group play python -m jepalab.play", file=sys.stderr)
        return 1
    try:
        viewer = Viewer(worlds, session, f"{name} (modified)" if args.overrides else name, args)
    except pygame.error as err:
        pygame.quit()
        print(f"could not open a window: {err}", file=sys.stderr)
        return 1
    viewer.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
