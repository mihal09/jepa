"""Run the conditions of one experiment.

    python -m jepalab.run exp1 --list
    python -m jepalab.run exp1 --smoke
    python -m jepalab.run exp1 --seeds 0 1 2
    python -m jepalab.run exp2 --only 'static-*' --set world.bg_strength=0.3 --out results_bg03

Nothing of value lives only in the terminal. A grid leaves in results/<experiment>/:

    run.log                        every line the grid printed, time-stamped, appended across invocations
    <condition>/seed<k>.json       configuration, metrics, loss history, tracking during training, provenance
    <condition>/seed<k>.log        the lines of that run alone (kept even if the run is killed half-way)
    <condition>/seed<k>.error.txt  the traceback, if the run failed

The weights of flat models go to a directory of their own next to the results, which git ignores:
weights/results/<experiment>/<condition>/seed<k>.pt (about 7 MB each; `flat.load_flat` reads them).

A run whose JSON file exists is skipped, so an interrupted grid resumes where it stopped. That
holds only if the file was made with the same configuration: a result of a different
configuration (another --steps or --set, or defaults that have changed since) is neither reused
nor overwritten, and the run is refused until --force or a separate --out is given. A result
that is older than a configuration field counts as made with that field's neutral value
(compat.py), so adding a field does not orphan the results that exist.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import fnmatch
import json
import logging
import math
import os
import platform
import shlex
import signal
import sys
import time
import traceback
from pathlib import Path

import torch

from . import ROOT
from .cifar import run_cifar
from .compat import with_later_fields
from .device import pick_device
from .experiments import EXPERIMENTS, Condition, shrink
from .flat import run_flat
from .hier import run_hier
from .overrides import apply_overrides

RUNNERS = {"flat": run_flat, "hier": run_hier, "cifar": run_cifar}

LOG = logging.getLogger("jepalab")
_LOGGERS = ("jepalab", "py.warnings")  # the second one carries Python warnings


# ---------------------------------------------------------------------- configuration


def final_config(cond: Condition, seed: int, args: argparse.Namespace):
    cfg = cond.cfg
    for pair in args.overrides:
        key = pair.partition("=")[0].strip()
        if key == "seed":
            raise TypeError("seeds are chosen with --seeds, not with --set seed=...")
        if key == "steps" and cond.kind != "cifar":
            raise TypeError("the number of training steps is set with --steps, not with --set steps=...")
    if args.steps is not None:
        if cond.kind == "cifar":
            raise TypeError("this experiment counts epochs: use --set epochs=N instead of --steps")
        if args.steps < 1:
            raise TypeError("--steps must be at least 1")
        if cfg.steps > 0:  # a condition with zero steps is an untrained control and stays one
            # A shorter run keeps the shape of its schedule: the warm-up shrinks with it.
            cfg = dataclasses.replace(cfg, steps=args.steps, warmup=min(cfg.warmup, max(1, args.steps // 10)))
    cfg = apply_overrides(cfg, args.overrides)
    cfg = dataclasses.replace(cfg, seed=seed)
    return shrink(cond.kind, cfg) if args.smoke else cfg


# ---------------------------------------------------------------------- logs and result files


def _file_handler(path: Path, mode: str) -> logging.FileHandler:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, mode=mode, encoding="utf-8")  # flushes after every line
    handler.setFormatter(logging.Formatter("%(asctime)s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    return handler


def setup_logging(grid_log: Path, quiet: bool) -> None:
    """Send every message to the terminal and, time-stamped, to a file that outlives it. Python
    warnings (for instance about operators that fall back from the Apple GPU to the CPU) go the
    same way. `quiet` hides the progress lines from the terminal only; the files keep them."""
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(message)s"))
    console.setLevel(logging.INFO if quiet else logging.DEBUG)
    grid = _file_handler(grid_log, "a")
    for name in _LOGGERS:
        logger = logging.getLogger(name)
        for old in list(logger.handlers):
            logger.removeHandler(old)
            old.close()
        logger.addHandler(console)
        logger.addHandler(grid)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
    logging.captureWarnings(True)


@contextlib.contextmanager
def also_log_to(path: Path):
    """For the duration of one run, copy the log into a file of that run's own."""
    handler = _file_handler(path, "w")
    for name in _LOGGERS:
        logging.getLogger(name).addHandler(handler)
    try:
        yield
    finally:
        for name in _LOGGERS:
            logging.getLogger(name).removeHandler(handler)
        handler.close()


def progress(message: str) -> None:
    """Callback handed to the runners: one line per logging interval of a run."""
    LOG.debug("      %s", message)


def _stop_on_signal(signum: int, _frame) -> None:
    # The signal can arrive twice (once directly, once passed on by a parent process); a second
    # copy must not interrupt the orderly stop that the first one started.
    signal.signal(signum, signal.SIG_IGN)
    raise KeyboardInterrupt(signal.Signals(signum).name)


def note_termination_in_log() -> None:
    """Turn a polite kill (SIGTERM) or a closed terminal (SIGHUP) into an orderly stop, so that
    the log says why the grid ended. A signal that is being ignored, as SIGHUP is under nohup,
    stays ignored."""
    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is not None and signal.getsignal(sig) is not signal.SIG_IGN:
            signal.signal(sig, _stop_on_signal)


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _clean(obj):
    """JSON has no NaN or infinity: they become null."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(key): _clean(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(value) for value in obj]
    return obj


def write_json(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(_clean(result), indent=1, allow_nan=False, default=str), encoding="utf-8")
    os.replace(partial, path)  # a run killed half-way never leaves a truncated result


def save_weights(path: Path, state: dict, cfg) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".pt.partial")
    torch.save({"config": dataclasses.asdict(cfg), "state": state}, partial)
    os.replace(partial, path)


def same_config(path: Path, cfg) -> bool:
    """Whether the result file at `path` was made with the configuration `cfg`. Fields that the
    file is too old to hold are read at their neutral values."""
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        stored = with_later_fields(data.get("kind"), data["config"])
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return False
    # Compare in the form a configuration has after a trip through JSON (tuples become lists).
    return stored == json.loads(json.dumps(_clean(dataclasses.asdict(cfg))))


def headline(result: dict) -> str:
    """The few numbers worth seeing while a grid is running."""
    try:
        return _headline(result)
    except (KeyError, TypeError, ValueError):  # a summary line must never stop a grid
        return "(no summary)"


def _headline(result: dict) -> str:
    if result.get("diverged"):
        return "DIVERGED: the loss stopped being finite, no metrics"
    metrics = result.get("metrics") or {}
    bits: list[str] = []
    if result.get("kind") == "flat":
        for key in ("rankme", "total_std", "plan_success", "wall_skill"):
            if key in metrics:
                bits.append(f"{key} {metrics[key]:.3g}")
        bits += [f"sens[{name}] {value:.2f}" for name, value in metrics.get("sens", {}).items()]
        for part, within in metrics.get("part_sens", {}).items():
            bits += [f"{part}[{name}] {value:.2f}" for name, value in within.items()]
        bits += [f"R2[{name}] {value:.2f}" for name, value in metrics.get("lin_r2", {}).items()]
    elif result.get("kind") == "hier":
        for name, head in metrics.get("heads", {}).items():
            r2 = ", ".join(f"{factor} {value:.2f}" for factor, value in head.get("lin_r2", {}).items())
            bits.append(f"{name}: rankme {head.get('rankme', math.nan):.1f}, R2 {r2}")
    else:
        bits += [f"acc[{name}] {value:.3f}" for name, value in metrics.get("acc", {}).items()]
    return "; ".join(bits)


# ---------------------------------------------------------------------- command line


def _matches(name: str, patterns: list[str] | None) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns or [])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m jepalab.run", description="Run one experiment's conditions.")
    parser.add_argument("experiment", choices=sorted(EXPERIMENTS))
    parser.add_argument("--list", action="store_true", help="print the conditions and exit")
    # The list options use "extend", so that giving one twice adds to it instead of replacing it.
    parser.add_argument("--seeds", type=int, nargs="+", action="extend", help="default: 0 1 2 (0 with --smoke)")
    parser.add_argument("--only", nargs="+", action="extend", metavar="GLOB",
                        help="run only the conditions matching a pattern")
    parser.add_argument("--skip", nargs="+", action="extend", metavar="GLOB",
                        help="leave out the conditions matching a pattern")
    parser.add_argument("--extras", action="store_true", help="include the optional conditions")
    parser.add_argument("--steps", type=int,
                        help="training steps per run (overrides the configuration; the warm-up shrinks along)")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--amp", action="store_true",
                        help="train with reduced precision for speed (bfloat16 and TF32 on CUDA, float16 on MPS); "
                             "off by default because it blurs what happens close to collapse")
    parser.add_argument("--smoke", action="store_true", help="a few steps per run, to check that everything runs")
    parser.add_argument("--force", action="store_true", help="rerun even where a result file exists")
    parser.add_argument("--quiet", action="store_true", help="no progress lines in the terminal (the logs keep them)")
    parser.add_argument("--out", help="results directory (default: results/ in the project)")
    parser.add_argument("--set", dest="overrides", nargs="+", action="extend", default=[], metavar="KEY=VALUE",
                        help="override configuration fields of every selected condition, e.g. world.size=64")
    args = parser.parse_args(argv)

    title, make = EXPERIMENTS[args.experiment]
    conditions = [
        (order, cond)
        for order, cond in enumerate(make())
        if (not args.only or _matches(cond.name, args.only)) and not _matches(cond.name, args.skip)
    ]
    if args.list:
        print(f"{args.experiment}: {title}")
        for _, cond in conditions:
            print(f"  {cond.name:<30}{'' if cond.core else '  (only with --extras)'}")
        return 0
    named = args.only or []
    conditions = [(order, cond) for order, cond in conditions if cond.core or args.extras or cond.name in named]
    if not conditions:
        parser.error("no condition matches")

    seeds = args.seeds if args.seeds is not None else ([0] if args.smoke else [0, 1, 2])
    try:
        # Seeds form the outer loop: a complete first pass gives a full table early.
        jobs = [(order, cond, seed, final_config(cond, seed, args)) for seed in seeds for order, cond in conditions]
    except (KeyError, TypeError) as err:
        parser.error(str(err.args[0]))

    root = Path(args.out) if args.out else ROOT / "results"
    # Next to the results and not among them, so that adding the results to git leaves them out.
    weights_dir = root.parent / "weights" / root.name
    if args.smoke:
        root, weights_dir = root / "_smoke", weights_dir / "_smoke"
    out_dir, weights_dir = root / args.experiment, weights_dir / args.experiment
    grid_log = out_dir / "run.log"
    command = shlex.join(["python", "-m", "jepalab.run", *(sys.argv[1:] if argv is None else argv)])
    setup_logging(grid_log, args.quiet)
    note_termination_in_log()
    LOG.info("==== %s", command)

    done = skipped = failed = blocked = 0
    try:
        dev = pick_device(args.device, args.amp)
        LOG.info("%s (%s): %d runs on %s", args.experiment, title, len(jobs), dev.describe())
        LOG.info("torch %s, python %s, %s", torch.__version__, platform.python_version(), platform.platform())
        LOG.info("results and logs in %s, weights in %s", out_dir, weights_dir)

        # Decide up front what happens to each run, so that results which are in the way are
        # announced at the start and not somewhere in the middle of the night.
        plan = []
        for order, cond, seed, cfg in jobs:
            path = out_dir / cond.name / f"seed{seed}.json"
            if args.force or args.smoke or not path.exists():
                state = "run"
            else:
                state = "skip" if same_config(path, cfg) else "blocked"
            plan.append((state, order, cond, seed, cfg, path))
        in_the_way = sum(state == "blocked" for state, *_ in plan)
        if in_the_way:
            LOG.info("WARNING: %d runs will not start, because results made with a different configuration are in "
                     "the way. --force replaces them; --out DIR keeps both.", in_the_way)

        for i, (state, order, cond, seed, cfg, path) in enumerate(plan, 1):
            error_path = path.with_suffix(".error.txt")
            label = f"[{i}/{len(plan)}] {cond.name} seed {seed}"
            if state == "skip":
                skipped += 1
                LOG.info("%s: result exists, skipped (--force reruns it)", label)
                continue
            if state == "blocked":
                blocked += 1
                LOG.info("%s: NOT RUN, %s holds a result of a different configuration", label, path)
                continue
            with also_log_to(path.with_suffix(".log")):
                LOG.info("%s: started", label)
                began, started = _now(), time.time()
                try:
                    result = RUNNERS[cond.kind](cfg, dev, progress)
                except Exception:  # noqa: BLE001
                    # Deliberately broad: one broken condition should not cost the rest of an
                    # overnight grid. The traceback is kept next to where the result would be.
                    failed += 1
                    trace = traceback.format_exc()
                    error_path.write_text(trace, encoding="utf-8")
                    LOG.info("%s: FAILED with %s; traceback in %s", label, trace.strip().splitlines()[-1], error_path)
                    if path.exists():
                        # An older result must not stand in for the run that has just failed.
                        aside = path.with_suffix(".json.stale")
                        os.replace(path, aside)
                        LOG.info("%s: the older result was moved to %s", label, aside)
                    continue
                finally:
                    dev.release()
                result.update(
                    experiment=args.experiment, condition=cond.name, order=order, seed=seed, smoke=args.smoke,
                    meta={
                        "started": began,
                        "finished": _now(),
                        "command": command,
                        "torch": torch.__version__,
                        "python": platform.python_version(),
                        "platform": platform.platform(),
                    },
                )
                weights = result.pop("weights", None)
                if weights is not None:
                    save_weights(weights_dir / cond.name / f"seed{seed}.pt", weights, cfg)
                write_json(path, result)
                error_path.unlink(missing_ok=True)
                done += 1
                minutes = (time.time() - started) / 60.0
                LOG.info("%s: done in %.1f min | %s", label, minutes, headline(result))
    except KeyboardInterrupt as stop:
        reason = f" by {stop}" if str(stop) else ""
        LOG.info("interrupted%s; finished runs are kept and the same command resumes the grid", reason)
        return 130
    except Exception:
        LOG.exception("the grid stopped on an unexpected error")
        raise

    LOG.info("finished: %d done, %d skipped, %d failed, %d not run (a different configuration's result in the way); "
             "log in %s", done, skipped, failed, blocked, grid_log)
    return 1 if failed or blocked else 0


if __name__ == "__main__":
    sys.exit(main())
