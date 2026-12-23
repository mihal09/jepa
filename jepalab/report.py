"""Aggregate an experiment's result files over seeds and print a markdown table.

    python -m jepalab.report exp1
    python -m jepalab.report exp1 --names                      # which metrics exist
    python -m jepalab.report exp4 --metrics 'future_r2/*' copy_skill
    python -m jepalab.report exp2 --only 'static-*' --csv exp2.csv
    python -m jepalab.report exp6 --per-seed                   # every run in a row of its own

Cells show the mean over seeds, followed by the half-width of the 95 % confidence interval
(Student t) when there are at least two seeds. For the hierarchical experiment every
prediction head is a row of its own, named <condition>:<head>, and so is every level of the
backbone, named <condition>:raw_L<level>. Where seeds end in different places, a mean
describes none of them: --per-seed prints one row per run, named "<row> [seed k]".

Besides printing, every invocation stores the printed table in results/<experiment>/report.md
and all metrics of all rows in results/<experiment>/report.csv (--no-save turns that off).
With --per-seed the two files are report_seeds.md and report_seeds.csv.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import fnmatch
import json
import math
import shlex
import sys
from pathlib import Path

from . import ROOT
from .compat import with_later_fields

# two-sided 95 % critical values of Student's t for 1..30 degrees of freedom
_T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)

DEFAULT_METRICS = {
    "exp1": ["total_std", "rankme", "sens/agent", "sens/background", "lin_r2/agent", "within_r2/agent",
             "rollout_skill/agent@4", "plan_success"],
    "exp2": ["rankme", "sens/agent", "sens/background", "sens/distractor", "sens/wall", "lin_r2/agent",
             "within_r2/agent", "lin_r2/wall", "plan_success"],
    "exp3": ["rankme", "sens/stoch", "lin_r2/agent", "lin_r2/stoch", "mlp_r2/stoch", "rollout_skill/agent@1"],
    "exp4": ["rankme", "copy_skill", "sens/background", "lin_r2/*"],
    "exp5": ["acc/*", "rankme/*"],
    "exp6": ["sens/agent", "sens/distractor", "lin_r2/agent", "lin_r2/distractor", "plan_success"],
    "exp7": ["sens/agent", "sens/background", "sens/distractor", "lin_r2/agent", "plan_success"],
    "exp8": ["rankme", "sens/agent", "sens/background", "sens/wall", "lin_r2/agent", "lin_r2/wall", "plan_success"],
    "exp9": ["rankme", "copy_skill", "sens/*", "lin_r2/*"],
    "exp10": ["total_std", "rankme", "sens/agent", "sens/background", "sens/distractor", "lin_r2/agent",
              "within_r2/agent", "plan_success"],
    "exp11": ["sens/agent", "sens/wall", "sens/background", "lin_r2/agent", "lin_r2/wall", "wall_skill",
              "plan_success", "plan_success_wall", "plan_success_open"],
    "exp12": ["rankme", "sens/agent", "sens/background", "sens/wall", "lin_r2/agent", "lin_r2/wall", "wall_skill",
              "plan_success", "plan_success_wall"],
    "exp13": ["sens/agent", "sens/background", "sens/distractor", "sens/wall", "lin_r2/agent", "lin_r2/wall",
              "wall_skill", "plan_success", "plan_success_wall", "plan_agent_success"],
    "exp14": ["sens/agent", "sens/distractor", "lin_r2/agent", "lin_r2/distractor", "plan_success"],
    "exp15": ["rankme", "sens/agent", "sens/distractor", "sens/background", "lin_r2/agent", "settled_at",
              "plan_success", "plan_rank_predicted"],
    "exp16": ["sens/agent", "sens/background", "sens/distractor", "sens/wall", "lin_r2/agent", "lin_r2/wall",
              "settled_at", "plan_success", "plan_rank_predicted"],
    "exp17": ["rankme", "sens/agent", "sens/background", "sens/camera", "lin_r2/agent", "lin_r2/camera",
              "plan_success", "plan_rank_predicted"],
    "exp18": ["rankme", "sens/agent", "sens/distractor", "lin_r2/agent", "lin_r2/distractor", "settled_at",
              "plan_success"],
    "exp21": ["sens/agent", "sens/wall", "lin_r2/agent", "lin_r2/wall", "wall_skill", "plan_success",
              "plan_success_wall", "plan_rank_encoded", "plan_rank_predicted"],
    "exp23": ["sens/agent", "sens/background", "lin_r2/agent", "settled_at", "plan_success", "plan_rank_predicted"],
}
WIDE_LIMIT = 10  # more metric columns than this are printed one per line


def flatten(tree: dict, prefix: str = "") -> dict[str, float]:
    """{'lin_r2': {'agent': 0.9}} -> {'lin_r2/agent': 0.9}; null becomes NaN, non-numbers are dropped."""
    out: dict[str, float] = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "/"))
        elif value is None:
            out[name] = math.nan
        elif isinstance(value, (bool, int, float)):
            out[name] = float(value)
    return out


def rows_of(data: dict, fallback_name: str) -> dict[str, dict[str, float]]:
    """The table rows that one result file contributes: row label -> metrics."""
    name = data.get("condition", fallback_name)
    metrics = data.get("metrics") or {}
    seconds = data.get("train_seconds")
    common = {
        "train_minutes": seconds / 60.0 if isinstance(seconds, (int, float)) else math.nan,
        "diverged": float(bool(data.get("diverged"))),
    }
    if data.get("kind") != "hier":
        return {name: {**flatten(metrics), **common}}
    rows = {name: {**flatten({"cka": metrics.get("cka") or {}}), **common}}
    for head, values in (metrics.get("heads") or {}).items():
        rows[f"{name}:{head}"] = flatten(values)
    for level, values in (metrics.get("levels") or {}).items():
        rows[f"{name}:raw_{level}"] = flatten(values)
    return rows


def load(
    exp_dir: Path, per_seed: bool = False
) -> tuple[list[str], dict[str, dict[str, list[float]]], dict[str, int], dict[str, list[str]]]:
    """Row labels in experiment order, the values of every metric per row, seeds per row, and
    what should not be averaged without a second look: conditions whose seeds were made with
    different configurations ("config") or on different devices or precisions ("device").
    With `per_seed` every run is a row of its own, "<row> [seed k]", in the order of the seeds."""
    values: dict[str, dict[str, list[float]]] = {}
    position: dict[str, tuple[float, int, float]] = {}
    seeds: dict[str, int] = {}
    seen: dict[str, dict[str, set[str]]] = {"config": {}, "device": {}}
    for path in sorted(exp_dir.glob("*/seed*.json")):
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        condition = data.get("condition", path.parent.name)
        # A file that is older than a configuration field holds that field's neutral value.
        stored = with_later_fields(data.get("kind"), data.get("config") or {})
        config = {key: value for key, value in stored.items() if key != "seed"}
        seen["config"].setdefault(condition, set()).add(json.dumps(config, sort_keys=True))
        seen["device"].setdefault(condition, set()).add(str(data.get("device")))
        seed = data.get("seed")
        if not isinstance(seed, int):
            seed = path.stem.removeprefix("seed")  # a file without the entry: go by its name
        rank = float(seed) if per_seed and isinstance(seed, int) else 0.0
        for i, (label, metrics) in enumerate(rows_of(data, path.parent.name).items()):
            if per_seed:
                label = f"{label} [seed {seed}]"
            position.setdefault(label, (float(data.get("order", math.inf)), i, rank))
            seeds[label] = seeds.get(label, 0) + 1
            bucket = values.setdefault(label, {})
            for name, value in metrics.items():
                bucket.setdefault(name, []).append(value)
    labels = sorted(values, key=lambda label: (position[label], label))
    mixed = {kind: sorted(name for name, kinds in found.items() if len(kinds) > 1) for kind, found in seen.items()}
    return labels, values, seeds, mixed


def summarise(values: list[float]) -> tuple[float, float, int]:
    """Mean, half-width of the 95 % confidence interval, number of finite values."""
    finite = [v for v in values if math.isfinite(v)]
    n = len(finite)
    if n == 0:
        return math.nan, math.nan, 0
    mean = sum(finite) / n
    if n == 1:
        return mean, math.nan, 1
    var = sum((v - mean) ** 2 for v in finite) / (n - 1)
    t = _T95[n - 2] if n - 2 < len(_T95) else 1.96
    return mean, t * math.sqrt(var / n), n


def cell(values: list[float], seeds: int) -> str:
    mean, half, n = summarise(values)
    if n == 0:
        return "—"
    text = f"{mean:.3f}" if n == 1 else f"{mean:.3f} ± {half:.3f}"
    return text if n == seeds else f"{text} (n={n})"


def pick(patterns: list[str], available: list[str]) -> list[str]:
    chosen: list[str] = []
    for pattern in patterns:
        chosen += [name for name in available if fnmatch.fnmatchcase(name, pattern) and name not in chosen]
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m jepalab.report", description="Tabulate an experiment's results.")
    parser.add_argument("experiment")
    parser.add_argument("--metrics", nargs="+", action="extend", metavar="GLOB",
                        help="metric names or patterns, e.g. 'lin_r2/*'")
    parser.add_argument("--only", nargs="+", action="extend", metavar="GLOB",
                        help="keep only the rows matching a pattern")
    parser.add_argument("--names", action="store_true", help="list the available metric names and exit")
    parser.add_argument("--long", action="store_true", help="one line per row and metric")
    parser.add_argument("--per-seed", action="store_true",
                        help="one row per run instead of the mean over seeds (saved as report_seeds.*)")
    parser.add_argument("--smoke", action="store_true", help="read the results of --smoke runs")
    parser.add_argument("--out", help="results directory (default: results/ in the project)")
    parser.add_argument("--csv", metavar="PATH", help="write every metric of every row to this CSV file as well")
    parser.add_argument("--no-save", action="store_true", help="print only; leave report.md and report.csv alone")
    args = parser.parse_args(argv)

    root = Path(args.out) if args.out else ROOT / "results"
    exp_dir = (root / "_smoke" if args.smoke else root) / args.experiment
    all_labels, values, seeds, mixed = load(exp_dir, args.per_seed)
    labels = all_labels
    if args.only:
        # A pattern selects rows by their name without the seed, in both layouts.
        labels = [
            label for label in labels if any(fnmatch.fnmatchcase(label.partition(" [seed ")[0], p) for p in args.only)
        ]
    if not labels:
        print(f"no results in {exp_dir}", file=sys.stderr)
        return 1

    available = sorted({name for label in labels for name in values[label]})
    if args.names:
        print("\n".join(available))
        return 0
    patterns = args.metrics or DEFAULT_METRICS.get(args.experiment, ["*"])
    metrics = pick(patterns, available)
    if not metrics:
        print(f"no metric matches {patterns}; --names lists what exists", file=sys.stderr)
        return 1

    def has_data(label: str) -> bool:
        return any(summarise(values[label].get(metric, []))[2] for metric in metrics)

    def table_row(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    shown = [label for label in labels if has_data(label)]
    counted = not args.per_seed  # a row per run needs no column that counts its seeds
    summary = "mean ± 95 % CI over seeds" if counted else "one per run"
    lines = [f"## {args.experiment}: {len(shown)} rows, {summary}", ""]
    if args.long or len(metrics) > WIDE_LIMIT:
        head = ["row", "metric", "value"] + (["seeds"] if counted else [])
        lines += [table_row(head), "|" + "---|" * len(head)]
        for label in shown:
            for metric in metrics:
                text = cell(values[label].get(metric, []), seeds[label])
                if text != "—":
                    count = [str(seeds[label])] if counted else []
                    lines.append(table_row([label, f"`{metric}`", text, *count]))
    else:
        head = ["row"] + (["seeds"] if counted else []) + [f"`{metric}`" for metric in metrics]
        lines += [table_row(head), "|" + "---|" * len(head)]
        for label in shown:
            count = [str(seeds[label])] if counted else []
            cells = [cell(values[label].get(metric, []), seeds[label]) for metric in metrics]
            lines.append(table_row([label, *count, *cells]))

    diverged = [label for label in labels if any(v > 0 for v in values[label].get("diverged", []))]
    if diverged:
        lines += ["", f"Diverged{' in at least one seed' if counted else ''}: {', '.join(diverged)}"]
    if mixed["config"]:
        names = ", ".join(mixed["config"])
        what = "are averaged together in" if counted else "stand side by side in"
        lines += ["", f"WARNING: seeds made with different configurations {what}: {names}"]
    if mixed["device"]:
        names = ", ".join(mixed["device"])
        what = "are averaged together in" if counted else "stand side by side in"
        lines += ["", f"Note: seeds that ran on different devices or precisions {what}: {names}"]
    errors = sorted(exp_dir.glob("*/seed*.error.txt"))
    if errors:
        lines += ["", f"{len(errors)} failed runs left a traceback, e.g. {errors[0]}"]
    print("\n".join(lines))

    def write_csv(path: Path) -> None:
        """Every metric of every row, whatever was selected for the printed table."""
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["row", "metric", "mean", "ci95", "n", "seeds"])
            for label in all_labels:
                for metric in sorted(values[label]):
                    mean, half, n = summarise(values[label][metric])
                    writer.writerow([label, metric, mean, half, n, seeds[label]])

    # The table just printed and the complete numbers are kept next to the results, so a report
    # is never only in the terminal.
    written = []
    if not args.no_save:
        stamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        command = shlex.join(["python", "-m", "jepalab.report", *(sys.argv[1:] if argv is None else argv)])
        stem = "report_seeds" if args.per_seed else "report"  # the two layouts do not overwrite each other
        table_path, csv_path = exp_dir / f"{stem}.md", exp_dir / f"{stem}.csv"
        header = f"Generated {stamp} with `{command}`"
        table_path.write_text(header + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
        write_csv(csv_path)
        written += [table_path, csv_path]
    if args.csv:
        write_csv(Path(args.csv))
        written.append(Path(args.csv))
    if written:
        print("\nsaved " + ", ".join(str(path) for path in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
