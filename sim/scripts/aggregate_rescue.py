#!/usr/bin/env python3
"""Put the results of several rescue finale walks into one benchmark table.

Every run folder holds the ``summary.json`` that ``rescue_finale.py`` writes after a walk of one or more robots.
This script reads many of them (other sites, other people) and reports, per walk and over all of them, how many
robots arrived, how many were a strict success (arrived, held without a fall, stopped within the success radius
of a real person), the falls, the arrival times and how far from the person's centre the robots stopped.

The pooled rates come with a 95 % Wilson score interval that counts every robot as one trial. The robots of one
walk follow the same route from nearly the same spot, so they are far from independent: read the interval as a
lower bound on the uncertainty, next to the per-walk rates and the number of walks.

Writes ``benchmark.csv`` (one row per walk), ``benchmark.json`` (the rows and the aggregate) and ``benchmark.md``
(both as tables) into ``--out`` (default: a folder ``benchmark`` next to the first run), and prints the tables.
Summaries written before the strict rule existed still count for arrivals, falls and times; their strict columns
stay empty.

Example (after ``scripts/run_rescue_benchmark.sh --seeds 0-4`` at the repository root)::

    python scripts/aggregate_rescue.py runs/rescue_s*
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

Z95 = 1.959964
"""Normal quantile of a two-sided 95 % interval."""

COLUMNS = (
    "run",
    "sar_seed",
    "goal",
    "goal_pose",
    "planned_length_m",
    "robots",
    "arrived",
    "strict",
    "strict_rate",
    "strict_low95",
    "strict_high95",
    "strict_failures",
    "falls",
    "robots_with_falls",
    "falls_after_arrival",
    "time_mean_s",
    "time_min_s",
    "time_max_s",
    "stop_mean_m",
    "stop_min_m",
    "stop_max_m",
    "interrupted",
)
"""Columns of ``benchmark.csv``, in order."""


def wilson_interval(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """Wilson score interval ``(low, high)`` of the rate ``k / n``; None without trials."""
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / denom
    return (0.0 if k == 0 else max(0.0, centre - half), 1.0 if k == n else min(1.0, centre + half))


def spread(values: list[float]) -> dict | None:
    """Count, mean, sample standard deviation (0 for one value), minimum and maximum; None without values."""
    if not values:
        return None
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def robots_of(summary: dict) -> list[dict]:
    """The per-robot records of a summary: ``envs`` for several robots, the top level (robot 0) for one."""
    envs = summary.get("envs")
    return envs if isinstance(envs, list) and envs else [summary]


def read_run(run_dir: Path) -> tuple[dict, list[dict]] | None:
    """One row of the table and the run's robots from ``run_dir/summary.json``; None without a usable summary."""
    try:
        summary = json.loads((run_dir / "summary.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(summary, dict) or "outcome" not in summary:
        return None
    robots = robots_of(summary)
    for r in robots:  # older summaries know "success" (= arrived) only
        r.setdefault("arrived", bool(r.get("success")))
    has_strict = all("strict_success" in r for r in robots)
    arrived = [r for r in robots if r["arrived"]]
    n = len(robots)
    strict = sum(bool(r["strict_success"]) for r in robots) if has_strict else None
    interval = wilson_interval(strict, n) if strict is not None else None
    reasons = Counter(r.get("strict_failure") for r in robots if has_strict and r.get("strict_failure"))
    times = [float(r["time_s"]) for r in arrived if r.get("time_s") is not None]
    stops = [float(r["success_distance_m"]) for r in arrived if r.get("success_distance_m") is not None]
    goal = summary.get("goal_pin") or {}
    t, d = spread(times), spread(stops)
    row = {
        "run": run_dir.name,
        "sar_seed": summary.get("sar_seed"),
        "goal": goal.get("id"),
        "goal_pose": goal.get("pose") or None,
        "planned_length_m": summary.get("planned_length_m"),
        "robots": n,
        "arrived": len(arrived),
        "strict": strict,
        "strict_rate": None if strict is None else strict / n,
        "strict_low95": None if interval is None else interval[0],
        "strict_high95": None if interval is None else interval[1],
        "strict_failures": "; ".join(f"{c} {k}" for k, c in sorted(reasons.items())) or None,
        "falls": int(sum(int(r.get("falls") or 0) for r in robots)),
        "robots_with_falls": sum(bool(r.get("falls")) for r in robots),
        "falls_after_arrival": sum(int(r.get("falls_after_arrival") or 0) for r in robots) if has_strict else None,
        "time_mean_s": None if t is None else t["mean"],
        "time_min_s": None if t is None else t["min"],
        "time_max_s": None if t is None else t["max"],
        "stop_mean_m": None if d is None else d["mean"],
        "stop_min_m": None if d is None else d["min"],
        "stop_max_m": None if d is None else d["max"],
        "interrupted": summary.get("interrupted"),
    }
    return row, robots


def pooled(k: int, n: int) -> dict | None:
    """A pooled count, its rate and its Wilson interval; None without trials."""
    if n <= 0:
        return None
    return {"k": k, "n": n, "rate": k / n, "interval95": list(wilson_interval(k, n))}


def aggregate(rows: list[dict], robots: list[list[dict]]) -> dict:
    """The benchmark's numbers over the walks that ran to the end; walks without the strict rule are left out of its
    counts. An interrupted walk (Ctrl+C, an error) is listed but not counted: its robots did not get the chance."""
    stopped = [row["run"] for row in rows if row.get("interrupted")]
    kept = [(row, rs) for row, rs in zip(rows, robots, strict=True) if not row.get("interrupted")]
    rows = [row for row, _ in kept]
    robots = [rs for _, rs in kept]
    every = [r for rs in robots for r in rs]
    arrived = [r for r in every if r["arrived"]]
    strict_rows = [row for row in rows if row["strict"] is not None]
    strict_robots = [r for rs, row in zip(robots, rows, strict=True) if row["strict"] is not None for r in rs]
    reasons = Counter(r.get("strict_failure") for r in strict_robots if r.get("strict_failure"))
    return {
        "walks": len(rows),
        "interrupted_walks": stopped,
        "robots": len(every),
        "arrived": pooled(len(arrived), len(every)),
        "strict": pooled(sum(bool(r["strict_success"]) for r in strict_robots), len(strict_robots)),
        "strict_walks": len(strict_rows),
        "strict_walks_all": sum(row["strict"] == row["robots"] for row in strict_rows),
        "strict_per_walk": spread([row["strict_rate"] for row in strict_rows]),
        "strict_failures": dict(sorted(reasons.items())),
        "falls": int(sum(row["falls"] for row in rows)),
        "robots_with_falls": int(sum(row["robots_with_falls"] for row in rows)),
        "falls_after_arrival": int(sum(row["falls_after_arrival"] or 0 for row in strict_rows)),
        "time_s": spread([float(r["time_s"]) for r in arrived if r.get("time_s") is not None]),
        "stop_m": spread([float(r["success_distance_m"]) for r in arrived if r.get("success_distance_m") is not None]),
    }


def _cell(value, digits: int | None = None) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}" if digits is not None else str(value)


def _rate(p: dict | None) -> str:
    if p is None:
        return "-"
    lo, hi = p["interval95"]
    return f"{p['k']} / {p['n']} ({100 * p['rate']:.1f} %; 95 % interval {100 * lo:.1f}-{100 * hi:.1f} %)"


def _range(s: dict | None, digits: int, unit: str) -> str:
    if s is None:
        return "-"
    return (
        f"{s['mean']:.{digits}f} ± {s['std']:.{digits}f}{unit} ({s['min']:.{digits}f} .. {s['max']:.{digits}f}, "
        f"{s['n']} robots)"
    )


def markdown(rows: list[dict], agg: dict, failed: list[str]) -> str:
    """The benchmark as Markdown: the aggregate, then one line per walk."""
    per_walk = agg["strict_per_walk"]
    reasons = ", ".join(f"{c} {k}" for k, c in agg["strict_failures"].items()) or "none"
    summary = [
        (
            "Walks",
            f"{agg['walks']} ({agg['robots']} robots)"
            + (f"; interrupted, left out: {', '.join(agg['interrupted_walks'])}" if agg["interrupted_walks"] else ""),
        ),
        ("Arrived", _rate(agg["arrived"])),
        ("Strict successes", _rate(agg["strict"])),
        ("Walks with every robot a strict success", f"{agg['strict_walks_all']} / {agg['strict_walks']}"),
        (
            "Strict successes per walk",
            "-"
            if per_walk is None
            else f"{100 * per_walk['mean']:.1f} ± {100 * per_walk['std']:.1f} % (lowest {100 * per_walk['min']:.1f} %)",
        ),
        ("Not a strict success", reasons),
        (
            "Falls",
            f"{agg['falls']} ({agg['robots_with_falls']} robots fell at least once; "
            f"{agg['falls_after_arrival']} after arriving)",
        ),
        ("Time to arrive", _range(agg["time_s"], 1, " s")),
        ("Stop distance to the real person's centre", _range(agg["stop_m"], 2, " m")),
    ]
    lines = [f"# Rescue benchmark: {agg['walks']} walks", "", "| | |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary]
    lines += [
        "",
        "Rates pool every robot as one trial (Wilson score interval); the robots of one walk share its route, so the "
        "interval understates the uncertainty. Times and stop distances are over the robots that arrived.",
        "",
        "## Walks",
        "",
        "| Run | Site | Person | Route [m] | Arrived | Strict (95 % interval) | Falls (after arrival) | "
        "Time [s] | Stop [m] | Not strict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        strict = "-"
        if r["strict"] is not None:
            strict = f"{r['strict']} / {r['robots']} ({100 * r['strict_low95']:.0f}-{100 * r['strict_high95']:.0f} %)"
        person = _cell(r["goal"]) + (f" ({r['goal_pose']})" if r["goal_pose"] else "")
        time_cell = "-" if r["time_mean_s"] is None else f"{r['time_min_s']:.1f}-{r['time_max_s']:.1f}"
        stop_cell = "-" if r["stop_mean_m"] is None else f"{r['stop_min_m']:.2f}-{r['stop_max_m']:.2f}"
        run = r["run"] + (" (interrupted)" if r.get("interrupted") else "")
        lines.append(
            f"| {run} | {_cell(r['sar_seed'])} | {person} | {_cell(r['planned_length_m'], 1)} | "
            f"{r['arrived']} / {r['robots']} | {strict} | {r['falls']} ({_cell(r['falls_after_arrival'])}) | "
            f"{time_cell} | {stop_cell} | {_cell(r['strict_failures'])} |"
        )
    if failed:
        lines += ["", f"Without a summary (left out): {', '.join(failed)}."]
    return "\n".join(lines) + "\n"


def write_outputs(out_dir: Path, rows: list[dict], agg: dict, failed: list[str]) -> None:
    """``benchmark.csv``, ``benchmark.json`` and ``benchmark.md`` in ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "benchmark.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "benchmark.json").write_text(json.dumps({"aggregate": agg, "runs": rows, "failed": failed}, indent=2))
    (out_dir / "benchmark.md").write_text(markdown(rows, agg, failed))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="rescue finale run folders (each with a summary.json)")
    p.add_argument("--out", default=None, help="output folder (default: 'benchmark' next to the first run)")
    a = p.parse_args(argv)
    run_dirs = [Path(r).expanduser() for r in a.runs]
    rows, robots, failed = [], [], []
    for run_dir in run_dirs:
        got = read_run(run_dir)
        if got is None:
            failed.append(run_dir.name)
        else:
            rows.append(got[0])
            robots.append(got[1])
    if not rows:
        print(f"no run with a summary among: {', '.join(failed)}", file=sys.stderr)
        return 1
    agg = aggregate(rows, robots)
    out_dir = Path(a.out).expanduser() if a.out else run_dirs[0].resolve().parent / "benchmark"
    write_outputs(out_dir, rows, agg, failed)
    print(markdown(rows, agg, failed))
    print(f"wrote {out_dir}/benchmark.md, benchmark.csv and benchmark.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
