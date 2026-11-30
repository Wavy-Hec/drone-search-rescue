#!/usr/bin/env python3
"""Put the results of several rescue finale walks into one benchmark table.

Every run folder holds the ``summary.json`` that ``rescue_finale.py`` writes after a walk of one or more robots.
This script reads many of them (other sites, other people) and reports, per walk and over all of them, how many
robots arrived, how many were a strict success (arrived, held without a fall, stopped within the success radius
of a real person), the falls, the arrival times and how far from the person's centre the robots stopped.

It also reports how the robots stopped next to the person, where the summaries measured it: whether the walk's
route ended in an approach leg facing the person (the summary's ``approach``), and from the robots' records
(``drone_lab.teaming.outcome.approach_walk_metrics``) the stand-off of their centre from the person's outline and
how much closer they came during the hold, their heading error to the person's centre and how many faced the person
(within 15 deg), the closest gap between their body and the outline, and their top speed.

The pooled rates come with a 95 % Wilson score interval that counts every robot as one trial. The robots of one
walk follow the same route from nearly the same spot, so they are far from independent: read the interval as a
lower bound on the uncertainty, next to the per-walk rates and the number of walks.

Writes ``benchmark.csv`` (one row per walk), ``benchmark.json`` (the rows and the aggregate) and ``benchmark.md``
(both as tables) into ``--out`` (default: a folder ``benchmark`` next to the first run), and prints the tables.
Summaries written before the strict rule existed still count for arrivals, falls and times; their strict columns
stay empty. So do the stop columns of summaries written before the walks measured the stop.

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

FACED_DEG = 15.0
"""A robot faces the person when its heading at the end of the hold is at most this far off the bearing to their
centre [deg]."""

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
    "approach",
    "stand_off_min_m",
    "stand_off_max_m",
    "body_gap_min_m",
    "closing_max_m",
    "facing_max_deg",
    "faced",
    "faced_n",
    "faced_rate",
    "faced_low95",
    "faced_high95",
    "top_speed_max_mps",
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


def approach_of(summary: dict) -> str | None:
    """``"yes"`` when the walk's route ended in an approach leg facing the person (a dict under the summary's
    ``approach``, or its plan's), ``"no"`` when it stopped at the free cell nearest the person (None there), None for a
    summary from before the key."""
    for record in (summary, summary.get("plan") or {}):
        if "approach" in record:
            return "yes" if record["approach"] else "no"
    return None


# taken where the robot was at the end of its hold: a robot that fell after arriving was respawned back on the route
# by then, so these say nothing about its stop and are left out
END_OF_HOLD_KEYS = frozenset({"stand_off_m", "closing_m", "facing_error_deg"})


def values_of(robots: list[dict], key: str) -> list[float]:
    """The robots' values of ``key``, leaving out the robots without one (older summaries, no arrival) and, for the
    measures taken at the end of the hold (:data:`END_OF_HOLD_KEYS`), the robots that fell after arriving."""
    return [
        float(r[key])
        for r in robots
        if r.get(key) is not None and not (key in END_OF_HOLD_KEYS and (r.get("falls_after_arrival") or 0) > 0)
    ]


def count_faced(robots: list[dict]) -> tuple[int, int]:
    """``(k, n)``: of the ``n`` robots with a heading error at the end of the hold, the ``k`` that faced the
    person (:data:`FACED_DEG`)."""
    errors = values_of(robots, "facing_error_deg")
    return sum(e <= FACED_DEG for e in errors), len(errors)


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
    stand_off, closing = values_of(robots, "stand_off_m"), values_of(robots, "closing_m")
    faced, faced_n = count_faced(robots)
    faced_interval = wilson_interval(faced, faced_n)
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
        "approach": approach_of(summary),
        "stand_off_min_m": min(stand_off, default=None),
        "stand_off_max_m": max(stand_off, default=None),
        "body_gap_min_m": min(values_of(robots, "body_gap_min_m"), default=None),
        "closing_max_m": max(closing, default=None),
        "facing_max_deg": max(values_of(robots, "facing_error_deg"), default=None),
        "faced": faced if faced_n else None,
        "faced_n": faced_n or None,
        "faced_rate": faced / faced_n if faced_n else None,
        "faced_low95": None if faced_interval is None else faced_interval[0],
        "faced_high95": None if faced_interval is None else faced_interval[1],
        "top_speed_max_mps": max(values_of(robots, "top_speed_mps"), default=None),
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
    counts, robots without a stop measure out of that measure's. An interrupted walk (Ctrl+C, an error) is listed but
    not counted: its robots did not get the chance."""
    stopped = [row["run"] for row in rows if row.get("interrupted")]
    kept = [(row, rs) for row, rs in zip(rows, robots, strict=True) if not row.get("interrupted")]
    rows = [row for row, _ in kept]
    robots = [rs for _, rs in kept]
    every = [r for rs in robots for r in rs]
    arrived = [r for r in every if r["arrived"]]
    strict_rows = [row for row in rows if row["strict"] is not None]
    strict_robots = [r for rs, row in zip(robots, rows, strict=True) if row["strict"] is not None for r in rs]
    reasons = Counter(r.get("strict_failure") for r in strict_robots if r.get("strict_failure"))
    approach = [row["approach"] for row in rows]
    leg_robots = [r for rs, row in zip(robots, rows, strict=True) if row["approach"] == "yes" for r in rs]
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
        "approach_walks": {"yes": approach.count("yes"), "no": approach.count("no"), "unknown": approach.count(None)},
        "stand_off_m": spread(values_of(every, "stand_off_m")),
        "body_gap_min_m": spread(values_of(every, "body_gap_min_m")),
        "closing_m": spread(values_of(every, "closing_m")),
        "facing_error_deg": spread(values_of(every, "facing_error_deg")),
        "faced": pooled(*count_faced(every)),
        "faced_with_approach": pooled(*count_faced(leg_robots)),
        "top_speed_mps": spread(values_of(every, "top_speed_mps")),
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


def _run_name(row: dict) -> str:
    return row["run"] + (" (interrupted)" if row.get("interrupted") else "")


def markdown(rows: list[dict], agg: dict, failed: list[str]) -> str:
    """The benchmark as Markdown: the aggregate, then one line per walk, then how each walk's robots stopped."""
    per_walk = agg["strict_per_walk"]
    reasons = ", ".join(f"{c} {k}" for k, c in agg["strict_failures"].items()) or "none"
    walks = agg["approach_walks"]
    known = walks["yes"] + walks["no"]
    approach = "-"
    if known:
        approach = f"{walks['yes']} / {known}" + (
            f"; not recorded for {walks['unknown']} (older summaries)" if walks["unknown"] else ""
        )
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
        ("Walks whose route ends in an approach leg", approach),
        ("Stand-off of the robot's centre from the person's outline", _range(agg["stand_off_m"], 2, " m")),
        ("Closing in on the outline during the hold", _range(agg["closing_m"], 2, " m")),
        ("Heading error to the person's centre", _range(agg["facing_error_deg"], 1, " deg")),
        (f"Facing the person (within {FACED_DEG:g} deg)", _rate(agg["faced"])),
        ("Facing the person, walks with an approach leg", _rate(agg["faced_with_approach"])),
        ("Closest gap between the body and the person's outline", _range(agg["body_gap_min_m"], 2, " m")),
        ("Top speed", _range(agg["top_speed_mps"], 2, " m/s")),
    ]
    lines = [f"# Rescue benchmark: {agg['walks']} walks", "", "| | |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary]
    lines += [
        "",
        "Rates pool every robot as one trial (Wilson score interval); the robots of one walk share its route, so the "
        "interval understates the uncertainty. Times and stop distances are over the robots that arrived. So are the "
        "stand-off, the heading error and facing the person, taken at the end of the hold, and the closing from the "
        "arrival to then; the body gap and the top speed are over each robot's whole walk.",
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
        lines.append(
            f"| {_run_name(r)} | {_cell(r['sar_seed'])} | {person} | {_cell(r['planned_length_m'], 1)} | "
            f"{r['arrived']} / {r['robots']} | {strict} | {r['falls']} ({_cell(r['falls_after_arrival'])}) | "
            f"{time_cell} | {stop_cell} | {_cell(r['strict_failures'])} |"
        )
    lines += [
        "",
        "## Stops next to the person",
        "",
        "| Run | Approach leg | Stand-off [m] | Body gap, min [m] | Closing, max [m] | Heading error, max [deg] | "
        f"Faced within {FACED_DEG:g} deg (95 % interval) | Top speed, max [m/s] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        stand_off = "-"
        if r["stand_off_min_m"] is not None:
            stand_off = f"{r['stand_off_min_m']:.2f}-{r['stand_off_max_m']:.2f}"
        faced = "-"
        if r["faced"] is not None:
            faced = f"{r['faced']} / {r['faced_n']} ({100 * r['faced_low95']:.0f}-{100 * r['faced_high95']:.0f} %)"
        lines.append(
            f"| {_run_name(r)} | {_cell(r['approach'])} | {stand_off} | {_cell(r['body_gap_min_m'], 2)} | "
            f"{_cell(r['closing_max_m'], 2)} | {_cell(r['facing_max_deg'], 1)} | {faced} | "
            f"{_cell(r['top_speed_max_mps'], 2)} |"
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
