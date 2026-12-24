#!/usr/bin/env python3
"""Put the ``summary.json`` of several rescue walks into one table (``benchmark.csv``, ``.json`` and ``.md``).

After ``scripts/run_rescue_benchmark.sh`` at the root of the repository:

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

Z95 = 1.959964  # normal quantile of a two-sided 95 % interval
FACED_DEG = 15.0  # a robot faces the person when its heading at the end of the hold is at most this far off

# Taken at the end of the hold. A robot that fell after arriving was put back on the route by then, so its values say
# nothing about how it stopped.
END_OF_HOLD_KEYS = frozenset({"stand_off_m", "closing_m", "facing_error_deg"})


def wilson_interval(k: int, n: int) -> tuple[float, float] | None:
    """95 % Wilson score interval of the rate ``k / n``, None without trials."""
    if n <= 0:
        return None
    z, p = Z95, k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / denom
    return (0.0 if k == 0 else max(0.0, centre - half), 1.0 if k == n else min(1.0, centre + half))


def rate(k: int, n: int) -> dict | None:
    if n <= 0:
        return None
    return {"k": k, "n": n, "rate": k / n, "interval95": list(wilson_interval(k, n))}


def spread(values: list[float]) -> dict | None:
    if not values:
        return None
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def values_of(robots: list[dict], key: str) -> list[float]:
    """The values of ``key`` of the robots that have one (older summaries do not have all keys)."""
    if key in END_OF_HOLD_KEYS:
        robots = [r for r in robots if not r.get("falls_after_arrival")]
    return [float(r[key]) for r in robots if r.get(key) is not None]


def count_faced(robots: list[dict]) -> tuple[int, int]:
    """How many robots faced the person, and of how many that is known."""
    errors = values_of(robots, "facing_error_deg")
    return sum(e <= FACED_DEG for e in errors), len(errors)


def count_failures(robots: list[dict]) -> dict[str, int]:
    """Why robots were no strict success, and how often."""
    return dict(sorted(Counter(r["strict_failure"] for r in robots if r.get("strict_failure")).items()))


def approach_of(summary: dict) -> str | None:
    """Whether the route ended in an approach leg (``yes`` or ``no``), None for a summary that does not say."""
    for record in (summary, summary.get("plan") or {}):
        if "approach" in record:
            return "yes" if record["approach"] else "no"
    return None


def read_run(run_dir: Path) -> tuple[dict, list[dict]] | None:
    """The row of a walk and the records of its robots, None without a usable ``summary.json``."""
    try:
        summary = json.loads((run_dir / "summary.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(summary, dict) or "outcome" not in summary:
        return None
    robots = summary.get("envs") or [summary]  # one robot has its results at the top level
    for r in robots:  # older summaries only have "success", which means arrived
        r.setdefault("arrived", bool(r.get("success")))
    arrived = [r for r in robots if r["arrived"]]
    goal = summary.get("goal_pin") or {}
    # older summaries do not have the strict rule either
    strict, failures, falls_after_arrival = None, {}, None
    if all("strict_success" in r for r in robots):
        strict = rate(sum(bool(r["strict_success"]) for r in robots), len(robots))
        failures = count_failures(robots)
        falls_after_arrival = sum(int(r.get("falls_after_arrival") or 0) for r in robots)
    strict_low, strict_high = strict["interval95"] if strict else (None, None)
    faced = rate(*count_faced(robots))
    faced_low, faced_high = faced["interval95"] if faced else (None, None)
    time_s = spread(values_of(arrived, "time_s")) or {}
    stop = spread(values_of(arrived, "success_distance_m")) or {}
    stand_off = spread(values_of(robots, "stand_off_m")) or {}
    row = {
        "run": run_dir.name,
        "sar_seed": summary.get("sar_seed"),
        "goal": goal.get("id"),
        "goal_pose": goal.get("pose") or None,
        "planned_length_m": summary.get("planned_length_m"),
        "robots": len(robots),
        "arrived": len(arrived),
        "strict": strict["k"] if strict else None,
        "strict_rate": strict["rate"] if strict else None,
        "strict_low95": strict_low,
        "strict_high95": strict_high,
        "strict_failures": "; ".join(f"{n} {reason}" for reason, n in failures.items()) or None,
        "falls": sum(int(r.get("falls") or 0) for r in robots),
        "robots_with_falls": sum(bool(r.get("falls")) for r in robots),
        "falls_after_arrival": falls_after_arrival,
        "time_mean_s": time_s.get("mean"),
        "time_min_s": time_s.get("min"),
        "time_max_s": time_s.get("max"),
        "stop_mean_m": stop.get("mean"),
        "stop_min_m": stop.get("min"),
        "stop_max_m": stop.get("max"),
        "approach": approach_of(summary),
        "stand_off_min_m": stand_off.get("min"),
        "stand_off_max_m": stand_off.get("max"),
        "body_gap_min_m": min(values_of(robots, "body_gap_min_m"), default=None),
        "closing_max_m": max(values_of(robots, "closing_m"), default=None),
        "facing_max_deg": max(values_of(robots, "facing_error_deg"), default=None),
        "faced": faced["k"] if faced else None,
        "faced_n": faced["n"] if faced else None,
        "faced_rate": faced["rate"] if faced else None,
        "faced_low95": faced_low,
        "faced_high95": faced_high,
        "top_speed_max_mps": max(values_of(robots, "top_speed_mps"), default=None),
        "interrupted": summary.get("interrupted"),
    }
    return row, robots


def aggregate(rows: list[dict], robots: list[list[dict]]) -> dict:
    """The numbers over all walks and robots, without the walks that were interrupted."""
    walks = [(row, rs) for row, rs in zip(rows, robots, strict=True) if not row["interrupted"]]
    every = [r for _, rs in walks for r in rs]
    arrived = [r for r in every if r["arrived"]]
    strict_rows = [row for row, _ in walks if row["strict"] is not None]
    strict_robots = [r for row, rs in walks if row["strict"] is not None for r in rs]
    approach = [row["approach"] for row, _ in walks]
    robots_with_approach = [r for row, rs in walks if row["approach"] == "yes" for r in rs]
    return {
        "walks": len(walks),
        "interrupted_walks": [row["run"] for row in rows if row["interrupted"]],
        "robots": len(every),
        "arrived": rate(len(arrived), len(every)),
        "strict": rate(sum(bool(r["strict_success"]) for r in strict_robots), len(strict_robots)),
        "strict_walks": len(strict_rows),
        "strict_walks_all": sum(row["strict"] == row["robots"] for row in strict_rows),
        "strict_per_walk": spread([row["strict_rate"] for row in strict_rows]),
        "strict_failures": count_failures(strict_robots),
        "falls": sum(row["falls"] for row, _ in walks),
        "robots_with_falls": sum(row["robots_with_falls"] for row, _ in walks),
        "falls_after_arrival": sum(row["falls_after_arrival"] for row in strict_rows),
        "time_s": spread(values_of(arrived, "time_s")),
        "stop_m": spread(values_of(arrived, "success_distance_m")),
        "approach_walks": {"yes": approach.count("yes"), "no": approach.count("no"), "unknown": approach.count(None)},
        "stand_off_m": spread(values_of(every, "stand_off_m")),
        "body_gap_min_m": spread(values_of(every, "body_gap_min_m")),
        "closing_m": spread(values_of(every, "closing_m")),
        "facing_error_deg": spread(values_of(every, "facing_error_deg")),
        "faced": rate(*count_faced(every)),
        "faced_with_approach": rate(*count_faced(robots_with_approach)),
        "top_speed_mps": spread(values_of(every, "top_speed_mps")),
    }


def _cell(value, digits: int | None = None) -> str:
    if value is None:
        return "-"
    return str(value) if digits is None else f"{value:.{digits}f}"


def _range_cell(low: float | None, high: float | None, digits: int) -> str:
    return "-" if low is None else f"{low:.{digits}f}-{high:.{digits}f}"


def _count_cell(k: int | None, n: int | None, low: float | None, high: float | None) -> str:
    return "-" if k is None else f"{k} / {n} ({100 * low:.0f}-{100 * high:.0f} %)"


def _rate_text(r: dict | None) -> str:
    if r is None:
        return "-"
    low, high = r["interval95"]
    return f"{r['k']} / {r['n']} ({100 * r['rate']:.1f} %; 95 % interval {100 * low:.1f}-{100 * high:.1f} %)"


def _spread_text(s: dict | None, digits: int, unit: str) -> str:
    if s is None:
        return "-"
    mean, std, low, high = (f"{s[k]:.{digits}f}" for k in ("mean", "std", "min", "max"))
    return f"{mean} ± {std}{unit} ({low} .. {high}, {s['n']} robots)"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = [f"| {' | '.join(cells)} |" for cells in (header, *rows)]
    return [lines[0], "|---" * len(header) + "|", *lines[1:]]


def _run_name(row: dict) -> str:
    return row["run"] + (" (interrupted)" if row["interrupted"] else "")


def _overview(agg: dict) -> list[tuple[str, str]]:
    walks = f"{agg['walks']} ({agg['robots']} robots)"
    if agg["interrupted_walks"]:
        walks += f"; interrupted, left out: {', '.join(agg['interrupted_walks'])}"
    per_walk, per_walk_text = agg["strict_per_walk"], "-"
    if per_walk is not None:
        mean, std, low = (100 * per_walk[k] for k in ("mean", "std", "min"))
        per_walk_text = f"{mean:.1f} ± {std:.1f} % (lowest {low:.1f} %)"
    approach, approach_text = agg["approach_walks"], "-"
    known = approach["yes"] + approach["no"]
    if known:
        approach_text = f"{approach['yes']} / {known}"
        if approach["unknown"]:
            approach_text += f"; not recorded for {approach['unknown']} (older summaries)"
    falls = (
        f"{agg['falls']} ({agg['robots_with_falls']} robots fell at least once; "
        f"{agg['falls_after_arrival']} after arriving)"
    )
    return [
        ("Walks", walks),
        ("Arrived", _rate_text(agg["arrived"])),
        ("Strict successes", _rate_text(agg["strict"])),
        ("Walks with every robot a strict success", f"{agg['strict_walks_all']} / {agg['strict_walks']}"),
        ("Strict successes per walk", per_walk_text),
        ("Not a strict success", ", ".join(f"{n} {k}" for k, n in agg["strict_failures"].items()) or "none"),
        ("Falls", falls),
        ("Time to arrive", _spread_text(agg["time_s"], 1, " s")),
        ("Stop distance to the real person's centre", _spread_text(agg["stop_m"], 2, " m")),
        ("Walks whose route ends in an approach leg", approach_text),
        ("Stand-off of the robot's centre from the person's outline", _spread_text(agg["stand_off_m"], 2, " m")),
        ("Closing in on the outline during the hold", _spread_text(agg["closing_m"], 2, " m")),
        ("Heading error to the person's centre", _spread_text(agg["facing_error_deg"], 1, " deg")),
        (f"Facing the person (within {FACED_DEG:g} deg)", _rate_text(agg["faced"])),
        ("Facing the person, walks with an approach leg", _rate_text(agg["faced_with_approach"])),
        ("Closest gap between the body and the person's outline", _spread_text(agg["body_gap_min_m"], 2, " m")),
        ("Top speed", _spread_text(agg["top_speed_mps"], 2, " m/s")),
    ]


def _walk_cells(r: dict) -> list[str]:
    return [
        _run_name(r),
        _cell(r["sar_seed"]),
        _cell(r["goal"]) + (f" ({r['goal_pose']})" if r["goal_pose"] else ""),
        _cell(r["planned_length_m"], 1),
        f"{r['arrived']} / {r['robots']}",
        _count_cell(r["strict"], r["robots"], r["strict_low95"], r["strict_high95"]),
        f"{r['falls']} ({_cell(r['falls_after_arrival'])})",
        _range_cell(r["time_min_s"], r["time_max_s"], 1),
        _range_cell(r["stop_min_m"], r["stop_max_m"], 2),
        _cell(r["strict_failures"]),
    ]


def _stop_cells(r: dict) -> list[str]:
    return [
        _run_name(r),
        _cell(r["approach"]),
        _range_cell(r["stand_off_min_m"], r["stand_off_max_m"], 2),
        _cell(r["body_gap_min_m"], 2),
        _cell(r["closing_max_m"], 2),
        _cell(r["facing_max_deg"], 1),
        _count_cell(r["faced"], r["faced_n"], r["faced_low95"], r["faced_high95"]),
        _cell(r["top_speed_max_mps"], 2),
    ]


WALK_HEADER = [
    "Run", "Site", "Person", "Route [m]", "Arrived", "Strict (95 % interval)", "Falls (after arrival)", "Time [s]",
    "Stop [m]", "Not strict",
]  # fmt: skip
STOP_HEADER = [
    "Run", "Approach leg", "Stand-off [m]", "Body gap, min [m]", "Closing, max [m]", "Heading error, max [deg]",
    f"Faced within {FACED_DEG:g} deg (95 % interval)", "Top speed, max [m/s]",
]  # fmt: skip


def markdown(rows: list[dict], agg: dict, failed: list[str]) -> str:
    """All numbers together, then one line per walk, then how the robots of each walk stopped."""
    lines = [f"# Rescue benchmark: {agg['walks']} walks", "", "| | |", "|---|---|"]
    lines += [f"| {name} | {text} |" for name, text in _overview(agg)]
    lines += [
        "",
        "Rates pool every robot as one trial (Wilson score interval); the robots of one walk share its route, so the "
        "interval understates the uncertainty. Times and stop distances are over the robots that arrived. So are the "
        "stand-off, the heading error and facing the person, taken at the end of the hold, and the closing from the "
        "arrival to then; the body gap and the top speed are over each robot's whole walk.",
        "",
        "## Walks",
        "",
        *_table(WALK_HEADER, [_walk_cells(r) for r in rows]),
        "",
        "## Stops next to the person",
        "",
        *_table(STOP_HEADER, [_stop_cells(r) for r in rows]),
    ]
    if failed:
        lines += ["", f"Without a summary (left out): {', '.join(failed)}."]
    return "\n".join(lines) + "\n"


def write_outputs(out_dir: Path, rows: list[dict], agg: dict, failed: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "benchmark.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "benchmark.json").write_text(json.dumps({"aggregate": agg, "runs": rows, "failed": failed}, indent=2))
    (out_dir / "benchmark.md").write_text(markdown(rows, agg, failed))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run folders of rescue_finale.py")
    p.add_argument("--out", default=None, help="output folder (default: 'benchmark' next to the first run)")
    a = p.parse_args(argv)
    run_dirs = [Path(r).expanduser() for r in a.runs]
    results = [read_run(run_dir) for run_dir in run_dirs]
    read = [result for result in results if result is not None]
    failed = [run_dir.name for run_dir, result in zip(run_dirs, results, strict=True) if result is None]
    if not read:
        print(f"no run with a summary among: {', '.join(failed)}", file=sys.stderr)
        return 1
    rows = [row for row, _ in read]
    agg = aggregate(rows, [robots for _, robots in read])
    out_dir = Path(a.out).expanduser() if a.out else run_dirs[0].resolve().parent / "benchmark"
    write_outputs(out_dir, rows, agg, failed)
    print(markdown(rows, agg, failed))
    print(f"wrote {out_dir}/benchmark.md, benchmark.csv and benchmark.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
