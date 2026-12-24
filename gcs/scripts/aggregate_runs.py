#!/usr/bin/env python3
"""Put the scorecards of several missions into one table: benchmark.md, .csv and .json.

    python scripts/aggregate_runs.py runs/bench_s*      # after scripts/run_benchmark.sh of the repository

The rate of people found gets a 95 % Wilson interval. It counts every person as an independent trial, but the people of
one site share a flight, so the real uncertainty is larger.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

LANDED = ("landed", "complete")  # END reasons of a mission that flew its whole plan
Z95 = 1.959964  # normal quantile of a two-sided 95 % interval

METRICS = (  # copied from the scorecard as they are
    "pin_error_m", "people_pin_error_m", "map_height_error_m", "map_height_error_smooth_m",
    "coverage_pct", "photo_coverage_pct", "flight_time_s", "closest_approach_m",
)  # fmt: skip
COLUMNS = (
    "run", "mission", "seed", "terrain_seed", "end_reason", "people_found", "people_total", "outside_found",
    "outside_total", "false_alarms", "objects_found", "objects_total", *METRICS,
)  # fmt: skip


def wilson_interval(found: int, total: int) -> tuple[float, float] | None:
    """95 % Wilson score interval of the rate ``found / total``; None without trials."""
    if total <= 0:
        return None
    z = Z95
    p = found / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4 * total * total)) / denom
    # exactly 0 and 1 at the ends, without the rounding error
    low = 0.0 if found == 0 else max(0.0, centre - half)
    high = 1.0 if found == total else min(1.0, centre + half)
    return low, high


def read_run(run_dir: Path) -> dict | None:
    """The table row of a run folder; None without a readable scorecard."""
    try:
        summary = json.loads((run_dir / "summary.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    card = summary.get("scorecard")
    if not isinstance(card, dict):
        return None
    mission = summary.get("mission") or {}
    evaluation = summary.get("evaluation") or {}
    outside = card.get("people_outside_area") or {}
    return {
        "run": run_dir.name,
        "mission": mission.get("name"),
        "seed": mission.get("seed"),
        "terrain_seed": mission.get("terrain_seed"),
        "end_reason": summary.get("end_reason"),
        "people_found": card.get("people_found"),
        "people_total": card.get("people_total"),
        "outside_found": outside.get("found"),
        "outside_total": outside.get("total"),
        "false_alarms": card.get("false_alarms"),
        "objects_found": evaluation.get("tp"),
        "objects_total": evaluation.get("ground_truth"),
        **{key: card.get(key) for key in METRICS},
    }


def spread(values: list[float]) -> dict | None:
    """Mean, sample standard deviation (0 for one value) and range; None without values."""
    if not values:
        return None
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def known_values(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows if r[key] is not None]


def pooled(rows: list[dict], found_key: str, total_key: str) -> dict | None:
    """Counts summed over the runs that know both, their rate and its interval; None when no run does."""
    pairs = [(int(r[found_key]), int(r[total_key])) for r in rows if r[found_key] is not None and r[total_key]]
    if not pairs:
        return None
    found, total = sum(f for f, _ in pairs), sum(t for _, t in pairs)
    return {
        "runs": len(pairs),
        "found": found,
        "total": total,
        "rate": found / total,
        "interval95": list(wilson_interval(found, total)),
        "runs_all_found": sum(f == t for f, t in pairs),
        "per_run_rate": spread([f / t for f, t in pairs]),
    }


def aggregate(rows: list[dict]) -> dict:
    """The numbers over all runs. A run that does not know a value is left out of its mean."""
    alarms = known_values(rows, "false_alarms")
    alarm_stats = spread(alarms)
    if alarm_stats is not None:
        alarm_stats |= {"total": int(sum(alarms)), "runs_without": sum(a == 0 for a in alarms)}
    return {
        "runs": len(rows),
        "landed": sum(r["end_reason"] in LANDED for r in rows),
        "people": pooled(rows, "people_found", "people_total"),
        "objects": pooled(rows, "objects_found", "objects_total"),
        "false_alarms": alarm_stats,
        **{key: spread(known_values(rows, key)) for key in METRICS},
    }


def _spread_text(s: dict | None, digits: int, unit: str) -> str:
    if s is None:
        return "-"
    return (
        f"{s['mean']:.{digits}f} ± {s['std']:.{digits}f} {unit} "
        f"({s['min']:.{digits}f} .. {s['max']:.{digits}f}, {s['n']} runs)"
    )


def _rate_text(p: dict | None, what: str) -> str:
    if p is None:
        return "-"
    low, high = p["interval95"]
    return (
        f"{p['found']} / {p['total']} ({100 * p['rate']:.1f} %; 95 % interval {100 * low:.1f}-{100 * high:.1f} %, "
        f"every {what} counted as one trial)"
    )


def _summary_lines(agg: dict) -> list[str]:
    people, alarms = agg["people"], agg["false_alarms"]
    rows = [
        ("Missions", f"{agg['runs']} ({agg['landed']} flew the whole plan)"),
        ("People found", _rate_text(people, "person")),
    ]
    if people is not None:
        rate = people["per_run_rate"]
        per_mission = f"{100 * rate['mean']:.1f} ± {100 * rate['std']:.1f} % (lowest {100 * rate['min']:.1f} %)"
        rows += [
            ("Missions with every person found", f"{people['runs_all_found']} / {people['runs']}"),
            ("People found per mission", per_mission),
        ]
    if alarms is not None:
        text = (
            f"{alarms['total']} in total; {alarms['mean']:.2f} per mission (most {alarms['max']:.0f}); "
            f"none in {alarms['runs_without']} / {alarms['n']} missions"
        )
        rows.append(("False alarms", text))
    rows += [
        ("Objects found (all classes)", _rate_text(agg["objects"], "object")),
        ("Pin error", _spread_text(agg["pin_error_m"], 3, "m")),
        ("Pin error, people", _spread_text(agg["people_pin_error_m"], 3, "m")),
        ("Map height error (RMSE)", _spread_text(agg["map_height_error_m"], 3, "m")),
        ("Map height error away from steps", _spread_text(agg["map_height_error_smooth_m"], 4, "m")),
        ("Scan coverage", _spread_text(agg["coverage_pct"], 1, "%")),
        ("Photo coverage", _spread_text(agg["photo_coverage_pct"], 1, "%")),
        ("Flight time", _spread_text(agg["flight_time_s"], 1, "s")),
        ("Closest approach to obstacles", _spread_text(agg["closest_approach_m"], 2, "m")),
    ]
    return [f"| {name} | {value} |" for name, value in rows]


def _cell(value: float | str | None, digits: int | None = None) -> str:
    if value is None:
        return "-"
    return str(value) if digits is None else f"{value:.{digits}f}"


def _run_line(r: dict) -> str:
    people = "-" if r["people_found"] is None else f"{r['people_found']} / {_cell(r['people_total'])}"
    objects = "-" if r["objects_found"] is None else f"{r['objects_found']} / {_cell(r['objects_total'])}"
    cells = (
        r["run"],
        _cell(r["seed"]),
        _cell(r["terrain_seed"]),
        _cell(r["end_reason"]),
        people,
        _cell(r["false_alarms"]),
        objects,
        _cell(r["pin_error_m"], 3),
        _cell(r["map_height_error_m"], 3),
        _cell(r["coverage_pct"], 1),
        _cell(r["flight_time_s"], 1),
    )
    return f"| {' | '.join(cells)} |"


def markdown(rows: list[dict], agg: dict, failed: list[str]) -> str:
    lines = [
        f"# Benchmark: {agg['runs']} missions",
        "",
        "| | |",
        "|---|---|",
        *_summary_lines(agg),
        "",
        "Each value is the mean ± the standard deviation over the missions (lowest .. highest). The interval of the "
        "pooled counts is a Wilson score interval.",
        "",
        "## Missions",
        "",
        "| Run | Site seed | Terrain seed | End | People | False alarms | Objects | Pin error [m] | "
        "Map error [m] | Scanned [%] | Flight [s] |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        *(_run_line(r) for r in rows),
    ]
    if failed:
        lines += ["", f"Without a scorecard (left out): {', '.join(failed)}."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run folders of the ground station")
    p.add_argument("--out", default=None, help="output folder (default: 'benchmark' next to the first run)")
    a = p.parse_args(argv)
    run_dirs = [Path(r).expanduser() for r in a.runs]
    results = [(run_dir.name, read_run(run_dir)) for run_dir in run_dirs]
    rows = [row for _, row in results if row is not None]
    failed = [name for name, row in results if row is None]
    if not rows:
        print(f"no run with a scorecard among: {', '.join(failed)}", file=sys.stderr)
        return 1

    out_dir = Path(a.out).expanduser() if a.out else run_dirs[0].resolve().parent / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = aggregate(rows)
    text = markdown(rows, agg, failed)
    with open(out_dir / "benchmark.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "benchmark.json").write_text(json.dumps({"aggregate": agg, "runs": rows, "failed": failed}, indent=2))
    (out_dir / "benchmark.md").write_text(text)
    print(text)
    print(f"wrote {out_dir}/benchmark.md, benchmark.csv and benchmark.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
