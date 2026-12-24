#!/usr/bin/env python3
"""Replay one recorded mission at several levels of one kind of sensor noise and compare the scorecards.

    python scripts/gcs.py --record --name flight          # once, with the simulator running
    python scripts/noise_sweep.py --replay runs/flight/link.dgcrec --param pos --values 0,0.5,1,2 --seeds 0,1,2 \\
        --fixed att=0.5,depth=0.01 -- --detector gt       # what follows -- goes to gcs.py

Writes ``sweep.csv`` (a row per run), ``sweep.md`` (mean and spread over the seeds per level) and a folder per run.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from drone_gcs.noise import KEYS, parse_noise  # noqa: E402

GCS_SCRIPT = PROJECT_ROOT / "scripts" / "gcs.py"

METRICS = (  # key in the scorecard of summary.json, column title, digits
    ("people_found", "People found", 2),
    ("false_alarms", "False alarms", 2),
    ("pin_error_m", "Pin error [m]", 3),
    ("people_pin_error_m", "Pin error, people [m]", 3),
    ("map_height_error_smooth_m", "Map height error away from steps [m]", 4),
)
COLUMNS = ("param", "value", "seed", "noise", "run", "ok", "people_total", *(key for key, _, _ in METRICS))


def read_scorecard(run_dir: Path) -> dict | None:
    """The scorecard of a run, if it wrote one."""
    try:
        return json.loads((run_dir / "summary.json").read_text()).get("scorecard")
    except (OSError, json.JSONDecodeError):
        return None


def run_one(replay: Path, spec: str, out_dir: Path, name: str, extra: list[str]) -> dict | None:
    """Replay the recording with the noise ``spec``; returns the scorecard, or ``None`` if the run failed."""
    cmd = [sys.executable, str(GCS_SCRIPT), "--replay", str(replay), "--headless", "--no-video", "--noise", spec]
    cmd += ["--out-dir", str(out_dir), "--name", name, "--linger", "0", *extra]
    done = subprocess.run(cmd, capture_output=True, text=True)
    card = read_scorecard(out_dir / name) if done.returncode == 0 else None
    if card is None:
        print(f"{name}: FAILED (exit code {done.returncode}); the end of its output:", file=sys.stderr)
        print("\n".join(done.stderr.splitlines()[-8:]), file=sys.stderr)
    return card


def mean_std(values: list[float]) -> tuple[float, float] | None:
    """Mean and sample standard deviation (0 for a single value)."""
    if not values:
        return None
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def summarize(rows: list[dict]) -> list[dict]:
    """One entry per level over the runs that succeeded, with ``(mean, std)`` or ``None`` for each metric."""
    table = []
    for value in dict.fromkeys(r["value"] for r in rows):
        runs = [r for r in rows if r["value"] == value]
        ok = [r for r in runs if r["ok"]]
        entry = {"value": value, "runs": len(runs), "ok": len(ok)}
        entry["people_total"] = next((r["people_total"] for r in ok if r["people_total"] is not None), None)
        for key, _, _ in METRICS:
            entry[key] = mean_std([float(r[key]) for r in ok if r[key] is not None])
        table.append(entry)
    return table


def markdown(param: str, rows: list[dict], setup: str) -> str:
    """The sweep as a Markdown table. ``setup`` says which recording and settings it was made with."""
    head = [f"{param} ({KEYS[param]})", "Runs", *(name for _, name, _ in METRICS)]
    lines = [f"# Noise sweep: {param}", "", setup, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for entry in summarize(rows):
        cells = [entry["value"], f"{entry['ok']} / {entry['runs']}"]
        for key, _, digits in METRICS:
            cell = "-"
            if entry[key] is not None:
                mean, std = entry[key]
                cell = f"{mean:.{digits}f} ± {std:.{digits}f}"
                if key == "people_found" and entry["people_total"] is not None:
                    cell += f" of {entry['people_total']}"
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Each cell is the mean ± the standard deviation over the seeds (the runs that succeeded)."]
    failed = [r["run"] for r in rows if not r["ok"]]
    if failed:
        lines += ["", f"Failed runs (left out): {', '.join(failed)}."]
    return "\n".join(lines) + "\n"


def plan_runs(param: str, values: list[str], seeds: list[int], fixed: str) -> list[dict]:
    """The rows of the table, still without results. ValueError for a noise setting gcs.py would refuse."""
    rows = []
    for value in values:
        for seed in seeds:
            spec = ",".join(part for part in (fixed, f"{param}={value}", f"seed={seed}") if part)
            try:
                parse_noise(spec)
            except ValueError as e:
                raise ValueError(f"noise settings '{spec}': {e}") from None
            run = f"{param}_{value}_s{seed}"
            row = {"param": param, "value": value, "seed": seed, "noise": spec, "run": run, "ok": 0}
            rows.append(dict.fromkeys(COLUMNS) | row)
    return rows


def parse_args(argv: list[str]) -> argparse.Namespace:
    """The options, plus ``rows`` (the runs to do) and ``extra`` (what goes to gcs.py)."""
    extra: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1 :]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--replay", required=True, metavar="FILE", help="link recording made with gcs.py --record")
    p.add_argument("--param", required=True, choices=[k for k in KEYS if k != "seed"], help="the swept noise setting")
    p.add_argument("--values", required=True, help="comma-separated levels of --param, e.g. 0,0.1,0.25,0.5,1,2")
    p.add_argument("--fixed", default="", metavar="SPEC", help="the other noise settings, e.g. att=0.5,depth=0.01")
    p.add_argument("--seeds", default="0", help="comma-separated noise seeds, one run per level and seed (default 0)")
    p.add_argument("--out", default=None, metavar="DIR", help="output folder (default: runs/<time>_sweep_<param>)")
    a = p.parse_args(argv)
    a.extra = extra
    a.replay = Path(a.replay).expanduser().resolve()
    if not a.replay.is_file():
        p.error(f"--replay: no such file: {a.replay}")
    a.values = [v.strip() for v in a.values.split(",") if v.strip()]
    try:
        a.seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    except ValueError:
        p.error("--seeds must be whole numbers, e.g. 0,1,2")
    if not a.values or not a.seeds:
        p.error("--values and --seeds need at least one entry each")
    # gcs.py does not write into a folder that exists but next to it (<name>_2): the table would read the old results
    for flag, items in (("--values", a.values), ("--seeds", a.seeds)):
        twice = sorted({str(v) for v in items if items.count(v) > 1})
        if twice:
            p.error(f"{flag}: {', '.join(twice)} listed twice")
    default_out = PROJECT_ROOT / "runs" / f"{datetime.now():%Y%m%d_%H%M%S}_sweep_{a.param}"
    a.out = Path(a.out).expanduser() if a.out else default_out
    try:
        a.rows = plan_runs(a.param, a.values, a.seeds, a.fixed)
    except ValueError as e:
        p.error(str(e))
    taken = [row["run"] for row in a.rows if (a.out / row["run"]).exists()]
    if taken:
        p.error(f"{a.out} already holds runs of this sweep ({', '.join(taken)}): choose another --out")
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse_args(sys.argv[1:] if argv is None else argv)
    for k, row in enumerate(a.rows, 1):
        card = run_one(a.replay, row["noise"], a.out, row["run"], a.extra)
        if card is None:
            continue
        row["ok"] = 1
        for key in ("people_total", *(key for key, _, _ in METRICS)):
            row[key] = card.get(key)
        shown = [f"{key}={'-' if row[key] is None else round(row[key], digits)}" for key, _, digits in METRICS]
        print(f"[{k}/{len(a.rows)}] {row['run']}: {'  '.join(shown)}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "sweep.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(a.rows)
    setup = (
        f"Recording {a.replay.name}; other noise settings: {a.fixed or 'none'}; "
        f"seeds: {', '.join(map(str, a.seeds))}; ground-station arguments: {' '.join(a.extra) or 'none'}."
    )
    text = markdown(a.param, a.rows, setup)
    (a.out / "sweep.md").write_text(text)
    print(text)
    print(f"wrote {a.out}/sweep.md and sweep.csv")
    return 0 if all(row["ok"] for row in a.rows) else 1


if __name__ == "__main__":
    sys.exit(main())
