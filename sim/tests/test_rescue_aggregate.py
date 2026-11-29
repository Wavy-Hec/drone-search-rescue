"""scripts/aggregate_rescue.py: the rescue benchmark table of several walks, against hand-computed numbers.

Pure Python (runs in env_isaaclab with ``python tests/test_rescue_aggregate.py`` or under pytest).
"""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import shutil
import tempfile
from pathlib import Path

from _runner import main_for

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_rescue.py"


def _load():
    spec = importlib.util.spec_from_file_location("aggregate_rescue", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _robot(env, arrived=True, strict=True, reason=None, t=24.0, stop=1.5, falls=0, after=0):
    return {
        "env": env,
        "success": arrived,
        "arrived": arrived,
        "strict_success": strict,
        "strict_failure": reason,
        "falls_after_arrival": after,
        "falls": falls,
        "time_s": t,
        "success_distance_m": stop,
        "outcome": "reached" if arrived else "fell",
    }


def _write(root: Path, name: str, robots: list[dict], *, seed=0, goal="person_08", legacy=False, stopped=None) -> Path:
    if legacy:  # a summary from before the strict rule
        new_keys = ("arrived", "strict_success", "strict_failure")
        robots = [{k: v for k, v in r.items() if k not in new_keys} for r in robots]
    run = root / name
    run.mkdir(parents=True)
    summary = {
        **robots[0],
        "robots": len(robots),
        "envs": robots if len(robots) > 1 else None,
        "sar_seed": seed,
        "goal_pin": {"id": goal, "pose": "lying"},
        "planned_length_m": 16.5,
        "interrupted": stopped,
    }
    (run / "summary.json").write_text(json.dumps(summary))
    return run


def test_wilson_interval_edges():
    agg = _load()
    lo, hi = agg.wilson_interval(32, 32)
    assert hi == 1.0 and abs(lo - 32 / (32 + agg.Z95**2)) < 1e-12  # k = n: low = n / (n + z^2)
    lo, hi = agg.wilson_interval(0, 10)
    assert lo == 0.0 and abs(hi - agg.Z95**2 / (10 + agg.Z95**2)) < 1e-12
    assert agg.wilson_interval(0, 0) is None


def test_rows_and_aggregate():
    agg = _load()
    root = Path(tempfile.mkdtemp())
    try:
        a = _write(
            root,
            "r_s0",
            [
                _robot(0, t=24.0, stop=1.0),
                _robot(1, t=26.0, stop=2.0),
                _robot(2, strict=False, reason="fell_after_arrival", t=25.0, stop=1.5, falls=1, after=1),
                _robot(3, arrived=False, strict=False, reason="not_arrived", t=90.0, stop=None, falls=3),
            ],
        )
        b = _write(root, "r_s3", [_robot(0, t=30.0, stop=0.5)], seed=3, goal="person_04")
        c = _write(root, "r_old", [_robot(0, t=20.0, stop=1.2), _robot(1, t=22.0, stop=1.4)], legacy=True)
        missing = root / "r_missing"
        missing.mkdir()
        out = root / "bench"
        with contextlib.redirect_stdout(io.StringIO()):
            assert agg.main([str(a), str(b), str(c), str(missing), "--out", str(out)]) == 0

        data = json.loads((out / "benchmark.json").read_text())
        rows = {r["run"]: r for r in data["runs"]}
        assert data["failed"] == ["r_missing"]
        r0 = rows["r_s0"]
        assert (r0["robots"], r0["arrived"], r0["strict"], r0["falls"], r0["robots_with_falls"]) == (4, 3, 2, 4, 2)
        assert r0["falls_after_arrival"] == 1
        assert r0["strict_failures"] == "1 fell_after_arrival; 1 not_arrived"
        assert (r0["time_min_s"], r0["time_max_s"]) == (24.0, 26.0) and abs(r0["time_mean_s"] - 25.0) < 1e-12
        assert (r0["stop_min_m"], r0["stop_max_m"]) == (1.0, 2.0)
        assert rows["r_s3"]["strict"] == 1 and rows["r_s3"]["sar_seed"] == 3 and rows["r_s3"]["goal"] == "person_04"
        old = rows["r_old"]
        assert old["arrived"] == 2 and old["strict"] is None and old["strict_rate"] is None

        g = data["aggregate"]
        assert (g["walks"], g["robots"]) == (3, 7)
        assert (g["arrived"]["k"], g["arrived"]["n"]) == (6, 7)
        assert (g["strict"]["k"], g["strict"]["n"]) == (3, 5)  # the legacy walk is left out of the strict counts
        assert (g["strict_walks"], g["strict_walks_all"]) == (2, 1)
        assert g["strict_failures"] == {"fell_after_arrival": 1, "not_arrived": 1}
        assert (g["falls"], g["falls_after_arrival"]) == (4, 1)
        assert g["time_s"]["n"] == 6 and g["time_s"]["max"] == 30.0
        assert g["stop_m"]["n"] == 6 and g["stop_m"]["min"] == 0.5

        with open(out / "benchmark.csv") as fh:
            assert len(list(csv.DictReader(fh))) == 3
        md = (out / "benchmark.md").read_text()
        assert "3 / 5 (60.0 %" in md and "Without a summary (left out): r_missing." in md
    finally:
        shutil.rmtree(root)


def test_interrupted_walk_is_listed_but_not_counted():
    agg = _load()
    root = Path(tempfile.mkdtemp())
    try:
        done = _write(root, "done", [_robot(0), _robot(1)])
        cut = _write(
            root,
            "cut",
            [_robot(0), _robot(1, arrived=False, strict=False, reason="not_arrived", stop=None)],
            stopped="stopped with Ctrl+C",
        )
        out = root / "bench"
        with contextlib.redirect_stdout(io.StringIO()):
            assert agg.main([str(done), str(cut), "--out", str(out)]) == 0
        data = json.loads((out / "benchmark.json").read_text())
        g = data["aggregate"]
        assert g["walks"] == 1 and g["interrupted_walks"] == ["cut"]
        assert (g["arrived"]["k"], g["arrived"]["n"]) == (2, 2) and (g["strict"]["k"], g["strict"]["n"]) == (2, 2)
        assert len(data["runs"]) == 2  # still in the table, marked
        md = (out / "benchmark.md").read_text()
        assert "interrupted, left out: cut" in md and "| cut (interrupted) |" in md
    finally:
        shutil.rmtree(root)


def test_single_robot_summary_reads_the_top_level():
    agg = _load()
    root = Path(tempfile.mkdtemp())
    try:
        run = _write(root, "one", [_robot(0, strict=False, reason="too_far", stop=3.1)])
        row, robots = agg.read_run(run)
        assert row["robots"] == 1 and row["strict"] == 0 and row["strict_failures"] == "1 too_far"
        assert len(robots) == 1
    finally:
        shutil.rmtree(root)


if __name__ == "__main__":
    main_for(globals(), "test_rescue_aggregate")
