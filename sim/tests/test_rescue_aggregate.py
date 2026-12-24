"""The table ``scripts/aggregate_rescue.py`` makes of several walks, against numbers worked out by hand."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_rescue.py"
_spec = importlib.util.spec_from_file_location("aggregate_rescue", SCRIPT)
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)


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


def _stopped(robot, stand=None, closing=None, gap=None, facing=None, top=None):
    """``robot`` with the measures of its stop next to the person."""
    return {
        **robot,
        "stand_off_m": stand,
        "closing_m": closing,
        "body_gap_min_m": gap,
        "facing_error_deg": facing,
        "hold_drift_m": None if closing is None else abs(closing),
        "top_speed_mps": top,
        "steep_yaw_rate_max": 0.0,
    }


def _write(run: Path, robots: list[dict], *, legacy=False, **changes) -> Path:
    """A run folder with a summary; ``legacy``: from before the strict rule."""
    if legacy:
        new_keys = ("arrived", "strict_success", "strict_failure")
        robots = [{k: v for k, v in r.items() if k not in new_keys} for r in robots]
    summary = {
        **robots[0],
        "robots": len(robots),
        "envs": robots if len(robots) > 1 else None,
        "sar_seed": 0,
        "goal_pin": {"id": "person_08", "pose": "lying"},
        "planned_length_m": 16.5,
        "interrupted": None,
        "plan": {"success": True, "length_m": 16.5},
        **changes,
    }
    run.mkdir()
    (run / "summary.json").write_text(json.dumps(summary))
    return run


def _benchmark(out: Path, *runs: Path) -> tuple[dict, list[dict], str]:
    """``benchmark.json``, the rows of ``benchmark.csv`` and ``benchmark.md`` of ``runs``."""
    assert agg.main([*map(str, runs), "--out", str(out)]) == 0
    with open(out / "benchmark.csv") as fh:
        table = list(csv.DictReader(fh))
    return json.loads((out / "benchmark.json").read_text()), table, (out / "benchmark.md").read_text()


def test_wilson_interval_edges():
    lo, hi = agg.wilson_interval(32, 32)
    assert hi == 1.0 and abs(lo - 32 / (32 + agg.Z95**2)) < 1e-12  # k = n: low = n / (n + z^2)
    lo, hi = agg.wilson_interval(0, 10)
    assert lo == 0.0 and abs(hi - agg.Z95**2 / (10 + agg.Z95**2)) < 1e-12
    assert agg.wilson_interval(0, 0) is None


def test_rows_and_aggregate(tmp_path):
    a = _write(
        tmp_path / "r_s0",
        [
            _robot(0, t=24.0, stop=1.0),
            _robot(1, t=26.0, stop=2.0),
            _robot(2, strict=False, reason="fell_after_arrival", t=25.0, stop=1.5, falls=1, after=1),
            _robot(3, arrived=False, strict=False, reason="not_arrived", t=90.0, stop=None, falls=3),
        ],
    )
    b = _write(tmp_path / "r_s3", [_robot(0, t=30.0, stop=0.5)], sar_seed=3, goal_pin={"id": "person_04"})
    c = _write(tmp_path / "r_old", [_robot(0, t=20.0, stop=1.2), _robot(1, t=22.0, stop=1.4)], legacy=True)
    missing = tmp_path / "r_missing"
    missing.mkdir()
    data, table, md = _benchmark(tmp_path / "bench", a, b, c, missing)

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
    assert (g["strict"]["k"], g["strict"]["n"]) == (3, 5)  # without the legacy walk
    assert (g["strict_walks"], g["strict_walks_all"]) == (2, 1)
    assert g["strict_failures"] == {"fell_after_arrival": 1, "not_arrived": 1}
    assert (g["falls"], g["falls_after_arrival"]) == (4, 1)
    assert g["time_s"]["n"] == 6 and g["time_s"]["max"] == 30.0
    assert g["stop_m"]["n"] == 6 and g["stop_m"]["min"] == 0.5
    assert len(table) == 3
    assert "3 / 5 (60.0 %" in md and "Without a summary (left out): r_missing." in md

    # none of these summaries measured the stop next to the person
    columns = list(rows["r_old"])
    stop_columns = columns[columns.index("approach") : columns.index("interrupted")]
    assert len(stop_columns) == 12 and all(r[k] is None for r in data["runs"] for k in stop_columns)
    assert g["approach_walks"] == {"yes": 0, "no": 0, "unknown": 3} and g["faced"] is None
    assert g["stand_off_m"] is None and g["body_gap_min_m"] is None and g["top_speed_mps"] is None
    assert "| r_old | - | - | - | - | - | - | - |" in md
    assert "| Walks whose route ends in an approach leg | - |" in md


def test_stop_columns_and_pooled(tmp_path):
    not_arrived = _robot(3, arrived=False, strict=False, reason="not_arrived", stop=None)
    leg = _write(
        tmp_path / "leg",
        [
            _stopped(_robot(0), stand=1.02, closing=0.01, gap=0.55, facing=3.0, top=0.9),
            _stopped(_robot(1), stand=0.98, closing=0.03, gap=0.52, facing=16.0, top=1.1),
            _stopped(_robot(2), stand=1.05, closing=-0.02, gap=0.60, facing=15.0, top=1.0),
            _stopped(not_arrived, gap=2.5, top=0.8),  # only the measures of the whole walk
        ],
        approach={"stop_xy": [1.0, 2.0], "yaw": 1.57, "leg_m": 2.0, "flaws": []},
    )
    plain = _write(
        tmp_path / "plain",
        [
            _stopped(_robot(0), stand=0.70, closing=0.10, gap=0.20, facing=30.0, top=1.3),
            _stopped(_robot(1), stand=0.75, closing=0.12, gap=0.25, facing=10.0, top=1.2),
        ],
        sar_seed=2,
        approach=None,
    )
    old = _write(tmp_path / "old", [_robot(0), _robot(1)], sar_seed=3)
    data, table, md = _benchmark(tmp_path / "bench", leg, plain, old)

    rows = {r["run"]: r for r in data["runs"]}
    r = rows["leg"]
    assert r["approach"] == "yes"
    assert (r["stand_off_min_m"], r["stand_off_max_m"], r["body_gap_min_m"]) == (0.98, 1.05, 0.52)
    assert (r["closing_max_m"], r["facing_max_deg"], r["top_speed_max_mps"]) == (0.03, 16.0, 1.1)
    # 3.0 and 15.0 deg face the person (on the limit counts), 16.0 deg does not
    assert (r["faced"], r["faced_n"]) == (2, 3) and abs(r["faced_rate"] - 2 / 3) < 1e-12
    assert [r["faced_low95"], r["faced_high95"]] == list(agg.wilson_interval(2, 3))
    r = rows["plain"]
    assert r["approach"] == "no"
    assert (r["stand_off_min_m"], r["stand_off_max_m"], r["body_gap_min_m"]) == (0.7, 0.75, 0.2)
    assert (r["closing_max_m"], r["facing_max_deg"], r["faced"], r["faced_n"]) == (0.12, 30.0, 1, 2)
    assert r["top_speed_max_mps"] == 1.3
    assert rows["old"]["approach"] is None and rows["old"]["faced"] is None

    g = data["aggregate"]
    assert g["approach_walks"] == {"yes": 1, "no": 1, "unknown": 1}
    assert (g["stand_off_m"]["n"], g["stand_off_m"]["min"], g["stand_off_m"]["max"]) == (5, 0.7, 1.05)
    assert abs(g["stand_off_m"]["mean"] - (1.02 + 0.98 + 1.05 + 0.70 + 0.75) / 5) < 1e-12
    assert (g["body_gap_min_m"]["n"], g["body_gap_min_m"]["min"]) == (6, 0.2)  # every robot that walked
    assert (g["closing_m"]["n"], g["closing_m"]["min"], g["closing_m"]["max"]) == (5, -0.02, 0.12)
    assert (g["facing_error_deg"]["n"], g["facing_error_deg"]["max"]) == (5, 30.0)
    assert (g["faced"]["k"], g["faced"]["n"]) == (3, 5)
    assert (g["faced_with_approach"]["k"], g["faced_with_approach"]["n"]) == (2, 3)
    assert (g["top_speed_mps"]["n"], g["top_speed_mps"]["max"]) == (6, 1.3)

    assert list(table[0]) == list(rows["leg"])
    assert [(r["run"], r["approach"]) for r in table] == [("leg", "yes"), ("plain", "no"), ("old", "")]
    assert "| leg | yes | 0.98-1.05 | 0.52 | 0.03 | 16.0 | 2 / 3 (21-94 %) | 1.10 |" in md
    assert "| plain | no | 0.70-0.75 | 0.20 | 0.12 | 30.0 | 1 / 2 (9-91 %) | 1.30 |" in md
    assert "| old | - | - | - | - | - | - | - |" in md
    assert "| Walks whose route ends in an approach leg | 1 / 2; not recorded for 1 (older summaries) |" in md
    assert "| Facing the person (within 15 deg) | 3 / 5 (60.0 %" in md
    assert "| Facing the person, walks with an approach leg | 2 / 3 (66.7 %" in md
    # the body gaps: mean 4.62 / 6 = 0.77 m, sample standard deviation sqrt(3.728 / 5) = 0.86 m
    gaps = "0.77 ± 0.86 m (0.20 .. 2.50, 6 robots)"
    assert f"| Closest gap between the body and the person's outline | {gaps} |" in md


def test_a_fall_after_arriving_leaves_the_end_of_hold_measures():
    fell = _stopped(_robot(1, strict=False, reason="fell", falls=1, after=1), 3.4, 0.0, 0.4, 80.0, 1.15)
    robots = [_stopped(_robot(0), stand=1.0, closing=0.02, gap=0.55, facing=4.0, top=0.9), fell]
    assert agg.values_of(robots, "stand_off_m") == [1.0]
    assert agg.values_of(robots, "closing_m") == [0.02]
    assert agg.count_faced(robots) == (1, 1)
    # the measures over the whole walk keep it
    assert agg.values_of(robots, "body_gap_min_m") == [0.55, 0.4]
    assert agg.values_of(robots, "top_speed_mps") == [0.9, 1.15]


def test_approach_from_the_plan(tmp_path):
    with_leg = {"success": True, "approach": {"leg_m": 2.0}}
    runs = [
        _write(tmp_path / "a", [_robot(0)], plan=with_leg),
        _write(tmp_path / "b", [_robot(0)], plan={"success": True, "approach": None}),
        _write(tmp_path / "c", [_robot(0)], approach=None, plan=with_leg),  # the summary's own key wins
    ]
    assert [agg.read_run(run)[0]["approach"] for run in runs] == ["yes", "no", "no"]


def test_interrupted_walk_is_listed_but_not_counted(tmp_path):
    done = _write(tmp_path / "done", [_robot(0), _robot(1)])
    not_arrived = _robot(1, arrived=False, strict=False, reason="not_arrived", stop=None)
    cut = _write(tmp_path / "cut", [_robot(0), not_arrived], interrupted="stopped with Ctrl+C")
    data, _, md = _benchmark(tmp_path / "bench", done, cut)
    g = data["aggregate"]
    assert g["walks"] == 1 and g["interrupted_walks"] == ["cut"]
    assert (g["arrived"]["k"], g["arrived"]["n"]) == (2, 2) and (g["strict"]["k"], g["strict"]["n"]) == (2, 2)
    assert len(data["runs"]) == 2
    assert "interrupted, left out: cut" in md and "| cut (interrupted) |" in md


def test_single_robot_summary_reads_the_top_level(tmp_path):
    run = _write(tmp_path / "one", [_robot(0, strict=False, reason="too_far", stop=3.1)])
    row, robots = agg.read_run(run)
    assert row["robots"] == 1 and row["strict"] == 0 and row["strict_failures"] == "1 too_far"
    assert len(robots) == 1
