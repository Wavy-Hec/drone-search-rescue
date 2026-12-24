"""Fly a survey without Isaac Sim: same terrain, path, map and files, but a point mass instead of the trained policy.

CUDA_VISIBLE_DEVICES= python scripts/synthetic_survey.py --pattern spiral --out synthetic_spiral
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drone_lab.paths import PATTERNS, build_env_paths, load_waypoints, resolve_pattern
from drone_lab.survey_io import finish_run, resolve_run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pattern", choices=PATTERNS, default=None, help="Survey pattern (default lawnmower).")
    parser.add_argument("--spacing", type=float, default=4.0, help="Distance between lines or rings [m].")
    parser.add_argument("--altitude", type=float, default=4.0, help="Clearance above the highest terrain point [m].")
    parser.add_argument("--speed", type=float, default=1.0, help="Carrot speed [m/s].")
    parser.add_argument("--num_drones", type=int, default=1)
    parser.add_argument("--waypoints", type=str, default=None, help="Fly the points of this CSV or JSON file instead.")
    parser.add_argument("--turn", choices=("round", "square"), default="round")
    parser.add_argument("--direction", choices=("x", "y"), default="x", help="Direction of the lawnmower lines.")
    parser.add_argument("--map_resolution", type=float, default=0.25, help="Cell size of the map [m].")
    parser.add_argument("--reducer", choices=("median", "mean", "max", "min"), default="median")
    parser.add_argument("--noise", type=float, default=0.0, help="Standard deviation of the position noise [m].")
    parser.add_argument("--max_time", type=float, default=None, help="Stop after this many seconds of flight.")
    parser.add_argument("--out", type=str, default=None, help="Run name under runs/, or a path.")
    parser.add_argument("--no_plots", action="store_true")
    args = parser.parse_args()
    try:
        args.pattern = resolve_pattern(args.pattern, bool(args.waypoints))
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main() -> None:
    args = parse_args()
    from drone_lab.synthetic import MAX_LEAD, simulate_survey
    from drone_lab.terrain import SURVEY_TERRAIN_CFG, generate_terrain_mesh, terrain_area, terrain_height_range

    t0 = time.time()
    vertices, faces = generate_terrain_mesh()
    area = terrain_area(SURVEY_TERRAIN_CFG)
    z_min, z_max = terrain_height_range(vertices, area, args.spacing)
    flight_z = z_max + args.altitude
    paths = build_env_paths(
        args.pattern,
        args.num_drones,
        area,
        args.spacing,
        flight_z,
        waypoints=load_waypoints(args.waypoints, flight_z) if args.waypoints else None,
        direction=args.direction,
        turn=args.turn,
    )
    print(f"[synthetic] terrain {len(faces):,} triangles, z {z_min:.2f}..{z_max:.2f} m, flight z {flight_z:.2f} m")
    recorder, mapper, hits = simulate_survey(
        vertices,
        faces,
        paths,
        area=area,
        speed=args.speed,
        map_resolution=args.map_resolution,
        position_noise=args.noise,
        max_time=args.max_time,
    )
    run_dir = resolve_run_dir(args.out, f"synthetic_{args.pattern}")
    finish_run(
        run_dir,
        recorder=recorder,
        planned=paths,
        area=area,
        mapper=mapper,
        reducer=args.reducer,
        hits=hits,
        mesh=(vertices, faces),
        commanded_speed=args.speed,
        crashed=[False] * args.num_drones,
        meta={
            "source": "synthetic",
            "map_reducer": args.reducer,
            "footprint_m": [5.0, 5.0],
            "ray_resolution_m": 0.25,
            "terrain": "drone_lab.terrain.SURVEY_TERRAIN_CFG",
        },
        extra={
            "source": "synthetic (kinematic stand-in for the policy, CPU)",
            "pattern": args.pattern,
            "lawnmower_spacing_m": args.spacing,
            "altitude_clearance_m": args.altitude,
            "terrain_z_min_m": z_min,
            "terrain_z_max_m": z_max,
            "flight_z_m": flight_z,
            "max_lead_m": MAX_LEAD,
            "map_reducer": args.reducer,
            "created": datetime.now().isoformat(timespec="seconds"),
        },
    )
    print(f"[synthetic] {mapper.num_points:,} ray hits, {len(recorder):,} samples, {time.time() - t0:.1f} s wall time")
    print((run_dir / "summary.txt").read_text())
    if not args.no_plots:
        from drone_lab.plotting import make_all_plots

        for path in make_all_plots(run_dir):
            print(f"[synthetic] wrote {path}")
    print(f"[synthetic] run directory: {run_dir}")


if __name__ == "__main__":
    main()
