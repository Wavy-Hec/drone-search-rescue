"""Draw the survey area and the planned path into ``runs/<out>/``, without a flight and without Isaac Sim.

CUDA_VISIBLE_DEVICES= python scripts/preview_area.py --pattern spiral --num_drones 2 --out preview_spiral
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from drone_lab.mapping import GridSpec, ground_truth_map
from drone_lab.paths import PATTERNS, build_env_paths, load_waypoints, polyline_length, resolve_pattern
from drone_lab.survey_io import RUNS_DIR, write_planned_path_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pattern", choices=PATTERNS, default=None, help="Survey pattern (default lawnmower).")
    parser.add_argument("--spacing", type=float, default=4.0, help="Distance between lines or rings [m].")
    parser.add_argument("--altitude", type=float, default=4.0, help="Clearance above the highest terrain point [m].")
    parser.add_argument("--num_drones", type=int, default=1)
    parser.add_argument("--waypoints", type=str, default=None, help="Fly the points of this CSV or JSON file instead.")
    parser.add_argument("--turn", choices=("round", "square"), default="round")
    parser.add_argument("--direction", choices=("x", "y"), default="x", help="Direction of the lawnmower lines.")
    parser.add_argument("--resolution", type=float, default=0.25, help="Cell size of the height map [m].")
    parser.add_argument("--speed", type=float, default=1.0, help="Only for the estimated flight time [m/s].")
    parser.add_argument("--theme", choices=("light", "dark"), default="light")
    parser.add_argument("--out", type=str, default=None, help="Run name under runs/ (default preview_<pattern>).")
    args = parser.parse_args()
    try:
        args.pattern = resolve_pattern(args.pattern, bool(args.waypoints))
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main() -> None:
    args = parse_args()
    from drone_lab.plotting import get_theme, plot_area_preview
    from drone_lab.terrain import SURVEY_TERRAIN_CFG, generate_terrain_mesh, terrain_area, terrain_height_range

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
    grid = GridSpec.from_area(area, args.resolution, padding=SURVEY_TERRAIN_CFG.border_width)
    terrain, _ = ground_truth_map(vertices, faces, grid, supersample=1)

    out_dir = RUNS_DIR / (args.out or f"preview_{args.pattern}")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "ground_truth.npy", terrain)
    write_planned_path_csv(out_dir / "planned_path.csv", paths)
    lengths = [polyline_length(p) for p in paths]
    info = {
        "pattern": args.pattern,
        "num_drones": args.num_drones,
        "area": list(area.as_tuple()),
        "terrain_z_min_m": z_min,
        "terrain_z_max_m": z_max,
        "flight_z_m": flight_z,
        "path_length_m": lengths,
        "estimated_flight_time_s": [length / args.speed for length in lengths],
    }
    (out_dir / "preview.json").write_text(json.dumps({**info, "grid": grid.to_dict()}, indent=2))
    subtitle = (
        f"{args.pattern}, {args.num_drones} drone(s) at z = {flight_z:.1f} m (terrain max {z_max:.1f} m + "
        f"{args.altitude:g} m) · path {max(lengths):.0f} m ≈ {max(lengths) / args.speed / 60:.1f} min at "
        f"{args.speed:g} m/s"
    )
    png = out_dir / "area_preview.png"
    plot_area_preview(terrain, grid, area, paths, png, get_theme(args.theme), subtitle)
    print(json.dumps(info, indent=2))
    print(f"[preview_area] wrote {png}")


if __name__ == "__main__":
    main()
