"""What a plan starts from: the elevation map, what stands on it, the pins and the robot's start."""

from __future__ import annotations

import time
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from drone_lab.mapping import GridSpec
from drone_lab.teaming.inputs import (
    Pin,
    carry_to_grid,
    extend_with_apron,
    ground_truth_elevation,
    infer_person_poses,
    load_elevation,
    load_pins,
    load_surface,
    on_map,
    pins_from_data,
    surface_obstacles,
    survey_site_bounds,
)

from .log import log

DEFAULT_START = (-23.0, -18.0)  # the landing pad of the demo site


@dataclass
class Site:
    """The map (heights in m, NaN = unknown), the pins and the start a route is planned from."""

    elevation: np.ndarray
    grid: GridSpec
    mode: str  # "drone_map" or "ground_truth"
    source: str  # where the map comes from
    label: str  # the same for the figures
    obstacles: np.ndarray | None  # cells where the drone's camera saw something stand, None without a surface map
    apron_cells: int  # cells of the flat border that were added to the drone's map
    pins: list[Pin]
    pins_source: str
    drone_pins: bool  # the pins are the drone's (or a file's), not the ground truth
    start: np.ndarray
    requested_start: np.ndarray
    objects: list[dict]  # the objects the simulator spawns, empty on the plain terrain
    people: list[Pin]  # the real people among them


def load_site(args: Namespace) -> Site:
    z, grid, source, mode = _load_map(args)
    surface = _load_surface_map(args, grid)

    objects, true_pins, landing_pad = [], [], None
    if not args.plain_terrain:
        objects, true_pins, landing_pad = _site_ground_truth(args.sar_seed)
    pins, pins_source, drone_pins = _load_pins(args, true_pins)

    if args.start is not None:
        requested_start = np.array(args.start, dtype=float)
    elif landing_pad is not None:
        requested_start = landing_pad
    else:
        pad = next((p for p in pins if p.label == "landing_pad"), None)
        requested_start = np.array(DEFAULT_START) if pad is None else pad.xy

    apron_cells = 0
    if mode == "drone_map" and not args.no_apron:
        # The landing pad is on the flat border around the terrain, which the drone maps in part or not at all.
        old_grid = grid
        z, grid, apron = extend_with_apron(z, grid, *survey_site_bounds())
        if surface is not None:
            surface = carry_to_grid(surface, old_grid, grid, np.nan)
        apron_cells = int(apron.sum())
        if apron_cells:
            _log_apron(apron_cells, old_grid, grid, requested_start)
    start = _onto_map(requested_start, grid)

    # Only now, because the camera also sees what stands on the border, such as a tree next to the landing pad.
    obstacles = None if surface is None else surface_obstacles(z, surface, args.obstacle_height)
    if drone_pins:
        # The detector does not tell lying from standing, but the height of its pin above the ground does.
        pins = infer_person_poses(pins, z, grid)
        _log_poses(pins)

    label = "terrain ground truth" if mode == "ground_truth" else "drone elevation map"
    label += f" ({grid.resolution:g} m cells)"
    if apron_cells:
        label += " + the site's flat apron around it"
    if not args.plain_terrain:
        label += f", SAR site seed {args.sar_seed}"
    return Site(
        elevation=z,
        grid=grid,
        mode=mode,
        source=source,
        label=label,
        obstacles=obstacles,
        apron_cells=apron_cells,
        pins=pins,
        pins_source=pins_source,
        drone_pins=drone_pins,
        start=start,
        requested_start=requested_start,
        objects=objects,
        people=[p for p in true_pins if p.label == "person"],
    )


def _load_map(args: Namespace) -> tuple[np.ndarray, GridSpec, str, str]:
    """``(heights, grid, source, mode)`` of the drone's map, or of the simulator's terrain without one."""
    if args.report or args.elevation:
        z, grid, source = load_elevation(args.report or args.elevation, args.grid, layer=args.gcs_layer)
        mode = "drone_map"
    else:
        t0 = time.time()
        z, grid, source = ground_truth_elevation(args.resolution)
        mode = "ground_truth"
        log(f"ground truth rasterised in {time.time() - t0:.1f} s")
    known = 100 * np.mean(np.isfinite(z))
    log(f"map: {source}, {grid.nx} x {grid.ny} cells of {grid.resolution} m, {known:.1f} % known")
    return z, grid, source, mode


def _load_surface_map(args: Namespace, grid: GridSpec) -> np.ndarray | None:
    """The top of whatever the drone's camera saw in each cell, if the report has it and it is wanted."""
    if not args.report:
        return None
    if args.no_surface_obstacles:
        log("--no_surface_obstacles: obstacles come from the pins only")
        return None
    surface = load_surface(args.report, grid)
    if surface is None:
        log("the report has no surface map (maps/surface_max.npy): obstacles come from the pins only")
    return surface


def _site_ground_truth(seed: int) -> tuple[list[dict], list[Pin], np.ndarray]:
    """``(objects, pins, landing pad (x, y))`` of the disaster site the simulator builds for ``seed``."""
    from drone_lab.sar.scene import SarSiteCfg, scenario_for

    truth = scenario_for(SarSiteCfg(seed=seed)).ground_truth()
    landing_pad = np.array([truth["home"]["x"], truth["home"]["y"]], dtype=float)
    counts = {k: v for k, v in truth["counts"].items() if v}
    log(f"SAR site seed {seed}: {counts}, landing pad at {landing_pad.tolist()}")
    return list(truth["objects"]), pins_from_data(truth["objects"], source=f"SAR site seed {seed}"), landing_pad


def _load_pins(args: Namespace, true_pins: list[Pin]) -> tuple[list[Pin], str, bool]:
    """``(pins, source, whether they are the drone's)``: ``--pins``, else the report's, else the ground truth."""
    path = Path(args.pins).expanduser() if args.pins else None
    if path is None and args.report:
        candidates = [Path(args.report).expanduser() / name for name in ("detections.json", "pins.json")]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            log("the report has no detections.json / pins.json: using the site's ground truth for the pins")
    if path is not None:
        pins, source = load_pins(path, confirmed_only=not args.all_pins), str(path)
    else:
        pins, source = list(true_pins), f"SAR site seed {args.sar_seed} ground truth" if true_pins else "none"
    log(f"pins: {len(pins)} from {source} ({', '.join(sorted({p.label for p in pins})) or 'none'})")
    return pins, source, path is not None


def _onto_map(start: np.ndarray, grid: GridSpec) -> np.ndarray:
    if on_map(grid, start):
        return start
    moved = np.clip(start, [grid.x_min + 0.5, grid.y_min + 0.5], [grid.x_max - 0.5, grid.y_max - 0.5])
    log(
        f"WARNING: the start {start.round(2).tolist()} is outside the map {grid.extent}: moved "
        f"{np.linalg.norm(moved - start):.1f} m onto the map edge, to {moved.round(2).tolist()}"
    )
    return moved


def _log_apron(cells: int, old_grid: GridSpec, grid: GridSpec, start: np.ndarray) -> None:
    message = (
        f"added the site's flat apron around the surveyed terrain: {cells} cells at z = 0 the drone did not map (its "
        f"own cells are unchanged) -> {grid.nx} x {grid.ny} cells, {grid.extent}"
    )
    if not on_map(old_grid, start):
        message += f"; the start {start.round(2).tolist()} was off the map {old_grid.extent}"
    log(message)


def _log_poses(pins: list[Pin]) -> None:
    poses = [p.pose for p in pins if p.label == "person"]
    if poses:
        unknown = f", {poses.count('')} unknown" if "" in poses else ""
        log(
            f"people from the pins' height above the ground: {poses.count('lying')} lying, "
            f"{poses.count('standing')} standing{unknown}"
        )
