#!/usr/bin/env python3
"""Fly a survey over a synthetic world and stream it to the ground station, in place of Isaac Sim.

python scripts/fake_drone.py --speedup 8     # scripts/gcs.py may be started before or after it
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from drone_gcs.geometry import C_BODY_TO_NADIR_CAM, PinholeCamera, intrinsics_from_fov, quat_to_matrix  # noqa: E402
from drone_gcs.link import Sender, default_address  # noqa: E402
from drone_gcs.sim.fake_world import FakeWorld  # noqa: E402
from drone_gcs.sim.flight import CarrotFlight, lawnmower  # noqa: E402

log = logging.getLogger("fake_drone")

CAMERA_OFFSET = np.array([0.05, 0.0, -0.08])  # m, in the body frame
SCANNER_OFFSET = np.array([0.0, 0.0, -0.1])  # m, in the world frame


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--addr", default=None, help=f"GCS link address (default {default_address()})")
    p.add_argument("--name", default="fake_survey", help="mission name")
    p.add_argument("--area", type=float, nargs="+", default=[40.0, 40.0], help="W H (centred) or x0 x1 y0 y1 [m]")
    p.add_argument("--seed", type=int, default=0, help="world seed")
    p.add_argument("--resolution", type=float, default=0.25, help="map cell size announced in MISSION [m]")
    p.add_argument("--spacing", type=float, default=4.0, help="lawnmower line spacing [m]")
    p.add_argument("--direction", choices=("x", "y"), default="x", help="lawnmower line direction")
    p.add_argument("--speed", type=float, default=3.0, help="cruise speed [m/s]")
    p.add_argument("--clearance", type=float, default=4.0, help="survey height above the highest terrain point [m]")
    p.add_argument("--altitude", type=float, default=None, help="absolute survey z [m] (overrides --clearance)")
    p.add_argument("--scan-size", type=float, nargs=2, default=(5.0, 5.0), help="ray grid size [m]")
    p.add_argument("--scan-res", type=float, default=0.25, help="ray grid spacing [m]")
    p.add_argument("--scan-noise", type=float, default=0.0, help="std of ray-hit height noise [m]")
    p.add_argument("--telemetry-hz", type=float, default=20.0)
    p.add_argument("--scan-hz", type=float, default=10.0)
    p.add_argument("--camera-hz", type=float, default=5.0)
    p.add_argument("--camera-size", type=int, nargs=2, default=(640, 480), metavar=("W", "H"))
    p.add_argument("--hfov", type=float, default=75.0, help="camera horizontal field of view [deg]")
    p.add_argument("--mount", choices=("gimbal", "fixed"), default="gimbal", help="nadir camera mount")
    p.add_argument("--no-depth", action="store_true", help="send RGB without depth")
    p.add_argument("--jpeg", action="store_true", help="JPEG-compress the RGB frames")
    p.add_argument("--no-gt", action="store_true", help="do not send GT_OBJECTS")
    p.add_argument("--speedup", type=float, default=1.0, help="sim time / wall time (default 1 = real time)")
    p.add_argument("--sim-dt", type=float, default=0.02, help="flight model step [s]")
    p.add_argument("--max-sim-time", type=float, default=1800.0)
    p.add_argument("--wait-gcs", type=float, default=15.0, help="wait up to N s for the GCS before flying (0 = no)")
    p.add_argument("-q", "--quiet", action="store_true")
    a = p.parse_args(argv)
    if len(a.area) == 2:
        w, h = a.area
        a.area = [-w / 2, w / 2, -h / 2, h / 2]
    return a


def camera_at(flight: CarrotFlight, K: np.ndarray, a: argparse.Namespace) -> PinholeCamera:
    """The downward camera on the drone. On a gimbal only the drone's yaw turns it."""
    body = quat_to_matrix(flight.quat)
    mount = body
    if a.mount == "gimbal":
        c, s = math.cos(flight.yaw), math.sin(flight.yaw)
        mount = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return PinholeCamera(K, *a.camera_size, mount @ C_BODY_TO_NADIR_CAM, flight.p + body @ CAMERA_OFFSET)


def fly(a: argparse.Namespace, world: FakeWorld, flight: CarrotFlight, sender: Sender) -> tuple[str, float, int]:
    """Fly the path and stream the sensors. Returns how it ended, the simulated time [s] and the number of frames."""
    rng = np.random.default_rng(a.seed + 1)
    K = intrinsics_from_fov(*a.camera_size, a.hfov)
    t = 0.0
    next_telemetry = next_scan = next_camera = 0.0
    next_status = 10.0
    frames = 0
    start = time.monotonic()
    try:
        while not flight.done and t < a.max_sim_time:
            flight.step(a.sim_dt)
            t += a.sim_dt
            if t >= next_telemetry:
                next_telemetry += 1.0 / a.telemetry_hz
                carrot, _ = flight.carrot()
                sender.send_telemetry(t, flight.p, flight.quat, flight.v, wp_index=flight.wp_index, carrot=carrot)
            if t >= next_scan:
                next_scan += 1.0 / a.scan_hz
                origin = flight.p + SCANNER_OFFSET
                points, valid = world.scan_grid(origin, flight.yaw, a.scan_size, a.scan_res, a.scan_noise, rng)
                sender.send_scan(t, points, valid, origin)
            if t >= next_camera:
                next_camera += 1.0 / a.camera_hz
                cam = camera_at(flight, K, a)
                rgb, depth = world.render(cam)
                if a.no_depth:
                    depth = None
                sender.send_camera(t, rgb, K, cam.t, cam.quat, depth, jpeg=a.jpeg, frame_id=frames)
                frames += 1
            if t >= next_status:
                next_status += 10.0
                stats = sender.stats()
                log.info(
                    f"t = {t:.0f} s, waypoint {flight.wp_index + 1}/{len(flight.path)}, "
                    f"{t / (time.monotonic() - start):.1f}x real time, link {'up' if stats['connected'] else 'DOWN'}, "
                    f"sent {stats.get('sent', 0)}, dropped {stats['dropped']}"
                )
            ahead = start + t / a.speedup - time.monotonic()
            if ahead > 0:
                time.sleep(ahead)
    except KeyboardInterrupt:
        return "aborted", t, frames
    return "complete", t, frames


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if a.quiet else logging.INFO,
        format="%(asctime)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    world = FakeWorld(a.area, seed=a.seed)
    z = world.hmax + a.clearance if a.altitude is None else a.altitude
    path = lawnmower(a.area, a.spacing, z, direction=a.direction)
    flight = CarrotFlight(path, speed=a.speed)
    log.info(
        f"{len(world.objects)} objects, terrain {world.hmin:.1f} to {world.hmax:.1f} m, "
        f"survey at {z:.1f} m, path {flight.length:.0f} m"
    )

    sender = Sender(a.addr, name="fake_drone")
    if a.wait_gcs > 0:
        log.info(f"waiting up to {a.wait_gcs:.0f} s for the GCS at {sender.address_str}")
        if not sender.wait_connected(a.wait_gcs):
            log.info("no GCS yet, flying anyway (data is dropped until it connects)")
    sender.send_mission(
        a.area,
        a.resolution,
        path,
        z,
        name=a.name,
        ground_z=float(np.median(world.ground)),
        z_range=(world.hmin, world.hmax),
        pattern="lawnmower",
        spacing=a.spacing,
        speed=a.speed,
    )
    if not a.no_gt:
        sender.send_gt_objects(world.gt_objects())

    start = time.monotonic()
    outcome, t, frames = fly(a, world, flight, sender)
    sender.send_end(outcome, t, flush_timeout=10.0, path_length=flight.length)
    stats = sender.stats()
    sender.close(flush_timeout=2.0)
    world.close()
    log.info(
        f"{outcome}: {t:.1f} s of flight in {time.monotonic() - start:.1f} s, {frames} camera frames, "
        f"sent {stats.get('sent', 0)} messages ({stats.get('sent_bytes', 0) / 1e6:.1f} MB), "
        f"dropped {stats['dropped_by_type'] or 'none'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
