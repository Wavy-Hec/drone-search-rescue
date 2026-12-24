#!/usr/bin/env python3
"""The ground station: a live map with the people and objects the drone finds, a video and a mission report.

Start it before the simulator (sim/scripts/sar_mission.py, or scripts/fake_drone.py for a try without one).

    python scripts/gcs.py                                             # window and video, YOLO on the CPU
    python scripts/gcs.py --detector blob                             # for the fake drone, needs no YOLO
    python scripts/gcs.py --headless --record                         # no window, keep the link stream
    python scripts/gcs.py --headless --replay runs/demo/link.dgcrec   # process a recording again

Keys in the window: m map layer, e mean or highest elevation, g ground truth, c next drone, s screenshot, q quit.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from drone_gcs.app import AppConfig, GCSApp  # noqa: E402
from drone_gcs.detector import COCO_WEIGHTS, MODELS_DIR, SAR_WEIGHTS  # noqa: E402
from drone_gcs.link import default_address  # noqa: E402
from drone_gcs.noise import KEYS, parse_noise  # noqa: E402
from drone_gcs.state import GCSConfig  # noqa: E402


def parse_size(s: str) -> tuple[int, int]:
    w, h = s.lower().split("x")
    return int(w), int(h)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("run")
    g.add_argument("--name", default=None, help="name of the run folder (default: a time stamp)")
    g.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs"), help="folder of the run folders")
    g.add_argument("--headless", action="store_true", help="no window")
    exit_group = g.add_mutually_exclusive_group()
    exit_group.add_argument(
        "--exit-on-end", dest="exit_on_end", action="store_true", default=None,
        help="quit after the mission's END (default without a window)",
    )  # fmt: skip
    exit_group.add_argument("--stay", dest="exit_on_end", action="store_false", help="keep running after END")
    g.add_argument("--linger", type=float, default=2.0, help="time to go on after END [s]")
    g.add_argument("--max-time", type=float, default=None, help="quit after this time [s]")
    g.add_argument("-v", "--verbose", action="store_true")

    g = p.add_argument_group("link")
    g.add_argument("--addr", default=None, help=f"link address (default {default_address()}, or $DRONE_GCS_ADDR)")
    source = g.add_mutually_exclusive_group()
    source.add_argument(
        "--record", nargs="?", const="", default=None, metavar="PATH",
        help="save the link stream (default PATH: link.dgcrec in the run folder; .gz at the end compresses it)",
    )  # fmt: skip
    source.add_argument("--replay", default=None, metavar="FILE", help="process a recording instead of the link")
    g.add_argument(
        "--replay-speed", type=float, default=0.0, metavar="X",
        help="0 (default): as fast as possible without skipping a frame, 1: real time, N: N times faster",
    )  # fmt: skip
    g.add_argument(
        "--noise", default=None, metavar="SPEC",
        help=f"add sensor noise to the messages, e.g. 'pos=0.5,att=1,seed=1' (keys: {', '.join(KEYS)})",
    )  # fmt: skip

    g = p.add_argument_group("detector")
    g.add_argument(
        "--detector", choices=("yolo", "blob", "gt", "none"), default="yolo",
        help="yolo (default), blob (colours, for the fake drone), gt (boxes sent by the simulator) or none",
    )  # fmt: skip
    g.add_argument(
        "--weights", default=None,
        help=f"YOLO weights (default: $DRONE_GCS_WEIGHTS, else {SAR_WEIGHTS.name} if it exists, else "
        f"{COCO_WEIGHTS.name}, both in {MODELS_DIR})",
    )  # fmt: skip
    g.add_argument("--device", default="cpu", help="cpu (default), cuda:0 or auto (cuda:0 if at least 2 GiB are free)")
    g.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    g.add_argument("--iou", type=float, default=0.45, help="YOLO NMS IoU threshold")
    g.add_argument("--imgsz", type=int, default=640, help="YOLO inference size [px]")
    g.add_argument("--classes", default=None, help="comma-separated class names to keep")
    g.add_argument("--class-map", default=None, help="rename or drop classes, e.g. 'truck=car,bench='")

    g = p.add_argument_group("maps and pins")
    g.add_argument(
        "--photo-mode", choices=("nadir", "latest", "blend"), default="nadir",
        help="photo map: the view closest to straight down (default), the newest, or a mean",
    )  # fmt: skip
    g.add_argument("--depth-elevation", action="store_true", help="also add the camera depth to the elevation map")
    g.add_argument(
        "--no-surface-map", action="store_true",
        help="no second height map from the camera depth (maps/surface_*.npy in the report)",
    )  # fmt: skip
    g.add_argument(
        "--depth-min", type=float, default=0.5, help="nearer camera depth is the drone itself and ignored [m]"
    )
    g.add_argument(
        "--merge-radius", type=float, default=2.0,
        help="detections of a class within this distance are one object [m]. Fixed for person (1.5), vehicle (3), "
        "crate, barrel, cone (0.8) and pallet (1)",
    )  # fmt: skip
    g.add_argument("--min-hits", type=int, default=2, help="detections that confirm an object")
    g.add_argument(
        "--min-rate", type=float, default=0.0, metavar="X",
        help="and only if they are in at least this fraction of the frames that had it in view (default 0 = off)",
    )  # fmt: skip
    g.add_argument(
        "--det-ref", choices=("auto", "center", "bottom"), default="auto", help="point of a box that is located"
    )
    g.add_argument(
        "--edge-margin", type=float, default=3.0,
        help="boxes this close to the image border are not mapped [px] (0 = map all)",
    )  # fmt: skip

    g = p.add_argument_group("dashboard and video")
    g.add_argument("--fps", type=float, default=12.0, help="frame rate of the dashboard and its video")
    g.add_argument("--size", type=parse_size, default=(1600, 900), help="size WxH (default 1600x900)")
    g.add_argument("--window-pos", type=int, nargs=2, default=None, metavar=("X", "Y"), help="window position")
    g.add_argument("--layer", choices=("elevation", "photo", "coverage"), default="elevation", help="first map layer")
    g.add_argument("--show-gt", action="store_true", help="show the ground truth on the map")
    g.add_argument("--auto-layer-cycle", type=float, default=None, help="switch the map layer this often [s]")
    g.add_argument("--screenshot-at", default="", help="take screenshots at these times, comma-separated [s]")
    g.add_argument("--no-video", action="store_true", help="do not write dashboard.mp4")
    g.add_argument("--no-transcode", action="store_true", help="keep OpenCV's mp4v video, no H.264")

    a = p.parse_args(argv)
    if a.replay_speed < 0:
        p.error("--replay-speed must be 0 or more")
    if not 0 <= a.min_rate <= 1:
        p.error("--min-rate must be between 0 and 1")
    if a.noise is not None:
        try:
            a.noise = parse_noise(a.noise)
        except ValueError as e:
            p.error(f"--noise: {e}")
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if a.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = AppConfig(
        addr=a.addr,
        name=a.name,
        out_dir=Path(a.out_dir),
        headless=a.headless,
        fps=a.fps,
        size=a.size,
        detector=a.detector,
        weights=a.weights,
        device=a.device,
        conf=a.conf,
        iou=a.iou,
        imgsz=a.imgsz,
        classes=a.classes,
        class_map=a.class_map,
        layer=a.layer,
        show_gt=a.show_gt,
        exit_on_end=a.exit_on_end,
        linger=a.linger,
        max_time=a.max_time,
        video=not a.no_video,
        transcode=not a.no_transcode,
        screenshot_at=[float(s) for s in a.screenshot_at.split(",") if s.strip()],
        auto_layer_cycle=a.auto_layer_cycle,
        window_pos=tuple(a.window_pos) if a.window_pos else None,
        record=a.record,
        replay=Path(a.replay) if a.replay else None,
        replay_speed=a.replay_speed,
        noise=a.noise,
        gcs=GCSConfig(
            photo_mode=a.photo_mode,
            depth_elevation=a.depth_elevation,
            surface_map=not a.no_surface_map,
            merge_radius=a.merge_radius,
            min_hits=a.min_hits,
            min_rate=a.min_rate,
            det_ref=a.det_ref,
            edge_margin=a.edge_margin,
            depth_min_range=max(0.0, a.depth_min),  # depth 0 and below is invalid
        ),
    )
    return GCSApp(cfg).run()


if __name__ == "__main__":
    sys.exit(main())
