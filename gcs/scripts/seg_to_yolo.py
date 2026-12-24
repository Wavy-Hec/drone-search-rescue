#!/usr/bin/env python3
"""Convert camera captures with instance segmentation (Isaac Lab) into a YOLO detection dataset.

The layout of a capture is described in drone_gcs/dataset.py. sim/scripts/gen_yolo_dataset.py writes one of the
search-and-rescue site.

    python scripts/seg_to_yolo.py --src ../datasets/drone_sar_yolo/capture \\
        --out ../datasets/drone_sar_yolo/yolo --classes person,vehicle,crate,barrel,pallet,cone,landing_pad \\
        --min-area 100 --min-side 6 --max-truncation 0.6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from drone_gcs.dataset import ConvertConfig, convert_dataset  # noqa: E402


def parse_prim_rules(text: str | None) -> dict[str, str]:
    """``"Car=car,Tent=tent"`` -> ``{"Car": "car", "Tent": "tent"}``."""
    pairs = [part.split("=", 1) for part in (text or "").split(",") if "=" in part]
    return {part.strip(): cls.strip() for part, cls in pairs}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="capture directory")
    p.add_argument("--out", required=True, help="output dataset directory")
    p.add_argument("--classes", default=None, help="class names in YOLO id order (default: all, sorted)")
    p.add_argument("--mapping", default=None, help="JSON file with the classes of the ids in all frames")
    p.add_argument("--prim-rules", default=None, help="prim-path substring -> class, e.g. 'Car=car,Tent=tent'")
    p.add_argument("--min-area", type=int, default=20, help="min visible pixels per instance")
    p.add_argument("--min-side", type=int, default=4, help="min box width/height [px]")
    p.add_argument(
        "--max-truncation",
        type=float,
        default=1.0,
        help="drop objects of which more than this share lies outside the image (default 1.0: keep them all)",
    )
    p.add_argument(
        "--no-mask-dropped",
        action="store_true",
        help="leave dropped objects in the picture instead of painting them over",
    )
    p.add_argument("--val-frac", type=float, default=0.15, help="val share (captures without split folders)")
    p.add_argument("--split-mode", choices=("block", "random"), default="block", help="block: contiguous runs to val")
    p.add_argument("--block-size", type=int, default=50, help="frames per block in block mode")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--image-format", choices=("copy", "png", "jpg"), default="copy")
    p.add_argument("--skip-empty", action="store_true", help="drop frames without any label (default: keep them)")
    a = p.parse_args(argv)
    cfg = ConvertConfig(
        classes=[c.strip() for c in a.classes.split(",")] if a.classes else None,
        min_area=a.min_area,
        min_side=a.min_side,
        max_truncation=a.max_truncation,
        mask_dropped=not a.no_mask_dropped,
        val_frac=a.val_frac,
        split_mode=a.split_mode,
        block_size=a.block_size,
        seed=a.seed,
        image_format=a.image_format,
        skip_empty=a.skip_empty,
        prim_rules=parse_prim_rules(a.prim_rules),
    )
    mapping = json.loads(Path(a.mapping).read_text()) if a.mapping else None
    stats = convert_dataset(a.src, a.out, cfg, mapping)
    keys = ("classes", "frames", "images", "boxes", "per_class", "dropped", "painted_instances", "split", "warnings")
    print(json.dumps({k: stats[k] for k in keys}, indent=2))
    print(f"data.yaml: {Path(a.out) / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
