#!/usr/bin/env python3
"""Draw a robot that explores a floor on its own: a film, or a picture of six moments.

    mkdir -p logs/film && indoor/explorer/build/explore_floor logs/floor_202.pgm --seed 202 --film logs/film
    python indoor/scripts/draw_exploration.py logs/floor_202.pgm logs/film --out logs/explore.mkv      # or .png

White is what the robot has seen, with the walls in black. Grey is what it does not know yet, and the walls there are
only drawn for us. Green are the places where its map ends, and the way it wants to go. Needs OpenCV, the film ffmpeg.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from draw_map import CELL, read_map
from draw_movie import with_title

FPS = 12
SCALE, EDGE = 40, 0.4  # [px/m], and what to show around the floor [m]
PIXEL = 0.1  # of the floor plan [m]
FRONT, SIDE = 0.45, 0.22  # the robot, from its middle [m]
UNKNOWN, HIDDEN_WALL, FREE, WALL = (222, 222, 222), (196, 196, 196), (255, 255, 255), (25, 25, 25)  # blue, green, red
WAY, ROBOT, BEAM, PLAN = (48, 114, 244), (224, 125, 37), (250, 226, 200), (90, 160, 30)
SHIFT = 4  # OpenCV draws on whole pixels; with the last 4 bits as fraction lines get smooth


def read_moment(path: Path) -> dict[str, list[np.ndarray]]:
    """The lines of a text file of ``explore_floor --film``: points ``(N, 2)`` [m], by what they are."""
    out: dict[str, list[np.ndarray]] = {}
    for line in path.read_text().splitlines():
        what, *numbers = line.split()
        out.setdefault(what, []).append(np.array(numbers, dtype=float).reshape(-1, 2))
    return out


def draw(floor: np.ndarray, path: Path) -> np.ndarray:
    """One moment. ``floor`` is the image of the real floor, ``path`` the text file."""
    moment = read_moment(path)
    top = floor.shape[0] * PIXEL + EDGE

    def pixels(points: np.ndarray) -> np.ndarray:
        x, y = points[..., 0] + EDGE, top - points[..., 1]
        return np.round(np.stack([x, y], axis=-1) * SCALE * 2**SHIFT).astype(np.int32)

    edge = round(EDGE * SCALE)
    plan = cv2.resize(floor, None, fx=PIXEL * SCALE, fy=PIXEL * SCALE, interpolation=cv2.INTER_NEAREST)
    image = np.full((plan.shape[0] + 2 * edge, plan.shape[1] + 2 * edge, 3), UNKNOWN, np.uint8)
    image[edge:-edge, edge:-edge][plan < 128] = HIDDEN_WALL

    known = read_map(path.with_suffix(".pgm"))
    known = cv2.resize(known, None, fx=CELL * SCALE, fy=CELL * SCALE, interpolation=cv2.INTER_NEAREST)
    corner = moment["corner"][0][0]
    x, y = round((corner[0] + EDGE) * SCALE), round((top - corner[1]) * SCALE) - known.shape[0]
    canvas = np.full((image.shape[0] + 400, image.shape[1] + 400), 205, np.uint8)  # the map may reach beyond the image
    canvas[y + 200 : y + 200 + known.shape[0], x + 200 : x + 200 + known.shape[1]] = known
    known = canvas[200:-200, 200:-200]
    image[known > 250] = FREE

    here, ahead = moment["robot"][0]
    cv2.fillPoly(image, [pixels(np.vstack([here, moment["hits"][0]]))], BEAM, cv2.LINE_AA, SHIFT)
    image[known < 5] = WALL
    for i, frontier in enumerate(moment.get("frontier", [])):
        for point in pixels(frontier):
            cv2.circle(image, point.tolist(), (4 if i == 0 else 2) << SHIFT, PLAN, -1, cv2.LINE_AA, SHIFT)
    cv2.polylines(image, [pixels(moment["way"][0])], False, WAY, 2, cv2.LINE_AA, SHIFT)
    if len(moment["plan"][0]):
        cv2.polylines(image, [pixels(moment["plan"][0])], False, PLAN, 2, cv2.LINE_AA, SHIFT)
    ahead = ahead - here
    left = np.array([-ahead[1], ahead[0]])
    body = [FRONT * ahead + SIDE * left, FRONT * ahead - SIDE * left, -FRONT * ahead - SIDE * left]
    cv2.fillPoly(image, [pixels(here + np.array([*body, -FRONT * ahead + SIDE * left]))], ROBOT, cv2.LINE_AA, SHIFT)
    nose = [0.35 * ahead, 0.1 * ahead + 0.14 * left, 0.1 * ahead - 0.14 * left]
    cv2.fillPoly(image, [pixels(here + np.array(nose))], FREE, cv2.LINE_AA, SHIFT)
    return image


def picture(floor: np.ndarray, path: Path, title: str) -> np.ndarray:
    seconds = int(path.stem)
    return with_title(draw(floor, path), title, f"{seconds // 60}:{seconds % 60:02d} min")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("floor", type=Path, help="the floor plan")
    parser.add_argument("film", type=Path, help="the folder explore_floor --film wrote into")
    parser.add_argument("--every", type=int, default=1, help="show only every so many seconds")
    parser.add_argument("--title", default="A simulated robot explores a building on its own")
    parser.add_argument("--out", type=Path, required=True, help="a video (.mkv) or a picture (.png)")
    args = parser.parse_args()
    floor, moments = read_map(args.floor), sorted(args.film.glob("*.txt"))

    if args.out.suffix == ".png":
        picks = [moments[round(i * (len(moments) - 1) / 5)] for i in range(6)]
        shots = [cv2.copyMakeBorder(picture(floor, p, ""), 0, 0, 8, 8, cv2.BORDER_CONSTANT, value=FREE) for p in picks]
        cv2.imwrite(str(args.out), np.vstack([np.hstack(shots[:3]), np.hstack(shots[3:])]))
        return
    moments = moments[:: args.every] + [moments[-1]]
    height, width = picture(floor, moments[0], args.title).shape[:2]
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}"]
    command += ["-r", str(FPS), "-i", "-", "-c:v", "libx264rgb", "-qp", "0", str(args.out)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        for path in moments:
            ffmpeg.stdin.write(picture(floor, path, args.title).tobytes())
    print(f"{args.out}: {len(moments)} pictures")


if __name__ == "__main__":
    main()
