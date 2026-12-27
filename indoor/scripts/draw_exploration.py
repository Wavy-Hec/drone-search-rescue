#!/usr/bin/env python3
"""Draw a robot that explores a floor on its own: a film, or a picture of six moments.

    mkdir -p logs/film
    indoor/explorer/build/explore_floor indoor/explorer/floors/floor_202.pgm --seed 202 --film logs/film
    python indoor/scripts/draw_exploration.py indoor/explorer/floors/floor_202.pgm logs/film --out logs/explore.mkv

``--out logs/explore.png`` makes the picture. ``isaac_explore.py`` writes such a folder, too.

White is what the robot has seen, with the walls in black. Grey is what it does not know yet, and the walls there are
only drawn for us. Green are the places where its map ends, and the way it wants to go.

With ``--people``, for a robot that looks for them: yellow is the floor where its camera has not looked well enough yet,
and orange what the camera sees now. The people are drawn for us. A red disc is somebody the robot has found, a red ring
somebody it is not sure about.

Needs OpenCV, the film ffmpeg.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from draw_map import read_map
from draw_movie import with_title
from indoor_sar.people import Body, read_people
from indoor_sar.pilot import MAP_CELL, UNSEEN, from_start, read_moment, start_of, to_floor

FPS = 12
SCALE, EDGE = 40, 0.4  # [px/m], and what to show around the floor [m]
PIXEL = 0.1  # of the floor plan [m]
FRONT, SIDE = 0.45, 0.22  # the robot, from its middle [m]
UNKNOWN, HIDDEN_WALL, FREE, WALL = (222, 222, 222), (196, 196, 196), (255, 255, 255), (25, 25, 25)  # blue, green, red
WAY, ROBOT, BEAM, PLAN = (48, 114, 244), (224, 125, 37), (250, 226, 200), (90, 160, 30)
NOT_SEARCHED, VIEW = (196, 238, 255), (170, 214, 255)
PERSON, HIDDEN_PERSON, FOUND = (120, 120, 120), (185, 185, 185), (40, 40, 214)
MARK = 9  # the radius of a disc [px]
EYE, WIDE, FAR = 0.4, 1.52, 6.0  # the camera: how far ahead of the middle of the robot [m], its angle, how far it sees
SHIFT = 4  # OpenCV draws on whole pixels; with the last 4 bits as fraction lines get smooth


def view(here: np.ndarray, ahead: np.ndarray, hits: np.ndarray) -> np.ndarray:
    """The corners of what the camera sees, as far as the laser says, for a robot at ``here`` that looks ``ahead``."""
    eye = here + EYE * ahead
    way = hits - eye
    angle = np.arctan2(ahead[0] * way[:, 1] - ahead[1] * way[:, 0], way @ ahead)
    order = np.argsort(angle)
    order = order[np.abs(angle[order]) < WIDE / 2]
    far = np.linalg.norm(way[order], axis=1, keepdims=True)
    return np.vstack([eye, eye + way[order] * np.minimum(1.0, FAR / far)])


def draw(floor: np.ndarray, path: Path, people: Sequence[Body] = ()) -> np.ndarray:
    """One moment. ``floor`` is the image of the real floor, ``path`` one of the two files of the moment."""
    known, moment = read_moment(path)
    start = start_of(path.parent)
    top = floor.shape[0] * PIXEL + EDGE

    def place(points: np.ndarray) -> np.ndarray:
        """Where points are in the image that the robot sees from its start [px]."""
        x, y = np.moveaxis(to_floor(start, points), -1, 0)
        return np.stack([x + EDGE, top - y], axis=-1) * SCALE

    def pixels(points: np.ndarray) -> np.ndarray:
        return np.round(place(points) * 2**SHIFT).astype(np.int32)

    edge = round(EDGE * SCALE)
    plan = cv2.resize(floor, None, fx=PIXEL * SCALE, fy=PIXEL * SCALE, interpolation=cv2.INTER_NEAREST)
    image = np.full((plan.shape[0] + 2 * edge, plan.shape[1] + 2 * edge, 3), UNKNOWN, np.uint8)
    image[edge:-edge, edge:-edge][plan < 128] = HIDDEN_WALL

    # The robot does not know how it stood to the walls, so its map is turned. Three corners say how it lies here.
    (rows, columns), corner = known.shape, moment["corner"][0][0]
    corners = np.array([[0, 0], [columns, 0], [0, rows]])  # the first row is at the top
    there = place(corner + MAP_CELL * (np.array([0, rows]) + corners * [1, -1]))
    turn = cv2.getAffineTransform(np.float32(corners - 0.5), np.float32(there - 0.5))
    known = cv2.warpAffine(known, turn, image.shape[1::-1], flags=cv2.INTER_NEAREST, borderValue=UNSEEN)
    image[known > 250] = FREE
    image[known == 230] = NOT_SEARCHED

    here, ahead = moment["robot"][0]
    hits = moment["hits"][0]
    cv2.fillPoly(image, [pixels(np.vstack([here, hits]))], BEAM, cv2.LINE_AA, SHIFT)
    if people:
        cv2.fillPoly(image, [pixels(view(here, ahead - here, hits))], VIEW, cv2.LINE_AA, SHIFT)
    for body in people:
        x, y = np.round(place(from_start(start, np.array([body.x, body.y])))).astype(int)
        colour = HIDDEN_PERSON if known[y, x] == UNSEEN else PERSON
        cv2.fillPoly(image, [pixels(from_start(start, body.outline()))], colour, cv2.LINE_AA, SHIFT)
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
    for what, thickness in (("maybe", 2), ("person", -1)):
        for point in moment.get(what, []):
            cv2.circle(image, pixels(point)[0].tolist(), MARK << SHIFT, FOUND, thickness, cv2.LINE_AA, SHIFT)
    return image


def picture(floor: np.ndarray, path: Path, title: str, people: Sequence[Body] = ()) -> np.ndarray:
    seconds = int(path.stem)
    return with_title(draw(floor, path, people), title, f"{seconds // 60}:{seconds % 60:02d} min")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("floor", type=Path, help="the floor plan")
    parser.add_argument("film", type=Path, help="the folder explore_floor --film wrote into")
    parser.add_argument("--people", type=Path, metavar="FILE", help="who is there, from make_floor.py --people")
    parser.add_argument("--every", type=int, default=1, help="show only every so many seconds")
    parser.add_argument("--title", default="A simulated robot explores a building on its own")
    parser.add_argument("--out", type=Path, required=True, help="a video (.mkv) or a picture (.png)")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    floor, moments = read_map(args.floor), sorted(args.film.glob("*.txt"))
    people = read_people(args.people) if args.people else []

    if args.out.suffix == ".png":
        picks = [picture(floor, moments[round(i * (len(moments) - 1) / 5)], "", people) for i in range(6)]
        shots = [cv2.copyMakeBorder(pick, 0, 0, 8, 8, cv2.BORDER_CONSTANT, value=FREE) for pick in picks]
        cv2.imwrite(str(args.out), np.vstack([np.hstack(shots[:3]), np.hstack(shots[3:])]))
        return
    shown = moments[:: args.every]
    if shown[-1] != moments[-1]:
        shown.append(moments[-1])
    height, width = picture(floor, shown[0], args.title).shape[:2]
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}"]
    command += ["-r", str(FPS), "-i", "-", "-c:v", "libx264rgb", "-qp", "0", str(args.out)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        for path in shown:
            ffmpeg.stdin.write(picture(floor, path, args.title, people).tobytes())
    print(f"{args.out}: {len(shown)} pictures")


if __name__ == "__main__":
    main()
