#!/usr/bin/env python3
"""Make a video of the SLAM drawing its map: the map so far, the way driven, the robot, and what the laser sees.

    indoor/lidar_slam/build/run_log logs/intel.log --trajectory logs/intel.tum --movie logs/movie
    python indoor/scripts/draw_movie.py logs/intel.log logs/intel.tum logs/movie --out logs/intel.mkv

``scripts/make_gif.sh`` makes a GIF of it. Needs ffmpeg and OpenCV.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from draw_map import CELL, read_map
from evaluate_trajectory import read_tum

FPS = 12
SIZE, BAR = 744, 54  # width of the video and height of the line above the map [px]
FREE, WALL, UNKNOWN = (255, 255, 255), (25, 25, 25), (222, 222, 222)  # blue, green, red, as OpenCV has them
PATH, ROBOT, BEAM = (48, 114, 244), (224, 125, 37), (250, 226, 200)
INK, SOFT = (25, 25, 25), (102, 102, 102)
SHIFT = 4  # OpenCV draws on whole pixels; with the last 4 bits as fraction lines get smooth


class View:
    """The part of the map worth showing, and how large to draw it."""

    def __init__(self, grid: np.ndarray, middle: np.ndarray):
        corner = middle - CELL * np.array(grid.shape[::-1]) / 2
        walls = np.argwhere(np.flipud(grid) == 0)[:, ::-1] * CELL + corner
        low, high = np.percentile(walls, [1, 99], axis=0)  # without what it saw far away through a window
        self.low, self.high = low - 1.5, high + 1.5
        self.scale = SIZE / (self.high[0] - self.low[0])  # [px/m]
        self.shape = (int(self.scale * (self.high[1] - self.low[1])) // 2 * 2, SIZE)
        cells = np.round((np.array([self.low, self.high]) - corner) / CELL).astype(int)
        rows = grid.shape[0]
        self.window = slice(rows - cells[1, 1], rows - cells[0, 1]), slice(cells[0, 0], cells[1, 0])

    def pixels(self, points: np.ndarray) -> np.ndarray:
        x, y = points[..., 0] - self.low[0], self.high[1] - points[..., 1]
        return np.round(np.stack([x, y], axis=-1) * self.scale * 2**SHIFT).astype(np.int32)

    def picture(self, grid: np.ndarray, way: np.ndarray, pose: np.ndarray, hits: np.ndarray) -> np.ndarray:
        """``way`` ``(N, 2)`` and ``hits`` ``(M, 2)`` are on the map [m], ``pose`` is x, y, yaw."""
        part = cv2.resize(grid[self.window], self.shape[::-1], interpolation=cv2.INTER_NEAREST)
        image = np.empty((*part.shape, 3), np.uint8)
        image[:] = UNKNOWN
        image[part > 250] = FREE
        cv2.fillPoly(image, [self.pixels(np.vstack([pose[:2], hits]))], BEAM, cv2.LINE_AA, SHIFT)
        image[part < 5] = WALL
        cv2.polylines(image, [self.pixels(way)], False, PATH, 1, cv2.LINE_AA, SHIFT)
        ahead = np.array([np.cos(pose[2]), np.sin(pose[2])]) / self.scale
        left = np.array([-ahead[1], ahead[0]])
        arrow = [15 * ahead, -9 * ahead + 9 * left, -5 * ahead, -9 * ahead - 9 * left]
        cv2.fillPoly(image, [self.pixels(pose[:2] + np.array(arrow))], ROBOT, cv2.LINE_AA, SHIFT)
        return image


def with_title(image: np.ndarray, title: str, note: str) -> np.ndarray:
    bar = np.full((BAR, image.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.66, INK, 2, cv2.LINE_AA)
    width = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
    cv2.putText(bar, note, (image.shape[1] - width - 6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, SOFT, 1, cv2.LINE_AA)
    return np.vstack([bar, image])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path)
    parser.add_argument("trajectory", type=Path, help="what run_log --trajectory wrote")
    parser.add_argument("maps", type=Path, help="the folder of run_log --movie")
    parser.add_argument("--title", default="The SLAM on a real robot's recording")
    parser.add_argument("--out", type=Path, required=True, help="the video; .mkv keeps every pixel")
    args = parser.parse_args()

    with open(args.log) as file:
        first, step, low, high, x, y, _ = map(float, file.readline().split())
        rows = np.loadtxt(file)
    slam, maps = read_tum(args.trajectory), sorted(args.maps.glob("*.pgm"))
    angles = first + step * np.arange(rows.shape[1] - 4)
    driven = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(slam[:, 1:3], axis=0).T))])
    view = View(read_map(maps[-1]), rows[0, 1:3])
    height = view.shape[0] + BAR
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{SIZE}x{height}"]
    command += ["-r", str(FPS), "-i", "-", "-c:v", "libx264rgb", "-qp", "0", str(args.out)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        for path in maps:
            i = int(path.stem)  # the scan after which this was the map
            ranges, pose = rows[i, 4:], slam[i, 1:]
            seen = (ranges >= low) & (ranges <= high)
            ahead, left = x + ranges[seen] * np.cos(angles[seen]), y + ranges[seen] * np.sin(angles[seen])
            c, s = np.cos(pose[2]), np.sin(pose[2])
            hits = pose[:2] + np.column_stack([c * ahead - s * left, s * ahead + c * left])
            image = view.picture(read_map(path), slam[: i + 1, 1:3], pose, hits)
            note = f"{(slam[i, 0] - slam[0, 0]) / 60:.0f} min   {driven[i]:.0f} m driven"
            ffmpeg.stdin.write(with_title(image, args.title, note).tobytes())
    print(f"{args.out}: {len(maps)} pictures")


if __name__ == "__main__":
    main()
