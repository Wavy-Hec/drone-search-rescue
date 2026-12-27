"""The floor plans for the simulated robot of ``explorer/``, and the pictures of what it knows."""

from __future__ import annotations

import shutil
import sys

import numpy as np
import pytest

from indoor_sar.people import Body, read_people, write_people
from indoor_sar.pilot import from_start, to_floor
from indoor_sar.standin import make_floor

cv2 = pytest.importorskip("cv2")

import draw_exploration as drawing  # noqa: E402 - it needs OpenCV
import make_floor as script  # noqa: E402


def write_pgm(path, pixels: np.ndarray) -> None:
    path.write_bytes(b"P5\n%d %d\n255\n" % pixels.shape[::-1] + pixels.astype(np.uint8).tobytes())


def test_the_image_of_a_floor_shows_its_walls_with_the_top_first(tmp_path, monkeypatch):
    out = tmp_path / "new" / "floor.pgm"
    monkeypatch.setattr(sys, "argv", ["make_floor.py", "--seed", "3", "--size", "12", "8", "--out", str(out)])
    script.main()
    image = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
    assert image.shape == (80, 120)
    np.testing.assert_array_equal(image[::-1] == 0, make_floor(3, (12.0, 8.0), resolution=0.1)[0])


@pytest.fixture(params=[(0.0, 0.0, 0.0), (1.0, 1.5, 0.0), (1.0, 1.5, 2.2)], ids=["corner", "start", "turned"])
def film(request, tmp_path):
    """A floor of 4 m x 3 m with a wall across at x = 3 m, and what a robot at (1, 1.5) knows: only x < 2.5 m.

    It sees everything from its start, ``request.param``.
    """
    floor = np.full((30, 40), 254)
    floor[[0, -1]] = floor[:, [0, -1]] = 0
    floor[:, 30] = 0
    start, folder = np.array(request.param), tmp_path / "film"
    folder.mkdir()
    np.savetxt(folder / "start.pose", start)

    corner = np.array([-5.0, -5.0])  # of its map, whose cells are 5 cm
    y, x = np.mgrid[0:200, 0:200]
    on_the_floor = to_floor(start, corner + 0.05 * (np.stack([x, y], axis=-1) + 0.5))
    x, y = np.moveaxis(on_the_floor, -1, 0)
    known = np.where((x > 0) & (x < 2.5) & (y > 0) & (y < 3), 254, 205)
    known[(known == 254) & (y > 2.7)] = 230  # there the camera has not looked yet
    known[(known == 254) & (x < 0.07)] = 0

    things = ["robot 1 1.5 2 1.5", "hits 0.1 0.1 2.4 0.1 2.4 2.8 0.1 2.8", "way 0.5 0.5 1 0.5 1 1.5"]
    things += ["plan 1 1.5 2.2 1.5", "frontier 2.45 1.2 2.45 1.5", "frontier 2.45 2.5"]
    things += ["person 2.2 0.4", "maybe 0.4 2.3"]
    lines = ["corner -5 -5"]
    for what, *numbers in map(str.split, things):
        own = from_start(start, np.array(numbers, dtype=float).reshape(-1, 2))
        lines.append(" ".join([what, *map(str, own.ravel())]))
    for second in range(0, 70, 10):
        write_pgm(folder / f"{second:06d}.pgm", known[::-1])
        (folder / f"{second:06d}.txt").write_text("\n".join(lines) + "\n")
    write_pgm(tmp_path / "floor.pgm", floor)
    write_people(tmp_path / "people.txt", [Body(2.15, 0.45, 0.0, "sitting"), Body(3.5, 1.5, 1.57, "lying")])
    return tmp_path


def colours(film, people=()):
    """Draws the first moment, and returns what tells the colour at a place on the floor."""
    floor = cv2.imread(str(film / "floor.pgm"), cv2.IMREAD_GRAYSCALE)
    image = drawing.draw(floor, film / "film" / "000000.txt", people)

    def colour(x: float, y: float) -> tuple[int, ...]:
        row, column = (3.0 + drawing.EDGE - y) * drawing.SCALE, (x + drawing.EDGE) * drawing.SCALE
        return tuple(int(v) for v in image[int(row), int(column)])

    return colour


def test_a_picture_shows_what_the_robot_knows_and_what_it_does_not(film):
    colour = colours(film)
    assert colour(0.03, 1.0) == drawing.WALL
    assert colour(2.45, 0.05) == drawing.FREE  # known, but the laser does not reach it now
    assert colour(2.0, 2.0) == drawing.BEAM
    assert colour(3.05, 1.5) == drawing.HIDDEN_WALL
    assert colour(3.5, 1.5) == colour(4.2, 1.5) == drawing.UNKNOWN
    assert colour(0.7, 1.5) == colour(1.4, 1.65) == drawing.ROBOT  # its rear, and its left front corner
    assert colour(1.2, 1.5) == drawing.FREE  # the arrow on it
    assert colour(0.75, 0.5) == drawing.WAY
    assert colour(1.8, 1.5) == colour(2.45, 1.2) == colour(2.45, 2.5) == drawing.PLAN


def test_a_picture_shows_who_is_there_and_whom_the_robot_has_found(film):
    colour = colours(film, read_people(film / "people.txt"))
    assert colour(0.5, 2.85) == drawing.NOT_SEARCHED
    assert colour(3.5, 1.0) == colour(3.5, 2.0) == drawing.HIDDEN_PERSON  # behind the wall
    assert colour(1.75, 0.45) == drawing.PERSON  # the feet
    assert colour(2.2, 0.4) == drawing.FOUND
    assert colour(0.4, 2.3) == drawing.FREE != colour(0.4 + drawing.MARK / drawing.SCALE, 2.3)  # a ring, not a disc


def run(film, monkeypatch, out, *options: str) -> None:
    command = ["draw_exploration.py", str(film / "floor.pgm"), str(film / "film"), "--out", str(out), *options]
    monkeypatch.setattr(sys, "argv", command)
    drawing.main()


def test_six_moments_fit_into_one_picture(film, monkeypatch):
    out = film / "new" / "explore.png"
    run(film, monkeypatch, out)
    one = drawing.picture(cv2.imread(str(film / "floor.pgm"), cv2.IMREAD_GRAYSCALE), film / "film" / "000000.txt", "")
    height, width = one.shape[:2]
    assert cv2.imread(str(out)).shape == (2 * height, 3 * (width + 16), 3)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("film", [(0.0, 0.0, 0.0)], indirect=True)
@pytest.mark.parametrize(("every", "pictures"), [(1, 7), (3, 3), (4, 3)])
def test_a_film_ends_with_the_last_moment_and_shows_none_twice(film, monkeypatch, every, pictures):
    out = film / "new" / "explore.mkv"
    run(film, monkeypatch, out, "--title", "", "--every", str(every))
    video, shown = cv2.VideoCapture(str(out)), []
    while (image := video.read()[1]) is not None:
        shown.append(image)
    assert len(shown) == pictures
    floor = cv2.imread(str(film / "floor.pgm"), cv2.IMREAD_GRAYSCALE)
    np.testing.assert_array_equal(shown[-1], drawing.picture(floor, film / "film" / "000060.txt", ""))
