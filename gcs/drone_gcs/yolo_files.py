"""The files of a YOLO dataset: ``data.yaml``, the images and the label files."""

from __future__ import annotations

from pathlib import Path

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
SPLITS = ("train", "val", "test")

Label = tuple[int, float, float, float, float]  # class id, centre x, centre y, width, height; 0 to 1 of the image


def write_data_yaml(folder: Path, about: str, splits: dict[str, str], names: dict[int, str]) -> None:
    """The dataset file Ultralytics reads: ``folder/data.yaml`` with the image folder of every split."""
    lines = [f"# written by drone_gcs {about}", f"path: {folder.resolve()}"]
    lines += [f"{split}: {images}" for split, images in splits.items()]
    lines += ["names:", *(f"  {i}: {name}" for i, name in sorted(names.items()))]
    (folder / "data.yaml").write_text("\n".join(lines) + "\n")


def read_data_yaml(path: Path) -> tuple[Path, dict[str, str], dict[int, str]]:
    """Dataset root, ``{split: image folder}`` and ``{id: class}`` from a file of :func:`write_data_yaml`, without
    needing a YAML package."""
    root, splits, names = path.parent, {}, {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, _, value = (s.strip() for s in line.split(" #")[0].partition(":"))
        if line[0].isspace():
            names[int(key)] = value
        elif key == "path" and value:
            root = Path(value)
        elif key in SPLITS and value:
            splits[key] = value
    return root, splits, names


def list_images(folder: Path) -> list[Path]:
    """The image files of a folder, sorted by name."""
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def read_label_file(path: Path) -> list[Label]:
    """The labels of one image. Columns after the fifth do not matter."""
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    return [(int(row[0]), *(float(v) for v in row[1:5])) for row in rows]


def read_labels(root: Path, image_dir: str) -> dict[str, list[Label]]:
    """``{frame: labels}`` of the split whose images are in ``image_dir`` under the dataset root."""
    folder = root / image_dir.replace("images", "labels", 1)
    return {path.stem: read_label_file(path) for path in sorted(folder.glob("*.txt"))}


def pixel_box(label: Label, width: int, height: int) -> tuple[float, float, float, float]:
    """(x1, y1, x2, y2) [px] of a label in an image of ``width`` x ``height`` px."""
    _, cx, cy, w, h = label
    return (cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height
