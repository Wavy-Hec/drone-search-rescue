"""Draw a site from above: terrain, survey path and every object in the colour of its class."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .assets import UNLABELED
from .labels import CLASS_COLORS
from .natural_people import RESPONDER_GROUP
from .people import POSES
from .placement import SceneObject, pose_family
from .scenario import Scenario, TerrainSite

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_TREE_COLOR = "#9ef01a"


def person_tag(obj: SceneObject) -> str:
    """What a person does: lying, on side, sitting, waving, standing or responder."""
    if obj.group == RESPONDER_GROUP:
        return "responder"
    return POSES[obj.pose].tag if obj.pose in POSES else pose_family(obj.pose)


def plot_object_map(scenario: Scenario, site: TerrainSite, path: Path, path_xy: np.ndarray) -> Path:
    """Write the map as a PNG, with the survey path ``path_xy`` (N, 2)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(12.5, 10.5))
    _draw_terrain(ax, site)
    x0, x1, y0, y1 = scenario.area
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.5, ls="--", zorder=3))
    ax.plot(path_xy[:, 0], path_xy[:, 1], color="#4cc9f0", lw=0.9, alpha=0.8, zorder=3)
    for obj in scenario.objects:
        _draw_object(ax, obj)
    _draw_legend(ax, scenario)
    ax.set_xlim(*site.bounds[:2])
    ax.set_ylim(*site.bounds[2:])
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    tags = sorted(person_tag(o) for o in scenario.by_category("person"))
    mix = ", ".join(f"{tags.count(tag)} {tag}" for tag in dict.fromkeys(tags))
    ax.set_title(f"SAR site, seed {scenario.cfg.seed}: {len(tags)} people ({mix}), flight z {scenario.flight_z:.2f} m")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def _draw_terrain(ax: Axes, site: TerrainSite, resolution: float = 0.1) -> None:
    """Heights in colour, with a hill shade over them."""
    x0, x1, y0, y1 = site.bounds
    xx, yy = np.meshgrid(
        np.arange(x0 + 0.5 * resolution, x1, resolution), np.arange(y0 + 0.5 * resolution, y1, resolution)
    )
    z = site.heights(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    gy, gx = np.gradient(np.nan_to_num(z), resolution)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    azimuth, altitude = np.radians(315.0), np.radians(45.0)  # of the light
    shade = np.sin(altitude) * np.cos(slope) + np.cos(altitude) * np.sin(slope) * np.cos(azimuth - aspect)
    ax.imshow(z, extent=site.bounds, origin="lower", cmap="terrain", alpha=0.9, vmin=-2.5, vmax=4.5)
    ax.imshow(np.clip(shade, 0, 1), extent=site.bounds, origin="lower", cmap="gray", alpha=0.35)


def _draw_object(ax: Axes, obj: SceneObject) -> None:
    import matplotlib.patheffects as pe
    from matplotlib.patches import Circle, Polygon

    x, y, _ = obj.center
    if obj.category == UNLABELED:
        radius = 0.5 * (obj.half_extents[0] + obj.half_extents[1])
        ax.add_patch(Circle((x, y), radius, fill=False, ec=_TREE_COLOR, lw=1.2, ls="--", zorder=4))
        return
    color = np.array(CLASS_COLORS[obj.category]) / 255.0
    if obj.category == "landing_pad":
        ax.add_patch(Circle((x, y), obj.half_extents[0], fc=(*color, 0.35), ec=color, lw=2, zorder=4))
        return
    ax.add_patch(Polygon(obj.footprint_xy, closed=True, fc=(*color, 0.55), ec=color, lw=1.4, zorder=5))
    if obj.category == "person":
        ax.plot(x, y, marker="x", color="white", ms=5, zorder=6)
        ax.annotate(
            f"{obj.name.split('_')[-1]} {person_tag(obj)}",
            (x, y),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=7.5,
            color="white",
            path_effects=[pe.withStroke(linewidth=2.5, foreground="black")],
            zorder=7,
        )


def _draw_legend(ax: Axes, scenario: Scenario) -> None:
    from matplotlib.lines import Line2D

    handles = []
    for category, n in scenario.counts().items():
        if n == 0:
            continue
        if category == UNLABELED:
            style = {"marker": "o", "mfc": "none", "color": _TREE_COLOR, "label": f"tree, unlabeled ({n})"}
        else:
            style = {"marker": "s", "color": np.array(CLASS_COLORS[category]) / 255.0, "label": f"{category} ({n})"}
        handles.append(Line2D([0], [0], ls="", ms=9, **style))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, frameon=False)
