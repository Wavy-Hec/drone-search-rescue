"""Figures of the rescue finale: the plan, the tour, the walk, the robot's own sensing, and the minimap of the video.

The colours mean the same in all of them: the planned route is orange, the walked path blue, no-go cells are dark, what
the robot itself found blocked is green, and a fall is a red cross.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.colors import LightSource, LinearSegmentedColormap, ListedColormap, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Patch, Polygon, Rectangle  # noqa: E402

from drone_lab.plotting import Theme, get_theme  # noqa: E402

from .planner import PlanResult  # noqa: E402
from .tour import TourResult  # noqa: E402
from .traversability import TraversabilityMap  # noqa: E402

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from drone_lab.mapping import GridSpec

    from .approach import Approach
    from .inputs import Pin

COST_RAMP = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")  # light = cheap
FALL_COLOR = "#d03b3b"
WALKED, ROUTE, FOUND = 0, 1, 2  # slots of Theme.series

GRID_PATH_DASH = (0, (3, 2))
PLANNED_DASH = (0, (4, 2))
FOOTPRINT_DASH = (0, (2, 1.5))
NO_GO_LABEL = "no-go (slope, step, roughness or object, + robot radius)"


def _halo(th: Theme, width: float = 2.4):
    return [patheffects.withStroke(linewidth=width, foreground=th.surface)]


def _style_axes(ax, th: Theme) -> None:
    ax.set_facecolor(th.surface)
    for spine in ax.spines.values():
        spine.set_color(th.axis)
        spine.set_linewidth(0.6)
    ax.tick_params(colors=th.ink_muted, labelcolor=th.ink_secondary, labelsize=8, width=0.6)
    ax.xaxis.label.set_color(th.ink_secondary)
    ax.yaxis.label.set_color(th.ink_secondary)


def _show(ax, image: np.ndarray, grid: GridSpec, **kwargs):
    return ax.imshow(image, origin="lower", extent=grid.extent, interpolation="nearest", **kwargs)


def _shade_cells(ax, mask: np.ndarray, grid: GridSpec, color, **kwargs) -> None:
    """Fill the cells of ``mask`` with one colour."""
    _show(ax, np.where(mask, 1.0, np.nan), grid, cmap=ListedColormap([color]), vmin=0, vmax=1, **kwargs)


def _draw_no_go(ax, th: Theme, tmap: TraversabilityMap, alpha: float) -> None:
    _shade_cells(ax, tmap.lethal & ~tmap.unknown, tmap.grid, th.ink, alpha=alpha, zorder=2)


def _draw_elevation(ax, th: Theme, tmap: TraversabilityMap) -> None:
    """The heights with a soft hillshade; unknown cells get the background colour."""
    z = tmap.elevation
    known = np.isfinite(z)
    lo, hi = (np.nanpercentile(z, 1), np.nanpercentile(z, 99)) if known.any() else (0.0, 1.0)
    if hi - lo < 1e-6:
        hi = lo + 1.0
    filled = np.where(known, z, np.nanmin(z) if known.any() else 0.0)
    cmap = LinearSegmentedColormap.from_list(f"elev_{th.name}", list(th.elevation_ramp))
    res = tmap.grid.resolution
    light = LightSource(azdeg=315, altdeg=45)
    rgb = light.shade(filled, cmap=cmap, dx=res, dy=res, blend_mode="soft", vmin=lo, vmax=hi)[..., :3]
    rgb[~known] = to_rgb(th.surface)
    _show(ax, rgb, tmap.grid, zorder=1)


def _draw_cost(ax, th: Theme, tmap: TraversabilityMap):
    """Cost of the free cells, no-go cells and the outline of the unknown area; returns the image for the colour bar."""
    g = tmap.grid
    free = np.isfinite(tmap.cost)
    top = max(float(np.percentile(tmap.cost[free], 99)) if free.any() else 2.0, 1.5)
    cmap = LinearSegmentedColormap.from_list("cost_blue", list(COST_RAMP))
    image = _show(ax, np.where(free, tmap.cost, np.nan), g, cmap=cmap, vmin=1.0, vmax=top, zorder=1)
    _draw_no_go(ax, th, tmap, alpha=0.82)
    if np.any(tmap.unknown):
        _shade_cells(ax, tmap.unknown, g, th.surface, zorder=2)
        ax.contour(
            *np.meshgrid(*g.cell_centers()),
            tmap.unknown.astype(float),
            levels=[0.5],
            colors=[th.ink_muted],
            linewidths=0.6,
            zorder=3,
        )
    return image


def _cost_colorbar(fig, image, cax, th: Theme) -> None:
    bar = fig.colorbar(image, cax=cax)
    bar.set_label("cost per metre (1 = flat open ground)", color=th.ink_secondary, fontsize=8)
    bar.outline.set_edgecolor(th.axis)
    bar.ax.tick_params(colors=th.ink_muted, labelcolor=th.ink_secondary, labelsize=7.5)


def _draw_footprints(ax, th: Theme, tmap: TraversabilityMap) -> None:
    style = {"fill": False, "ec": th.ink_secondary, "lw": 0.8, "ls": FOOTPRINT_DASH, "zorder": 7}
    for fp in tmap.footprints:
        if fp.polygon is not None:
            ax.add_patch(Polygon(np.asarray(fp.polygon), closed=True, **style))
        else:
            ax.add_patch(Circle((fp.x, fp.y), fp.radius, **style))


def _pin_name(pin: Pin) -> str:
    if pin.id.startswith(pin.label):
        return pin.id
    return pin.label if pin.id in ("goal", "") else f"{pin.label} #{pin.id}"


def _draw_pins(ax, th: Theme, pins: Sequence[Pin], goal_pin: Pin | None, *, labels: bool = True) -> None:
    for p in pins:
        is_goal = goal_pin is not None and p.id == goal_pin.id
        if p.label == "person":
            ax.plot(p.x, p.y, marker="*", ms=13 if is_goal else 9, color=th.ink, mec=th.surface, mew=1.0, zorder=9)
        else:
            ax.plot(p.x, p.y, marker="s", ms=5, color=th.ink_secondary, mec=th.surface, mew=0.8, zorder=8)
        if labels and (is_goal or p.label == "person"):
            ax.annotate(
                _pin_name(p) + (" (goal)" if is_goal else ""),
                (p.x, p.y),
                xytext=(6, 5),
                textcoords="offset points",
                fontsize=7,
                color=th.ink if is_goal else th.ink_secondary,
                zorder=10,
                path_effects=_halo(th),
            )


def _draw_line(ax, th: Theme, xy: ArrayLike, color, *, lw: float = 2.0, ls="-", zorder=6, halo: bool = True) -> None:
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(xy):
        effects = _halo(th, lw + 2.2) if halo else None
        ax.plot(*xy.T, color=color, lw=lw, ls=ls, zorder=zorder, solid_capstyle="round", path_effects=effects)


def _draw_dot(ax, th: Theme, xy, color, *, ms: float = 6, mew: float = 1.0) -> None:
    ax.plot(*xy, marker="o", ms=ms, color=color, mec=th.surface, mew=mew, zorder=10)


def _draw_approach(ax, th: Theme, approach: Approach, *, lw: float = 2.4) -> None:
    """The final leg, bolder than the route, the stop, and an arrow along the heading there."""
    stop = np.asarray(approach.stop_xy, dtype=float)
    _draw_line(ax, th, np.vstack([approach.leg_start_xy, stop]), th.series[ROUTE], lw=lw + 1.6, zorder=7)
    _draw_dot(ax, th, stop, th.series[ROUTE])
    tip = stop + 0.75 * approach.stand_off_m * np.array([np.cos(approach.yaw), np.sin(approach.yaw)])
    arrow = {"arrowstyle": "-|>", "color": th.ink, "lw": 1.3, "mutation_scale": 9, "shrinkA": 0, "shrinkB": 0}
    ax.annotate("", xy=tuple(tip), xytext=tuple(stop), arrowprops=arrow).set_zorder(11)


def _draw_start(ax, th: Theme, xy, *, label: bool = True) -> None:
    ax.plot(*xy, marker="o", ms=9, mfc=th.surface, mec=th.ink, mew=1.8, zorder=10)
    if label:
        ax.annotate(
            "start",
            xy,
            xytext=(7, -11),
            textcoords="offset points",
            fontsize=7.5,
            color=th.ink,
            zorder=10,
            path_effects=_halo(th),
        )


def _draw_number(ax, th: Theme, xy, number: int) -> None:
    """A ring in the route's colour with a number in it."""
    ax.plot(*xy, marker="o", ms=11, mfc=th.surface, mec=th.series[ROUTE], mew=1.6, zorder=11)
    ax.text(
        *xy,
        str(number),
        ha="center",
        va="center_baseline",
        fontsize=6.5,
        fontweight="bold",
        color=th.ink,
        zorder=12,
    )


def _view_around(tmap: TraversabilityMap, points: Sequence[np.ndarray], margin: float = 3.0):
    """Square ``(x0, x1, y0, y1)`` around the points, cut off at the edge of the map."""
    g = tmap.grid
    p = np.vstack([q.reshape(-1, 2) for q in points if len(q)])
    lo, hi = p.min(axis=0) - margin, p.max(axis=0) + margin
    c = 0.5 * (lo + hi)
    half = 0.5 * max(hi - lo)
    return max(g.x_min, c[0] - half), min(g.x_max, c[0] + half), max(g.y_min, c[1] - half), min(g.y_max, c[1] + half)


def _set_view(ax, view) -> None:
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    ax.set_aspect("equal")


def _frame_map(ax, th: Theme, view) -> None:
    """Limits, axis labels and a scale bar."""
    _set_view(ax, view)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    span = view[1] - view[0]
    x0, y0 = view[0] + 0.04 * span, view[2] + 0.04 * (view[3] - view[2])
    length = max([n for n in (1, 2, 5, 10, 20, 50) if n <= 0.3 * span], default=1)
    height = 0.012 * span
    ax.add_patch(Rectangle((x0, y0), length, height, color=th.ink, lw=0, zorder=8))
    ax.text(
        x0 + length + 0.015 * span,
        y0 + 0.5 * height,
        f"{length:g} m",
        ha="left",
        va="center",
        fontsize=7.5,
        color=th.ink,
        zorder=8,
        path_effects=_halo(th),
    )


def _panel_title(ax, th: Theme, text: str, y: float = 1.03, va: str = "baseline") -> None:
    ax.text(0.0, y, text, transform=ax.transAxes, va=va, fontsize=9.5, color=th.ink, fontweight="semibold")


def _time_axes(ax, th: Theme, title: str) -> None:
    _style_axes(ax, th)
    ax.grid(True, color=th.grid, lw=0.5)
    ax.set_axisbelow(True)
    _panel_title(ax, th, title)


def _line_key(color, label: str, lw: float, ls="-") -> Line2D:
    return Line2D([], [], color=color, lw=lw, ls=ls, label=label)


def _ring_key(th: Theme, color, label: str, ms: float) -> Line2D:
    return Line2D([], [], marker="o", ls="", ms=ms, mfc=th.surface, mec=color, mew=1.6, label=label)


def _person_key(th: Theme, label: str = "person") -> Line2D:
    return Line2D([], [], marker="*", ls="", ms=11, color=th.ink, label=label)


def _map_keys(th: Theme, tmap: TraversabilityMap) -> list:
    """Legend entries of what :func:`_draw_cost` and :func:`_draw_footprints` drew."""
    keys = [Patch(facecolor=th.ink, alpha=0.82, label=NO_GO_LABEL)]
    if tmap.footprints:
        keys.append(_line_key(th.ink_secondary, "object footprint", 0.8, FOOTPRINT_DASH))
    if np.any(tmap.unknown):
        keys.append(Patch(facecolor=th.surface, edgecolor=th.ink_muted, label="not seen by the drone"))
    return keys


def _legend(fig, th: Theme, handles: list, y: float, ncol: int, *, handlelength=2.2, columnspacing=1.6) -> None:
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.045, y),
        ncol=ncol,
        frameon=False,
        fontsize=7.8,
        labelcolor=th.ink_secondary,
        handlelength=handlelength,
        columnspacing=columnspacing,
    )


def _heading(fig, th: Theme, title: str, lines: dict[float, str], y: float = 0.975) -> None:
    """The title and smaller lines under it, by their height in the figure."""
    fig.text(0.04, y, title, ha="left", va="top", fontsize=13, fontweight="semibold", color=th.ink)
    for line_y, text in lines.items():
        fig.text(0.04, line_y, text, ha="left", va="top", fontsize=8.5, color=th.ink_secondary)


def _limits_text(tmap: TraversabilityMap, robot: str) -> str:
    c = tmap.cfg
    return (
        f"{robot} limits: slope <= {c.max_slope_deg:g} deg, step <= {c.max_step_m:g} m, roughness <= "
        f"{c.max_roughness_m:g} m, robot radius {c.robot_radius_m:g} m  |  "
        f"{100 * tmap.summary()['free_fraction']:.0f} % of the map walkable"
    )


def _save(fig, th: Theme, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=th.surface)
    plt.close(fig)
    return out_path


def plot_plan(
    tmap: TraversabilityMap,
    plan: PlanResult,
    out_path: str | Path,
    *,
    pins: Sequence[Pin] = (),
    goal_pin: Pin | None = None,
    source: str = "",
    robot: str = "Go2",
    theme: str = "light",
) -> Path:
    """The route on the elevation map (left) and on the traversability cost with the no-go cells (right)."""
    th = get_theme(theme)
    route = th.series[ROUTE]
    fig = plt.figure(figsize=(13.0, 7.0), dpi=150, facecolor=th.surface)
    ax_z, ax_cost = fig.add_axes([0.05, 0.07, 0.42, 0.72]), fig.add_axes([0.52, 0.07, 0.42, 0.72])
    _draw_elevation(ax_z, th, tmap)
    cost_image = _draw_cost(ax_cost, th, tmap)
    for ax, panel in ((ax_z, "Elevation the robot planned on"), (ax_cost, "Traversability cost and no-go cells")):
        _style_axes(ax, th)
        _draw_footprints(ax, th, tmap)
        _draw_line(ax, th, plan.raw_xy, th.ink_muted, lw=0.8, ls=GRID_PATH_DASH, zorder=5, halo=False)
        if plan.success:
            _draw_line(ax, th, plan.path_xy, route, lw=2.4)
        _draw_pins(ax, th, pins, goal_pin, labels=ax is ax_z)
        _draw_start(ax, th, plan.start_xy)
        if plan.approach is not None:
            _draw_approach(ax, th, plan.approach)
        elif plan.goal_snapped_xy is not None:
            _draw_dot(ax, th, plan.goal_snapped_xy, route)
        if goal_pin is None:
            ax.plot(*plan.goal_xy, marker="*", ms=13, color=th.ink, mec=th.surface, mew=1.0, zorder=9)
        _panel_title(ax, th, panel, y=1.015, va="bottom")
        _frame_map(ax, th, tmap.grid.extent)
    _cost_colorbar(fig, cost_image, fig.add_axes([0.957, 0.15, 0.010, 0.56]), th)

    keys = [_line_key(route, "planned route (smoothed)", 2.4)]
    if plan.approach is not None:
        keys.append(_line_key(route, "final leg, then facing the person (arrow)", 4.0))
    keys += [
        _line_key(th.ink_muted, "A* grid path", 0.8, GRID_PATH_DASH),
        _ring_key(th, th.ink, "start", 8),
        _person_key(th, "person (goal)"),
        *_map_keys(th, tmap),
    ]
    _legend(fig, th, keys, y=0.892, ncol=4)

    title = "Rescue route: no safe route found"
    if plan.success:
        title = f"Rescue route: {plan.length_m:.1f} m to the person"
    if plan.approach is not None:
        a = plan.approach
        source += (
            f"  |  stops {a.stand_off_m:.1f} m from the person ({plan.goal_snap_m:.1f} m from the centre), facing "
            f"them, at the end of a {a.leg_m:.1f} m straight leg"
        )
    elif plan.success and plan.goal_snap_m > 0.05:
        source += f"  |  stops {plan.goal_snap_m:.1f} m from the person's centre"
    if not plan.success:
        source += f"  |  {plan.message}"
    _heading(fig, th, title, {0.938: _limits_text(tmap, robot), 0.913: source})
    return _save(fig, th, out_path)


def plot_tour(
    tmap: TraversabilityMap,
    tour: TourResult,
    out_path: str | Path,
    *,
    pins: Sequence[Pin] = (),
    source: str = "",
    robot: str = "Go2",
    theme: str = "light",
) -> Path:
    """Every leg of the tour on the traversability cost, the stops numbered in visiting order."""
    th = get_theme(theme)
    route = th.series[ROUTE]
    fig = plt.figure(figsize=(8.6, 8.4), dpi=150, facecolor=th.surface)
    ax = fig.add_axes([0.085, 0.055, 0.77, 0.79])
    cost_image = _draw_cost(ax, th, tmap)
    _style_axes(ax, th)
    _draw_footprints(ax, th, tmap)
    for leg in tour.legs:
        _draw_line(ax, th, leg.path_xy, route, lw=2.2)
    _draw_pins(ax, th, pins, None)
    _draw_start(ax, th, tour.start_xy)
    for number, leg in enumerate(tour.legs, start=1):
        _draw_number(ax, th, leg.goal_snapped_xy, number)
    _frame_map(ax, th, tmap.grid.extent)
    _cost_colorbar(fig, cost_image, fig.add_axes([0.875, 0.165, 0.016, 0.57]), th)
    keys = [
        _line_key(route, "planned route, leg by leg", 2.2),
        _ring_key(th, route, "stop (visiting order)", 9),
        _ring_key(th, th.ink, "start", 8),
        _person_key(th),
        *_map_keys(th, tmap),
    ]
    _legend(fig, th, keys, y=0.912, ncol=4)

    title = "Rescue tour: no safe route found"
    if tour.success:
        order = "in the cheapest order" if tour.method == "held_karp" else "(order: nearest neighbour + 2-opt)"
        title = f"Rescue tour: {tour.length_m:.1f} m past {len(tour.order)} people {order}"
    if tour.unreachable:
        source += f"  |  {len(tour.unreachable)} of the {len(tour.goals_xy)} goals not reachable"
    if not tour.success:
        source += f"  |  {tour.message}"
    _heading(fig, th, title, {0.949: _limits_text(tmap, robot), 0.928: source}, y=0.980)
    return _save(fig, th, out_path)


def plot_walk(
    tmap: TraversabilityMap,
    plan: PlanResult,
    walk: dict,
    out_path: str | Path,
    *,
    pins: Sequence[Pin] = (),
    goal_pin: Pin | None = None,
    summary: dict,
    theme: str = "light",
    robot: str = "Go2",
) -> Path:
    """The planned and the walked path (left), speed and distance to the goal over time (right).

    ``walk`` holds the arrays ``t``, ``x``, ``y``, ``speed``, ``cmd_vx`` and ``dist_goal``, and ``falls``, a list of
    ``(t, x, y)``.
    """
    th = get_theme(theme)
    route, blue = th.series[ROUTE], th.series[WALKED]
    fig = plt.figure(figsize=(13.0, 7.0), dpi=150, facecolor=th.surface)
    ax = fig.add_axes([0.05, 0.07, 0.45, 0.76])
    ax_v, ax_d = fig.add_axes([0.58, 0.50, 0.38, 0.30]), fig.add_axes([0.58, 0.10, 0.38, 0.30])
    t = walk["t"]
    walked = np.column_stack([walk["x"], walk["y"]]).astype(float)

    _draw_elevation(ax, th, tmap)
    _draw_no_go(ax, th, tmap, alpha=0.35)
    _style_axes(ax, th)
    _draw_footprints(ax, th, tmap)
    _draw_line(ax, th, plan.path_xy, route, ls=PLANNED_DASH, zorder=5)
    _draw_line(ax, th, walked, blue, lw=2.2)
    _draw_pins(ax, th, pins, goal_pin)
    _draw_start(ax, th, plan.start_xy, label=False)
    for number, (fall_t, x, y) in enumerate(walk["falls"], start=1):
        ax.plot(x, y, marker="X", ms=11, color=FALL_COLOR, mec=th.surface, mew=1.0, zorder=11)
        ax.annotate(
            f"fall {number} ({fall_t:.0f} s)",
            (x, y),
            xytext=(7, 6),
            textcoords="offset points",
            fontsize=7.5,
            color=th.ink,
            zorder=11,
            path_effects=_halo(th),
        )
    if len(walked):
        _draw_dot(ax, th, walked[-1], blue, ms=7, mew=1.2)
    _frame_map(ax, th, _view_around(tmap, [plan.path_xy, walked, plan.start_xy, plan.goal_xy]))
    keys = [
        _line_key(route, "planned route", 2.0, PLANNED_DASH),
        _line_key(blue, f"walked ({robot})", 2.2),
        _person_key(th),
        Patch(facecolor=th.ink, alpha=0.35, label="no-go"),
    ]
    if walk["falls"]:
        keys.append(Line2D([], [], marker="X", ls="", ms=9, color=FALL_COLOR, label="fall"))
    _legend(fig, th, keys, y=0.915, ncol=5, handlelength=2.0, columnspacing=2.0)

    _time_axes(ax_v, th, "Speed")
    _time_axes(ax_d, th, "Distance to the goal")
    if len(t):
        ax_v.plot(t, walk["cmd_vx"], color=route, lw=1.4, label="commanded forward speed")
        ax_v.plot(t, walk["speed"], color=blue, lw=1.4, label="actual speed")
        ax_v.set_ylabel("speed [m/s]")
        legend_style = {"ncol": 2, "frameon": False, "fontsize": 7.5, "labelcolor": th.ink_secondary}
        ax_v.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), **legend_style)
        ax_d.plot(t, walk["dist_goal"], color=th.ink_secondary, lw=1.6)
        ax_d.set_ylabel("distance to the goal [m]")
        ax_d.set_xlabel("time [s]")
        for a in (ax_v, ax_d):
            for fall_t, _, _ in walk["falls"]:
                a.axvline(fall_t, color=FALL_COLOR, lw=1.0, ls=GRID_PATH_DASH)
            a.set_xlim(t[0], t[-1])
        ax_d.set_ylim(bottom=0)

    title = f"Rescue walk: {summary.get('outcome', 'did not arrive')}"
    if summary["success"]:
        title = "Rescue walk: reached the person"
    _heading(fig, th, title, {0.938: _walk_facts(summary)})
    return _save(fig, th, out_path)


def _walk_facts(summary: dict) -> str:
    facts = [
        f"{summary['time_s']:.1f} s",
        f"walked {summary['walked_length_m']:.1f} m (plan {summary['planned_length_m']:.1f} m)",
        f"{summary['falls']} fall(s)",
    ]
    if summary.get("final_distance_to_person_m") is not None:
        facts.append(f"stopped {summary['final_distance_to_person_m']:.2f} m from the person")
    if summary.get("cross_track_mean_m") is not None:
        facts.append(f"mean cross-track {summary['cross_track_mean_m']:.2f} m")
    facts.append(f"physics {summary['physics']}")
    return "  |  ".join(facts)


def plot_sensing(
    tmap: TraversabilityMap,
    plan: PlanResult,
    out_path: str | Path,
    *,
    walked_xy: ArrayLike,
    routes: Sequence[tuple[float, ArrayLike]] = (),
    found: np.ndarray | None = None,
    estimated_xy: ArrayLike | None = None,
    errors: ArrayLike | None = None,
    pins: Sequence[Pin] = (),
    goal_pin: Pin | None = None,
    title: str = "",
    subtitle: str = "",
    theme: str = "light",
) -> Path:
    """What one robot sensed: its own map at the end (``tmap``) with the first plan and where it walked.

    ``routes`` are its new routes as ``(time, points)``, ``found`` the cells it found blocked that the drone's map had
    open, ``estimated_xy`` where it thought it walked. With ``errors``, rows of ``(time [s], position error [m],
    heading error [rad])``, two more panels show how far off its pose estimate was.
    """
    th = get_theme(theme)
    route, blue = th.series[ROUTE], th.series[WALKED]
    walked = np.asarray(walked_xy, dtype=float).reshape(-1, 2)
    errors = np.zeros((0, 3)) if errors is None else np.asarray(errors, dtype=float).reshape(-1, 3)
    new_routes = [np.asarray(points, dtype=float).reshape(-1, 2) for _, points in routes]
    any_found = found is not None and np.any(found)
    if len(errors):
        fig = plt.figure(figsize=(13.0, 7.0), dpi=150, facecolor=th.surface)
        ax = fig.add_axes([0.05, 0.07, 0.45, 0.76])
        _plot_pose_errors(fig, th, errors)
    else:
        fig = plt.figure(figsize=(8.6, 8.4), dpi=150, facecolor=th.surface)
        ax = fig.add_axes([0.085, 0.055, 0.86, 0.79])

    _draw_elevation(ax, th, tmap)
    _draw_no_go(ax, th, tmap, alpha=0.35)
    if any_found:
        _shade_cells(ax, found, tmap.grid, th.series[FOUND], alpha=0.9, zorder=3)
    _style_axes(ax, th)
    _draw_footprints(ax, th, tmap)
    _draw_line(ax, th, plan.path_xy, route, lw=1.8, ls=PLANNED_DASH, zorder=5)
    for points in new_routes:
        _draw_line(ax, th, points, route, zorder=5)
    if estimated_xy is not None:
        _draw_line(ax, th, estimated_xy, blue, lw=1.2, ls=FOOTPRINT_DASH, halo=False)
    _draw_line(ax, th, walked, blue, lw=2.2)
    for number, points in enumerate(new_routes, start=1):
        _draw_number(ax, th, points[0], number)
    _draw_pins(ax, th, pins, goal_pin)
    _draw_start(ax, th, plan.start_xy, label=False)
    if len(walked):
        _draw_dot(ax, th, walked[-1], blue, ms=7, mew=1.2)
    _frame_map(ax, th, _view_around(tmap, [plan.path_xy, walked, *new_routes]))

    keys = [_line_key(route, "first plan", 1.8, PLANNED_DASH)]
    if new_routes:
        keys.append(_line_key(route, "planned again on the way", 2.0))
    keys += [_line_key(blue, "walked", 2.2), Patch(facecolor=th.ink, alpha=0.35, label="no-go on the robot's map")]
    if new_routes:
        keys.append(_ring_key(th, route, "new plan (order)", 9))
    if estimated_xy is not None:
        keys.append(_line_key(blue, "where it thought it was", 1.2, FOOTPRINT_DASH))
    if any_found:
        keys.append(Patch(facecolor=th.series[FOUND], alpha=0.9, label="found blocked by the robot"))
    if len(errors):
        _legend(fig, th, keys, y=0.915, ncol=4)
    else:
        _legend(fig, th, keys, y=0.925, ncol=3)
    _heading(fig, th, title or "The robot's own sensing", {0.945: subtitle})
    return _save(fig, th, out_path)


def _plot_pose_errors(fig, th: Theme, errors: np.ndarray) -> None:
    ax_p, ax_h = fig.add_axes([0.58, 0.50, 0.38, 0.30]), fig.add_axes([0.58, 0.10, 0.38, 0.30])
    t = errors[:, 0]
    panels = (
        (ax_p, "Pose estimate: position error", "position error [m]", errors[:, 1]),
        (ax_h, "Heading error", "heading error [deg]", np.degrees(errors[:, 2])),
    )
    for ax, title, label, values in panels:
        _time_axes(ax, th, title)
        ax.set_xlim(t[0], t[-1] if t[-1] > t[0] else t[0] + 1.0)
        ax.plot(t, values, color=th.series[WALKED], lw=1.4)
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    ax_h.set_xlabel("time [s]")


def render_minimap(
    tmap: TraversabilityMap,
    plan: PlanResult,
    *,
    pins: Sequence[Pin] = (),
    goal_pin: Pin,
    size_px: int = 300,
    theme: str = "light",
) -> tuple[np.ndarray, Callable[[ArrayLike, ArrayLike], tuple[np.ndarray, np.ndarray]]]:
    """Square RGB image ``(size_px, size_px, 3)`` of the route, and the function that takes world ``(x, y)`` to its
    ``(column, row)``."""
    th = get_theme(theme)
    dpi = 100
    fig = plt.figure(figsize=(size_px / dpi, size_px / dpi), dpi=dpi, facecolor=th.surface)
    ax = fig.add_axes([0, 0, 1, 1])
    _draw_elevation(ax, th, tmap)
    _draw_no_go(ax, th, tmap, alpha=0.45)
    _draw_line(ax, th, plan.path_xy, th.series[ROUTE])
    _draw_pins(ax, th, pins, goal_pin, labels=False)
    if plan.approach is not None:
        _draw_approach(ax, th, plan.approach, lw=2.0)
    view = _view_around(tmap, [plan.path_xy, plan.start_xy, plan.goal_xy])
    _set_view(ax, view)
    ax.axis("off")
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)

    h, w = rgb.shape[:2]
    x0, x1, y0, y1 = view
    # equal aspect in a square picture: matplotlib widens the shorter side around its centre
    span = max(x1 - x0, y1 - y0)
    left, bottom = 0.5 * (x0 + x1) - 0.5 * span, 0.5 * (y0 + y1) - 0.5 * span

    def to_pixel(x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        return (np.asarray(x) - left) / span * w, (1.0 - (np.asarray(y) - bottom) / span) * h

    return rgb, to_pixel
