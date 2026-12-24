"""Figures of a survey run, of the area preview and of the trajectory tracking test, in a light and a dark theme."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.colors import LightSource, LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from .mapping import GridSpec  # noqa: E402
from .paths import Area  # noqa: E402
from .survey_io import SurveyRun, load_run  # noqa: E402
from .survey_summary import map_error_stats  # noqa: E402


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str  # background, also of cells without data
    ink: str
    ink_secondary: str
    ink_muted: str
    grid: str
    axis: str
    series: tuple[str, ...]  # one colour per drone, chosen to stay apart for colour-blind readers
    elevation_ramp: tuple[str, ...]  # low to high
    diverging: tuple[str, str, str]  # too low, right, too high


LIGHT = Theme(
    name="light",
    surface="#fcfcfb",
    ink="#0b0b0b",
    ink_secondary="#52514e",
    ink_muted="#898781",
    grid="#e1e0d9",
    axis="#c3c2b7",
    series=("#2a78d6", "#eb6834", "#1baf7a"),
    elevation_ramp=("#e1e0d9", "#c3c2b7", "#898781", "#52514e"),
    diverging=("#2a78d6", "#f0efec", "#e34948"),
)
DARK = Theme(
    name="dark",
    surface="#1a1a19",
    ink="#f0efec",
    ink_secondary="#c3c2b7",
    ink_muted="#898781",
    grid="#2c2c2a",
    axis="#383835",
    series=("#3987e5", "#d95926", "#199e70"),
    elevation_ramp=("#2c2c2a", "#383835", "#898781", "#c3c2b7"),
    diverging=("#3987e5", "#383835", "#e66767"),
)
THEMES = {"light": LIGHT, "dark": DARK}

DASHED = (0, (4, 3))
NO_HITS_LINEWIDTH = 0.9


def get_theme(name: str) -> Theme:
    if name not in THEMES:
        raise ValueError(f"theme must be one of {sorted(THEMES)}")
    return THEMES[name]


def _cmap(colors: tuple[str, ...], theme: Theme) -> LinearSegmentedColormap:
    cmap = LinearSegmentedColormap.from_list("survey", list(colors))
    cmap.set_bad(theme.surface)
    return cmap


def _new_figure(theme: Theme, size: tuple[float, float], title: str, subtitle: str):
    fig = plt.figure(figsize=size, dpi=150, facecolor=theme.surface)
    fig.text(0.02, 0.975, title, ha="left", va="top", fontsize=13, fontweight="semibold", color=theme.ink)
    fig.text(0.02, 0.938, subtitle, ha="left", va="top", fontsize=9, color=theme.ink_secondary)
    return fig


def _save(fig, path: str | Path, theme: Theme) -> Path:
    fig.savefig(path, facecolor=theme.surface)
    plt.close(fig)
    return Path(path)


def _style_axes(ax, theme: Theme, grid: bool = False) -> None:
    ax.set_facecolor(theme.surface)
    for spine in ax.spines.values():
        spine.set_color(theme.axis)
        spine.set_linewidth(0.6)
    ax.tick_params(colors=theme.ink_muted, labelcolor=theme.ink_secondary, labelsize=8.5, width=0.6)
    ax.xaxis.label.set_color(theme.ink_secondary)
    ax.yaxis.label.set_color(theme.ink_secondary)
    if grid:
        ax.grid(True, color=theme.grid, linewidth=0.5, linestyle="-")
        ax.set_axisbelow(True)


def _style_axes_3d(ax, theme: Theme) -> None:
    ax.set_facecolor(theme.surface)
    ax.computed_zorder = False  # draw by zorder: a path is always above the terrain
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color(matplotlib.colors.to_rgba(theme.surface))
        axis._axinfo["grid"].update(color=matplotlib.colors.to_rgba(theme.grid), linewidth=0.5)
        axis.line.set_color(theme.axis)
        axis.label.set_color(theme.ink_secondary)
    ax.tick_params(colors=theme.ink_muted, labelcolor=theme.ink_secondary, labelsize=7.5)
    ax.set_xlabel("x [m]", fontsize=8.5)
    ax.set_ylabel("y [m]", fontsize=8.5)
    ax.set_zlabel("z [m]", fontsize=8.5)


def _style_colorbar(bar, theme: Theme, label: str) -> None:
    bar.set_label(label, color=theme.ink_secondary, fontsize=9)
    bar.ax.tick_params(colors=theme.ink_muted, labelcolor=theme.ink_secondary, labelsize=8, width=0.6)
    bar.outline.set_edgecolor(theme.axis)


def _halo(theme: Theme) -> list:
    """Background-coloured ring around a line, so that it stays visible on the map."""
    return [patheffects.withStroke(linewidth=2.6, foreground=theme.surface)]


def _header_legend(fig, handles: list, theme: Theme, y: float = 0.895) -> None:
    """Legend between the subtitle and the plot, where it covers nothing."""
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.085, y),
        ncol=len(handles) if len(handles) <= 6 else math.ceil(len(handles) / 2),
        fontsize=8,
        frameon=False,
        labelcolor=theme.ink_secondary,
        handlelength=2.2,
        columnspacing=1.4,
    )


def _marker_handle(theme: Theme, marker: str, size: float, label: str, color: str | None = None) -> Line2D:
    color = color or theme.ink_secondary
    return Line2D([], [], ls="", marker=marker, ms=size, mfc=color, mec=theme.surface, label=label)


def _drone_color(theme: Theme, k: int) -> str:
    return theme.series[k] if k < len(theme.series) else theme.ink_muted


def _drone_handles(theme: Theme, labels: list[str], **line) -> list[Line2D]:
    """One legend entry per drone; those without a colour of their own share the entry "other drones"."""
    handles = [Line2D([], [], color=c, label=label, **line) for c, label in zip(theme.series, labels, strict=False)]
    if len(labels) > len(theme.series):
        handles.append(Line2D([], [], color=theme.ink_muted, label="other drones", **line))
    return handles


def _flown_labels(run: SurveyRun, single: str) -> list[str]:
    ids = run.env_ids()
    return [single] if len(ids) == 1 else [f"drone {i}" for i in ids]


def _plan_handle(theme: Theme, label: str) -> Line2D:
    return Line2D([], [], color=theme.ink, lw=0.8, ls=DASHED, label=label)


def _reference_line(ax, value: float, text: str, theme: Theme, zorder: float = 3) -> None:
    ax.axhline(value, color=theme.ink_secondary, lw=0.8, ls=DASHED, zorder=zorder)
    ax.text(
        0.995,
        value,
        f"{text} ",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=8,
        color=theme.ink_secondary,
    )


def _elevation_limits(*maps: np.ndarray) -> tuple[float, float]:
    """Colour range of height maps, without the most extreme 0.5 % at each end."""
    values = np.concatenate([np.asarray(m, dtype=np.float64)[np.isfinite(m)] for m in maps])
    low, high = float(np.percentile(values, 0.5)), float(np.percentile(values, 99.5))
    return (low, high) if high > low else (low - 0.5, high + 0.5)


def _draw_map(ax, values: np.ndarray, grid: GridSpec, area: Area, theme: Theme, colors, limits: tuple[float, float]):
    """A map seen from above with the outline of the survey area; returns the image for the colour bar."""
    _style_axes(ax, theme)
    image = ax.imshow(
        values,
        origin="lower",
        extent=grid.extent,
        cmap=_cmap(colors, theme),
        vmin=limits[0],
        vmax=limits[1],
        interpolation="nearest",
    )
    outline = dict(fill=False, ec=theme.ink_secondary, lw=0.6, zorder=2)
    ax.add_patch(Rectangle((area.x_min, area.y_min), area.width, area.height, **outline))
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    return image


def _height_map_axes(fig, theme: Theme, heights: np.ndarray, grid: GridSpec, area: Area, limits, label: str):
    """A height map that fills the figure, with its colour bar on the right."""
    ax = fig.add_axes([0.09, 0.07, 0.74, 0.76])
    image = _draw_map(ax, heights, grid, area, theme, theme.elevation_ramp, limits)
    _style_colorbar(fig.colorbar(image, cax=fig.add_axes([0.85, 0.07, 0.025, 0.76])), theme, label)
    return ax


def _scale_bar(ax, theme: Theme, x0: float, y0: float, span: float) -> None:
    """Scale bar of a round length, up to 0.3 of ``span``, with its lower left corner at (x0, y0)."""
    length = max([n for n in (1, 2, 5, 10, 20, 50, 100, 200, 500) if n <= 0.3 * span], default=1)
    height = 0.010 * span
    ax.add_patch(Rectangle((x0, y0), length, height, color=theme.ink, lw=0, zorder=6, clip_on=False))
    ax.text(
        x0 + length + 0.015 * span,
        y0 + 0.5 * height,
        f"{length:g} m",
        ha="left",
        va="center",
        fontsize=8,
        color=theme.ink,
        zorder=6,
        clip_on=False,
    )


def _no_hit_cells(run: SurveyRun) -> np.ndarray:
    """Boolean (ny, nx) mask of the cells in the survey area that no ray hit."""
    return (run.count == 0) & run.grid.area_mask(run.area)


def _outline_cells(ax, mask: np.ndarray, grid: GridSpec, theme: Theme) -> bool:
    """Outline the groups of cells in ``mask``; returns False when there are none.

    Without the outline, a hole in the map would look like low ground or like no error.
    """
    if not mask.any():
        return False
    # the 0.5 contour runs along the cell edges; a ring of empty cells closes it at the edge of the grid
    xs, ys = grid.cell_centers()
    r = grid.resolution
    contour = ax.contour(
        np.concatenate([[xs[0] - r], xs, [xs[-1] + r]]),
        np.concatenate([[ys[0] - r], ys, [ys[-1] + r]]),
        np.pad(mask.astype(float), 1),
        levels=[0.5],
        colors=[theme.ink_secondary],
        linewidths=NO_HITS_LINEWIDTH,
        zorder=2.5,
    )
    contour.set_path_effects(_halo(theme))
    return True


def _no_hits_handle(theme: Theme) -> Patch:
    return Patch(facecolor=theme.surface, edgecolor=theme.ink_secondary, lw=NO_HITS_LINEWIDTH, label="no ray hits")


def _dot(ax, x: float, y: float, marker: str, size: float, color: str, theme: Theme) -> None:
    ax.plot(x, y, marker, ms=size, mfc=color, mec=theme.surface, mew=1.0, zorder=7)


def _dot_3d(ax, xyz: np.ndarray, marker: str, size: float, color: str, theme: Theme) -> None:
    style = dict(edgecolors=theme.surface, linewidths=1.0, depthshade=False, zorder=5)
    ax.scatter(*np.reshape(xyz, (3, 1)), color=color, s=size, marker=marker, **style)


def plot_map_with_trajectory(run: SurveyRun, out_path: str | Path, theme: Theme) -> Path:
    """The height map from the ray hits, with the planned and the flown paths."""
    summary = run.summary
    flight, error = summary["flight"], summary["map"]["error_area"]
    subtitle = f"{summary['pattern']} at {summary['flight_z_m']:.1f} m"
    subtitle += f" · coverage {100 * summary['map']['coverage_area']:.1f} %"
    if error["rmse"] is not None:
        subtitle += f" · RMSE {error['rmse']:.3f} m vs ground truth"
    subtitle += f" · flown {flight['path_length_flown_m']:.0f} m in {flight['duration_s']:.0f} s"
    fig = _new_figure(theme, (8.2, 8.2), "Survey elevation map and flight path", subtitle)

    grid, area = run.grid, run.area
    limits = _elevation_limits(run.elevation, run.ground_truth)
    ax = _height_map_axes(fig, theme, run.elevation, grid, area, limits, "Elevation [m]")
    has_holes = _outline_cells(ax, _no_hit_cells(run), grid, theme)
    for plan in run.planned:
        ax.plot(plan[:, 0], plan[:, 1], color=theme.ink, lw=0.8, ls=DASHED, alpha=0.9, zorder=3)
    for k, env in enumerate(run.env_ids()):
        rows, color = run.env_trajectory(env), _drone_color(theme, k)
        x, y = rows["x"], rows["y"]
        ax.plot(x, y, color=color, lw=1.1, solid_capstyle="round", zorder=4, path_effects=_halo(theme))
        _dot(ax, x[0], y[0], "o", 6.5, color, theme)
        _dot(ax, x[-1], y[-1], "s", 6.0, color, theme)
    handles = [
        _plan_handle(theme, "planned path"),
        *_drone_handles(theme, _flown_labels(run, "flown trajectory"), lw=1.6),
        _marker_handle(theme, "o", 6, "start"),
        _marker_handle(theme, "s", 5.5, "end"),
    ]
    if has_holes:
        handles.append(_no_hits_handle(theme))
    _header_legend(fig, handles, theme)

    margin = 0.5 * summary.get("lawnmower_spacing_m", 0.0) + 1.0  # the turns reach outside the area
    x_low, x_high = min(grid.x_min, area.x_min - margin), max(grid.x_max, area.x_max + margin)
    y_low, y_high = min(grid.y_min, area.y_min - margin), max(grid.y_max, area.y_max + margin)
    y_low -= 0.06 * (y_high - y_low)  # room for the scale bar
    ax.set_xlim(x_low, x_high)
    ax.set_ylim(y_low, y_high)
    _scale_bar(ax, theme, area.x_min, y_low + 0.025 * (y_high - y_low), x_high - x_low)
    return _save(fig, out_path, theme)


def plot_map_error(run: SurveyRun, out_path: str | Path, theme: Theme) -> Path:
    """Map minus ground truth, as a map and as a histogram."""
    in_area = run.grid.area_mask(run.area)
    diff = np.where(in_area, run.elevation.astype(np.float64) - run.ground_truth.astype(np.float64), np.nan)
    errors = diff[np.isfinite(diff)]
    limit = max(float(np.percentile(np.abs(errors), 99)), 0.05) if errors.size else 0.1
    holes = _no_hit_cells(run)
    subtitle = (
        f"red = map too high, blue = too low · {in_area.sum() - holes.sum():,} of {in_area.sum():,} cells "
        f"({run.grid.resolution:g} m) have ray hits"
    )
    smooth = run.summary["map"]["error_area_smooth"]
    if smooth["rmse"] is not None:
        subtitle += f" · RMSE away from steps/walls {smooth['rmse']:.3f} m"
    fig = _new_figure(theme, (11.0, 5.6), "Elevation map error", subtitle)

    ax = fig.add_axes([0.06, 0.11, 0.48, 0.74])
    image = _draw_map(ax, diff, run.grid, run.area, theme, theme.diverging, (-limit, limit))
    ax.set_xlim(run.area.x_min - 1, run.area.x_max + 1)
    ax.set_ylim(run.area.y_min - 1, run.area.y_max + 1)
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    _style_colorbar(bar, theme, "Map − ground truth [m]")
    bar.outline.set_linewidth(0.6)
    if _outline_cells(ax, holes, run.grid, theme):
        _header_legend(fig, [_no_hits_handle(theme)], theme)

    ax = fig.add_axes([0.66, 0.11, 0.31, 0.74])
    _style_axes(ax, theme, grid=True)
    bins = np.linspace(-limit, limit, 41)
    ax.hist(np.clip(errors, -limit, limit), bins=bins, color=theme.series[0], rwidth=0.82, zorder=3)
    ax.axvline(0.0, color=theme.axis, lw=0.8, zorder=2)
    ax.set_xlabel(f"Map − ground truth [m] (end bins hold |e| > {limit:.2f} m)")
    ax.set_ylabel("Cells")
    text = "no covered cells"
    if errors.size:
        stats = map_error_stats(run.elevation, run.ground_truth, in_area)
        text = (
            f"RMSE {stats['rmse']:.3f} m\nMAE {stats['mae']:.3f} m\np95 |e| {stats['p95_abs']:.3f} m\n"
            f"max |e| {stats['max_abs']:.2f} m\nbias {stats['bias']:+.3f} m"
        )
        at_hits = run.summary["map"].get("error_area_at_hits")  # not in older runs
        if at_hits:
            text += f"\n\nvs terrain under\nthe same rays:\nRMSE {at_hits['rmse']:.3f} m"
    ax.text(
        0.97,
        0.96,
        text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color=theme.ink,
        bbox=dict(facecolor=theme.surface, edgecolor=theme.grid, lw=0.6, boxstyle="round,pad=0.4"),
    )
    return _save(fig, out_path, theme)


def plot_map_3d(run: SurveyRun, out_path: str | Path, theme: Theme) -> Path:
    """The true terrain in 3D with the planned and the flown paths."""
    z = run.ground_truth.astype(np.float64)
    z = np.where(np.isfinite(z), z, np.nanmin(z))
    step = math.ceil(max(z.shape) / 140)  # more cells than this only make the figure slow
    z = z[::step, ::step]
    xs, ys = run.grid.cell_centers()
    x, y = np.meshgrid(xs[::step], ys[::step])
    z_low = min(float(z.min()), 0.0)
    z_high = max(float(z.max()), float(np.nanmax(run.trajectory["z"]))) + 1.0
    x_span, y_span, z_box = float(np.ptp(x)), float(np.ptp(y)), 0.32
    exaggeration = z_box / ((z_high - z_low) / x_span)
    subtitle = f"terrain = ground truth · vertical exaggeration ×{exaggeration:.1f}"
    fig = _new_figure(theme, (9.0, 7.2), "Survey flight over the terrain (3D)", subtitle)

    ax = fig.add_axes([0.0, 0.0, 1.0, 0.90], projection="3d")
    _style_axes_3d(ax, theme)
    low, high = _elevation_limits(z)
    colors = _cmap(theme.elevation_ramp, theme)((np.clip(z, low, high) - low) / (high - low))
    light = LightSource(azdeg=315, altdeg=40)
    shaded = light.shade_rgb(colors[..., :3], z, vert_exag=1.0, blend_mode="soft")
    ax.plot_surface(x, y, z, facecolors=shaded, rstride=1, cstride=1, lw=0, antialiased=False, shade=False, zorder=1)
    for plan in run.planned:
        ax.plot(*plan.T, color=theme.ink, lw=0.7, ls=DASHED, alpha=0.8, zorder=3)
    for k, env in enumerate(run.env_ids()):
        rows, color = run.env_trajectory(env), _drone_color(theme, k)
        flown = np.stack([rows["x"], rows["y"], rows["z"]])
        ax.plot(*flown, color=color, lw=1.3, zorder=4)
        _dot_3d(ax, flown[:, 0], "o", 28, color, theme)
        _dot_3d(ax, flown[:, -1], "s", 26, color, theme)
    ax.set_zlim(z_low, z_high)
    ax.set_box_aspect((1.0, y_span / x_span, z_box), zoom=1.15)
    ax.view_init(elev=32, azim=-58)
    legend = ax.legend(
        handles=[
            _plan_handle(theme, "planned path"),
            *_drone_handles(theme, _flown_labels(run, "flown trajectory"), lw=1.6),
        ],
        loc="upper right",
        fontsize=8,
        facecolor=theme.surface,
        edgecolor=theme.grid,
        framealpha=0.92,
        labelcolor=theme.ink_secondary,
    )
    legend.get_frame().set_linewidth(0.6)
    return _save(fig, out_path, theme)


def plot_altitude_profile(run: SurveyRun, out_path: str | Path, theme: Theme) -> Path:
    """Over time: flight height with the terrain below, height above ground, speed, distance to the carrot."""
    subtitle = (
        f"lowest clearance above ground {np.nanmin(run.trajectory['agl']):.2f} m"
        f" · cross-track RMS {run.summary['tracking']['cross_track_rms_m']:.2f} m"
    )
    fig = _new_figure(theme, (10.0, 9.4), "Altitude, speed and tracking over time", subtitle)
    top, bottom, gap = 0.865, 0.065, 0.035
    height = (top - bottom - 3 * gap) / 4
    axes = [fig.add_axes([0.085, top - (i + 1) * height - i * gap, 0.885, height]) for i in range(4)]
    labels = ("Height z [m]", "Above ground [m]", "Speed [m/s]", "To carrot [m]")
    for ax, label in zip(axes, labels, strict=True):
        _style_axes(ax, theme, grid=True)
        ax.set_ylabel(label)
        ax.set_xlim(0, np.nanmax(run.trajectory["time"]))
        ax.tick_params(labelbottom=ax is axes[-1])
    axes[-1].set_xlabel("Time [s]")
    height_ax, *other_axes = axes

    for k, env in enumerate(run.env_ids()):
        rows, color = run.env_trajectory(env), _drone_color(theme, k)
        t, terrain = rows["time"], rows["z"] - rows["agl"]
        height_ax.fill_between(t, np.nanmin(terrain) - 0.5, terrain, color=theme.ink_muted, alpha=0.18, lw=0, zorder=2)
        height_ax.plot(t, terrain, color=theme.ink_muted, lw=0.8, zorder=3)
        height_ax.plot(t, rows["z"], color=color, lw=1.0, zorder=4)
        for ax, column in zip(other_axes, ("agl", "speed", "carrot_dist"), strict=True):
            ax.plot(t, rows[column], color=color, lw=1.0, zorder=4)

    agl_ax, speed_ax, carrot_ax = other_axes
    agl_ax.set_ylim(0, None)
    speed, lead = run.summary["commanded_speed_mps"], run.summary["max_lead_m"]
    _reference_line(speed_ax, speed, f"commanded {speed:g} m/s", theme)
    speed_ax.set_ylim(0, max(np.nanmax(run.trajectory["speed"]), speed) * 1.25)
    _reference_line(carrot_ax, lead, f"carrot max lead {lead:g} m", theme)
    carrot_ax.set_ylim(0, max(np.nanmax(run.trajectory["carrot_dist"]), lead) * 1.25)
    muted = theme.ink_muted
    handles = [
        *_drone_handles(theme, _flown_labels(run, "drone"), lw=1.6),
        Patch(facecolor=muted, alpha=0.35, edgecolor=muted, lw=0.6, label="terrain below the drone"),
    ]
    _header_legend(fig, handles, theme, y=0.893)
    return _save(fig, out_path, theme)


PLOT_FILES = {
    "map_with_trajectory.png": plot_map_with_trajectory,
    "map_error.png": plot_map_error,
    "map_3d.png": plot_map_3d,
    "altitude_profile.png": plot_altitude_profile,
}


def make_all_plots(run_dir: str | Path, theme: str = "light") -> list[Path]:
    """Draw every figure of a run into its folder; the dark ones end in ``_dark.png``."""
    run = load_run(run_dir)
    ending = ".png" if theme == "light" else f"_{theme}.png"
    return [
        plot(run, run.run_dir / name.replace(".png", ending), get_theme(theme)) for name, plot in PLOT_FILES.items()
    ]


def plot_area_preview(
    ground_truth: np.ndarray,
    grid: GridSpec,
    area: Area,
    planned: list[np.ndarray],
    out_path: str | Path,
    theme: Theme,
    subtitle: str,
) -> Path:
    """The terrain with the planned paths, before any flight."""
    fig = _new_figure(theme, (8.2, 8.2), "Survey area and planned path", subtitle)
    ax = _height_map_axes(fig, theme, ground_truth, grid, area, _elevation_limits(ground_truth), "Terrain height [m]")
    for k, plan in enumerate(planned):
        color = _drone_color(theme, k)
        ax.plot(plan[:, 0], plan[:, 1], color=color, lw=1.0, ls=DASHED, zorder=3, path_effects=_halo(theme))
        _dot(ax, plan[0, 0], plan[0, 1], "o", 6.5, color, theme)
    labels = ["planned path"] if len(planned) == 1 else [f"drone {k} plan" for k in range(len(planned))]
    handles = [
        *_drone_handles(theme, labels, lw=1.2, ls=DASHED),
        _marker_handle(theme, "o", 6, "start"),
        Line2D([], [], color=theme.ink_secondary, lw=0.6, label="survey area"),
    ]
    _header_legend(fig, handles, theme)
    width, y_high = grid.x_max - grid.x_min, grid.y_max
    y_low = grid.y_min - 0.06 * (y_high - grid.y_min)  # room for the scale bar
    ax.set_xlim(grid.x_min, grid.x_max)
    ax.set_ylim(y_low, y_high)
    _scale_bar(ax, theme, grid.x_min + 0.02 * width, y_low + 0.025 * (y_high - y_low), width)
    return _save(fig, out_path, theme)


def plot_trajectory_tracking(
    t: np.ndarray, flown: np.ndarray, reference: np.ndarray, out_path: str | Path, title: str
) -> Path:
    """Flown against reference trajectory (N, 3), in 3D, from above, and as the distance between them over time."""
    theme = LIGHT
    color = theme.series[0]
    error = np.linalg.norm(flown - reference, axis=1)
    rmse = float(np.sqrt(np.mean(error**2)))
    fig = _new_figure(theme, (12.0, 6.6), title, f"position RMSE {rmse:.3f} m, max {error.max():.3f} m")

    ax = fig.add_axes([0.0, 0.03, 0.52, 0.82], projection="3d")
    _style_axes_3d(ax, theme)
    ax.plot(*reference.T, color=theme.ink, lw=0.8, ls=DASHED, zorder=2)
    ax.plot(*flown.T, color=color, lw=1.2, zorder=3)
    _dot_3d(ax, flown[0], "o", 26, color, theme)
    span = np.ptp(np.vstack([flown, reference]), axis=0)
    ax.set_box_aspect(tuple(np.maximum(span, 0.25 * span.max())), zoom=0.95)
    ax.view_init(elev=28, azim=-55)

    ax = fig.add_axes([0.60, 0.50, 0.37, 0.35])
    _style_axes(ax, theme, grid=True)
    ax.plot(reference[:, 0], reference[:, 1], color=theme.ink, lw=0.8, ls=DASHED, zorder=2)
    ax.plot(flown[:, 0], flown[:, 1], color=color, lw=1.0, zorder=3)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

    ax = fig.add_axes([0.60, 0.09, 0.37, 0.30])
    _style_axes(ax, theme, grid=True)
    ax.plot(t, error, color=color, lw=1.0, zorder=3)
    _reference_line(ax, rmse, f"RMSE {rmse:.3f} m", theme, zorder=2)
    ax.set_ylim(0, error.max() * 1.2)
    ax.set_xlim(t.min(), t.max())
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Position error [m]")
    handles = [
        _plan_handle(theme, "reference"),
        Line2D([], [], color=color, lw=1.6, label="flown"),
        _marker_handle(theme, "o", 6, "start", color),
    ]
    _header_legend(fig, handles, theme, y=0.885)
    return _save(fig, out_path, theme)
