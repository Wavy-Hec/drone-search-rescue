"""How good the maps and the pins are, against the ground truth of the simulator."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from .tracking import horizontal_distance, match_nearest


def _position(d: dict) -> np.ndarray:
    pos = d["pos"] if "pos" in d else (d["x"], d["y"], d.get("z", 0.0))
    return np.asarray(pos, dtype=np.float64).reshape(3)


def evaluate_detections(predictions: list[dict], ground_truth: list[dict], match_radius: float = 2.0) -> dict:
    """Match the pins to the true objects, by class and nearest first within ``match_radius`` [m], and score them.

    Both lists hold dicts with ``class`` and either ``pos`` or ``x, y, z``.
    """
    P = [(str(d.get("class")), _position(d)) for d in predictions]
    G = [(str(d.get("class")), _position(d)) for d in ground_truth]
    candidates = []
    for i, (pred_class, pred_pos) in enumerate(P):
        for j, (true_class, true_pos) in enumerate(G):
            distance = horizontal_distance(pred_pos, true_pos)
            if pred_class == true_class and distance <= match_radius:
                candidates.append((distance, i, j))
    matches = [
        {"pred": i, "gt": j, "class": P[i][0], "err_xy": distance, "err_z": float(P[i][1][2] - G[j][1][2])}
        for distance, i, j in match_nearest(candidates)
    ]
    tp = len(matches)
    err_xy = np.array([m["err_xy"] for m in matches])
    err_xyz = np.array([math.hypot(m["err_xy"], m["err_z"]) for m in matches])
    per_class = {}
    for c in sorted({c for c, _ in P} | {c for c, _ in G}):
        n_pred = sum(cls == c for cls, _ in P)
        n_true = sum(cls == c for cls, _ in G)
        errors = [m["err_xy"] for m in matches if m["class"] == c]
        per_class[c] = {
            "predicted": n_pred,
            "ground_truth": n_true,
            "tp": len(errors),
            "precision": len(errors) / n_pred if n_pred else None,
            "recall": len(errors) / n_true if n_true else None,
            "mean_err_xy": float(np.mean(errors)) if errors else None,
        }
    return {
        "match_radius_m": match_radius,
        "predicted": len(P),
        "ground_truth": len(G),
        "tp": tp,
        "fp": len(P) - tp,
        "fn": len(G) - tp,
        "precision": tp / len(P) if P else None,
        "recall": tp / len(G) if G else None,
        "mean_err_xy_m": float(err_xy.mean()) if tp else None,
        "median_err_xy_m": float(np.median(err_xy)) if tp else None,
        "max_err_xy_m": float(err_xy.max()) if tp else None,
        "mean_err_xyz_m": float(err_xyz.mean()) if tp else None,
        "per_class": per_class,
        "matches": matches,
        "unmatched_gt": sorted(set(range(len(G))) - {m["gt"] for m in matches}),
        "unmatched_pred": sorted(set(range(len(P))) - {m["pred"] for m in matches}),
    }


def terrain_error(estimate: ArrayLike, truth: ArrayLike, mask: ArrayLike | None = None, step: float = 0.1) -> dict:
    """Height error (estimate - truth) [m] over the cells known in both maps and inside ``mask``.

    ``smooth`` leaves out the cells whose true height differs by more than ``step`` from one of the eight neighbours:
    the height of a cell across a wall is ambiguous.
    """
    est = np.asarray(estimate, dtype=np.float64)
    tru = np.asarray(truth, dtype=np.float64)
    ok = np.isfinite(est) & np.isfinite(tru)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    smooth = ok & ~_next_to_step(tru, step)
    return {
        "all": _error_stats(est[ok] - tru[ok]),
        "smooth": _error_stats(est[smooth] - tru[smooth]),
        "smooth_fraction": float(smooth.sum() / ok.sum()) if ok.any() else None,
        "step_threshold_m": step,
    }


def _next_to_step(heights: np.ndarray, step: float) -> np.ndarray:
    ny, nx = heights.shape
    padded = np.pad(heights, 1, mode="edge")
    result = np.zeros(heights.shape, bool)
    with np.errstate(invalid="ignore"):
        for dy in range(3):
            for dx in range(3):
                result |= np.abs(padded[dy : dy + ny, dx : dx + nx] - heights) > step
    return result


def _error_stats(e: np.ndarray) -> dict | None:
    if not e.size:
        return None
    return {
        "cells": int(e.size),
        "rmse_m": float(np.sqrt(np.mean(e * e))),
        "mae_m": float(np.mean(np.abs(e))),
        "bias_m": float(np.mean(e)),
        "max_abs_m": float(np.max(np.abs(e))),
    }


def path_length(points: ArrayLike) -> float:
    """Length of a polyline (N, 2 or 3) [m]."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
