"""Helpers for the tests of the task settings, which need Isaac Lab but no simulator."""

from __future__ import annotations

import pytest

GROUP_SETTINGS = {
    "concatenate_terms",
    "concatenate_dim",
    "enable_corruption",
    "history_length",
    "flatten_history_dim",
    "history_order",
}


def parse(task: str, *overrides: str):
    """The settings of a task as the scripts load them."""
    pytest.importorskip("isaaclab_tasks")
    from isaaclab_tasks.utils import parse_env_cfg

    import drone_lab.tasks  # noqa: F401

    return parse_env_cfg(task, device="cpu", overrides=list(overrides))


def parse_agent(task: str):
    """The training settings of a task."""
    pytest.importorskip("isaaclab_tasks")
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    import drone_lab.tasks  # noqa: F401

    return load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")


def active(cfg) -> list[str]:
    """Names of the fields that are not None, without the settings of an observation group."""
    return [name for name, value in vars(cfg).items() if name not in GROUP_SETTINGS and value is not None]
