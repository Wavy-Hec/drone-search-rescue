# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""Shared fixtures. The tests run on the CPU without Isaac Sim, and skip what is not installed."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))


@pytest.fixture(scope="session")
def require_file() -> Callable[[Path], Path]:
    """Return the path of a file, or skip the test if it is missing or only a Git LFS pointer."""

    def require(path: Path) -> Path:
        if not path.is_file() or path.read_bytes().startswith(b"version https://git-lfs"):
            pytest.skip(f"{path.name} is not downloaded")
        return path

    return require


@pytest.fixture(scope="session")
def resolve() -> Callable[..., tuple]:
    """``(env_cfg, agent_cfg)`` of a task, resolved as ``isaaclab train`` and ``isaaclab play`` do it."""
    from isaaclab_tasks.utils.hydra import resolve_task_config

    import quadruped_lab.tasks  # noqa: F401  (registers the tasks)

    def resolve_task(task_id: str, overrides: tuple[str, ...] = (), play_mode: bool = False) -> tuple:
        return resolve_task_config(task_id, "rsl_rl_cfg_entry_point", play_mode=play_mode, overrides=list(overrides))

    return resolve_task
