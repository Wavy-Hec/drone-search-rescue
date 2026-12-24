"""Local copies of the remote assets, in a folder that survives a reboot.

Isaac Lab downloads the files and checks each one against the server before every use. In every run it also writes new
copies of the USD layers, about 30 MB for a site. The old copies are deleted here.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from functools import cache

try:
    import fcntl
except ImportError:  # not POSIX: only their age protects the copies then
    fcntl = None

logger = logging.getLogger(__name__)

CACHE_ENV_VAR = "DRONE_LAB_ASSET_CACHE"  # another folder, or "tmp" for Isaac Lab's default in /tmp
DEFAULT_CACHE_DIR = "~/.cache/drone_lab/isaac_assets"
CACHE_COPY_PREFIX = "isaaclab_usd_"  # the folders Isaac Lab writes the rewritten layers to
IN_USE_LOCK = ".drone_lab_in_use.lock"  # every process that uses such a folder holds a shared lock on this file in it

_HELD_COPIES: dict[str, int] = {}  # folder -> descriptor with the lock


def asset_cache_dir(override: str | None = None) -> str | None:
    """The download folder, or None for Isaac Lab's default."""
    value = override if override is not None else os.environ.get(CACHE_ENV_VAR, DEFAULT_CACHE_DIR)
    if not value or value.lower() in ("tmp", "none", "default"):
        return None
    path = os.path.abspath(os.path.expanduser(value))
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as exc:
        logger.warning("Asset cache '%s' is not usable (%s); using Isaac Lab's default.", path, exc)
        return None
    return path


@cache
def localize(url: str, cache_dir: str | None) -> str:
    """Path of a local copy of a remote USD file. The copy stays for as long as this process runs."""
    from isaaclab.utils.assets import retrieve_file_path

    path = retrieve_file_path(url, download_dir=cache_dir)
    hold_cache_copy(cache_dir, path)
    return path


def hold_cache_copy(cache_dir: str | None, local_path: str) -> bool:
    """Lock the rewritten copy that ``local_path`` belongs to, so that no process deletes it.

    The system drops the lock when this process ends, also after a crash. False if there is nothing to lock.
    """
    folder = _copy_folder(cache_dir, local_path)
    if folder is None or fcntl is None:
        return False
    if folder in _HELD_COPIES:
        return True
    lock = _open_locked(os.path.join(folder, IN_USE_LOCK), os.O_RDONLY | os.O_CREAT, fcntl.LOCK_SH)
    if lock is None:
        return False
    _HELD_COPIES[folder] = lock
    return True


def prune_cache_copies(cache_dir: str | None, max_age_hours: float = 6.0) -> int:
    """Delete old rewritten copies that no process holds. Returns how many."""
    if not cache_dir or not os.path.isdir(cache_dir):
        return 0
    removed, now = 0, time.time()
    for name in os.listdir(cache_dir):
        folder = os.path.join(os.path.abspath(cache_dir), name)
        if not name.startswith(CACHE_COPY_PREFIX) or folder in _HELD_COPIES or not os.path.isdir(folder):
            continue
        try:
            if now - os.path.getmtime(folder) <= max_age_hours * 3600.0:
                continue
        except OSError:  # another process has just deleted it
            continue
        lock_file = os.path.join(folder, IN_USE_LOCK)
        lock = None
        if fcntl is not None and os.path.exists(lock_file):
            lock = _open_locked(lock_file, os.O_RDONLY, fcntl.LOCK_EX)  # fails while a process holds the folder
            if lock is None:
                continue
        shutil.rmtree(folder, ignore_errors=True)
        removed += 1
        if lock is not None:
            os.close(lock)
    return removed


def _copy_folder(cache_dir: str | None, local_path: str) -> str | None:
    """The folder of the rewritten copy that holds ``local_path``, None for a plain download."""
    if not cache_dir:
        return None
    top = os.path.relpath(os.path.abspath(local_path), os.path.abspath(cache_dir)).split(os.sep, 1)[0]
    return os.path.join(os.path.abspath(cache_dir), top) if top.startswith(CACHE_COPY_PREFIX) else None


def _open_locked(path: str, flags: int, kind: int) -> int | None:
    """Open a file and lock it without waiting. None if that fails."""
    try:
        fd = os.open(path, flags, 0o644)
    except OSError:
        return None
    try:
        fcntl.flock(fd, kind | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd
