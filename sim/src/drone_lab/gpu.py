"""How much GPU memory this process uses."""

from __future__ import annotations

import os
import subprocess


def gpu_memory_mib() -> int:
    """GPU memory of this process [MiB] as ``nvidia-smi`` reports it, 0 if it does not know."""
    cmd = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return 0
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        # some drivers list the process with "[N/A]" for its memory
        if len(parts) == 2 and parts[0] == str(os.getpid()) and parts[1].isdigit():
            return int(parts[1])
    return 0
