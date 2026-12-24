"""Puts ``drone_lab`` and, from the same repository, ``quadruped_lab`` on the search path."""

import sys
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM / "src"), str(SIM.parent / "quadruped" / "src")]
