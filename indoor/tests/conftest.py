"""Puts ``indoor_sar``, the scripts and ``drone_lab`` on the path."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "indoor"), str(ROOT / "indoor" / "scripts"), str(ROOT / "sim" / "src")]
