"""The drone's map guides a ground robot to a person: planning, following and judging the walk.

Runs on the CPU (numpy, scipy, matplotlib). The simulator side is in ``drone_lab.tasks.rescue`` and
``scripts/rescue_finale.py``.
"""

from .approach import ApproachCfg, plan_approach
from .planner import cost_to_come, plan_path
from .tour import plan_tour
from .traversability import Footprint, TraversabilityCfg, compute_traversability

__all__ = [
    "ApproachCfg",
    "Footprint",
    "TraversabilityCfg",
    "compute_traversability",
    "cost_to_come",
    "plan_approach",
    "plan_path",
    "plan_tour",
]
