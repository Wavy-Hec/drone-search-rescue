"""Air-ground teaming: the drone's map guides a ground robot to a person (the rescue finale).

After the survey flight, a quadruped (the custom one of quadruped_lab on Isaac Sim PhysX, or a Unitree Go2 on
Newton) gets the drone's elevation map and the pins of what it found, and walks to a person over the rubble:

* :mod:`.traversability` -- slope / step / roughness costs from the elevation grid, unknown cells, object
  footprints, obstacle cells, inflation by the robot radius -> a cost map.
* :mod:`.planner` -- cost-weighted 8-connected A* with start/goal snapping and path smoothing.
* :mod:`.approach` -- the end of the route: a stop next to the person, on the side to approach them from, facing
  them at the end of a straight leg.
* :mod:`.tour` -- one route past several people: the cheapest visiting order and the route of every leg.
* :mod:`.outcome` -- the strict success rule of a walk (arrived, held, no fall after arriving, near the real
  person).
* :mod:`.follower` -- pure pursuit -> body-frame ``(vx, vy, yaw_rate)`` clipped to the locomotion policy's
  command ranges.
* :mod:`.inputs` -- drone maps (drone_lab / drone_gcs runs), pins, terrain ground truth, and the obstacles the
  detector did not pin (the drone_gcs surface map against the elevation map).
* :mod:`.robots` -- the ground robots: task, policy, physics and planner limits of each.
* :mod:`.online_map` -- what the walking robot's own sensor sees, fused with the drone's map on the planning grid.
* :mod:`.replan` -- watch the route ahead on that map and plan again when it is blocked.
* :mod:`.localization` -- the robot's pose from odometry with drift, corrected by matching its height scan
  against the drone's elevation map and its range sensor's hits on what stands on the ground against the drone's
  surface map.
* :mod:`.onboard` -- the three together, robot by robot, for a walk (``rescue_finale.py --replan --localize``).
* :mod:`.plots` -- plan, tour, walked-path and own-sensing figures (matplotlib).

Everything here is CPU-only (numpy + scipy; matplotlib for the figures). The simulator side lives in
``drone_lab.tasks.rescue`` (tasks ``DroneLab-Rescue-CustomQuad-v0`` and ``DroneLab-Rescue-Go2-v0``) and
``scripts/rescue_finale.py``.
"""

from .approach import Approach, ApproachCfg, plan_approach
from .follower import FollowerCfg, FollowerOutput, PurePursuitFollower, VelocityLimits
from .planner import PlanResult, astar, cost_to_come, plan_path
from .tour import TourResult, plan_tour
from .traversability import Footprint, TraversabilityCfg, TraversabilityMap, compute_traversability

__all__ = [
    "Approach",
    "ApproachCfg",
    "Footprint",
    "FollowerCfg",
    "FollowerOutput",
    "PlanResult",
    "PurePursuitFollower",
    "TourResult",
    "TraversabilityCfg",
    "TraversabilityMap",
    "VelocityLimits",
    "astar",
    "compute_traversability",
    "cost_to_come",
    "plan_approach",
    "plan_path",
    "plan_tour",
]
