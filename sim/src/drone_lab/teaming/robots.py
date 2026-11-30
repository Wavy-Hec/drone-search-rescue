"""Ground robots of the rescue finale: task, policy, physics and what the planner may ask of each (no simulator).

* ``custom_rubble`` (the default) -- the custom quadruped (``quadruped_lab``) with sphere feet that touch the ground
  and the 2.x policy fine-tuned on rubble and slopes like the site's (task ``Isaac-Velocity-Rubble-Custom-Quad-v0``),
  on Isaac Sim PhysX, the drone mission's backend, so the robot walks the very site the drone flew over.
* ``custom`` -- the same robot as converted from Isaac Lab 2.x, with its height-scan policy: it walks on its calves
  and climbs worse.
* ``go2`` -- the Unitree Go2 with Isaac Lab's rough-terrain policy trained on Newton (the fallback; it flips within
  about 2 s on PhysX, so it walks on Newton).

The planner limits follow each policy's training terrain and what it was measured to walk, and the robot's size;
``scripts/rescue_finale.py`` uses them unless a ``--max_*`` / ``--robot_radius`` flag overrides one. Only
``custom_rubble`` ends its route in a final approach by default (``stand_off_m``): it is the robot that was walked with
one.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field, replace
from pathlib import Path

from .traversability import TraversabilityCfg

__all__ = ["ROBOTS", "RobotProfile", "quadruped_lab_dir"]


def quadruped_lab_dir() -> Path:
    """Project folder of the custom quadruped: the installed ``quadruped_lab``, else the ``quadruped`` (or
    ``quadruped_lab``) folder next to this project."""
    spec = importlib.util.find_spec("quadruped_lab")
    if spec is not None and spec.origin:
        return Path(spec.origin).resolve().parents[2]
    parent = Path(__file__).resolve().parents[4]
    for name in ("quadruped", "quadruped_lab"):
        if (parent / name / "pyproject.toml").is_file():
            return parent / name
    return parent / "quadruped"


@dataclass(frozen=True)
class RobotProfile:
    """One ground robot of the finale."""

    key: str
    """``--robot`` value."""
    name: str
    """Name in the figures and the video."""
    task: str
    """Rescue task id."""
    physics: str
    """Physics preset the policy walks on."""
    checkpoint: str
    """Default locomotion policy (RSL-RL checkpoint or TorchScript file); empty: ``--checkpoint`` is required."""
    traversability: TraversabilityCfg = field(default_factory=TraversabilityCfg)
    """Planner limits and weights."""
    cruise_speed: float = 0.7
    """Forward speed on open, straight stretches [m/s]."""
    lookahead_m: float = 0.8
    """Pure-pursuit look-ahead [m]."""
    stand_off_m: float = 0.0
    """Where the route to one person stops when ``--standoff`` is not given: this far from the person's planning
    footprint, at the end of a final approach (:mod:`~drone_lab.teaming.approach`) [m]; 0: at the free cell nearest
    the person, for a robot that was not walked with an approach."""
    camera_scale: float = 1.0
    """Follow-camera distance relative to a Go2-sized robot."""


CUSTOM_QUAD = RobotProfile(
    key="custom",
    name="Custom quadruped",
    task="DroneLab-Rescue-CustomQuad-v0",
    physics="isaacsim_physx",
    checkpoint=str(quadruped_lab_dir() / "checkpoints_2x" / "height_scanner_model_rslrl5.pt"),
    # trained on slopes up to 0.4 rise/run (21.8 deg), stairs up to 0.23 m, boxes up to 0.1 m and random rough
    # ground up to 0.06 m; 0.89 m long and 0.47 m wide (feet included), walking with the trunk about 0.7 m up.
    # 23 deg: the crater walls of the demo site fitted over half the body length; steeper walls are left out, since
    # the policy drifts downhill when it walks across them slowly. Turning on a steep descent makes it run away
    # downhill (yaw-rate commands of 0.4 rad/s or more on 17 deg and steeper: speed above 1.2 m/s in 5-74 % of the
    # cases, under 0.4 rad/s almost never), so the cross-slope term keeps routes on the fall line there.
    # Climbing is weaker than descending: routes that rose at 21.2 and 21.7 deg along the route (plane fit) out of
    # the crater got 12 of their 64 robots out, the others stalling on the wall; up its walls at an angle (17.5
    # and 18 deg) 49 of 64; while every robot arrived on the routes that rose at most 14.1 deg, and robots went
    # down the crater walls at 22 deg. 15 deg: just above what every robot climbed
    traversability=TraversabilityCfg(
        max_slope_deg=23.0,
        max_climb_deg=15.0,
        max_step_m=0.15,
        max_roughness_m=0.05,
        footprint_radius_m=0.45,
        robot_radius_m=0.45,
        w_cross_slope=6.0,
    ),
    cruise_speed=0.7,
    lookahead_m=0.8,
    camera_scale=1.25,
)
"""The custom quadruped: ``quadruped_lab`` task ``Isaac-Velocity-Rough-Custom-Quad-v0``, converted 2.x checkpoint."""

CUSTOM_QUAD_RUBBLE = RobotProfile(
    key="custom_rubble",
    name="Custom quadruped, rubble policy",
    task="DroneLab-Rescue-CustomQuad-Rubble-v0",
    physics="isaacsim_physx",
    # a release asset (scripts/download_assets.sh), where the training commands of quadruped/README.md put it too
    checkpoint=str(quadruped_lab_dir() / "checkpoints" / "rubble_policy.pt"),
    # the limits of `custom`, but it climbs the crater walls the 2.x policy stalls on: with no climb limit every robot
    # got up the routes that rose at 21.2 and 21.7 deg along the route (32 of 32 each; the 2.x policy 7 and 5), so
    # 22 deg, just above them
    traversability=replace(CUSTOM_QUAD.traversability, max_climb_deg=22.0),
    cruise_speed=CUSTOM_QUAD.cruise_speed,
    lookahead_m=CUSTOM_QUAD.lookahead_m,
    # walked with the final approach on sites 0-9 and to the pins of the recorded mission: as many strict successes
    # as without it and no fall (the teaming README, results)
    stand_off_m=1.0,
    camera_scale=CUSTOM_QUAD.camera_scale,
)
"""The custom quadruped with sphere feet: ``quadruped_lab`` task ``Isaac-Velocity-Rubble-Custom-Quad-v0``, the 2.x
policy fine-tuned (``quadruped/README.md``, "Retraining for the rescue finale"). The finale's default."""

GO2 = RobotProfile(
    key="go2",
    name="Go2",
    task="DroneLab-Rescue-Go2-v0",
    physics="newton_mjwarp",
    checkpoint="",  # no published policy: pass --checkpoint (a model_*.pt of Isaac-Velocity-Rough-UnitreeGo2)
    traversability=TraversabilityCfg(),
)
"""Unitree Go2: Isaac Lab's ``Isaac-Velocity-Rough-UnitreeGo2`` policy (600 + 900 iterations on Newton)."""

ROBOTS: dict[str, RobotProfile] = {p.key: p for p in (CUSTOM_QUAD_RUBBLE, CUSTOM_QUAD, GO2)}
"""Robots by ``--robot`` key; the first one is the default."""
