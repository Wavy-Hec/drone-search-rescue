"""The ground robots of the rescue finale: task, policy, physics engine and what the planner may ask of each."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field, replace
from pathlib import Path

from .traversability import TraversabilityCfg


def quadruped_lab_dir() -> Path:
    """Project folder of the custom quadruped: of the installed ``quadruped_lab``, else ``quadruped/`` in this repo."""
    spec = importlib.util.find_spec("quadruped_lab")
    if spec is not None and spec.origin:
        return Path(spec.origin).resolve().parents[2]
    return Path(__file__).resolve().parents[4] / "quadruped"


@dataclass(frozen=True)
class RobotProfile:
    """One ground robot; ``scripts/rescue_finale.py`` can override most of it from the command line."""

    key: str  # value of --robot
    name: str  # in the figures and the video
    task: str
    physics: str  # physics preset the policy walks on
    # RSL-RL checkpoint or TorchScript file, fetched by scripts/download_assets.sh. Empty: --checkpoint is required.
    checkpoint: str
    # Walks where the ground is level, calmer than the other. Empty: that one walks there too.
    level_checkpoint: str = ""
    traversability: TraversabilityCfg = field(default_factory=TraversabilityCfg)
    cruise_speed: float = 0.7  # on open, straight stretches [m/s]
    lookahead_m: float = 0.8  # of the path follower
    stand_off_m: float = 0.0  # where the final approach stops, from the person's footprint; 0: no final approach
    camera_scale: float = 1.0  # distance of the follow camera, 1 for a Go2-sized robot


# The robot as converted from Isaac Lab 2.x, with its oldest policy. It walks on its calves, and climbs worse than the
# next one. It is 0.89 m long and 0.47 m wide, feet included.
CUSTOM_QUAD = RobotProfile(
    key="custom",
    name="Custom quadruped, oldest policy",
    task="DroneLab-Rescue-CustomQuad-v0",
    physics="isaacsim_physx",
    checkpoint=str(quadruped_lab_dir() / "checkpoints_2x" / "height_scanner_model_rslrl5.pt"),
    traversability=TraversabilityCfg(
        max_slope_deg=23.0,  # the crater walls of the demo site; walking across steeper ones it drifts downhill
        max_climb_deg=15.0,  # every robot climbed 14.1 deg; at 21-22 deg only 12 of 64 got up
        max_step_m=0.15,
        max_roughness_m=0.05,
        footprint_radius_m=0.45,
        robot_radius_m=0.45,
        w_cross_slope=6.0,  # keeps to the fall line: turning on a steep descent makes it run away downhill
    ),
    camera_scale=1.25,
)

# The same robot with feet that touch the ground, and with two policies: one for level ground, and one that learned to
# walk on grounds like that of the site.
CUSTOM_QUAD_RUBBLE = RobotProfile(
    key="custom_rubble",
    name="Custom quadruped",
    task="DroneLab-Rescue-CustomQuad-Rubble-v0",
    physics="isaacsim_physx",
    checkpoint=str(quadruped_lab_dir() / "checkpoints" / "walk_rubble.pt"),
    level_checkpoint=str(quadruped_lab_dir() / "checkpoints" / "walk_flat.pt"),
    # every robot got up a route that rises at 23 deg over half a metre (32 of 32)
    traversability=replace(CUSTOM_QUAD.traversability, max_climb_deg=22.0),
    stand_off_m=1.0,  # the only robot that was walked with a final approach
    camera_scale=1.25,
)

# Isaac Lab's Isaac-Velocity-Rough-UnitreeGo2 policy, trained on Newton. On PhysX it flips within about 2 s.
GO2 = RobotProfile(
    key="go2",
    name="Go2",
    task="DroneLab-Rescue-Go2-v0",
    physics="newton_mjwarp",
    checkpoint="",  # no published policy
)

ROBOTS: dict[str, RobotProfile] = {p.key: p for p in (CUSTOM_QUAD_RUBBLE, CUSTOM_QUAD, GO2)}  # the first is the default
