"""Rescue finale with the custom quadruped's rubble policy (``quadruped_lab``, the 2.x policy fine-tuned).

The base is ``quadruped_lab``'s ``CustomQuadRubbleEnvCfg`` (task ``Isaac-Velocity-Rubble-Custom-Quad-v0``): the robot
with sphere feet (``robot_feet.usd``: the feet, not the calves, touch the ground), the same actions and policy
observations as the rough task (235 values), the height scan refreshed on every policy step, command ranges
(-1, 1). :func:`~drone_lab.tasks.rescue.rescue_env_cfg.apply_rescue_task` swaps in the survey terrain dressed as the
SAR site (seed 0), the path-following command and deterministic events, exactly as for ``DroneLab-Rescue-CustomQuad-v0``
(``rescue_env_cfg.py``), and physics is the same Isaac Sim PhysX with the 2.x execution settings, which the rubble
task trains with.

The robot spawns on the route :data:`RESPAWN_HEIGHT_OFFSET` above its training spawn height (0.5 m): standing on a
slope, its uphill feet are higher than the terrain under the trunk, and after a fall on a crater wall it must not be
placed into the ground. Training spawns it 0.5-0.7 m up, so the 0.65 m here lie within what it learned to land from.
"""

from __future__ import annotations

from quadruped_lab.tasks.locomotion.config.custom_quad.rubble_env_cfg import CustomQuadRubbleEnvCfg

from isaaclab.utils import configclass

from drone_lab.tasks.rescue.config.custom_quad.rescue_env_cfg import SITE_SEED, RescuePhysicsCfg
from drone_lab.tasks.rescue.rescue_env_cfg import apply_rescue_task

RESPAWN_HEIGHT_OFFSET = 0.15
"""Height above the training spawn height (``init_state.pos[2]`` = 0.5 m) at which the robot is placed on the route
[m]. At the training spawn height the feet are 0.045 m above flat ground. On a 23 deg slope, the steepest the planner
allows, the ground under the hind feet (0.34 m behind the trunk origin) lies 0.14 m higher than under the trunk when
the robot faces downhill; with 0.15 m more the feet start 0.05 m above it."""


@configclass
class RescueCustomQuadRubbleEnvCfg(CustomQuadRubbleEnvCfg):
    """The custom quadruped with its rubble policy walks the planned route to a person on the SAR site."""

    def __post_init__(self):
        super().__post_init__()
        apply_rescue_task(self, num_envs=1, episode_length_s=300.0, site_seed=SITE_SEED)
        self.sim.physics = RescuePhysicsCfg()
        self.sim.use_newton_actuators = False
        self.commands.base_velocity.spawn_height_offset = RESPAWN_HEIGHT_OFFSET

    def play_mode(self) -> None:
        """``isaaclab play``: only the shared defaults (no corruption, <= 50 envs).

        The velocity base's ``play_mode`` would shrink the terrain grid to 5 x 5 tiles; the survey area must stay
        exactly as the drone mapped it, so it is skipped on purpose.
        """
        from isaaclab.envs import ManagerBasedRLEnvCfg

        ManagerBasedRLEnvCfg.play_mode(self)
