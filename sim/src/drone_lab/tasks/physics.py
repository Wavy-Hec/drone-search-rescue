"""The physics engine of the drone tasks."""

from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg
from isaaclab_tasks.utils import PresetCfg


@configclass
class DronePhysicsCfg(PresetCfg):
    """Isaac Sim PhysX only: Isaac Lab 3.0 has no Newton path for rotor thrust.

    As a preset, ``physics=isaacsim_physx`` works on the command line and any other engine is refused with a message.
    """

    isaacsim_physx = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    default = isaacsim_physx
