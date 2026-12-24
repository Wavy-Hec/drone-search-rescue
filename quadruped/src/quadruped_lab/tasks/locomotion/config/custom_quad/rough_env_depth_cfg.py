# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""EXPERIMENTAL: velocity tracking on rough terrain with a depth camera on the robot instead of the height scan.

The camera looks forward and 50 degrees down from the front of the trunk. ``scripts/depth_camera_study.py`` shows what
it sees. The critic still gets the height scan, which only exists in simulation. No policy is trained yet.
"""

from typing import TYPE_CHECKING

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_physx.renderers import IsaacRtxRendererCfg
from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import MySceneCfg, ObservationsCfg
from isaaclab_tasks.utils import PresetCfg

from .rough_env_cfg import CustomQuadRoughEnvCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

DEPTH_CAMERA_WIDTH = 64  # [px]
DEPTH_CAMERA_HEIGHT = 48  # [px]
DEPTH_CAMERA_POS = (0.47, 0.0, 0.08)  # in the trunk frame [m], 1.1 cm ahead of the front face
DEPTH_CAMERA_ROT = (0.24184, -0.24184, -0.66446, 0.66446)  # (x, y, z, w), OpenGL convention
DEPTH_MAX_RANGE = 4.0  # far clip [m]. Flat ground is at most 1.3 m away, the rest is for downhill terrain.
DEPTH_NUM_ENVS = 1024  # needs 5.5 GB of GPU memory


@configclass
class DepthCameraRendererCfg(PresetCfg):
    """The renderer, chosen with ``renderer=`` on the command line. Newton Warp is the lighter one.

    With ``"max"`` a pixel that sees nothing reads as the far clip. Without it Newton gives 0 and RTX infinity.
    """

    newton_renderer: NewtonWarpRendererCfg = NewtonWarpRendererCfg(depth_clipping_behavior="max")
    isaacsim_rtx: IsaacRtxRendererCfg = IsaacRtxRendererCfg(depth_clipping_behavior="max")
    default: NewtonWarpRendererCfg = NewtonWarpRendererCfg(depth_clipping_behavior="max")


_DEFAULT_CAMERA_CFG = SceneEntityCfg("tiled_camera")
_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


class body_mounted_image_depth(mdp.image_depth):
    """The depth image of a camera on a robot link (``asset_cfg``), with the camera moved to the link first.

    With Isaac Sim PhysX and a renderer other than RTX, Isaac Lab 3.0 reads the camera's pose from a matrix that nothing
    updates, so every image shows the view from the spawn point. RTX and Newton physics follow the link themselves.
    """

    def __init__(self, cfg: ObsTerm, env: "ManagerBasedEnv") -> None:
        super().__init__(cfg, env)
        from isaaclab_physx.physics import PhysxCfg  # here, to keep the import of the config light

        self._camera = env.scene.sensors[cfg.params["sensor_cfg"].name]
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset = env.scene[asset_cfg.name]
        body_ids = asset_cfg.body_ids
        if isinstance(body_ids, slice) or len(body_ids) != 1:
            raise ValueError(f"body_mounted_image_depth needs exactly one body, got {asset_cfg.body_names!r}.")
        self._body_id = int(body_ids[0])
        renderer_type = getattr(self._camera.cfg.renderer_cfg, "renderer_type", None)
        # None, "default" and "isaac_rtx" all mean RTX
        self.refresh_pose = isinstance(env.cfg.sim.physics, PhysxCfg) and renderer_type not in (
            None,
            "default",
            "isaac_rtx",
        )
        offset = self._camera.cfg.offset
        rot = math_utils.convert_camera_frame_orientation_convention(
            torch.tensor([offset.rot], dtype=torch.float32), origin=offset.convention, target="opengl"
        )
        self._offset_rot = math_utils.normalize(rot).to(env.device).expand(env.num_envs, 4).contiguous()
        self._offset_pos = torch.tensor([offset.pos], dtype=torch.float32, device=env.device)
        body_name = self._asset.body_names[self._body_id]
        print(
            f"[INFO] {self._camera.cfg.prim_path}: pose refresh from '{body_name}' "
            f"{'on' if self.refresh_pose else 'off'} (physics {type(env.cfg.sim.physics).__name__}, "
            f"renderer {renderer_type})"
        )

    def __call__(
        self,
        env: "ManagerBasedEnv",
        sensor_cfg: SceneEntityCfg = _DEFAULT_CAMERA_CFG,
        data_type: str = "distance_to_image_plane",
        convert_perspective_to_orthogonal: bool = False,
        normalize: bool = True,
        invalid_value: float = 0.0,
        max_depth: float | None = None,
        tanh_scale: float | None = None,
        channel_first: bool = False,
        frame_stack: int = 1,
        asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    ) -> torch.Tensor:
        """Move the camera to its link if needed, then return the image."""
        if self.refresh_pose:
            link_pose = self._asset.data.body_link_pose_w.torch[:, self._body_id]
            link_quat = link_pose[:, 3:7]
            pos = link_pose[:, :3] + math_utils.quat_apply(link_quat, self._offset_pos)
            self._camera.set_world_poses(pos, math_utils.quat_mul(link_quat, self._offset_rot), convention="opengl")
        return super().__call__(
            env,
            sensor_cfg,
            data_type,
            convert_perspective_to_orthogonal,
            normalize,
            invalid_value,
            max_depth,
            tanh_scale,
            channel_first,
            frame_stack,
        )


@configclass
class CustomQuadDepthSceneCfg(MySceneCfg):
    """The scene of the velocity task with the depth camera on the trunk."""

    depth_camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/trunk/depth_camera",
        # 0 renders once per policy step, when the observation is read. With a period, rounding of the time stamps
        # skips images after about 16 s.
        update_period=0.0,
        update_latest_camera_pose=True,
        offset=CameraCfg.OffsetCfg(pos=DEPTH_CAMERA_POS, rot=DEPTH_CAMERA_ROT, convention="opengl"),
        data_types=["distance_to_camera"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=18.14756,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.01, DEPTH_MAX_RANGE),
        ),
        width=DEPTH_CAMERA_WIDTH,
        height=DEPTH_CAMERA_HEIGHT,
        renderer_cfg=DepthCameraRendererCfg(),
    )


@configclass
class CustomQuadDepthObservationsCfg(ObservationsCfg):
    """The velocity observations, the depth image for the actor and the height scan for the critic."""

    @configclass
    class DepthCfg(ObsGroup):
        """The depth image, ``(N, 1, H, W)`` in [0, 1]."""

        depth_image = ObsTerm(
            func=body_mounted_image_depth,
            params={
                "sensor_cfg": SceneEntityCfg("depth_camera"),
                "data_type": "distance_to_camera",
                "normalize": True,
                "max_depth": DEPTH_MAX_RANGE,
                "invalid_value": DEPTH_MAX_RANGE,
                "channel_first": True,
                "asset_cfg": SceneEntityCfg("robot", body_names="trunk"),
            },
            noise=Unoise(n_min=-0.005, n_max=0.005),  # 2 cm
            clip=(0.0, 1.0),
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        """The height scan without noise."""

        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    depth: DepthCfg = DepthCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class CustomQuadRoughDepthEnvCfg(CustomQuadRoughEnvCfg):
    """The rough task with a depth camera."""

    scene: CustomQuadDepthSceneCfg = CustomQuadDepthSceneCfg(num_envs=DEPTH_NUM_ENVS, env_spacing=2.5)
    observations: CustomQuadDepthObservationsCfg = CustomQuadDepthObservationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations.policy.height_scan = None
