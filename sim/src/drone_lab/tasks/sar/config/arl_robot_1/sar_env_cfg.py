"""The survey task over a disaster site with people, vehicles and debris, and a camera under the drone.

Only the scene differs from the survey task. The policy sees the same 17 inputs and never the camera image.
"""

from __future__ import annotations

from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from drone_lab.sar.camera import SAR_CAMERA
from drone_lab.sar.scene import SarSiteCfg, sar_camera_cfg, sky_light_cfg, sun_light_cfg
from drone_lab.tasks.survey.config.arl_robot_1.survey_env_cfg import SurveyEnvCfg, SurveySceneCfg


@configclass
class SarSceneCfg(SurveySceneCfg):
    """Survey scene with the site, its lights and the camera."""

    sky_light = sky_light_cfg(intensity=800.0)
    # in line with the sun in the sky image, otherwise every object casts two shadows
    sun_light = sun_light_cfg(intensity=2000.0, elevation_deg=43.0, azimuth_deg=136.0)

    sar_site = AssetBaseCfg(prim_path="/World/sar", spawn=SarSiteCfg(seed=0))

    sar_camera: CameraCfg = sar_camera_cfg(SAR_CAMERA)

    # fixed cameras for the renders of scripts/sar_preview.py
    overview_camera: CameraCfg | None = None
    topdown_camera: CameraCfg | None = None


@configclass
class SarEnvCfg(SurveyEnvCfg):
    """Survey flight over the disaster site."""

    scene: SarSceneCfg = SarSceneCfg(num_envs=1, env_spacing=2.0)

    def __post_init__(self):
        super().__post_init__()
        # the objects stand on the terrain of the scene, and the trees stay below the drone
        site = self.scene.sar_site.spawn
        site.terrain_generator = self.scene.terrain.terrain_generator
        site.terrain_prim_path = self.scene.terrain.prim_path
        site.survey_clearance = self.commands.survey_target.altitude
        site.survey_spacing = self.commands.survey_target.spacing
        self.scene.sar_camera.update_period = 0.0  # a new image every policy step
