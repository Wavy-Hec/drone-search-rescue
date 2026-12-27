"""The SAR task: its config, the camera, the assets and the asset cache (needs Isaac Lab, no simulator)."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from _sar_site import sar_scenario, terrain_site
from drone_lab.sar import asset_cache
from drone_lab.sar.assets import ASSETS, GROUND_MATERIALS, SEMANTIC_TYPE, UNLABELED, asset_root, assets_of
from drone_lab.sar.camera import SAR_CAMERA, quat_xyzw_to_matrix, world_to_pixel

SAR = "DroneLab-SAR-ARL-Robot-1-v0"
SURVEY = "DroneLab-Survey-ARL-Robot-1-v0"
_GROUP_SETTINGS = {
    "concatenate_terms",
    "concatenate_dim",
    "enable_corruption",
    "history_length",
    "flatten_history_dim",
    "history_order",
}


def _parse(task: str, overrides=()):
    isaaclab_tasks_utils = pytest.importorskip("isaaclab_tasks.utils")
    import drone_lab.tasks  # noqa: F401 (registers the tasks)

    return isaaclab_tasks_utils.parse_env_cfg(task, device="cpu", overrides=list(overrides))


def _terms(group) -> list[str]:
    return [k for k, v in group.__dict__.items() if k not in _GROUP_SETTINGS and v is not None]


def test_sar_task_registered():
    pytest.importorskip("isaaclab_tasks")
    import gymnasium as gym

    import drone_lab.tasks  # noqa: F401 (registers the tasks)

    spec = gym.spec(SAR)
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["env_cfg_entry_point"] == "drone_lab.tasks.sar.config.arl_robot_1.sar_env_cfg:SarEnvCfg"
    assert spec.kwargs["rsl_rl_cfg_entry_point"] == gym.spec(SURVEY).kwargs["rsl_rl_cfg_entry_point"]


def test_policy_sees_and_does_the_same_as_in_the_survey_task():
    cfg, ref = _parse(SAR), _parse(SURVEY)
    policy, ref_policy = cfg.observations.policy, ref.observations.policy
    assert _terms(policy) == _terms(ref_policy)
    for name in _terms(policy):
        a, b = getattr(policy, name), getattr(ref_policy, name)
        assert a.func is b.func and a.params == b.params and a.scale == b.scale and a.clip == b.clip, name
        assert a.noise is None and b.noise is None, name
    for key in _GROUP_SETTINGS:
        assert getattr(policy, key, None) == getattr(ref_policy, key, None), key
    assert [k for k, v in cfg.observations.__dict__.items() if v is not None] == ["policy"]
    a, b = cfg.actions.thrust_command, ref.actions.thrust_command
    assert (a.scale, a.offset, a.clip) == (b.scale, b.offset, b.clip)
    assert (cfg.sim.dt, cfg.decimation, cfg.sim.render_interval) == (
        ref.sim.dt,
        ref.decimation,
        ref.sim.render_interval,
    )
    assert cfg.commands.survey_target.to_dict() == ref.commands.survey_target.to_dict()
    assert cfg.terminations.to_dict() == ref.terminations.to_dict()
    assert cfg.events.to_dict() == ref.events.to_dict()


def test_scene_has_site_camera_and_lights():
    cfg = _parse(SAR, ["physics=isaacsim_physx"])
    scene = cfg.scene
    site = scene.sar_site
    assert site.prim_path == "/World/sar" and type(site.spawn).__name__ == "SarSiteCfg"
    assert site.spawn.terrain_generator.to_dict() == scene.terrain.terrain_generator.to_dict()
    assert site.spawn.survey_clearance == cfg.commands.survey_target.altitude
    assert type(scene.sun_light.spawn).__name__ == "DistantLightCfg"
    assert scene.sky_light.spawn.texture_file.endswith(".hdr")
    assert scene.overview_camera is None and scene.topdown_camera is None

    cam = scene.sar_camera
    assert cam.prim_path.endswith("/Robot/base_link/sar_camera")
    assert (cam.width, cam.height) == (SAR_CAMERA.width, SAR_CAMERA.height) == (640, 480)
    assert cam.data_types == ["rgb", "distance_to_image_plane", "instance_segmentation"]
    assert cam.renderer_cfg.semantic_filter == f"{SEMANTIC_TYPE}:*"
    assert cam.renderer_cfg.colorize_instance_segmentation is False
    assert cam.renderer_cfg.global_settings.antialiasing_mode == "FXAA"
    assert cam.renderer_cfg.enable_scene_partitioning is False
    assert cam.offset.convention == "ros" and np.allclose(cam.offset.rot, SAR_CAMERA.mount_rot_ros)
    focal_px = cam.spawn.focal_length / cam.spawn.horizontal_aperture * cam.width
    assert abs(focal_px - SAR_CAMERA.focal_px) < 1e-6


def test_site_settings_from_the_command_line():
    def site(*overrides: str):
        return _parse(SAR, overrides).scene.sar_site.spawn

    assert site("env.scene.sar_site.spawn.seed=3").seed == 3
    default = site()
    assert default.people_style == "natural" and default.scenario_cfg().people_style == "natural"
    assert default.scenario_cfg().num_responders == (2, 3)
    tpose = site("env.scene.sar_site.spawn.people_style=tpose")
    assert tpose.people_style == "tpose" and tpose.scenario_cfg().people_style == "tpose"


def test_camera_mount_looks_down_with_nose_up_in_the_image():
    x, y, z, w = SAR_CAMERA.mount_rot_ros
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    assert np.allclose(R @ [0, 0, 1], [0, 0, -1], atol=1e-6)  # the camera looks down
    assert np.allclose(R @ [0, -1, 0], [1, 0, 0], atol=1e-6)  # image up is the drone's nose (+x)
    assert np.allclose(R @ [1, 0, 0], [0, -1, 0], atol=1e-6)  # image right is the drone's right (-y)


def test_isaac_lab_reads_the_camera_mount_the_same_way():
    pytest.importorskip("isaaclab")
    import torch

    from isaaclab.utils.math import convert_camera_frame_orientation_convention

    quat = torch.tensor([SAR_CAMERA.mount_rot_ros], dtype=torch.float32)
    quat = convert_camera_frame_orientation_convention(quat, origin="ros", target="world")[0]
    forward = quat_xyzw_to_matrix(quat.tolist())[:, 0]  # the "world" convention looks along +x
    assert np.allclose(forward, [0, 0, -1], atol=1e-5)


def test_pixel_budget_lying_person_at_survey_altitude():
    """A lying person is at least 20 px wide from the survey height, on the real default site."""
    cam = SAR_CAMERA
    assert abs(cam.hfov_deg - 67.38) < 0.05 and abs(cam.vfov_deg - 53.13) < 0.05
    site = terrain_site()
    zmin, _ = site.terrain_z_range()
    flight_z = site.flight_z(clearance=4.0, spacing=4.0)
    assert abs(flight_z - 7.515) < 0.01
    cam_z = flight_z + cam.mount_pos[2]
    shoulders, thinnest = 0.40, min(a.size[1] for a in assets_of("person"))
    assert cam.pixels(shoulders, cam_z) >= 25 and cam.pixels(thinnest, cam_z) >= 20  # on flat ground
    assert cam.pixels(shoulders, cam_z - zmin) >= 20  # on the lowest ground
    shortest = min(a.size[2] for a in assets_of("person"))
    assert cam.pixels(shortest, cam_z - zmin) >= 80
    assert cam.footprint(4.0 + cam.mount_pos[2])[0] > 4.0  # over the highest point, wider than the line spacing
    for seed in (0, 1, 2):
        for p in sar_scenario(seed).by_category("person"):
            assert cam.pixels(shoulders, cam_z - p.ground_z) >= 20, (seed, p.name, p.ground_z)


def test_assets_units_and_urls():
    assert asset_root().startswith("http")
    for a in ASSETS.values():
        assert a.url.startswith(asset_root() + "/") and a.url.endswith(".usd")
        assert all(lo < hi for lo, hi in zip(a.bbox_min, a.bbox_max, strict=True)), a.key
        in_centimetres = a.path.startswith("NVIDIA/Assets/")
        assert a.meters_per_unit == (0.01 if in_centimetres else 1.0), a.key
    for p in assets_of("person"):
        assert 1.55 < p.size[2] < 1.85 and p.bbox_min[2] == 0.0
    assert len(assets_of("person")) >= 8 and len(assets_of(UNLABELED)) >= 3
    assert all(m.url.endswith(".mdl") for m in GROUND_MATERIALS.values())


@pytest.mark.parametrize("yaw", (0.0, 0.7, -2.0))
def test_projection_and_image_orientation(yaw):
    pytest.importorskip("isaaclab")
    from drone_lab.sar.scene import _matrix_to_quat

    cam = SAR_CAMERA
    K = np.array(cam.intrinsic_matrix())
    R_body = quat_xyzw_to_matrix((0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)))
    R_cam = R_body @ quat_xyzw_to_matrix(cam.mount_rot_ros)
    quat = _matrix_to_quat(R_cam)  # a turn of 180 deg, w = 0
    assert np.allclose(quat_xyzw_to_matrix(quat), R_cam, atol=1e-6)
    pos = np.array([3.0, -4.0, 7.515]) + R_body @ np.array(cam.mount_pos)
    h = pos[2]

    def pixel_on_the_ground(point) -> np.ndarray:
        return world_to_pixel([[point[0], point[1], 0.0]], pos, quat, K)[0][0]

    assert abs(world_to_pixel([[pos[0], pos[1], 0.0]], pos, quat, K)[1][0] - h) < 1e-9
    assert np.allclose(pixel_on_the_ground(pos), [cam.cx, cam.cy], atol=1e-6)
    ahead, right = pos + R_body @ [1.0, 0.0, 0.0], pos + R_body @ [0.0, -1.0, 0.0]
    assert np.allclose(pixel_on_the_ground(ahead), [cam.cx, cam.cy - cam.focal_px / h], atol=1e-6)
    assert np.allclose(pixel_on_the_ground(right), [cam.cx + cam.focal_px / h, cam.cy], atol=1e-6)
    points = np.array([[1.0, 2.0, 0.3], [-2.0, -6.0, 1.7], [4.0, -1.0, -1.2]])
    uv, depth = world_to_pixel(points, pos, quat, K)
    ahead, left, up = ((points - pos) @ R_body).T
    assert np.allclose(depth, -up) and np.allclose(cam.cy - uv[:, 1], cam.focal_px * ahead / depth, atol=1e-6)
    assert np.allclose(cam.cx - uv[:, 0], cam.focal_px * left / depth, atol=1e-6)


def test_look_at_quaternion():
    pytest.importorskip("isaaclab")
    from drone_lab.sar.scene import look_at_quat_ros

    R = quat_xyzw_to_matrix(look_at_quat_ros((0, 0, 75), (0, 0, 0)))  # straight down: north (+y) is up in the image
    assert np.allclose(R[:, 2], [0, 0, -1], atol=1e-9) and np.allclose(R @ [0, -1, 0], [0, 1, 0], atol=1e-9)
    eye, target = np.array([-28.0, -38.0, 26.0]), np.array([1.0, 2.0, 0.0])
    R = quat_xyzw_to_matrix(look_at_quat_ros(eye, target))
    forward = (target - eye) / np.linalg.norm(target - eye)
    assert np.allclose(R[:, 2], forward, atol=1e-9) and R[2, 1] < 0  # down in the image is down in the world
    assert math.isclose(np.linalg.det(R), 1.0, abs_tol=1e-9)


def test_cache_pruning_keeps_layer_copies_that_a_live_process_uses(tmp_path):
    """Old copies go unless this or another process holds them. New copies and plain downloads always stay."""
    cache = str(tmp_path)

    def make_copy(name: str) -> str:
        folder = tmp_path / f"{asset_cache.CACHE_COPY_PREFIX}{name}"
        (folder / "1").mkdir(parents=True)
        (folder / "1" / "asset.usd").touch()
        return str(folder)

    old_unused, mine, theirs, fresh = (make_copy(name) for name in ("old_unused", "mine", "theirs", "fresh"))
    download = tmp_path / "https" / "example.org" / "asset.usd"
    download.parent.mkdir(parents=True)
    download.touch()
    assert asset_cache.hold_cache_copy(cache, os.path.join(mine, "1", "asset.usd"))
    assert not asset_cache.hold_cache_copy(cache, str(download))
    holder = (
        "import fcntl, os, sys\n"
        "fd = os.open(sys.argv[1], os.O_RDONLY | os.O_CREAT)\n"
        "fcntl.flock(fd, fcntl.LOCK_SH)\n"
        "print('held', flush=True)\n"
        "sys.stdin.read()\n"
    )
    command = [sys.executable, "-c", holder, os.path.join(theirs, asset_cache.IN_USE_LOCK)]
    other = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline().strip() == "held"
        seven_hours_ago = time.time() - 7 * 3600.0
        for folder in (old_unused, mine, theirs):
            os.utime(folder, (seven_hours_ago, seven_hours_ago))
        assert asset_cache.prune_cache_copies(cache, max_age_hours=6.0) == 1
        assert not os.path.exists(old_unused) and download.is_file()
        assert all(os.path.isdir(f) for f in (mine, theirs, fresh))
    finally:
        other.stdin.close()
        other.wait(timeout=30)
    assert asset_cache.prune_cache_copies(cache, max_age_hours=6.0) == 1  # the other process has ended
    assert not os.path.exists(theirs) and os.path.isdir(mine) and os.path.isdir(fresh)
    os.close(asset_cache._HELD_COPIES.pop(mine))
    assert asset_cache.prune_cache_copies(cache, max_age_hours=6.0) == 1
    assert not os.path.exists(mine) and os.path.isdir(fresh) and download.is_file()
