# Copyright (c) 2026 Hector Lugo
# SPDX-License-Identifier: MIT

"""The scripts for the robot files, the depth camera and the evaluation."""

import math
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import depth_camera_study as study
import eval_policy


def test_depth_camera_geometry() -> None:
    """Camera rotation, pixel rays and the cut of a ray with a triangle."""
    for pitch in (0.0, 30.0, 50.0, 60.0):
        rot = study.quat_to_matrix(study.pitch_down_quat(pitch))
        # an OpenGL camera looks along -z, with +x to the right of the image
        forward = rot @ np.array([0.0, 0.0, -1.0])
        assert forward == pytest.approx([math.cos(math.radians(pitch)), 0.0, -math.sin(math.radians(pitch))])
        assert rot @ np.array([1.0, 0.0, 0.0]) == pytest.approx([0.0, -1.0, 0.0])
    assert study.pitch_down_quat(50.0) == pytest.approx(study.MOUNT_2X[1], abs=2e-4)

    width, height, focal, aperture = 64, 48, 18.14756, 20.955
    _, dirs = study.camera_rays((0.0, 0.0, 0.0), study.pitch_down_quat(0.0), width, height, focal, aperture)
    assert dirs.shape == (width * height, 3) and np.linalg.norm(dirs, axis=1) == pytest.approx(1.0)
    row = dirs[(height // 2) * width : (height // 2 + 1) * width]
    edge_angle = math.degrees(math.acos(float(row[0] @ row[-1])))
    half_fov = math.atan(aperture / 2 / focal)
    expected = 2 * math.degrees(math.atan((width / 2 - 0.5) / (width / 2) * math.tan(half_fov)))  # pixel centres
    assert math.degrees(2 * half_fov) == pytest.approx(60.0, abs=0.01)
    assert edge_angle == pytest.approx(expected, abs=0.05)

    # one ray through a triangle and one beside it
    triangle = np.array([[[1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 0.0, 1.0]]], dtype=np.float32)
    rays = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert study._ray_triangles(np.zeros(3), rays, triangle).tolist() == [pytest.approx(1.0), math.inf]


def test_depth_camera_does_not_see_the_robot(require_file: Callable[[Path], Path]) -> None:
    """The task's camera sees only ground, the first one on its mast saw the robot."""
    pytest.importorskip("pxr")
    pytest.importorskip("isaaclab_tasks")
    camera, usd_path, joint_pos = study.configured_setup()
    triangles, standing_height = study.posed_robot_triangles(str(require_file(Path(usd_path))), joint_pos)
    assert standing_height == pytest.approx(0.452, abs=0.005)
    spawn = camera.spawn
    results = {}
    for name, (pos, rot) in {"configured": (camera.offset.pos, camera.offset.rot), "2.x": study.MOUNT_2X}.items():
        origin, dirs = study.camera_rays(
            pos,
            rot,
            camera.width,
            camera.height,
            spawn.focal_length,
            spawn.horizontal_aperture,
            spawn.vertical_aperture,
        )
        for kind in study.GEOMETRY_KINDS:
            results[name, kind] = study.study_mount(
                origin, dirs, triangles, kind, standing_height, spawn.clipping_range[1]
            )
    for kind in study.GEOMETRY_KINDS:
        configured = results["configured", kind]
        assert configured["robot_pct"] == 0.0, kind
        assert configured["nearest_ground_centre"] < 0.7 and configured["beyond_far_clip_pct"] == 0.0
        assert results["2.x", kind]["robot_pct"] > 25.0


def _episode(**overrides: object) -> dict:
    """The record of an episode without a fall."""
    record = {
        "length_s": 20.0,
        "base_contact": False,
        "time_out": True,
        "tilt_gt_60deg": False,
        "lean_deg": 2.0,
        "lin_err": 0.2,
        "ang_err": 0.1,
        "cmd_speed": 0.8,
        "speed": 0.7,
        "base_height": 0.65,
        "foot_contact_frac": 0.0,
        "calf_contact_frac": 0.5,
        "alive_steps": 1000,
        "reward_sum": {"track_lin_vel_xy_exp": 30.0, "lin_vel_z_l2": -1.0},
        "joint_pos_mean_deg": {"hip": 2.0, "thigh": -15.0, "calf": 42.0},
        "action_abs_mean": 2.5,
        "bc_trunk": False,
        "bc_thigh": False,
        "min_base_height": 0.5,
    }
    return record | overrides


def test_eval_summary() -> None:
    """Three good episodes and a fall after 5 s."""
    records = [
        _episode(),
        _episode(),
        _episode(),
        _episode(
            length_s=5.0,
            base_contact=True,
            time_out=False,
            tilt_gt_60deg=True,
            lean_deg=54.0,
            lin_err=0.6,
            alive_steps=250,
            reward_sum={"track_lin_vel_xy_exp": 5.0, "lin_vel_z_l2": -2.0},
            bc_thigh=True,
            min_base_height=0.1,
        ),
    ]
    terms = ["track_lin_vel_xy_exp", "lin_vel_z_l2"]
    summary = eval_policy.summarize(records, terms, max_episode_length_s=20.0)
    assert summary["episodes"] == 4
    assert summary["frac_base_contact"] == summary["frac_tilt_gt_60deg"] == summary["frac_bc_thigh"] == 0.25
    assert summary["frac_time_out"] == 0.75 and summary["frac_short_lt_5s"] == 0.0
    assert summary["mean_episode_length_s"] == pytest.approx(16.25)
    # these are means over steps, so the short episode counts a quarter of a full one
    assert summary["lin_vel_err_mps"] == pytest.approx((3 * 1000 * 0.2 + 250 * 0.6) / 3250)
    assert summary["lean_deg"] == pytest.approx((3 * 1000 * 2.0 + 250 * 54.0) / 3250)
    # episode sum / 20 s, averaged over episodes
    rewards = summary["episode_reward_per_term"]
    assert rewards == pytest.approx({"track_lin_vel_xy_exp": 1.1875, "lin_vel_z_l2": -0.0625})
    assert summary["episode_reward_total"] == pytest.approx(1.125)
    assert summary["median_min_base_height_m"] == 0.5
    assert eval_policy.summarize([], terms, max_episode_length_s=20.0) == {"episodes": 0}


def test_newton_asset(require_file: Callable[[Path], Path]) -> None:
    """Newton finds a collider for every body, and nothing but the colliders changed."""
    pytest.importorskip("pxr")
    pytest.importorskip("newton")
    import make_newton_asset as asset

    for path in (asset.ROBOT_USD, asset.NEWTON_USD, asset.PHYSICS_LAYER, asset.NEWTON_PHYSICS_LAYER):
        require_file(path)
    # in a process of its own, where Newton does not see the GPU
    out = subprocess.run(
        [sys.executable, asset.__file__, "--check", "--newton"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "robot.usd: 0 collision shapes" in out.stdout
    assert "robot_newton.usd: 17 collision shapes on 17 bodies" in out.stdout


def test_feet_asset(require_file: Callable[[Path], Path], tmp_path: Path) -> None:
    """The feet stick out of the calves, and nothing changed but the foot colliders and the friction in the joints."""
    pytest.importorskip("pxr")
    pytest.importorskip("scipy")
    import make_feet_asset as asset

    for path in (asset.ROBOT_USD, asset.FEET_USD, asset.FEET_PHYSICS_LAYER):
        require_file(path)
    # the files in the repository are what the script writes
    written = asset.write_layers(out_dir=tmp_path)
    assert [p.read_text() for p in written] == [asset.FEET_PHYSICS_LAYER.read_text(), asset.FEET_USD.read_text()]
    assert asset.composition_problems() == ([], 310)

    measured = asset.measure()
    for leg in asset.LEGS:
        foot = measured["hull"][leg]
        assert foot["old_foot_inside"] == foot["old_foot_vertices"] == 27072
        assert foot["old_foot_min_depth_m"] == pytest.approx(0.0061, abs=5e-5)
        assert foot["hull_min_reach_m"] == pytest.approx(0.0211, abs=5e-5)
        assert foot["radius_m"] == asset.DEFAULT_RADIUS == 0.045
        assert foot["cone_max_reach_m"] == pytest.approx(0.0371, abs=5e-5) and foot["cone_min_margin_m"] >= 0.0078
        assert foot["margin_positive_up_to_deg"] > asset.CONE_DEG
    poses = measured["poses"]
    assert poses["default_feet_lowest"] and min(poses["default_leg_clearance_m"].values()) >= asset.MIN_MARGIN
    assert poses["standing_height_m"] == pytest.approx(0.460, abs=5e-4)
    assert poses["standing_height_old_m"] == pytest.approx(0.452, abs=5e-4)
    assert poses["sweep_within_ok"] == poses["sweep_within"] > 15000 and poses["sweep_worst_margin_m"] > 0.0078
    assert asset.check() == 0


def test_no_hidden_friction_in_the_joints(require_file: Callable[[Path], Path]) -> None:
    """Isaac Lab's ``friction=0.0`` does not reach the old kind of friction that ``robot.usd`` sets."""
    pytest.importorskip("pxr")
    from robot_usd import ASSET_DIR, open_stage

    def friction(name: str) -> list[float]:
        stage = open_stage(require_file(ASSET_DIR / name))
        joints = stage.GetPrimAtPath("/quadruped_robot/joints").GetChildren()
        values = [joint.GetAttribute("physxJoint:jointFriction").Get() for joint in joints]
        return [value for value in values if value is not None]  # the fixed feet have none

    assert friction("robot.usd") == pytest.approx([0.1] * 12)
    assert friction("robot_feet.usd") == [0.0] * 12


@pytest.mark.parametrize("name", ["robot.usd", "robot_feet.usd"])
def test_joint_order_is_the_one_the_policies_expect(name: str, require_file: Callable[[Path], Path]) -> None:
    """Hips, thighs, calves: the order Isaac Sim PhysX derives from the file."""
    pytest.importorskip("pxr")
    from robot_usd import ASSET_DIR, Robot

    order = [joint.name for joint in Robot(require_file(ASSET_DIR / name)).joints if joint.axis is not None]
    assert order == [f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
