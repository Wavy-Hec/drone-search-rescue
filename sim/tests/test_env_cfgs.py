"""The settings of the drone tasks, and that they fit the policies that fly them."""

from __future__ import annotations

import pytest

from _task_cfgs import active, parse, parse_agent

SURVEY = "DroneLab-Survey-ARL-Robot-1-v0"
TRACKING = "DroneLab-TrackTrajectory-ARL-Robot-1-v0"
BUILTIN = "IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1"


def test_survey_policy_observations_match_training():
    cfg, base = parse(SURVEY), parse(BUILTIN)
    pol, bpol = cfg.observations.policy, base.observations.policy
    names = ["base_link_position", "base_orientation", "base_lin_vel", "base_ang_vel", "last_action"]
    assert active(pol) == active(bpol) == names
    for name in names[1:]:
        t, b = getattr(pol, name), getattr(bpol, name)
        assert t.func is b.func and t.params == b.params and t.scale == b.scale and t.clip == b.clip, name
    from drone_lab.tasks.survey.mdp import position_relative_to_target

    assert pol.base_link_position.func is position_relative_to_target
    assert pol.base_link_position.params["max_offset"] <= 1.0
    assert pol.enable_corruption is False and bpol.enable_corruption is False
    assert all(getattr(pol, name).noise is None for name in names)
    assert pol.concatenate_terms and bpol.concatenate_terms
    assert active(cfg.observations) == ["policy"]  # no other group that could reach the network


def test_survey_actions_and_timing_match_training():
    cfg, base = parse(SURVEY), parse(BUILTIN)
    a, b = cfg.actions.thrust_command, base.actions.thrust_command
    assert (a.scale, a.offset, a.clip) == (b.scale, b.offset, b.clip)
    assert (cfg.sim.dt, cfg.decimation) == (base.sim.dt, base.decimation) == (0.01, 10)
    assert cfg.scene.robot.spawn.usd_path == base.scene.robot.spawn.usd_path
    assert cfg.scene.robot.actuators["thrusters"].dt == cfg.sim.dt


def test_survey_mission_settings():
    cfg = parse(SURVEY)
    assert cfg.scene.num_envs == 1 and cfg.episode_length_s >= 600.0
    assert cfg.terminations.time_out is None
    assert {"crash", "collision", "flipped"} <= set(active(cfg.terminations))
    assert cfg.terminations.survey_complete.time_out is True
    assert cfg.events.reset_base.mode == "reset"
    assert cfg.scene.terrain.terrain_type == "generator" and cfg.scene.terrain.terrain_generator.num_rows == 4
    scanner = cfg.scene.mapping_scanner
    assert scanner.mesh_prim_paths == ["/World/ground"] and scanner.prim_path.endswith("/Robot/base_link")
    assert type(scanner.pattern_cfg).__name__ == "GridPatternCfg" and scanner.pattern_cfg.resolution == 0.25
    cmd = cfg.commands.survey_target
    assert cmd.pattern == "lawnmower" and cmd.max_lead <= 1.0 and cmd.resampling_time_range[0] >= 1e6


def test_physics_presets_and_overrides():
    cfg = parse(SURVEY, "physics=isaacsim_physx")
    assert type(cfg.sim.physics).__name__ == "PhysxCfg" and cfg.sim.physics.gpu_max_rigid_patch_count == 10 * 2**15
    with pytest.raises(ValueError, match="newton_mjwarp"):
        parse(SURVEY, "physics=newton_mjwarp")
    # without presets, as in the built-in task, any choice of engine is an error
    with pytest.raises(ValueError, match="did not match a selectable preset"):
        parse(BUILTIN, "physics=isaacsim_physx")
    cfg = parse(SURVEY, "env.commands.survey_target.speed=1.7", "env.commands.survey_target.pattern=spiral")
    assert cfg.commands.survey_target.speed == 1.7 and cfg.commands.survey_target.pattern == "spiral"


def test_agent_cfg_loads_builtin_checkpoints():
    ours, base = parse_agent(SURVEY), parse_agent(BUILTIN)
    assert ours.experiment_name == base.experiment_name
    for model in ("actor", "critic"):
        a, b = getattr(ours, model), getattr(base, model)
        assert (a.hidden_dims, a.activation, a.obs_normalization) == (b.hidden_dims, b.activation, b.obs_normalization)


def test_track_trajectory_cfg():
    cfg = parse(TRACKING)
    names = active(cfg.observations.policy)
    assert names[0] == "reference_error" and "last_action" in names
    assert cfg.terminations.time_out is not None
    assert parse_agent(TRACKING).experiment_name == "drone_lab_track_trajectory"
