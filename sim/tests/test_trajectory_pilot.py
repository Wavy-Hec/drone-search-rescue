"""Missions flown by a trajectory-tracking policy: the two tasks, the carrot as its reference and the terrain seed."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from _task_cfgs import GROUP_SETTINGS, active, parse, parse_agent

torch = pytest.importorskip("torch")
pytest.importorskip("isaaclab_tasks")

SURVEY = "DroneLab-Survey-ARL-Robot-1-v0"
SAR = "DroneLab-SAR-ARL-Robot-1-v0"
SURVEY_TRAJECTORY = "DroneLab-Survey-Trajectory-ARL-Robot-1-v0"
SAR_TRAJECTORY = "DroneLab-SAR-Trajectory-ARL-Robot-1-v0"
TRAINING = "DroneLab-TrackTrajectory-ARL-Robot-1-v0"

REFERENCE_TERMS = ["reference_error", "velocity_error", "lookahead"]
POLICY_TERMS = [*REFERENCE_TERMS, "base_orientation", "base_lin_vel", "base_ang_vel", "last_action"]

trajectory_tasks = pytest.mark.parametrize("task", [SURVEY_TRAJECTORY, SAR_TRAJECTORY])


@trajectory_tasks
def test_policy_observations_are_the_training_tasks(task):
    cfg, train = parse(task), parse(TRAINING).observations.policy
    pol = cfg.observations.policy
    assert active(pol) == active(train) == POLICY_TERMS
    for name in POLICY_TERMS:
        ours, theirs = getattr(pol, name), getattr(train, name)
        assert ours.func is theirs.func and ours.scale == theirs.scale and ours.clip == theirs.clip, name
        expected = dict(theirs.params)
        if name in REFERENCE_TERMS:
            expected["command_name"] = "survey_target"
        assert ours.params == expected, name
        assert ours.noise is None, name
    assert pol.enable_corruption is False
    for key in GROUP_SETTINGS - {"enable_corruption"}:
        assert getattr(pol, key, None) == getattr(train, key, None), key
    assert active(cfg.observations) == ["policy"]
    assert type(cfg.commands.survey_target).__name__ == "SurveyCarrotCommandCfg"


def test_the_training_task_keeps_its_own_observations():
    parse(SURVEY_TRAJECTORY)  # derives its observations from the training task
    train = parse(TRAINING).observations.policy
    assert [getattr(train, name).params["clip"] for name in REFERENCE_TERMS] == [2.0, 3.0, 3.0]
    assert all(getattr(train, name).params["command_name"] == "reference" for name in REFERENCE_TERMS)
    assert train.enable_corruption is True and train.reference_error.noise is not None


@trajectory_tasks
def test_actions_and_timing_are_the_training_tasks(task):
    cfg, train = parse(task), parse(TRAINING)
    a, b = cfg.actions.thrust_command, train.actions.thrust_command
    assert (a.scale, a.offset, a.clip) == (b.scale, b.offset, b.clip)
    assert (cfg.sim.dt, cfg.decimation) == (train.sim.dt, train.decimation) == (0.01, 10)
    assert cfg.scene.robot.spawn.usd_path == train.scene.robot.spawn.usd_path
    assert cfg.scene.robot.actuators["thrusters"].to_dict() == train.scene.robot.actuators["thrusters"].to_dict()


@trajectory_tasks
def test_agent_config_is_the_trajectory_tasks(task):
    agent = parse_agent(task)
    assert agent.experiment_name == "drone_lab_track_trajectory"
    assert agent.actor.hidden_dims == [256, 128, 64] and agent.actor.obs_normalization is True


def test_trajectory_tasks_are_the_default_tasks_with_a_wider_smoother_carrot():
    from drone_lab.tasks.sar.config.arl_robot_1.sar_env_cfg import SarEnvCfg
    from drone_lab.tasks.survey.config.arl_robot_1.survey_env_cfg import SurveyEnvCfg

    for task, base_task, base_class in ((SURVEY_TRAJECTORY, SURVEY, SurveyEnvCfg), (SAR_TRAJECTORY, SAR, SarEnvCfg)):
        cfg, base = parse(task), parse(base_task)
        assert isinstance(cfg, base_class), task
        expected = base.commands.survey_target.to_dict() | {"max_accel": 1.0, "max_lead": 1.5, "slow_lead": 1.0}
        assert cfg.commands.survey_target.to_dict() == expected, task
        assert cfg.events.to_dict() == base.events.to_dict(), task
        assert cfg.terminations.to_dict() == base.terminations.to_dict(), task
        assert cfg.scene.to_dict() == base.scene.to_dict(), task
    assert not isinstance(parse(SURVEY_TRAJECTORY), SarEnvCfg)


@pytest.mark.parametrize("task", [SURVEY, SAR])
def test_default_tasks_keep_their_carrot_and_their_observations(task):
    cfg = parse(task)
    carrot = cfg.commands.survey_target
    assert carrot.max_accel is None
    assert (carrot.speed, carrot.max_lead, carrot.slow_lead) == (1.0, 1.0, 0.7)
    assert tuple(carrot.lookahead_times) == (0.5, 1.0)
    expected = ["base_link_position", "base_orientation", "base_lin_vel", "base_ang_vel", "last_action"]
    assert active(cfg.observations.policy) == expected


def _command(num_envs: int = 1, **settings):
    """The real carrot command on a 100 m line along +x at z = 5 m, and a stand-in env whose drone the test moves."""
    from drone_lab.tasks.survey.mdp import SurveyCarrotCommandCfg, commands

    data = SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 5.0]]).repeat(num_envs, 1)),
        root_lin_vel_w=SimpleNamespace(torch=torch.zeros(num_envs, 3)),
    )
    robot = SimpleNamespace(data=data)
    markers = SimpleNamespace(clear_debug_vis_callback=lambda term: None)
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        step_dt=0.1,
        scene={"robot": robot},
        sim=SimpleNamespace(vis_marker_registry=markers),
    )
    cfg = SurveyCarrotCommandCfg(
        pattern="waypoints",
        waypoints=[[0.0, 0.0, 5.0], [100.0, 0.0, 5.0]],
        multi_env_mode="copy",
        area=(-10.0, 10.0, -10.0, 10.0),
        **settings,
    )
    with mock.patch.object(commands, "terrain_mesh_from_stage", return_value=None):  # flat ground at z = 0
        term = commands.SurveyCarrotCommand(cfg, env)
    env.command_manager = SimpleNamespace(get_term={"survey_target": term}.__getitem__)
    return term, env, robot


def test_default_carrot_moves_exactly_as_advance_carrot_does():
    from drone_lab.carrot import advance_carrot

    term, env, robot = _command(speed=1.2)
    assert term.cfg.max_accel is None
    s = torch.zeros(1)
    drone = torch.tensor([[0.0, 0.0, 5.0]])
    for step in range(40):
        if step < 25:  # 0.3 m behind the carrot, then it stops and the carrot has to wait
            drone = term.carrot_w - torch.tensor([[0.3, 0.0, 0.0]])
        robot.data.root_pos_w.torch = drone
        s, carrot, gate = advance_carrot(s, term.path_points, term.path_arclength, drone, 1.2, 0.1, 1.0, 0.7)
        term.compute(env.step_dt)
        assert torch.equal(term.s, s) and torch.equal(term.carrot_w, carrot) and torch.equal(term.gate, gate), step
        if step == 24:  # 25 steps at 1.2 m/s
            assert torch.allclose(term.s, torch.tensor([3.0]), atol=1e-4)
            assert term.ref_pos_w is term.carrot_w
            assert torch.allclose(term.ref_vel_w, torch.tensor([[1.2, 0.0, 0.0]]), atol=1e-3)
            ahead = term.carrot_w.unsqueeze(1) + torch.tensor([[[0.6, 0.0, 0.0], [1.2, 0.0, 0.0]]])
            assert torch.allclose(term.lookahead_w, ahead, atol=1e-3)
    # it waits 1 m ahead of the drone, and the look-ahead points lie on it
    assert float(term.gate) < 0.05 and float(torch.linalg.norm(term.carrot_w - drone)) <= 1.0 + 1e-5
    assert float(term.ref_vel_w.abs().max()) < 0.05
    assert torch.allclose(term.lookahead_w, term.carrot_w.unsqueeze(1).expand(-1, 2, -1), atol=0.05)


def test_max_accel_ramps_the_carrot_speed():
    term, env, robot = _command(speed=1.5, max_accel=1.0)

    def step():
        robot.data.root_pos_w.torch = term.carrot_w.clone()
        term.compute(env.step_dt)

    assert float(term.speed) == 0.0
    for k in range(1, 21):
        step()
        speed = min(0.1 * k, 1.5)
        assert abs(float(term.speed) - speed) < 1e-5, k
        assert torch.allclose(term.ref_vel_w, torch.tensor([[speed, 0.0, 0.0]]), atol=1e-3), k
    # 0.1 s x (0.1 + 0.2 + ... + 1.5) m/s + 5 steps at 1.5 m/s
    assert abs(float(term.s) - (1.2 + 0.75)) < 1e-4
    term.cfg.speed = 0.3  # the mission slows the carrot down: it brakes at the same rate
    for k in range(1, 21):
        step()
        assert abs(float(term.speed) - max(1.5 - 0.1 * k, 0.3)) < 1e-5, k
    # 0.1 s x (1.4 + 1.3 + ... + 0.3) m/s + 8 steps at 0.3 m/s
    assert abs(float(term.s) - (1.95 + 1.02 + 0.24)) < 1e-4


def test_after_waiting_for_the_drone_the_carrot_speeds_up_by_max_accel():
    term, env, robot = _command(speed=1.5, max_accel=1.0, max_lead=1.5, slow_lead=1.0)
    behind = torch.tensor([[0.2, 0.0, 0.0]])
    speeds = []
    for step in range(90):
        if step < 30 or step >= 50:  # it hovers for 2 s in between, and the carrot has to wait
            robot.data.root_pos_w.torch = term.carrot_w - behind
        term.compute(env.step_dt)
        speeds.append(float(term.ref_vel_w[0, 0]))
    assert max(speeds[45:50]) < 0.05
    assert abs(float(term.speed) - speeds[-1]) < 1e-5
    rises = np.diff(speeds)
    assert max(rises) <= 0.1 + 1e-5  # max_accel * dt, also after the wait
    assert abs(speeds[-1] - 1.5) < 1e-3


def test_reset_restarts_the_speed_and_the_reference_of_that_env_only():
    term, env, robot = _command(num_envs=2, speed=1.5, max_accel=1.0)
    for _ in range(20):
        robot.data.root_pos_w.torch = term.carrot_w.clone()
        term.compute(env.step_dt)
    assert torch.allclose(term.speed, torch.tensor([1.5, 1.5]))
    term.reset(torch.tensor([0]))
    start = torch.tensor([0.0, 0.0, 5.0])
    assert float(term.s[0]) == 0.0 and float(term.speed[0]) == 0.0
    assert torch.equal(term.ref_pos_w[0], start) and torch.equal(term.ref_vel_w[0], torch.zeros(3))
    assert torch.equal(term.lookahead_w[0], start.expand(2, 3))
    # env 1 flies on
    assert abs(float(term.s[1]) - 1.95) < 1e-4 and abs(float(term.speed[1]) - 1.5) < 1e-6
    assert torch.allclose(term.ref_vel_w[1], torch.tensor([1.5, 0.0, 0.0]), atol=1e-3)
    robot.data.root_pos_w.torch = term.carrot_w.clone()
    term.compute(env.step_dt)
    assert torch.allclose(term.speed, torch.tensor([0.1, 1.5]), atol=1e-6)


def test_trajectory_observations_read_the_survey_carrot():
    pol = parse(SURVEY_TRAJECTORY).observations.policy
    term, env, robot = _command(speed=1.0)
    for _ in range(10):
        robot.data.root_pos_w.torch = term.carrot_w - torch.tensor([[0.3, 0.0, 0.0]])
        term.compute(env.step_dt)
    # the carrot flies 1 m/s along +x, the drone is 0.3 m behind and 0.2 m below it
    robot.data.root_pos_w.torch = term.carrot_w - torch.tensor([[0.3, 0.0, 0.2]])
    robot.data.root_lin_vel_w.torch = torch.tensor([[0.8, 0.0, 0.1]])
    obs = [getattr(pol, name).func(env, **getattr(pol, name).params) for name in REFERENCE_TERMS]
    assert torch.allclose(obs[0], torch.tensor([[-0.3, 0.0, -0.2]]), atol=1e-3)  # drone - reference
    assert torch.allclose(obs[1], torch.tensor([[-0.2, 0.0, 0.1]]), atol=1e-3)
    # the reference 0.5 m and 1 m further, seen from the drone
    assert torch.allclose(obs[2], torch.tensor([[0.8, 0.0, 0.2, 1.3, 0.0, 0.2]]), atol=1e-3)


def test_pilot_tasks():
    from drone_lab.sar.mission import PILOT_TASKS

    assert PILOT_TASKS == {"hover": SAR, "trajectory": SAR_TRAJECTORY}


def test_terrain_seed_builds_and_dresses_another_site():
    """The steps of ``scripts/sar_mission.py --terrain_seed``."""
    from isaaclab.utils import clone

    from drone_lab.sar.mission import PILOT_TASKS, plan_mission, set_terrain_seed
    from drone_lab.sar.scenario import TerrainSite
    from drone_lab.sar.scene import scenario_for
    from drone_lab.terrain import SURVEY_TERRAIN_CFG

    spacing, altitude = 5.0, 4.0
    grid = np.arange(-19.5, 20.0, 1.0)
    grid = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    heights, flight_z = {}, {}
    for seed in (1, 3):
        cfg = parse(PILOT_TASKS["trajectory"], "physics=isaacsim_physx", "env.scene.sar_site.spawn.seed=0")
        assert cfg.scene.terrain.terrain_generator.seed == 17
        # a site with its own copy of the generator settings must end up on the scene's one as well
        cfg.scene.sar_site.spawn.terrain_generator = clone(cfg.scene.terrain.terrain_generator)
        set_terrain_seed(cfg, seed)
        assert cfg.scene.terrain.terrain_generator.seed == seed
        assert cfg.scene.sar_site.spawn.terrain_generator is cfg.scene.terrain.terrain_generator
        assert SURVEY_TERRAIN_CFG.seed == 17  # the shared default is not touched

        built = TerrainSite(cfg.scene.terrain.terrain_generator)  # the terrain the simulator imports
        scenario = scenario_for(cfg.scene.sar_site.spawn)
        in_area = [o for o in scenario.objects if o.in_area]
        assert len(in_area) >= 20, seed
        for o in in_area:  # every object stands on that terrain
            ground = built.height(o.center[0], o.center[1])
            assert abs(o.ground_z - ground) <= o.ground_spread + 0.01, (seed, o.name, o.ground_z, ground)

        pad = next(o for o in scenario.objects if o.category == "landing_pad")
        home = (float(pad.center[0]), float(pad.center[1]), float(pad.aabb_max[2]))
        terrain_z = built.terrain_z_range(inset=-(0.5 * spacing + 0.5))
        plan = plan_mission(scenario.area, home, terrain_z[1] + altitude, spacing)
        first, last = plan.survey_waypoints
        survey = plan.waypoints[first : last + 1]
        assert float(np.min(survey[:, 2] - built.heights(survey[:, :2]))) >= altitude - 1e-6, seed
        np.testing.assert_allclose(plan.waypoints[0], [home[0], home[1], home[2] + 0.5])
        heights[seed], flight_z[seed] = built.heights(grid), plan.flight_z

    assert float(np.mean(np.abs(heights[1] - heights[3]))) > 0.3
    assert abs(flight_z[1] - flight_z[3]) > 0.05
