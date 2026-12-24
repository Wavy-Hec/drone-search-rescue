"""The robots' own sensing in the simulator (``--replan``, ``--localize``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from drone_lab.teaming.approach import plan_approach
from drone_lab.teaming.onboard import OnboardCfg, OnboardSensing
from drone_lab.teaming.planner import PlanResult
from drone_lab.teaming.plots import plot_sensing
from drone_lab.teaming.replan import PlanFn, ReplanCfg
from drone_lab.teaming.robots import RobotProfile
from drone_lab.teaming.traversability import TraversabilityMap

from .log import log
from .plan import RescuePlan
from .walk_log import WalkLog


def new_route_planner(plan: RescuePlan, cfg: ReplanCfg) -> PlanFn | None:
    """Plans a new route the way the first one was planned, with an approach to the same person.

    None when the first route has none: the replanner then uses A* to the goal.
    """
    if plan.approach_cfg is None:
        return None

    def plan_route(tmap: TraversabilityMap, start_xy: np.ndarray) -> PlanResult:
        return plan_approach(
            tmap,
            start_xy,
            plan.person,
            face_xy=plan.goal.face_xy,
            cfg=plan.approach_cfg,
            max_goal_snap_m=cfg.max_goal_snap_m,
            max_start_snap_m=cfg.max_start_snap_m,
        )

    return plan_route


class WalkSensing:
    """Connects the simulated sensors, :class:`OnboardSensing` and the path-following command ``term``."""

    def __init__(self, cfg: OnboardCfg, plan: RescuePlan, env, term):
        from drone_lab.tasks.rescue.rescue_env_cfg import MAPPING_SENSOR

        self.plan = plan
        self.term = term
        self.onboard = OnboardSensing(
            cfg,
            grid=plan.tmap.grid,
            elevation=plan.site.elevation,
            traversability_cfg=plan.tmap.cfg,
            footprints=plan.tmap.footprints,
            obstacles=plan.site.obstacles,
            route_xy=plan.route.path_xy,
            goal_xy=plan.goal.xy,
            num_robots=env.num_envs,
            step_dt=env.step_dt,
            final_leg_m=plan.final_leg_m,
            plan_fn=new_route_planner(plan, cfg.replanning),
        )
        # the range sensor maps what is around the robot, and matches it against the drone's surface map
        self.mapper = env.scene[MAPPING_SENSOR] if cfg.replan or self.onboard.matching_objects else None
        self.scanner = env.scene["height_scanner"] if cfg.localize == "map" else None
        if cfg.localize is not None:
            self.robot = env.scene["robot"]
            term.pose_source = self._follower_pose
        self._log_start()

    def _follower_pose(self, xy: np.ndarray, yaw: np.ndarray, restarted: np.ndarray):
        """What the path followers steer by; the command calls it every step, after the physics."""
        velocity = self.robot.data.root_lin_vel_w.torch[:, :2].detach().cpu().numpy()
        yaw_rate = self.robot.data.root_ang_vel_w.torch[:, 2].detach().cpu().numpy()
        return self.onboard.follower_pose(xy, yaw, restarted, velocity, yaw_rate)

    def update(self, step: int, t: float, pos: np.ndarray, yaw: np.ndarray, walking: np.ndarray) -> list[int]:
        """Take in the sensor data of this step; returns the robots that got a new route."""
        hits = scan = None
        mapping, matching = self.onboard.due_map(step), self.onboard.due_objects(step)
        if mapping or matching:
            hits = self.mapper.data.ray_hits_w.torch.detach().cpu().numpy()
        if self.onboard.due_scan(step):
            scan = self.scanner.data.ray_hits_w.torch.detach().cpu().numpy()
        if hits is None and scan is None:
            return []
        new_routes = self.onboard.observe(
            t,
            pos[:, :2],
            yaw,
            progress=self.term.progress_s.copy(),
            active=walking,
            map_hits=hits if mapping else None,
            height_scan=scan,
            object_hits=hits if matching else None,
        )
        for robot, route in new_routes.items():
            leg_m = self.onboard.robots[robot].replanner.final_leg_m
            self.term.set_route(robot, route, final_leg_m=leg_m)
            self._log_new_route(robot, t, leg_m)
        if step == 0 and mapping:
            self._log_first_scan(hits[0])
        return list(new_routes)

    def _log_start(self) -> None:
        c, parts = self.onboard.cfg, []
        if c.replan:
            targets = len(self.mapper.cfg.mesh_prim_paths)
            parts.append(
                f"range sensor of {self.mapper.num_rays} rays against {targets} meshes (the terrain and {targets - 1} "
                f"objects), mapped every {c.map_period_s:g} s within {c.map.max_range_m:g} m, obstacles above "
                f"{c.map.obstacle_height_m:g} m, a new route when the next {c.replanning.horizon_m:g} m are blocked"
                + (", ending in an approach to the person" if self.plan.approach_cfg is not None else "")
            )
        if c.localize == "odometry":
            parts.append("pose from odometry alone")
        elif c.localize == "map":
            text = f"pose from odometry, matched against the drone's map every {c.scan_period_s:g} s"
            if self.onboard.matching_objects:
                text += (
                    f" (the height scan, and the hits of a range sensor of {self.mapper.num_rays} rays on what stands "
                    f"more than {c.localizer.objects.min_height_m:g} m above the ground against the surface map's "
                    f"{int(self.plan.site.obstacles.sum())} obstacle cells)"
                )
            parts.append(text)
        log("own sensing: " + "; ".join(parts))

    def _log_first_scan(self, hits: np.ndarray) -> None:
        seen = self.onboard.robots[0].map
        hit = np.isfinite(hits).all(axis=1)
        log(
            f"first scan of robot 0: {int(hit.sum())} of {hit.size} rays hit within the sensor's range; its map: "
            f"{int(seen.seen.sum())} cells seen, {int(seen.robot_obstacles().sum())} with something standing on them"
        )

    def _log_new_route(self, robot: int, t: float, leg_m: float) -> None:
        event = self.onboard.robots[robot].replanner.events[-1]
        ahead = "" if event.blocked_at_m is None else f" {event.blocked_at_m:.1f} m ahead"
        leg = f", ending in a {leg_m:.1f} m leg to a stop next to the person" if leg_m > 0.0 else ""
        log(
            f"robot {robot} planned again at t={t:.1f} s at ({event.xy[0]:.1f}, {event.xy[1]:.1f}): route "
            f"{event.reason}{ahead}; new route {event.length_m:.1f} m{leg}"
        )

    def add_results(self, summary: dict, walk_log: WalkLog) -> None:
        """Add what the robots sensed, up to each one's last row, to the summary of the walk."""
        last_t = [rows[-1].t if rows else None for rows in map(walk_log.rows_of, range(len(walk_log.robots)))]
        for e, results in enumerate(summary["envs"] or []):
            results.update(self.onboard.robot_summary(e, until_t=last_t[e]))
        summary.update(self.onboard.robot_summary(0, until_t=last_t[0]))
        summary["sensing"] = {**self.onboard.summary(last_t), "sensor": self._sensor_record()}

    def _sensor_record(self) -> dict:
        onboard, record = self.onboard, {}
        if self.mapper is not None:
            record["range_sensor"] = {
                "rays": int(self.mapper.num_rays),
                "targets": len(self.mapper.cfg.mesh_prim_paths),
                "max_distance_m": float(self.mapper.cfg.max_distance),
            }
            if onboard.cfg.replan:
                record["range_sensor"]["map_every_steps"] = onboard.map_every
            if onboard.matching_objects:
                record["range_sensor"]["object_match_every_steps"] = onboard.scan_every
        if self.scanner is not None:
            record["height_scanner"] = {"rays": int(self.scanner.num_rays), "match_every_steps": onboard.scan_every}
        return record

    def plot(self, out_path: Path, profile: RobotProfile, walk_log: WalkLog, summary: dict, theme: str) -> None:
        """``sensing.png``: robot 0's map at the end, its new routes, where it walked and thought it walked."""
        rows, robot, plan = walk_log.rows_of(0), self.onboard.robots[0], self.plan
        found = estimated = errors = None
        facts = []
        if robot.replanner is not None:
            found = robot.map.found_cells(self.onboard.open_cells)
            facts.append(f"{robot.replanner.replans} new route(s), {int(found.sum())} cells found blocked")
        if self.onboard.localizing:
            estimated = [(r.est_x, r.est_y) for r in rows]
            last_t = rows[-1].t if rows else 0.0
            errors = [e for e in robot.errors if e[0] <= last_t + 1e-9]
            loc = summary["localization"]
            facts.append(f"pose error {loc.get('error_mean_m')} m on average, {loc.get('error_max_m')} m at most")
        plot_sensing(
            self.onboard.traversability(0) or plan.tmap,
            plan.route,
            out_path,
            walked_xy=[(r.x, r.y) for r in rows],
            routes=robot.routes,
            found=found,
            estimated_xy=estimated,
            errors=errors,
            pins=plan.pins,
            goal_pin=plan.goal,
            title=f"{profile.name}, robot 0: " + "; ".join(facts),
            subtitle=f"{plan.site.label}  |  outcome: {summary['outcome']}, strict success {summary['strict_success']}",
            theme=theme,
        )
