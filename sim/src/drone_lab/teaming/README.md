# Rescue finale: air-ground teaming

After the drone's survey, a ground robot gets the drone's elevation map and the pins of what it found, plans a safe
route over the rubble and walks to a person. The robot is the custom quadruped (`quadruped_lab`) with sphere feet and
its rubble policy (the converted Isaac Lab 2.x height-scan policy, fine-tuned) on Isaac Sim PhysX, the same backend as
the drone mission, on the same seeded terrain and dressed disaster site; `--robot custom` walks it with the 2.x
policy as converted. A Unitree Go2 on Newton is the fallback.

```
drone elevation map ─┐
   (or ground truth) │   traversability.py           planner.py                  follower.py               Isaac Lab
pins (people, props) ┴─► slope / step / roughness ─► cost-weighted 8-conn. A* ─► pure pursuit ─────────► locomotion
                         + object footprints          start/goal snapping         (vx, vy, yaw rate)        policy
                         + what the camera saw        shortcuts + smoothing       clipped to the policy's   (unchanged)
                           standing on the terrain    = route                     command ranges
                           (surface map)              (tour.py: one route past
                         + robot-radius inflation      several people)
                         + cross-slope cost
                         = cost map (inf = no-go)
```

While it walks, the robot can also sense for itself (`--replan`, `--localize`, both off by default): a range sensor
of its own and a map of what it sees, a new route when the one ahead is blocked, and a pose estimate from drifting
odometry matched against the drone's map. See [The robot's own sensing](#the-robots-own-sensing).

## Run it

From the project folder, in the conda env `env_isaaclab`:

```bash
# CPU only: plan on the ground truth of the mission's site (seed 0) and write runs/<out>/plan.png + plan.json
CUDA_VISIBLE_DEVICES= python scripts/rescue_finale.py --plan_only --out rescue_plan

# walk it with the custom quadruped (Isaac Sim PhysX) and record the follow-cam video
python scripts/rescue_finale.py --video --out finale

# 8 robots on the same route at once (small spawn jitter): arrival and strict success rates, falls, times
python scripts/rescue_finale.py --num_envs 8 --out finale_x8

# the benchmark: 32 robots on the default person of each site (and on named pins), one table per run and in total
../scripts/run_rescue_benchmark.sh --seeds 0-4                           # runs/rescue_s<seed>, runs/rescue_benchmark/
../scripts/run_rescue_benchmark.sh --seeds 0,3 --pins person_04 --dry-run  # print the commands only
python scripts/aggregate_rescue.py runs/rescue_s* --out runs/my_table    # the table of any set of runs

# from the drone mission: its map and pins (a ground-station report directory, or a drone_lab survey run);
# --goal_pin names a pin of the report (its id in report.md) instead of the planner's pick
python scripts/rescue_finale.py --report ../gcs/runs/<mission> --video --out from_drone
python scripts/rescue_finale.py --report ../gcs/runs/<mission> --goal_pin <id> --video --out from_drone_pin
python scripts/rescue_finale.py --report runs/lawnmower_v1 --video --out from_survey   # map only: site pins

# the final approach, the default robot's stop: a straight leg to a stop 1 m from the person, beside them and
# facing them; --standoff S sets the distance (for any robot), --standoff 0 stops at the free cell nearest them
CUDA_VISIBLE_DEVICES= python scripts/rescue_finale.py --plan_only --sar_seed 2 --out approach_plan
CUDA_VISIBLE_DEVICES= python scripts/rescue_finale.py --plan_only --sar_seed 2 --standoff 0 --out nearest_plan
python scripts/rescue_finale.py --sar_seed 2 --num_envs 32 --out approach_x32
../scripts/run_rescue_benchmark.sh --seeds 0-9 --name approach                   # with it
../scripts/run_rescue_benchmark.sh --seeds 0-9 --name nearest -- --standoff 0    # the same walks without it

# another person, stricter limits, another site
python scripts/rescue_finale.py --goal_pin person_04 --video --out person04
python scripts/rescue_finale.py --max_slope 22 --video --out rim                    # stays on the crater rim
python scripts/rescue_finale.py --max_climb 90 --out no_climb_limit                # up as steep as down (23 deg)
python scripts/rescue_finale.py --sar_seed 3 --video --out site3

# the custom quadruped with sphere feet and its rubble policy (quadruped/README.md; quadruped/checkpoints/)
python scripts/rescue_finale.py --robot custom_rubble --num_envs 8 --out finale_rubble_x8

# the Go2 fallback (Newton, the backend its policy was trained on), with your own Go2 rough-terrain checkpoint
python scripts/rescue_finale.py --robot go2 --checkpoint <model_*.pt> --video --out finale_go2

# what the drone's camera saw standing on the terrain, pinned or not (a report with maps/surface_max.npy):
# compare the two plan.png
python scripts/rescue_finale.py --report ../gcs/runs/<mission> --plan_only --out with_surface
python scripts/rescue_finale.py --report ../gcs/runs/<mission> --plan_only --no_surface_obstacles --out pins_only

# one route past several people (CPU only): all reachable ones, the 4 nearest, or on the drone's map and pins
CUDA_VISIBLE_DEVICES= python scripts/rescue_finale.py --tour --out tour
CUDA_VISIBLE_DEVICES= python scripts/rescue_finale.py --tour 4 --out tour4
CUDA_VISIBLE_DEVICES= python scripts/rescue_finale.py --report ../gcs/runs/<mission> --tour --out tour_drone
bash runs/tour/tour_legs.sh --video     # walk the legs one after another; options go to every leg (runs/tour_leg<k>/)

# the robot's own sensing: map what it sees and plan again when the route is blocked; steer by a pose estimate
python scripts/rescue_finale.py --report ../gcs/runs/<mission> --no_surface_obstacles --replan --num_envs 32 \
    --out own_map
python scripts/rescue_finale.py --report ../gcs/runs/<mission> --goal_pin <id> --localize --num_envs 32 --out own_pose
python scripts/rescue_finale.py --report ../gcs/runs/<mission> --goal_pin <id> --localize --no_object_match \
    --num_envs 32 --out own_pose_heights
python scripts/rescue_finale.py --report ../gcs/runs/<mission> --localize odometry --num_envs 32 --out dead_reckoning
```

Outputs in `runs/<out>/`: `plan.png` (elevation + traversability cost with the route), `plan.json` (route, pins,
settings, and for a drone report which real person the goal pin marks), `traversability.npz` (all layers), `walk.csv`
(per step: pose, velocities, command, progress, cross-track error, distances, falls), `walk.png` (walked vs planned,
speed, distance to the goal), `summary.json` / `summary.txt` (arrival and strict success, time, planned and walked
length, falls, stop distance, clearance; with several robots both rates and every robot's result) and, with `--video`,
`rescue.mp4`: a title card with the plan, the follow-cam walk with a minimap and a HUD, and an end card with the
result. `rescue_share.mp4` is the same video about 5x smaller (x264 crf 26) for a README or a chat. `plan.json` also
has `surface_obstacle_cells` (the cells the surface map marks, before the inflation; 0 without one) and
`surface_obstacle_cells_added` (those of them that were open ground for the terrain limits and the pins), and its
`traversability` the `surface_obstacle_fraction`; `plan.png` shows those cells as no-go on the cost panel.

**The stop next to the person.** Every robot's summary (robot 0's also at the top) says how it stopped next to the
real person it was sent to, the one nearest to the goal, even where another person stands nearer to its stop (their
outline on a site, the goal's pose-sized circle on `--plain_terrain`; `outcome.approach_walk_metrics`): `stand_off_m`
(its centre to the outline at the end of the hold), `closing_m` (how much closer it came during the hold),
`facing_error_deg` (its heading against the bearing to the person's centre), `hold_drift_m`, and over the whole walk
`body_gap_min_m` (the closest its 0.89 m x 0.47 m body came to the outline), `top_speed_mps` and `steep_yaw_rate_max`
(the largest yaw-rate command on ground of 17 deg or steeper). Rows without a position, heading or speed are left out,
so none of them is ever NaN. The summary's `approach` is the plan's (null without one), and `approach_cfg` its
settings (null when no approach was asked for: `--standoff 0`, a goal that is no person); `plan.json` has both, the
approach in `plan`, and `plan.png` and the video's minimap draw its leg, the stop and the heading there.
`summary.txt` says whether the route ends in an approach, whether one was asked for and no stop passed, or none was
asked for, and prints the stand-off, the heading error and the closest body gap, and their range over the robots. With
`--replan` these describe the planned route: a robot's new routes can end in an approach of their own.

A tour (`--tour`) writes `tour.png` (the cost map with every leg, the stops numbered in visiting order), `tour.json`
(the order as pin ids, the unreachable pins, the method, and per leg: pin, start, stop, distance from the stop to the
person, length, cost, walking time and path; totals; the same surface-obstacle counts) and `tour_legs.sh` (one
single-goal `rescue_finale.py --start X Y --goal_pin ID --tour_footprints --standoff 0` command per leg, with this
run's map and robot options), and no `plan.*` or `traversability.npz`. The table of legs is printed too.

**Success.** A robot *arrives* when the path follower reaches the end of the route (`arrived`, and `success` /
`success_rate` as before). A *strict success* (`strict_success`, `strict_success_rate`) also needs no fall from the
arrival to the end of the walk, the whole `--hold` (2 s) at the goal, and a last position within `--success_radius`
(2.5 m, as `--max_goal_snap`) of the centre of the nearest real person: the site's ground truth, not the pin the route
was planned to (on `--plain_terrain`, the person placed at the goal). `strict_failure` names the first condition that
failed (`not_arrived`, `fell_after_arrival`, `hold_not_completed`, `no_distance`, `too_far`); the rule is
`outcome.strict_success`.

**Benchmark.** `../scripts/run_rescue_benchmark.sh` walks 32 robots (`--num-envs`) on the ground truth of each site
seed (`--seeds 0-4`), for its default person and for every pin of `--pins`, one run each
(`runs/<name>_s<seed>[_<pin>]`, the console output in `console.log`; a walk that writes no summary is reported and the
benchmark goes on; options after `--` go to every walk). `scripts/aggregate_rescue.py` then writes
`runs/<name>_benchmark/benchmark.md`, `.csv` and `.json`: per walk and in total, arrivals, strict successes with a
95 % Wilson interval, falls (and those after arriving), times and stop distances to the real person. The interval
counts every robot as one trial; the robots of one walk share their route, so it understates the uncertainty.
Summaries written before the strict rule still count for arrivals, falls and times. How the robots stopped is in
the columns `approach` (the walk's route ended in an approach leg), `stand_off_min_m` / `stand_off_max_m`,
`body_gap_min_m`, `closing_max_m`, `facing_max_deg`, `faced` of `faced_n` (robots facing the person within 15 deg,
with a Wilson interval; pooled also over the walks with an approach leg alone) and `top_speed_max_mps`, and in a
second table of `benchmark.md`, "Stops next to the person"; summaries from before these measures leave them empty.
The stand-off, the closing and the heading error are taken at the end of the hold, so a robot that fell after
arriving (and was set back on the route) is left out of them; the body gap and the top speed keep every robot.

**Inputs.** `--report` takes a `drone_gcs` mission report (`maps/elevation_mean.npy` + `maps/grid.json`, pins from
`detections.json`, confirmed ones only) or a `drone_lab` survey run (`elevation_map.npy`; such a run has no pins, so
the site's ground truth gives them). Without a report the planner uses the ground truth: the exact terrain mesh the
simulator builds and the people and props of the dressed site (`--sar_seed`, default 0 = the mission's demo site),
with their exact footprints. The simulator always spawns that site (`--plain_terrain`: the bare terrain with one
person at the goal). With a report the goal pin is checked against the site's ground truth: the log, `plan.json` and
the summary say which real person it marks and how far off the pin is. The site is always that of the standard
terrain: `rescue_finale.py` takes no terrain seed, so it cannot follow a mission flown with `sar_mission.py
--terrain_seed` (and `../scripts/run_demo.sh` refuses `--finale` with `--terrain-seed`).

**What the detector did not pin.** The drone's elevation map is the bare terrain: in Isaac Sim its mapping rays hit
only the terrain mesh, so an object the detector missed, or a tree (trees are never labelled), did not exist for the
planner. A `drone_gcs` report can also hold a surface map from the camera's depth (`maps/surface_max.npy`, the
highest depth point per cell, NaN where the camera saw nothing, on the grid of `maps/elevation_mean.npy`). Every cell
where both maps are known and the surface lies more than `--obstacle_height` (default 0.2 m) above the elevation map
is a no-go area like a pin's footprint. `--no_surface_obstacles` plans on the pins alone; a report without the file
(older reports, `drone_lab` survey runs), `--elevation` and the ground truth plan as before, and the log says so. The
log line "surface map: N cells ...; M of them were open ground for the terrain limits and the pins" tells what the
map added: a wall or a pinned crate is in the surface map too. On the report of a flown mission over the demo site
(10 of 10 people found) it marks 7,030 cells and closes 1,462-1,470 of them, depending on the goal's footprint; the
detector pins no trees. Part of the crater's west wall is among them (see the results below): where steep ground gets
marked, raise `--obstacle_height`. The person the robot walks to is in the surface map too; the route still ends next
to them, at the stop of the final approach or at the nearest free cell.

**The landing pad and the apron.** The robot starts on the drone's landing pad, which sits on the flat 6 m border
around the surveyed area. A `drone_lab` survey map does not cover that border, and a `drone_gcs` map knows only the
parts the drone happened to scan. The planner fills in the border: every cell that lies entirely on it and has no
measurement gets its height (z = 0, the top of the generator's flat border; a test checks it against the terrain
mesh), the drone's cells stay as measured, and terrain the drone did not see stays unknown (no-go). `--no_apron`
plans on the drone map alone (a start off the map then moves onto the map edge, with a warning). The surface map is
carried onto the grown grid and compared once the border has its height: the camera sees more of the border than the
mapping rays reach, and what stands there (a tree next to the route from the landing pad) is an obstacle too.

## The robots (`robots.py`)

| `--robot` | Policy | Physics | Planner limits | Stop next to the person |
|---|---|---|---|---|
| `custom_rubble` (default) | `quadruped_lab/checkpoints/rubble_policy.pt` (task `Isaac-Velocity-Rubble-Custom-Quad-v0`, the 2.x policy fine-tuned) | Isaac Sim PhysX | those of `custom`, but climb 22 deg | 1 m from them, facing them (the [final approach](#how-it-works)) |
| `custom` | `quadruped_lab/checkpoints_2x/height_scanner_model_rslrl5.pt` (task `Isaac-Velocity-Rough-Custom-Quad-v0`) | Isaac Sim PhysX | slope 23 deg, climb 15 deg, step 0.15 m, roughness 0.05 m, robot radius 0.45 m, slope fit over 0.45 m, cross-slope weight 6 | the free cell nearest them |
| `go2` | a `model_*.pt` of Isaac Lab's `Isaac-Velocity-Rough-UnitreeGo2`, passed with `--checkpoint` | Newton (MJWarp) | slope 22 deg, step 0.12 m, roughness 0.05 m, robot radius 0.35 m, slope fit over 0.35 m | the free cell nearest them |

The custom quadruped's 2.x policy trained on slopes up to 0.4 rise/run (21.8 deg), stairs up to 0.23 m, boxes up to
0.1 m and random rough ground up to 0.06 m. The robot is 0.89 m long and 0.47 m wide (feet included) and walks with its
trunk about 0.7 m up, so it gets a larger clearance than the Go2 and the slope is fitted over half its body length.
Fitted that way, the crater walls of the demo site reach about 24 deg. At 23 deg the routes into the crater run down the
fall line and end on the crater floor. At 24 deg the planner also takes the steepest parts of the wall: on the ground
truth the robots still walked straight down them (8 of 8), but on the drone's map the last two metres then ran across
the wall, and while slowing down for the goal the robots drifted 0.4 m downhill and ended beside the person's legs
(still 8 of 8 reached). With `--max_slope 22` the route stays on the crater rim and stops on the slope 1.8-2.2 m from
the person. The `--max_*`, `--robot_radius` and `--cross_slope_weight` flags override any limit or weight; `--task`,
`--checkpoint`, `--physics`, `--speed` and `--lookahead` override the robot's walk settings (the legs of the final
approach are planned for the look-ahead), and `--standoff` its stop: only the rubble policy was walked with the
final approach, so the other two robots plan one only when asked.

**The rubble policy** (`custom_rubble`, the default) is the same robot with sphere feet, so that its feet and not its
calves touch the ground, and the 2.x policy fine-tuned on terrain like this site's (slopes and pits up to 28 deg,
rubble, boxes and debris up to 0.18 m) with commands like the follower's, a trunk-height target and a penalty for
running faster than commanded (`quadruped/README.md`, "Retraining for the rescue finale"). Its rescue task respawns it
0.15 m higher than its training spawn height (0.65 m above the route), which keeps the hind feet clear of a 23 deg
slope. Measured with the planner limits of `custom` (climb 15 deg), the benchmark (sites 0-4, 32 robots each) gives
160 / 160 strict successes and no fall, like the 2.x policy (one fall). It also climbs what the 2.x policy cannot:
without a climb limit (`--max_climb 90`) 160 / 160 and no fall (the 2.x policy: 135 / 160), and the tour of the demo
site whose fourth leg climbs out of the crater at 21.7 deg 256 / 256 and no fall (the 2.x policy: 226 / 256, 5 of 32
on that leg). So its own climb limit is 22 deg, just above the 21.7 deg it climbed with every robot.

**Steep ground along the fall line.** Turning on a steep descent is what makes this policy run away downhill. In the
walk logs on this site (about 8,700 policy steps on ground of 17 deg and steeper), yaw-rate commands below 0.4 rad/s
almost never lead to a speed above 1.2 m/s. Between 0.4 and 0.6 rad/s they do in 5 % of the cases at cruise speed
and in 44 % while the robot slows down for the goal; above 0.6 rad/s in 43-74 %. A route on a drone map that came
down the crater's gentler south-west corner and turned east on the wall in its last metre, into the only free lane
next to the person, made a recorded robot run away at 2.2 m/s and tumble into the person half a second after
arriving. So the custom quadruped's planner also pays `6 (cross_slope / max_slope)^2` per metre for the slope across
its direction of travel: its routes turn on flat ground and come straight down the fall line. On the recorded
mission's report the route turns on the flat border and comes down the crater's west wall: 32 of 32 robots, top
speed 1.33 m/s over the last 2.5 m, closest stop 1.63 m from the pin. On the rim route (`--max_slope 22`), which
ends on the slope above the person, no robot of 32 goes faster than 1.2 m/s while slowing down there (closest stop
1.97 m from the person). On the ground truth the route comes down the crater's corner, where the fall line itself
runs diagonally. The Go2 keeps the plain cost (weight 0).

**Climbing.** The policy gets down steeper ground than it can climb. Measured along the planned route (the plane-fit
gradient in the direction of travel, the quantity the planner limits), the two routes that rose at 21.2 and 21.7 deg,
both out of the demo site's crater, got 7 and 5 of 32 robots to the person: the others stalled on the wall, still
commanded 0.7 m/s, until they counted as stuck. Every route that rose at most 14.1 deg got every robot there, and
robots walked down the crater walls at 22 deg. With an 18 deg limit the two routes went up the walls at an angle
(17.5 deg along the route on site 1): 28 and 21 of 32. So the custom quadruped's planner refuses every move that rises
more steeply than `max_climb_deg` = 15 deg along its direction (`--max_climb`; a value at or above `--max_slope` means
no separate limit) and still lets it go down or across steeper ground, or up it at an angle at 15 deg or less. The
map is then direction-dependent: A* and the reachability check follow the moves one by one (a slope may lead down to
a place the robot cannot leave), and the path smoothing checks the same rule. The Go2 has no separate limit.

## Results (2026-11-30, RTX 5080): the final approach

**Custom quadruped, rubble policy, Isaac Sim PhysX**, 32 robots per walk starting on the landing pad (small spawn
jitter), counted with the strict rule (arrived, held 2 s without a fall, stopped within 2.5 m of the real person's
centre). Every walk was made with the final approach (the default, `--standoff 1`) and without it (`--standoff 0`).

**Benchmark** (`../scripts/run_rescue_benchmark.sh --seeds 0-9`, and the same with `-- --standoff 0`: the ground truth
of sites 0-9, each site's default person), without and with the approach:

| Site | Person | Without: strict | With: strict | Leg | Route [m] | Time [s] | Stop [m] | Stand-off [m] | Faced within 15 deg | Body gap, min [m] |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | person_08, lying on the crater floor | 32 / 32 | 32 / 32 | none | 16.1 | 23.8-24.3 | 0.85-0.97 | 0.43-0.55 | 0 / 32 | 0.09 |
| 1 | person_01, lying | 32 / 32 | 32 / 32 | 0.8 m | 29.2 / 29.7 | 47.4-48.3 | 1.92-2.06 | 1.03-1.13 | 32 / 32 | 0.54 |
| 2 | person_04, sitting | 32 / 32 | 32 / 32 | 2 m | 18.6 / 18.4 | 29.2-29.6 | 1.57-1.59 | 1.01-1.03 | 32 / 32 | 0.53 |
| 3 | person_04, lying | 32 / 32 | 32 / 32 | 2 m | 20.7 / 19.3 | 31.2-32.3 | 1.83-1.91 | 0.97-1.05 | 32 / 32 | 0.49 |
| 4 | person_02, sitting | 32 / 32 | 32 / 32 | 4 m, steep start | 22.7 / 21.4 | 34.7-35.6 | 1.24-1.32 | 1.02-1.09 | 23 / 32 | 0.55 |
| 5 | person_01, lying | 32 / 32 | 32 / 32 | none | 17.8 | 27.3-27.9 | 1.09-1.12 | 0.64-0.67 | 0 / 32 | 0.29 |
| 6 | person_03, standing | 32 / 32 | 32 / 32 | none | 23.7 | 37.0-37.5 | 1.20-1.23 | 0.92-0.95 | 13 / 32 | 0.42 |
| 7 | person_08, lying | 32 / 32 | 32 / 32 | 0.8 m | 27.4 / 25.1 | 39.1-40.4 | 1.84-1.89 | 1.00-1.05 | 25 / 32 | 0.50 |
| 8 | person_06, standing | 32 / 32 | 32 / 32 | 0.8 m | 22.6 / 22.0 | 34.5-35.1 | 1.26-1.33 | 0.96-1.03 | 32 / 32 | 0.51 |
| 9 | person_04, lying | 32 / 32 | 32 / 32 | 0.8 m | 24.9 / 24.5 | 38.8-39.5 | 1.34-1.36 | 0.99-1.04 | 32 / 32 | 0.49 |
| all | | 320 / 320 (100 %; 95 % interval 98.8-100 %) | **320 / 320** (100 %; 98.8-100 %) | 7 of 10 | | | | | with a leg: 208 / 224 (92.9 %; 88.7-95.6 %) | |

Where the approach changed the route both lengths are given, without / with; time, stop distance (to the centre of the
nearest real person), stand-off (from the robot's centre to the outline of the person it was sent to, at the end of
the hold), facing and the closest body gap are those with the approach. No robot fell, with it or without. Where a leg
is planned the robots stop 0.96-1.13 m from the person's outline instead of 0.61-1.09 m, 208 of 224 face the person
within 15 deg instead of 76 of 224 (heading errors up to 20.1 deg instead of 72.4 deg), and the closest a body came to
the outline is 0.49 m instead of 0.12 m. They close in on the person by at most 0.10 m during the hold, and no robot
goes faster than 1.01 m/s. Two walks have robots that do not face the person: site 4 (the 4 m leg from a steep start,
heading errors up to 20.1 deg) and site 7 (a 0.8 m leg, up to 17.2 deg). On sites 0, 5 and 6 no stop passes and the
walk is the same, robot for robot. On site 9 the stop is 1.34-1.36 m from person_10, who stands nearer to it than
person_04, the person the robot was sent to and the stand-off and the facing are measured against.

**Drone report, with and without the approach** (the report of a flown mission over the demo site, 10 of 10 people
found; `--report` with `--goal_pin`, 32 robots):

| Person | Approach | Route [m] | Strict | Time [s] | Stop [m] | Stand-off [m] | Heading error, max [deg] | Body gap, min [m] |
|---|---|---|---|---|---|---|---|---|
| pin 39 (person_05, sitting), the default | a 2 m leg | 17.6 | 32 / 32 | 28.1-28.5 | 2.23-2.25 | 1.67-1.69 | 7.8 | 1.20 |
| pin 39 | no (`--standoff 0`) | 17.7 | 32 / 32 | 27.2-27.6 | 1.90-1.93 | 1.34-1.37 | 14.2 | 0.85 |
| pin 33 (person_04, lying) | a 4 m leg from a steep start | 29.2 | 32 / 32 | 46.7-47.4 | 2.28-2.30 | 1.41-1.43 | 8.9 | 0.92 |
| pin 33 | no | 16.8 | 32 / 32 | 26.3-26.8 | 1.53-1.58 | 0.83-0.88 | 70.6 | 0.56 |
| pin 10 (person_02, lying) | a 2 m leg | 12.1 | 32 / 32 | 19.7-20.2 | 2.15-2.17 | 1.23-1.25 | 9.9 | 0.77 |
| pin 10 | no | 13.6 | 32 / 32 | 21.0-21.5 | 1.86-1.88 | 1.35-1.37 | 43.0 | 0.94 |
| pin 34 (person_08, in the crater) | no stop passes: the same walk | 15.7 | 32 / 32 | 23.1-23.6 | 1.17-1.37 | 0.27-0.47 | 23.7 | 0.00 |
| pin 50 (person_01, standing, 70 m) | no stop inside the margin: the same walk | 71.6 | 32 / 32 | 108.8-109.3 | 1.28-1.32 | 0.98-1.02 | 16.8 | 0.48 |

A stop is planned 2.20 m from the pin (1 m from its 1.2 m circle), and the pins of the three people with a leg are 0.04,
0.03 and 0.18 m from them: the robots end 2.15-2.30 m from the real person. The stand-off from the real outline is
larger than on the ground truth, because the stop counts from the pin's circle. For pin 33 the stop that wins on the
first ring has a 4 m leg from a steep start and a route 12.4 m longer: the innermost ring with a stop that passes is
taken, whatever the detour. For pin 50 the nearest stops that pass lie on the fourth ring, 2.45 m from the pin. Walked
before the rings kept their margin inside the success radius, that stop left all 32 robots 2.52-2.55 m from the person,
**0 / 32** strict successes with every robot arrived; with the margin the route is the one without the approach. For pin
34, as for person_08 on the ground truth, every stop in reach lies on ground steeper than 17 deg, and the robots slide
0.50-0.69 m towards the person during the hold, with or without the option.

**With the robot's own sensing** (pin 50 on the pins-only map, `--no_surface_obstacles --replan`). The planned route
has no approach. Every robot plans once more when it sees the tree no pin marks, on its own map and from where it
stands, and there a stop passes: 32 / 32 strict successes, no robot within 0.25 m of an object (closest 0.55 m), a
stand-off of 1.44-1.47 m and heading errors up to 10.0 deg. Without the approach: 32 / 32, heading errors up to
98.3 deg, and 53 new routes instead of 32.

## Results (2026-11-29, RTX 5080): strict success

**Custom quadruped, Isaac Sim PhysX**, 32 robots per walk starting on the landing pad (small spawn jitter), counted
with the strict rule (arrived, held 2 s without a fall, stopped within 2.5 m of the real person's centre). These are
the walks of the 2.x policy (`--robot custom`, the default robot of that day), which stops at the free cell nearest
the person. The simulation is deterministic: the walks of the 2026-11-01 table below that were repeated (site 0 and
site 3 on the ground truth) gave the same times to the tenth of a second.

**Benchmark** (`../scripts/run_rescue_benchmark.sh --seeds 0-4 -- --robot custom`: the ground truth of sites 0-4, each
site's default person), before and after the climb limit:

| Site | Person | No climb limit: strict | Climb limit 15 deg: strict | Route [m] | Time [s] | Stop [m] | Falls |
|---|---|---|---|---|---|---|---|
| 0 | person_08, lying on the crater floor | 32 / 32 | 32 / 32 | 16.1 | 23.5-24.1 | 1.01-1.08 | 0 |
| 1 | person_01, lying | 7 / 32 (25 stuck on the crater wall) | 32 / 32 | 29.2 / 30.1 | 45.7-52.9 | 0.99-1.20 | 1 |
| 2 | person_04, sitting | 32 / 32 | 32 / 32 | 18.6 | 29.9-31.0 | 1.64-1.89 | 0 |
| 3 | person_04, lying | 32 / 32 | 32 / 32 | 20.7 / 20.4 | 33.1-36.1 | 0.84-1.12 | 0 |
| 4 | person_02, sitting | 32 / 32 | 32 / 32 | 22.7 / 22.6 | 33.9-36.4 | 1.07-1.41 | 0 |
| all | | 135 / 160 (84.4 %; 95 % interval 78.0-89.2 %) | **160 / 160** (100 %; 97.7-100 %) | | | | |

Route, time, stop distance (to the real person's centre) and falls are those with the climb limit; where the limit
changed the route both lengths are given. Without it, site 1's route came down into the crater and climbed out of it
at 21.2 deg: 25 robots stalled on the wall (no progress for 30 s) and 3 fell there. With the limit it rises at most
12.0 deg: one robot fell on the way, respawned and arrived. No robot fell after arriving.

**Tour, walked** (`--tour` on the ground truth of site 0, then `bash runs/<tour>/tour_legs.sh --num_envs 32`). Without
the climb limit the tour visited 8 of the 11 people in 151.0 m; its fourth leg climbed out of the crater at 21.7 deg
and got 5 of 32 robots out (6 falls), and on the seventh leg 2 robots fell after arriving, which counting arrivals
alone misses: 226 / 256 strict successes over the 8 legs. With the limit the tour visits the same 8 people in 209.3 m
and ends on the crater floor: **256 / 256**, no fall, 0.7-126.5 s per leg.

**Drone report, with and without the surface map** (the flown mission's report above, 32 robots):

| Person | Surface map | Route [m] | Strict | Time [s] | Stop [m] | Closest no-go cell [m] |
|---|---|---|---|---|---|---|
| pin 39 (person_05, sitting), the default | yes | 17.7 | 32 / 32 | 26.3-27.9 | 1.42-1.91 | 0.25 |
| pin 39 | no (`--no_surface_obstacles`) | 17.7 | 32 / 32 | 26.6-28.1 | 1.52-1.95 | 0.25 |
| pin 34 (person_08, in the crater) | yes | 15.7 | 32 / 32 | 21.9-22.7 | 1.37-1.59 | 0.25 |
| pin 34 | no | 16.5 | 32 / 32 | 23.9-24.7 | 1.58-1.72 | 0.5 |

For the default person the two routes stay within 0.98 m of each other and never touch a cell the surface map marks.
For the person in the crater the route changes (up to 2.39 m apart; 0.8 m shorter and 2 s faster with the surface
map): without it, 27 of its 167 points lie on cells the surface map closes, at x -19.8 to -17.4 m, y -5.7 to -5.0 m.
That is the crater's west wall, 12.9-21 deg steep, with no object within 4 m in the site's ground truth. There the
mean of the camera's depth points agrees with the terrain map to 0.01 m, but their highest point (about 5,000 per
cell) lies 0.25 m above it (at most 0.29 m), over the 0.2 m threshold. The robots walked across it without trouble,
so these cells are no obstacle; comparing a less extreme statistic of the depth points than their maximum would keep
them open. The closest approach to a no-go cell is measured on each walk's own map.

## Results of 2026-11-01 (arrivals)

**Custom quadruped, Isaac Sim PhysX, dressed site seed 0**, robots starting on the landing pad, 32 at once (small
spawn jitter). A robot that falls respawns where it fell, up to `--retries` times (default 2), but no robot here
fell before reaching the person:

| Map and pins | Route | Robots reached | Time | Planned / walked | Falls |
|---|---|---|---|---|---|
| the recorded live mission's report (10 of 10 people found), `--goal_pin 32` | north along the border, then straight down the crater's west wall to the drone's pin of person_08 (0.05 m from the true centre) | 32/32 | 23.9-24.7 s | 16.5 / 16.3-16.6 m | 0 |
| the drone's survey map `runs/lawnmower_v1` (no detections: site pins) | along the crater's north rim, then down its north wall to person_08 | 32/32 | 32.4-33.1 s | 22.8 / 22.4-23.1 m | 1 |
| ground truth (default) | down the crater's south-west corner to person_08, lying in the recovery position on the crater floor 1.4 m below the rim | 32/32 | 23.5-24.1 s | 16.1 / 15.5-15.8 m | 0 |
| ground truth, `--goal_pin person_04` | past the collapsed buildings to person_04, lying face up | 32/32 | 28.3-29.3 s | 17.5 / 17.3-17.6 m | 0 |
| ground truth, `--max_slope 22` | along the crater's north rim, stops on the slope above person_08 | 32/32 | 34.7-36.8 s | 23.7 / 23.0-23.4 m | 0 |
| ground truth, `--sar_seed 3` (another site) | to that site's person_04, lying face up | 32/32 | 33.5-38.3 s | 20.7 / 20.4-20.8 m | 0 |

On the plain survey map the route ends on the crater's north wall, and one robot of the 32 tipped over there 0.1 s
after arriving. Mean cross-track error 2-10 cm, at most 23 cm (on the rim route up to 0.7 m:
turning on the 22 deg slope above the person, a few robots drift downhill, with the cross-slope weight or without),
walking speed 0.51-0.68 m/s at a cruise command of 0.7 m/s. The robots stopped 0.8-2.2 m from the person's centre (at
the free cell nearest the person's outline or, for a drone pin, a 1.2 m circle, plus the robot's clearance); from the
live mission's report
1.58-1.72 m from the real person's centre. With `--video` (one robot) on the live mission's report: 24.3 s, 16.5 m
walked, no falls, stopped 1.74 m from the pin; 8 robots at once: 8/8 in 24.0-24.4 s, no fall. Without
`--goal_pin` the planner picks the person sitting at pin #37 on that report, 18.4 m from the pad: 8/8 in
26.7-27.1 s, no fall. The planner keeps clear of every pin, false alarms included: a pin on the landing pad moves
the start to the nearest free cell.

**Go2 fallback, Newton**, the same dressed site: `--robot go2 --checkpoint <model_*.pt> --num_envs 4` reached
person_08 4/4 along the crater rim (its limits keep it off the steeper wall), 32.4-32.6 s, 23.7 m, 0 falls.

## PhysX and the textured site

The site textures the terrain by binding MDL ground materials to face subsets (`UsdGeom.Subset`, family
`materialBind`) of the terrain mesh. On Isaac Sim PhysX a collision mesh with such subsets stops colliding with the
robot: off the 4 cm landing-pad disk (a separate collider) the custom quadruped fell straight through the ground,
and on the pad it stamped in place (0 m of progress in 7 s). Binding the terrain's physics material to every
subset does not change that; without the subsets the robot walks normally. The drone never touches the terrain, so
the mission is not affected. The rescue tasks therefore spawn the site with `tasks/rescue/site.py`: the site is
unchanged, then the textured subsets move to a render-only copy of the terrain mesh (`/World/sar/ground_visual`) and
the collision mesh, which keeps its geometry, collider and physics material, is hidden. The robot's height scanner
reads that same collision mesh.

## How it works

**Traversability** (`traversability.py`). For every cell of the elevation grid:

* *slope*: a least-squares plane over a disk of `footprint_radius_m` around the cell, in degrees;
* *roughness*: the RMS residual of that plane fit;
* *step*: the largest height jump to a cell of a square window around it, after removing the local slope. The
  window reaches `step_radius_m` (0.25 m) along each axis, rounded to whole cells and at least one cell: on the
  finale's 0.25 m maps it is the 8 neighbours. The local slope is the *minmod* of the one-sided differences, so a
  smooth incline has no step while the flat side of a ledge sees the full ledge height.

A cell is no-go when the slope, the step or the roughness exceeds the robot's limit, when nothing is known there
(never seen by the drone), when it lies inside a known object footprint (circles per class, or the exact outline
from a ground-truth file), or when the surface map marks it (`compute_traversability(..., obstacles=mask)`, the mask
of `inputs.surface_obstacles`; kept as `lethal_obstacles`). No-go cells are inflated by the robot radius, and a soft
band beyond that keeps the route off edges when there is room. Free cells cost
`1 + 6 (slope/max)^2 + 4 (step/max)^2 + 3 (roughness/max)^2 + band` per metre, so flat open ground costs 1 and the
planner pays for every degree and every centimetre. With a cross-slope weight `w` (`w_cross_slope`; the custom
quadruped: 6) a move also pays `w (cross_slope/max)^2` per metre, where `cross_slope` is the slope across its
direction, from the gradient of the same plane fit: steep ground is then crossed along the fall line, and turns move
to flatter ground.

**Planner** (`planner.py`). 8-connected A* where a move costs its length times the mean cost of its two cells (plus
their cross-slope cost in the move's direction), with an octile heuristic scaled by the cheapest cell (admissible,
so the path is optimal on the grid; tests check it against Dijkstra, with and without direction costs). Diagonal
moves may not cut the corner of a no-go cell. The start snaps to the nearest free cell; the goal (a person, whose own
cells are no-go) snaps to the nearest free cell *reachable from the start*, so the robot stops next to the person
(the final approach below plans that stop itself, where one passes its rules).
The grid path is then shortcut by line of sight (never through a no-go cell, and at most 2 % more expensive than the
stretch it replaces, by the same direction-dependent cost), its corners are rounded where that stays safe, and it is
resampled every 0.1 m. With a climb limit a move may not rise more steeply than the limit along its direction in any
cell it touches (both cells, and for a diagonal the two it squeezes past); the moves are then one-way where the ground
is steep, so the goal snaps to the nearest free cell reachable move by move (`reachable_cells`, breadth-first with
the A* rules) and the shortcuts and corner rounding keep to the rule too. Without `--goal` / `--goal_pin` the script
tries the people 15-25 m from the start first,
lying ones first, nearest to 20 m first, and takes the first one it can reach.

**Tour** (`tour.py`, `--tour [N]`). One route from the start past the N reachable people nearest to it in a straight
line (all of them without N, or with 0); a person is reachable when the robot can get within `--max_goal_snap` (2.5 m)
of their centre, and the others are logged and listed as unreachable. Every person's stop is the one a single plan
without the final approach would choose (`--standoff 0`: the free cell nearest them), with the footprint a single plan
gives its goal (the exact outline on the ground truth; for a drone pin a 1.2 m circle lying, 0.7 m standing). The cost
between two stops is their A* cost on the map, cross-slope cost included, and the visiting order is the cheapest open
route (start, every stop once, no return): exact (Held-Karp) up to 12 people, nearest neighbour improved by 2-opt above
that, which is not always the best order; `tour.json` and the figure say which. Each leg is then planned with
`plan_path` from one stop to the next. With a climb limit the cost between two stops is planned in both directions: a
stop the robot can walk down to but not climb back from costs `inf` onwards, so the order ends there. When no order can
take in every person, the tour visits the largest set it can at the lowest cost and reports the others as *stranded*
(log, `tour.json`). The walking time is length / cruise speed (0.7 m/s for the custom quadruped), an estimate: the
robots walked 0.51-0.68 m/s above. On the ground truth of the demo site (CPU, seconds) with the 2.x policy's 15 deg
climb limit (`--robot custom`) the tour visits 8 of the 11 people in 209.3 m, about 299 s: person_10, 02, 01, 05, 04,
03, 09 and last 08, on the crater floor, the one stop it cannot climb out of (without the climb limit, and with the
rubble policy's 22 deg: 151.0 m, with person_08 third); person_00, 06 and 07 cannot be reached within 2.5 m. The walked
legs are in the results above. Each command of `tour_legs.sh` plans its leg again as a single-goal plan from the tour's
stop. A single plan gives only its goal the pose-sized footprint and every other person the smaller 0.6 m one;
`--tour_footprints`, which the commands pass, gives every person the tour's footprint instead, so each leg plans the
same path as in `tour.png` (a test checks this). Each leg is its own simulator run, with the robot spawned at the leg's
start. In code: `plan_tour(tmap, start_xy, goals_xy, max_goal_snap_m=2.5)` returns a `TourResult` (order, legs,
unreachable, stranded, method, length, cost), and `plots.plot_tour` draws it.

**Final approach** (`approach.py`, `--standoff S`; 1 m for the default robot). `plan_path` ends the route at the free
cell nearest the person, wherever it is, and the robot stops there facing wherever it came from (`--standoff 0`, and
the other two robots unless asked: [the robots](#the-robots-robotspy)). The final approach plans the stop instead
(`plan_approach`): every 10 deg around the person's planning footprint (the exact outline on the ground truth, a drone
pin's pose-sized circle), the point S m from it, the robot facing the footprint's centre at the end of a straight 2 m
leg, the follower's 1.2 m slow-down plus its 0.8 m look-ahead (the legs follow `--lookahead`), so that it has turned
onto the leg before it slows down.
A stop needs a free leg that climbs no more steeply than the limit, a start the robot can reach, ground at the stop of
at most 17 deg (steeper, a turn makes the policy run away: [the robots](#the-robots-robotspy)) that falls towards the
person by at most 10 deg (on a stop of 18.3 deg the robots crept 0.16-0.50 m towards them in the hold), at most 15 deg
across the leg's last 1.2 m (slowing down across a slope, the robots drifted downhill) and a turn onto the leg of at
most 90 deg, made while walking: nothing turns on the spot. A leg whose start lies on ground of 17 deg or steeper grows
in 0.4 m steps up to 4 m (and may be turned onto by 20 deg at most); where the 2 m leg is blocked, a shorter one with a
gentle start, down to 0.8 m, will do. Both are flaws. Of the stops that pass, the cheapest wins: the cost to come to the
leg's start (one Dijkstra on the A* graph), the leg's cost, 5 m per unit of side cost (in front of a face that looks
along the ground, beside a person lying on the back; a drone pin has no side) and 20 m per flaw. When no stop of a ring
passes, the next ring lies 0.25 m further out, as long as it has stops 0.25 m inside `--max_goal_snap` of the centre:
the success radius counts from the real person and the stop from the pin, and a stop 2.45 m from a standing person's
drone pin, on the fourth ring, left all 32 robots 2.52-2.55 m from the person. When none passes at all, the route is
`plan_path`'s, unchanged (`plan.approach` null; the log says so). S = 1 m puts the robot's nose 0.555 m from the
person, and at the stops of an approach the robots crept at most 0.10 m towards the person in the hold. The stop beside
a lying person's 1.2 m pin circle is 2.2 m from the pin, 0.3 m inside the 2.5 m success radius: the robots ended up to
0.16 m further from the real person than the stop lay from the planning centre (0.10 m on a drone pin), and the person
pins of the recorded mission are 0.03-0.18 m off, so the margin covers the largest of each, not both at once. The path
follower gets the leg with the route (`PathFollowCommandCfg.final_leg_m`): its target runs on past the end along the
leg, and the robot stops once its progress is within 0.05 m of the end, at a line across the leg wherever it is across
it, not within 0.35 m of the last point. With `--replan` a robot plans its new routes the same way, with
`plan_approach` on its own map to the same footprint, face and settings, its follower gets each new leg, and nothing is
planned again once it is on its final leg. A tour keeps its stops: `--tour` plans no approach and refuses a `--standoff`
above 0, and every command of `tour_legs.sh` has `--standoff 0`. The approach ends next to a person: another goal
(`--goal_pin` with the landing pad) gets the route to the free cell nearest it. Walked: [the results
above](#results-2026-11-30-rtx-5080-the-final-approach).

On the ground truth of sites 0-9, 7 of the 10 default people get an approach: a clean 2 m leg on sites 2 and 3, a
4 m leg from a steep start on site 4, a short 0.8 m leg on sites 1, 7, 8 and 9. Their stops lie 1.00 m from the
person's outline and 1.22-1.90 m from their centre (median 1.56 m); the routes without it stop 0.42-0.77 m from the
same outlines (median 0.50 m) and 0.68-1.37 m from the centres (median 0.88 m). The routes change by -2.3 to +0.5 m
(median -0.55 m). On sites 0, 5 and 6 no stop passes and the route is the same, point for point: around site 0's
person_08 every stop within 2.5 m lies on ground steeper than 17 deg, and site 5's nearest stop that passes, on the
third ring, is 2.27 m from the person's centre, only 0.23 m inside the success radius. Of the 68 people the robot can
reach on the ten sites, 53 get an approach. Measured on the CPU from `plan.json` (the last point of `path_xy` against
the goal pin's `footprint_xy` and centre):

```bash
for s in 0 1 2 3 4 5 6 7 8 9; do
  CUDA_VISIBLE_DEVICES= python scripts/rescue_finale.py --plan_only --sar_seed $s --out approach_s$s
  CUDA_VISIBLE_DEVICES= python scripts/rescue_finale.py --plan_only --sar_seed $s --standoff 0 --out nearest_s$s
done
```

**Follower** (`follower.py`). Pure pursuit: the closest point on the route is searched only around the previous
progress (so a route that folds back is never skipped), the target is 0.8 m further along, and the robot steers on
the arc through it (`kappa = 2 sin(alpha) / L`). Speed drops on tight arcs, when the target is off to the side and
over the last 1.2 m before the goal (a linear ramp). Above 1 rad of heading error the robot turns on the spot, and
it drives on once the error is down to 0.5 rad, so it does not switch back and forth around 1 rad. A small sideways
velocity pulls it back onto the route. Every command is clipped to the policy's training ranges (`vx, vy, yaw rate`
in [-1, 1]); the minimum driving speed is 0.3 m/s because the policies stand still for much smaller commands. On a
route that ends in a final leg (above) the robot stops at the line across the leg's end instead.

**Tasks** (`drone_lab/tasks/rescue/`). `apply_rescue_task` (robot-agnostic) turns a velocity-tracking config into the
rescue task: the survey terrain (`SURVEY_TERRAIN_CFG`, same seed: the same mesh the drone mapped), optionally dressed
as the SAR site of a seed, the `base_velocity` command replaced by the path-following command under the same name
(the policy observation `velocity_commands` reads it unchanged), observation noise off, deterministic events (no
mass / centre-of-mass randomisation, no pushes), the robot spawned on the route, a flip check and a `goal_reached`
time-out. The policy observations (235 values: base velocities, gravity, command, joints, last action, 187-ray
height scan) are those of the training task, so the checkpoints drive the robots as they are.

* `DroneLab-Rescue-CustomQuad-v0`: `quadruped_lab`'s `CustomQuadRoughEnvCfg` (same robot, actuators, actions,
  observations, command ranges, falls = trunk or thigh contact as in training) on the dressed site of seed 0
  (`env.scene.sar_site.spawn.seed=<n>`). Isaac Sim PhysX only, with the two execution settings under which the
  converted 2.x checkpoint walks as it did in Isaac Lab 2.3.2 (`quadruped/PORT_NOTES.md`, section 5):
  `sim.use_newton_actuators = False` and `enable_external_forces_every_iteration = False`. The robot respawns
  0.719 m above the ground, its training reset height.
* `DroneLab-Rescue-CustomQuad-Rubble-v0`: `quadruped_lab`'s `CustomQuadRubbleEnvCfg` (the robot with sphere feet,
  the same 235 observations as the rough task) on the same site with the same physics and rescue MDP; the agent
  config is the rubble runner's.
* `DroneLab-Rescue-Go2-v0`: Isaac Lab's `Isaac-Velocity-Rough-UnitreeGo2` on Newton by default (its checkpoint flips
  within about 2 s on PhysX, a sim-to-sim gap of that checkpoint), on the plain terrain with one person unless the
  script adds the site.

After a fall the robot respawns where it fell, a little behind (`--retries`, default 2); falls are counted.

## The robot's own sensing

The plan above uses the drone's map alone, and in the simulator the robot steers by its exact pose. Two options of
`rescue_finale.py` make it sense for itself; both are off by default, and without them a walk runs exactly as before.

**What it sees.** The policy's height scanner ray-casts the terrain mesh only: it never sees a crate, a person or a
tree. `--replan` (and `--localize map` with a surface map) gives the robot a second sensor and leaves the policy's
inputs as they are (`tasks/rescue/rescue_env_cfg.py`, `add_mapping_sensor`): Isaac Lab 3.0's multi-mesh ray caster
with a lidar pattern, 24 rings from 40 deg down to 10 deg up, a ray every 1.5 deg (5760 rays, 8 m), on the trunk 0.15 m
up and kept level, cast against the terrain and every object of the site (a tree by its trunk: its branches are
point-instanced). Trees and people have no colliders, so a robot can walk through them in the simulator; every walk on
the site now reports the closest approach to each object (`closest_object_m`, `robots_touching_objects`: closer than
0.25 m, about half the robot's width).

**Its map** (`online_map.py`). Every 0.2 s the hits within 6 m go into the planning grid (per cell: count, lowest,
highest, sum). A cell seen by at least 2 hits is an obstacle when its highest hit stands more than `--obstacle_height`
above the drone's bare-terrain elevation, as in the surface map's test; where the robot has seen a cell its verdict
wins, so it also reopens surface-map cells it saw open. Its own heights replace the drone's only where the drone knew
nothing or the two differ by more than 0.1 m (a few hits on one side of a cell would otherwise tip the crater wall's
fitted slope over the limit). `IncrementalTraversability` (`traversability.py`) then recomputes the cost map in a
window around the changed cells; a test checks every layer against a full recomputation.

**A new route** (`replan.py`). After every map update the robot checks the next 6 m of its route: a point on a cell
closed since the route was planned (an obstacle it found, ground steeper than the drone saw, or a climb over the
limit), or a stretch 50 % costlier than planned. Two such checks in a row, at least 2 s after its last plan and not
over the last metre, nor on the route's final leg, and it plans again from where it thinks it is, the way its first
route was planned (`PathFollowCommand.set_route`; a fall respawns it on the route it was following): with
`plan_approach` (the final approach above), or with A* to the person where no approach is asked for.

**Where it is** (`localization.py`, `--localize`). Odometry is the true body velocity with a drift drawn per robot
(speeds about 3 % off, a gyroscope bias of about 0.003 rad/s; `--odometry_drift F` scales it) and noise. An extended
Kalman filter over (x, y, yaw, gyroscope bias) integrates it and, every 0.4 s, corrects it with two correlative
matches, each searched over (dx, dy, dyaw) within three standard deviations of the prediction and weighted by its own
score landscape: the last 5 height scans against the drone's elevation map (skipped where the patch has under 2 cm of
relief, as on the flat border), and, with a report's surface map, the range sensor's hits standing above the ground
against the surface map's obstacle cells (a likelihood field; good to about 0.2 m, since the drone's cells cover a
little more than the objects; `--no_object_match` turns it off). `--localize odometry` steers by the odometry alone.
The path follower and the robot's map use the estimate; a respawn restarts it at the true pose.

**Results** (2026-11-29, RTX 5080; the flown mission's report of site 0, 32 robots per walk; the 2.x policy,
`--robot custom`, which stops at the free cell nearest the person. The default robot's walk past the tree, with the
final approach, is in [the results above](#results-2026-11-30-rtx-5080-the-final-approach)):

| Route | Without the option | With it |
|---|---|---|
| pin 50 (person_01, 70 m) on the pins-only map (`--no_surface_obstacles`): it passes tree_01, which no pin marks | 32 / 32 strict, but all 32 robots walk through the tree's trunk (closest 0.0 m) | `--replan`: 32 / 32 strict, none within 0.25 m of an object (closest 0.55 m); 38 new routes |
| pin 39 (person_05), with the surface map and pins-only | 32 / 32 | `--replan`: 32 / 32 and no new route on either map |
| pin 34 (person_08, in the crater) | `--localize odometry`: 31 / 32, error at the end 0.68 m (mean), 3 robots touch the person | `--localize map`: 32 / 32, 0.04 m |
| pin 33 (person_04) | `--localize odometry`: 29 / 32, 2 falls, 0.51 m | `--localize map`: 32 / 32, 0.18 m |
| pin 39, its route over the flat border | | `--localize map`: 31 / 32, 0.25 m; 2,273 object matches applied, every height match skipped as flat |

The object match is what holds the estimate on the border; the one robot that missed there drew the largest drift,
left the match's search window early and never came back into it (2.4 m off at the end, 4.2 m from the person).
Without a surface map the border gives the estimate nothing to hold on to: on the 70 m pins-only route `--replan
--localize map` drifted 3.4 m on average, mapped what it saw in the wrong place and planned again 355 times, and 3 of
32 robots arrived. With these options the walks take 1.3-2x the wall time (the CPU side of the sensing).

**Outputs.** With either option, `sensing.png` (robot 0: its map with the cells it found blocked, every route, where it
walked and, with `--localize`, where it thought it walked and the error over time) and per robot in `summary.json`:
`replans`, `replan_events`, `final_route_length_m`, `mapped_obstacle_cells`, `cleared_obstacle_cells`,
`map_cells_seen` and `localization` (position errors, heading errors, the matches by outcome); totals and settings
under `sensing`; with `--localize`, `walk.csv` has the columns `est_x`, `est_y`, `est_yaw`.

## Tests

```bash
python -m pytest tests/test_teaming_*.py                           # any Python with pytest (task tests need Isaac Lab)
CUDA_VISIBLE_DEVICES= python tests/test_teaming_task.py              # env_isaaclab: task configs + CLI plan mode
CUDA_VISIBLE_DEVICES= python tests/run_cpu_tests.py                  # env_isaaclab: the whole project, these included
```

Traversability on synthetic grids (planes, ledges, noise, holes, footprints, inflation), the cross-slope cost (zero
along the fall line, exact across a plane; A* with direction costs against Dijkstra; the path cost the shortcuts use),
A* optimality against Dijkstra and obstacle avoidance, snapping and smoothing, failure reasons (a start off the map or
boxed in is reported once, not once per person), follower limits / steering / goal / progress and a closed-loop run on
an S-curve, input formats and figures, the apron (added around a survey map, filled in on a site-sized map; drone
cells unchanged, equal to the terrain mesh), the rescue tasks' parity with the velocity task their checkpoint was
trained on (observations, actions, robot, sensors, command ranges, physics settings), the textured site terrain moved
to a render-only mesh (in-memory USD stage), the robot profiles, and the CLI on the ground truth, a survey map and a
drone_gcs mission report (start on the landing pad, drone pins only, the goal pin checked against the truth).

`tests/test_teaming_obstacles.py`: the surface-obstacle mask, its inflation against brute force, a route around an
unpinned box, the mask carried onto the grown grid, `load_surface` on a report folder, and plan mode on a synthetic
ground-station report (with the surface map, `--no_surface_obstacles`, `--obstacle_height 0.5`, a report without
the map; an object on the border the mapping rays did not reach is seen once the apron has its height).
`tests/test_teaming_tour.py`: the order functions against brute force, tours on synthetic maps against
Dijkstra and all permutations, a wall, unreachable people, connected legs and totals, 13 people (2-opt), the
cross-slope cost, `plot_tour`, and the CLI on the ground truth and a synthetic report, where every command of
`tour_legs.sh`, run in plan mode, plans the path of its tour leg. Both run with numpy, scipy
and matplotlib; their CLI tests need Isaac Lab and skip without it. The plan mode was tested on synthetic reports only.
`tests/test_teaming_climb.py`: the climb limit on synthetic ramps, two lanes and walled basins reached through a steep
trench (down but not up, a diagonal climb refused below and allowed above its grade, the detour over the gentle lane,
the smoothed path, the directed reachability against A*, tours that end in a dead end or strand one of two).
`tests/test_teaming_outcome.py`: the strict success rule, the closest object and the measures of a stop
(hand-computed numbers, the body gap against a dense sampling, rows without a position, heading or speed).
`tests/test_rescue_aggregate.py`: the benchmark table
against hand-computed numbers (Wilson interval, pooled counts, older summaries, single-robot summaries, the stops).

The final approach: `tests/test_teaming_approach.py` on synthetic maps (a stop 1 m from a lying person, facing their
centre, at the end of a straight leg; the side a sitting person faces, and a wall that moves the stop; the turn onto
the leg; a pit whose stops all fall towards the person, where the plan is `plan_path`'s bit for bit; a steep start
that lengthens the leg; a leg that would climb too steeply; a drone pin's circle; the margin every stop keeps inside
the goal snap, on the first ring and on one further out). `tests/test_teaming_planner.py`: the cost to every cell
against A* and Dijkstra. `tests/test_teaming_follower.py`: the target past the end of a final
leg, the stop line, a 90 deg turn onto a 2 m leg, a robot beside the leg, a leg that ends where it starts, and every
output without a leg as recorded before (`tests/data/follower_outputs.json`, within 1e-9). `tests/test_teaming_task.py`:
how `--standoff` resolves (the robot's own stop, 0 on a tour), the default in plan mode on site 2 (a straight 2 m leg
to a stop 1 m from the person's outline, facing them; with `--standoff 0` the route to the nearest free cell) and on
site 0 (no stop passes: the route of `--standoff 0`), a goal that is no person (the landing pad: no approach), and the
script's walk with kinematic robots in place of the simulator (the planned leg reaches the command, the robots stop at
the line across it, the measures of every stop in `summary.json` are those of `walk.csv`; with `--standoff 0` no leg
and no line; a walk where no stop passed says so; a leg planned for another look-ahead). `tests/test_teaming_tour.py`:
a leg command plans the leg of its tour, and would end in an approach without its `--standoff 0`.

The robot's own sensing, on synthetic worlds (`tests/_world.py`: terrain as a function, boxes on it, a ray-marched
range sensor, the height scanner, a kinematic robot with a velocity lag):
`tests/test_teaming_traversability.py` also checks the windowed update against a full computation (planes, ledges,
noise, holes, footprints and obstacles; random changes, the grid's edges included; three robot settings).
`tests/test_teaming_online_map.py`: the statistics of a cell, the obstacle test, the robot's view against the drone's.
`tests/test_teaming_replan.py`: the cost along a route, the triggers (the horizon, the cost threshold, checks in a
row, the least time between plans, the final approach and a final leg, a failed plan), the caller's planner of new
routes and their legs, and a robot that maps with its range sensor and goes around a box the drone's map does not
have (through it without `--replan`), also on routes that end in a leg; the same on the demo site's
real terrain and objects, where the route to person_01 brushes the trunk of a tree no pin marks (the detector never
labels trees): the robot sees the trunk 5 m ahead and passes 0.6 m from it (needs Isaac Lab's terrain generator).
`tests/test_teaming_localization.py`: the drift model and the prediction, one match on bumpy ground, flat and
unknown ground and a plane (odometry kept), a ledge (fixed across it, not along it), a match outside the window, and
the closed loop on a 22 m curve: bounded with the map while the odometry drifts, the odometry exactly on flat ground.
The object match (the drone's obstacle cells from a surface map of the synthetic world): one match among four boxes
on flat ground, no objects on the ground or on the map (odometry kept), a fence (fixed across it, not along it), a map
with two boxes moved each its own way (not applied) or all shifted beyond the window (its edge), and the closed loop
with boxes along the curve: bounded on flat ground while the odometry drifts, and on bumpy ground both matches fused,
the error no larger than with the height match alone and below the object match alone.
`tests/test_teaming_onboard.py`: the per-robot bundle (restarts, the hits placed by the estimate, the schedule, the
summaries; the object match only with obstacle cells and `localize="map"`), both options at once in closed loop
(bumpy ground, a box on the route; a corridor of crates the drone mapped on flat ground, where on the height scan
alone the drift moves them onto the route and the robot plans again, and with the object match it does not), a new
route round a box planned with `plan_approach`, whose leg the robot stops at, and `plot_sensing`.
`tests/test_teaming_task.py` also checks the range sensor's config (targets, pattern, the policy's inputs untouched),
the path-following command on a stand-in environment (the plain followers without new routes, a new route, the
pose source, respawns, final legs), and the script's side of a robot's new routes with the final approach: planned
with `plan_approach` on its own map, handed to the command with their leg.
