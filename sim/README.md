# The simulation

The Isaac Sim part of the project: the disaster site, the drone that searches it, and the walk to a person the drone
found. It runs on Isaac Lab 3.0 and Isaac Sim 6.2. The [ground station](../gcs/README.md), which finds the people, is
a program of its own.

<p align="center">
  <img src="../docs/media/flight.gif" width="800"
       alt="Isaac Sim chase view: the drone flies a survey line over the gravel yard, its mapping rays glowing on the ground, past the forklift and the people around it">
</p>

## Run it

Set up the two conda environments as in the [main README](../README.md#run-it). From the root of the repository:

```bash
scripts/download_assets.sh       # once: the trained policies and the detector
scripts/run_demo.sh --finale     # ground station and flight, then the walk to a person
```

To start the parts by hand, use two terminals:

```bash
# in gcs/, environment vision: the ground station, which waits for the drone
python scripts/gcs.py --name my_flight --weights ../downloads/drone_sar_yolo26n.pt --exit-on-end

# in sim/, environment env_isaaclab: the flight
python scripts/sar_mission.py --checkpoint ../downloads/arl-robot-1_policy.pt --viz kit --video --out my_flight

# in sim/, after the landing: the walk
python scripts/rescue_finale.py --report ../gcs/runs/my_flight --video --out my_walk
```

All further commands are for `sim/` and `env_isaaclab`. Results go to `sim/runs/<name>/`. Every script explains its
options with `--help`. These are the ones of the flight I use most:

| `sar_mission.py` | |
|---|---|
| `--viz kit` | open the Isaac Sim window; without it the flight runs without one |
| `--video` | record the view of the window, `mission.mp4` |
| `--seed N` | another layout of people and objects; 0 is the demo site |
| `--terrain_seed N` | another terrain under them |
| `--no_gcs` | fly without a ground station |
| `--max_time S` | stop after S seconds of flight |

## The flight

![The Isaac Sim view of the flight next to the ground station, which has marked five people so far](docs/images/sar_mission_demo.jpg)

*75 seconds into the flight. Left: Isaac Sim. Right: the ground station.*

The pilot is a neural network trained by reinforcement learning on a task that comes with Isaac Lab. It learned to fly
to a point about a metre away and hover there. To make it fly a long path, the script moves that point along the path
and lets it wait when the drone is a metre behind. The network was not trained for moving points and never gets much
faster than 1.3 m/s, however fast the point moves.

The path goes back and forth over the site in 8 lines, 5 m apart and 4 m above the highest hill. With take-off and
landing it is 428 m long. Ten times a second the drone measures the ground with 441 vertical rays and takes a colour
and a depth image, with 1.5 cm of ground per pixel. All of it goes to the ground station over a local socket, about 22
MB per second of flight. If the ground station is slow or missing, frames are dropped and the flight goes on.

One flight over the demo site, with both windows open and the video on, on an RTX 5080:

| | |
|---|---|
| Flight | 6 min 16 s, landed 7 mm from the centre of the pad |
| People found | all 10 in the survey area, 6 cm off on average, no false alarm |
| All people and objects found | 40 of 41; the missing one is a responder outside the survey area whom the camera never saw |
| Map | 100 % of the area scanned, 99.8 % photographed; heights 4 mm off where the ground has no step, 10 cm (RMSE) with the walls |
| Speed | 1.45 times real time, with 6.3 GiB of GPU memory at the peak |

## The site

![The disaster site: collapsed buildings, hills, a crater, sand pyramids, trees and the landing pad in the corner](docs/images/sar_overview.jpg)

40 × 40 m of hills, rubble, blocks, stairs and a crater, with a flat strip around it. On it are 6 to 10 victims, two
or three responders, a forklift, crates, barrels, pallets, cones and trees. The same seed always gives the same site.
How it is made, and how to look at one without flying: [src/drone_lab/sar](src/drone_lab/sar/README.md).

## The walk to a person

<p align="center">
  <img src="../docs/media/finale.gif" width="884"
       alt="The walking robot follows the route planned on the drone's map and stops in front of the person sitting at the foot of the hill, facing them">
</p>

The [walking robot](../quadruped/README.md) gets the drone's height map and the marked people and objects. It plans a
way over the rubble and walks to a person. On ten layouts of the site, planned on the simulator's own map, 320 of 320
walks arrived without a fall. On the drone's map of the demo site 160 of 160 arrived with the walk before the present
one, which is also the one in the film. How it plans, what I measured and what it cannot do:
[src/drone_lab/teaming](src/drone_lab/teaming/README.md).

## Many sites

One flight or one walk says little about the next site. Two scripts in `../scripts` repeat them without windows and put
the results in one table:

```bash
../scripts/run_benchmark.sh --seeds 0-9           # flights, with the ground station
../scripts/run_rescue_benchmark.sh --seeds 0-9    # walks, 32 robots on each site
```

The [results of the walks](src/drone_lab/teaming/README.md#results) come from the second one. I have not run the first
one yet.

## Only the map

`survey_map.py` flies over the bare terrain, without objects or a ground station, and compares the map with the real
heights:

```bash
python scripts/survey_map.py --checkpoint ../downloads/arl-robot-1_policy.pt --out survey \
    --video --camera chase --show_rays
```

<p align="center">
  <img src="docs/images/isaac_map_with_trajectory.png" width="560"
       alt="The height map of the survey area in grey, with the flown path in blue on top of it">
</p>

On the flight in the picture, 456 m in 457 s, the drone was at most 5.3 cm off its path, and the map has no holes. In
the 88 % of the cells without a step the heights are 1.0 cm off (RMSE). With all cells it is 7.5 cm, because a cell of
25 cm has only one height, also when a wall runs through it. `--pattern spiral` flies another path, and with
`--num_envs 3` three drones share the area.

![The drone over the bare terrain, following the red ball along the blue points; yellow points show where its rays hit](docs/images/isaac_chase_view.jpg)

*The red ball is the point the drone chases.*

## Train the pilot

```bash
isaaclab train --rl_library rsl_rl --task IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1 \
    --num_envs 4096 --max_iterations 1500 --seed 42

# write exported/policy.pt next to the newest checkpoint; play runs on after that, so it gets a time limit
timeout --signal=INT 600 isaaclab play --rl_library rsl_rl \
    --task IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1 --num_envs 16 --checkpoint latest
ls -t logs/rsl_rl/arl_robot_1_track_position_state_based/*/exported/policy.pt | head -1
```

Give that file to `--checkpoint` of the scripts above. The map above was flown after 1,300 iterations. I did not write
down which training run the released policy comes from.

There is also a task of my own, `DroneLab-TrackTrajectory-ARL-Robot-1-v0`, in which the drone learns to follow a
moving point and sees where it will be next. I hope for faster flights from it. `sar_mission.py --pilot trajectory`
flies with such a policy, but no mission has been flown with one yet.

```bash
python -m pip install --no-deps -e .    # so that isaaclab finds the task
isaaclab train --rl_library rsl_rl --task DroneLab-TrackTrajectory-ARL-Robot-1-v0 --num_envs 4096
```

## Without a GPU

These need Isaac Lab, but no GPU:

```bash
python scripts/preview_area.py                       # the terrain and the planned flight
python scripts/synthetic_survey.py --out synthetic   # a survey with a simple stand-in for the drone
python scripts/sar_preview.py --no_sim               # a map of the people and objects
python scripts/rescue_finale.py --plan_only          # the way to a person
python -m pytest tests                               # without Isaac Lab, the tests that need it are skipped
```

## Limits

- Nothing here has flown or walked outside the simulator. The drone knows its exact position, and there is no wind.
- The people do not move.
- No mission has been flown on another terrain (`--terrain_seed`) yet, and the walk works on the standard one only.
- The drone needs PhysX. Isaac Lab has no model of its rotors for the Newton engine.
