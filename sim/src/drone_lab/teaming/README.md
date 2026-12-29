# The walk to a person

After the flight, the [walking robot](../../../../quadruped/README.md) gets the drone's height map and the marked
people and objects. It works out where it can walk, plans a way to one person, and walks there in Isaac Sim, over the
same site the drone flew over.

<p align="center">
  <img src="../../../../docs/media/finale.gif" width="884"
       alt="The walking robot follows the route planned on the drone's map and stops in front of the person sitting at the foot of the hill, facing them">
</p>

This film from Isaac Sim still shows the walk before the present one. [How the robot walks
now](../../../../README.md#outside-find-the-people-and-walk-to-them)

## Run it

From `sim/`, in the environment `env_isaaclab`. `demo` is the flight of `scripts/run_demo.sh`.

```bash
# on the drone's map, with a video; then to a person of your choice
python scripts/rescue_finale.py --report ../gcs/runs/demo --video --out walk
python scripts/rescue_finale.py --report ../gcs/runs/demo --goal_pin NUMBER --video --out walk_2

# without a flight, on the simulator's own map: 32 robots at once on another site
python scripts/rescue_finale.py --sar_seed 3 --num_envs 32 --out site3

# only the route, without a GPU
python scripts/rescue_finale.py --plan_only --out plan

# one route past all the people it can reach (also without a GPU), then walk it leg by leg
python scripts/rescue_finale.py --tour --out tour
bash runs/tour/tour_legs.sh --video

# ten sites, one table
../scripts/run_rescue_benchmark.sh --seeds 0-9
```

The numbers for `--goal_pin` are in `report.md` of the flight and differ from flight to flight. Without the option the
robot prefers a person 15 to 25 m away who is lying down. On the drone's map it cannot tell lying from sitting.

The default robot has two walking policies, one for level ground and one for the rest. With `--no_level_policy` the
second one walks everywhere. A walk writes `plan.png`, `walk.png`, `summary.txt` and, with `--video`, `rescue.mp4` to
`runs/<name>/`. The same numbers for a program are in `plan.json`, `walk.csv` and `summary.json`.

| `--robot` | | Physics | Climbs |
|---|---|---|---|
| `custom_rubble` (default) | my robot with [two policies](../../../../quadruped/README.md), one for level ground and one for the rest | PhysX | 22° |
| `custom` | the same robot with its oldest policy, from Isaac Lab 2.3 | PhysX | 15° |
| `go2` | a Unitree Go2; needs a policy of your own with `--checkpoint` | Newton | 22° |

## How it works

![Left: the drone's height map with the route to the person in the crater. Right: the cost of walking, with everything the robot must avoid in dark grey](../../../docs/images/rescue_finale_plan.png)

*A route on the drone's map, to a person lying in a crater. Dark cells on the right are forbidden.*

First the robot works out where it can walk ([`traversability.py`](traversability.py)). The map has cells of 25 cm. A
cell is forbidden if it is steeper than 23°, has a step of more than 15 cm, is too rough, or was never seen by the
drone. The marked objects are forbidden too, and everything the drone's camera saw standing more than 20 cm above the
ground. All this grows by 45 cm, the room the robot needs around its centre. The other cells cost more the steeper and
rougher they are.

Then A* finds the cheapest way over the cells, which is straightened and rounded ([`planner.py`](planner.py)). Walking
across a slope costs extra, so the routes turn on flat ground and go straight down the slopes. The oldest policy ran
away downhill when it turned on ground of 17° or more.

The route ends on a straight leg to a point 1 m from the person, so that the robot arrives facing them
([`approach.py`](approach.py)). The point must be reachable and not too steep. If there is none, the route ends at the
free cell nearest to the person. `--standoff` changes the distance, and 0 turns this off.

On the way the robot steers towards a point on the route 80 cm ahead, at 0.7 m/s, and slows down over the last 1.2 m
([`follower.py`](follower.py)). That gives a speed and a turning rate, and the walking policies do the rest. If it
falls, the simulator puts it back on its feet, twice at most.

A tour visits several people in the cheapest order ([`tour.py`](tour.py)). On the demo site it reaches 8 of the 11
people in 151 m.

## The robot's own sensing

Normally the robot trusts the drone's map and knows its exact position. Two options take that away.

With `--replan` it has a laser of its own that sees 8 m far. It adds what it sees to the map, and plans again when the
next 6 m of its route are blocked. I tested it on the 72 m route to a person at the far end of the site, with a map on
which a tree was missing. Without the option all 32 robots, with the oldest policy, walked through the trunk, which is
not solid in the simulator. With it all 32 planned once more and arrived, and none came closer than 55 cm to anything.

With `--localize` it has to estimate its position. Its odometry is wrong by about 3 % in speed and 0.2° per second in
turning. It corrects that by comparing the ground and the objects around it with the drone's map. I tested it with the
oldest policy. On three routes it ended 4, 18 and 25 cm on average from where it believed it was, and 95 of 96 walks
succeeded. With odometry alone (`--localize odometry`) the first two were 68 and 51 cm. The correction needs something
to compare. The 72 m route follows the flat strip around the site. There, on a map without the objects the drone's
camera had measured, the robots were 3.4 m off on average, and 3 of 32 arrived.

```bash
python scripts/rescue_finale.py --report ../gcs/runs/demo --replan --localize --out own_senses
```

## Results

It is a success if the robot arrives, stands there for 2 seconds without falling, and is then at most 2.5 m from the
centre of the real person. 32 robots walk at once.

On 2026-12-29 the robot got a [new walk](../../../../quadruped/README.md#from-a-shuffle-to-a-walk): a calm trot where
the ground is level, and quicker steps on slopes and rubble. With it 320 of 320 robots arrived on ten sites. One of them
fell on the way, at the bottom of a crater, and was put back on the route. The routes were planned on the simulator's
own map, the steepest climb was 23°, and it all ran on a CPU, on PhysX without Isaac Sim. On the seven sites where a
stop was found, the robots stopped 0.85 to 1.17 m from the person, all 224 faced them within 15°, and the smallest gap
between body and person was 0.40 m.

The new walk has not been on the drone's map yet. Everything below is from the walk before it, measured on 2026-11-30 in
Isaac Sim on an RTX 5080. On the drone's map of the demo site, to five of the people it had found:

| Person | Route | Time | Success | Stops this far from the person's centre | Smallest gap between body and person |
|---|---|---|---|---|---|
| sitting at the foot of a hill (the default) | 17.6 m | 28 s | 32 of 32 | 2.2 m | 1.20 m |
| lying next to the blocks | 12.1 m | 20 s | 32 of 32 | 2.2 m | 0.77 m |
| lying behind the blocks | 29.2 m | 47 s | 32 of 32 | 2.3 m | 0.92 m |
| lying in the crater | 15.7 m | 23 s | 32 of 32 | 1.2 to 1.4 m | 0, it touches them |
| standing at the far end | 71.6 m | 109 s | 32 of 32 | 1.3 m | 0.48 m |

On ten sites, on the simulator's own map, with the planned stop and without it (`--standoff 0`):

| | Planned stop | Nearest free cell |
|---|---|---|
| Success | 320 of 320 | 320 of 320 |
| Falls | 0 | 0 |
| On the seven sites where a stop was found: | | |
| centre of the robot to the person | 0.96 to 1.13 m | 0.61 to 1.09 m |
| robots facing the person within 15° | 208 of 224 | 76 of 224 |
| smallest gap between body and person | 0.49 m | 0.12 m |

The tour of the demo site, walked leg by leg with 32 robots, gave 256 successes of 256.

## Limits

- All of it is simulation, and all routes on a drone's map come from one flight over one site.
- The 32 robots of a walk start almost at the same spot and take the same route. They are not 32 independent tests.
- In the crater every place to stop is too steep. The robots slide 50 to 69 cm towards the person while they stand
  there, and the closest one touches them. The picture below shows an earlier walk there, with the oldest policy.
- The planner stops as close to 1 m as it can, even if the detour is long. The route to the person behind the blocks
  is 29.2 m, and only 16.8 m with `--standoff 0`.
- It works on the standard terrain only, not after a flight with `--terrain_seed`.

![The robot next to the person in the crater at the end of an earlier walk](../../../docs/images/rescue_finale_arrival.jpg)
