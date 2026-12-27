# Search inside a building

A walking robot searches a damaged building on its own and without a map: it draws one with a laser, finds its place on
it, and decides where to look next. When nothing is left that it can get to, it walks back to the start. What is still
missing are the people: the robot has to find them on its way and put them on the map.

<p align="center">
  <img src="../docs/media/explore_walking.gif" width="900"
       alt="A four-legged robot walks from room to room through a building with rubble in it. Next to it its map grows with every door it passes, until all rooms are on it and it is back where it started">
</p>

The robot in a building it has never seen, simulated in Isaac Lab, 5 minutes in 25 seconds. Right: what it knows, in
white. Orange is the way it has walked. Green are the places where its map ends, and the way it wants to go next.

| Part | State |
|---|---|
| Where am I: [LiDAR SLAM](lidar_slam) in C++, with a ROS 2 node | works, also on [recordings of real robots](#3-the-slam-on-recordings-of-real-robots) |
| Where to look next, and how to get there: [explorer](explorer) in C++, with ROS 2 nodes | works together with the SLAM |
| Both on the walking robot in Isaac Lab: [`isaac_explore.py`](scripts/isaac_explore.py) | [works](#1-exploring-on-its-own) on the physics engine of Isaac Sim; not tried in Isaac Sim itself yet |
| Through rooms and doors with the laser: [training task](indoor_sar/isaac/navigation.py) | ready to train |
| People on the map | next |

## Set-up

Run all commands from the root of the repository, in `env_isaaclab` unless a line says otherwise. Once:

```bash
scripts/download_assets.sh
python -m pip install --no-deps -e quadruped -e indoor
sudo apt install cmake g++ libeigen3-dev libgtest-dev
scripts/check.sh lidar_slam explorer     # builds and tests the C++ parts; they need no ROS
```

## 1. Exploring on its own

### The walking robot

```bash
python indoor/scripts/isaac_explore.py --floors 202 --out runs/explore --video    # one robot, with a video from above
python indoor/scripts/isaac_explore.py --floors 200-231 --out runs/explore        # 32 robots, each on a floor of its own
```

Ten times a second the C++ program [`pilot`](explorer/src/pilot_main.cpp) gets what the robot could measure itself: its
laser and its odometry. It draws the map, finds the robot on it, plans, and says how fast to go. The walking policy of
[`quadruped/`](../quadruped/README.md) turns that into steps. The robot starts in any direction and does not know which.

I tested it once on 48 new floors of 24 m x 16 m, with the released walking policy. All 48 robots saw everything they
could get to through passages of 1.1 m, and came back to the start. None fell, and none touched a wall with its trunk,
hips or thighs. That took 3.2 minutes and 88 m on average, and the SLAM was 2 cm off. On 9 of the floors rubble closes
doors, and there is hardly more than one room to see.

A robot with legs does not do exactly as it is told, and that made three things harder than in the simple simulator
below:

- It ignores small speeds. Told to go back at 5 cm/s, it stands. So `SpeedControl` in [`pilot.py`](indoor_sar/pilot.py)
  adds up how far the robot has fallen behind, and asks for more until it moves.
- It sways, and in a doorway it can get so close to the frame that every movement seems to lead into it. Then it
  [plans a way out](#how-it-decides-where-to-go), like somebody who parks a car.
- Its legs reach farther than its trunk: while it walks it needs about 1.1 m x 0.7 m.

Some things are simpler than on a real robot: the laser stays level although the body leans, it measures all rays at
once, and the odometry is the true motion with [small errors](#2-the-slam-on-the-walking-robot). With the laser fixed to
the body, and a policy that had been trained for a short time to [walk upright](../quadruped/README.md#walking-upright),
31 of 32 robots came back and one fell, but only 21 saw everything: when the body leans, the laser hits the ground, and
the SLAM takes that for a wall.

The right half of the video above is made with the lines below. The left half is drawn from the recorded poses of the
robot with three.js, not by Isaac Sim.

```bash
python indoor/scripts/draw_exploration.py indoor/explorer/floors/floor_202.pgm runs/explore/film_202 --out logs/walk.mkv
```

### In a simple 2-D simulator

<p align="center">
  <img src="../docs/media/explore.gif" width="900"
       alt="A robot drives through a building from room to room. Its map grows with every door it passes, until all rooms are on it, and then it drives back to where it started">
</p>

```bash
mkdir -p logs/film
indoor/explorer/build/explore_floor indoor/explorer/floors/floor_202.pgm --seed 202 --film logs/film
python indoor/scripts/draw_exploration.py indoor/explorer/floors/floor_202.pgm logs/film --out logs/explore.png
```

The last line needs OpenCV, which the environment `vision` has.

The simulated robot is as long as the trunk of the walking one, 0.9 m, and 0.44 m wide. Its laser turns while it drives,
its odometry drifts, and it takes 0.3 s until it drives as it is told. It knows only what laser and odometry say, seen
from its start: it drives on the map of the SLAM, by the pose of the SLAM.

I drew 100 new floors for a test. On all of them the robot saw everything it could get to through passages of 0.9 m,
never touched a wall, and came back to the start. That took 3.8 minutes and 107 m on average, and the SLAM was 3 cm off.
On 16 of them rubble closes doors, and there is hardly more than one room to see. This draws one of these floors:

```bash
python indoor/scripts/make_floor.py --seed 1100 --out logs/floor_1100.pgm
```

What it cannot do are large halls. Where the laser, which sees 8 m far, reaches no wall, the map does not grow, and the
SLAM has nothing to hold on to. A hall of 20 m x 14 m worked, but of one of 24 m x 16 m it saw only about 80 % in 15
minutes.

ROS 2 on Ubuntu 22.04 is `ros-humble-desktop` and `ros-dev-tools`
([how to install them](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)); Jazzy works too. In a
terminal without conda:

```bash
source /opt/ros/humble/setup.bash
colcon build --base-paths indoor/lidar_slam indoor/explorer --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
ros2 launch explorer demo.launch.py rviz:=true rate:=3.0
```

There the simulated robot, the SLAM and the explorer are three nodes. `explorer.launch.py` starts only the last two, for
another robot. It has to publish `scan`, with a laser that sees all round, and on tf its odometry and where the laser
is, and to drive by `cmd_vel`. Its size and speed are arguments, for example `front:=0.3 side:=0.2 speed:=0.3`: a
simulated robot like that managed 20 of 20 floors. For a wider one make `narrow` larger, too: at least 0.06 m more than
`side`. One with legs may also step sideways: `sideways:=0.2`.

With another SLAM, start only `ros2 run explorer explorer_node`. I tried it with `slam_toolbox`.

## 2. The SLAM on the walking robot

<p align="center">
  <img src="docs/slam.png" width="900"
       alt="Three floor plans. Drawn by the odometry alone, the building is bent and the path ends in the wrong place. Drawn by the SLAM, walls and path match the real floor next to it">
</p>

The walking robot on floor 202, 98 m on foot. Left: what its odometry alone would draw. Middle: the map of the SLAM.
Right: the real floor.

```bash
python indoor/scripts/isaac_slam.py --seed 202 --out runs/isaac --video     # the walk; the video is in runs/isaac
indoor/lidar_slam/build/run_log runs/isaac/floor_202.log --trajectory runs/isaac/slam.tum
python indoor/scripts/evaluate_trajectory.py runs/isaac/floor_202.truth.tum runs/isaac/slam.tum   # how far off it was
```

With `--map runs/isaac/slam.pgm` on the second line, this makes the picture:

```bash
python indoor/scripts/draw_map.py runs/isaac/floor_202.log runs/isaac/slam.tum runs/isaac/slam.pgm \
    --truth runs/isaac/floor_202.truth.tum --floor 202 --out runs/isaac/slam.png
```

The way is planned beforehand on the floor plan, and the robot is steered by its exact position from the simulator. The
SLAM gets only the laser and the odometry. On floors 200 to 211 (734 m) it was 1.8 cm off on average and never more than
6.6 cm; the odometry alone was up to 13 m off.

Two things are simpler than on a real robot. The odometry is the true motion with a speed error of about 3 %, a small
gyroscope error and noise. And the laser always stays level, although this walking policy leans the body 10 to 30° to one
side. On a real robot that takes a gimbal, or a 3-D LiDAR and the IMU.

With the laser fixed to the body (`--fixed-laser`) the SLAM got lost. So the robot now learns to
[walk upright](../quadruped/README.md#walking-upright). After a short test training the SLAM was 5 cm off on average with a
fixed laser. `--policy model_N.pt` walks with another policy.

These walks were made on a CPU without Isaac Sim: Isaac Lab can also run PhysX, the physics engine of Isaac Sim, by itself
(the Python package `ovphysx`). The small changes this needed are not in the repository.

## 3. The SLAM on recordings of real robots

<p align="center">
  <img src="docs/real-robot.png" width="900"
       alt="Two maps of one floor of an office building. By the odometry alone the walls lie in a tangle and the path runs off. With the SLAM the rooms, the corridors and the path through them are clear">
</p>

The recording is a [public one](http://hdl.handle.net/1721.1/62287), not mine: a robot drove for 45 minutes and about 500 m
through the Intel Research Lab in Seattle. The SLAM ran on it with the settings of the simulated walks and mapped the
whole floor.

There is no ground truth, so I checked 242 moments when the robot was back where it had been before. In half of them the
old and the new walls are about 1 cm apart, in nine out of ten less than 3 cm, and never more than 5 cm. In five more
runs with 2 mm of noise on the ranges the worst was between 4 and 8 cm. Before the SLAM [closed loops](#closing-loops), a
quarter were more than 20 cm apart, and the worst 39 cm.

A [second recording](http://hdl.handle.net/1721.1/62274), from MIT, is harder: 370 m on a floor of 50 m x 60 m, and once
the odometry stands still for a second and then jumps by 50°. The SLAM maps the whole floor here, too, but less exactly:
in the room where the robot had started, the walls are 29 cm apart when it comes back, and 5 to 30 cm in five more runs.

To repeat it, make a folder `logs/` and download `intel.script.gz` into it, in a browser, from the page of the recording:

```bash
python indoor/scripts/convert_recording.py logs/intel.script.gz logs/intel.log
indoor/lidar_slam/build/run_log logs/intel.log --corrected logs/intel.tum --map logs/intel.pgm
python indoor/scripts/check_returns.py logs/intel.log logs/intel.tum --pairs 1000    # where the robot came back
python indoor/scripts/draw_map.py logs/intel.log logs/intel.tum logs/intel.pgm --out logs/intel.png
```

`--corrected` is the way of the robot as the SLAM knows it in the end. `--trajectory` is where the robot thought it was at
every moment, before it had closed the later loops.

The video on the [front page](../README.md#inside-search-a-building) needs ffmpeg and OpenCV, which `vision` has:

```bash
mkdir -p logs/movie && indoor/lidar_slam/build/run_log logs/intel.log --movie logs/movie
python indoor/scripts/draw_movie.py logs/intel.log logs/movie --out logs/intel.mkv
scripts/make_gif.sh logs/intel.mkv docs/media/slam.gif --dashboard --no-denoise --width 744 --fps 12 --hold 2 --colors 64
```

Both recordings are in the public domain (CC0): Dieter Fox, *intel_lab*, and Cyrill Stachniss, *mit-csail-3rd-floor*,
Radish data sets, DSpace@MIT, 2010.

## 4. Training

The robot learns to walk to a goal in a building it does not know, without bumping into anything. It has no map. It sees
its laser, its own motion, and where the goal is. It decides how fast to walk and turn; the walking itself is the policy
it already has. So train that one to [walk upright](../quadruped/README.md#walking-upright) first.

```bash
isaaclab train --rl_library rsl_rl --task Indoor-Navigation-Custom-Quad-v0
isaaclab play --rl_library rsl_rl --task Indoor-Navigation-Custom-Quad-v0 --num_envs 16 --checkpoint latest --viz kit
python indoor/scripts/eval_navigation.py --checkpoint "$(ls -v logs/rsl_rl/indoor_navigation/*/model_*.pt | tail -1)"
python indoor/scripts/eval_navigation.py --policy shortest
```

The training opens no window and writes to `logs/rsl_rl/indoor_navigation/`. It should take about an hour on an
RTX 5080; watch `Episode_Termination/reached`, the share of robots that got to their goal. `play` shows the newest policy
until Ctrl+C. The third line measures it on 48 floors it was not trained on; the last one does the same with a robot that
knows the floor plan, for comparison.

The full training has not been run yet. After 20 of the 300 rounds, on a CPU with 512 robots, the policy reached 156 of
200 goals on those floors. The robot that knows the floor plan reached 198.

## 5. The walking robot live in ROS 2

The simulator writes into a pipe and ROS 2 reads from it, so the simulator needs no ROS.

```bash
# terminal 1, without conda, after the `colcon build` of section 1
mkdir -p runs/live && mkfifo runs/live/floor_202.log
ros2 launch lidar_slam demo.launch.py log:=$PWD/runs/live/floor_202.log rate:=1000.0 rviz:=true

# terminal 2, in env_isaaclab
python indoor/scripts/isaac_slam.py --seed 202 --out runs/live
```

`rate:=1000.0` shows every scan as soon as it comes. Ctrl+C ends terminal 1.

## How it decides where to go

A frontier is the border between floor the map knows and what nobody has seen (Yamauchi, 1997). Once a second the robot

1. looks for the frontiers on the newest map, and drives to the nearest one it can get to
   ([`frontiers.cpp`](explorer/src/frontiers.cpp)). It keeps its target until another one is a metre nearer
   ([`explorer.cpp`](explorer/src/explorer.cpp)),
2. plans the way with Dijkstra. A metre close to a wall counts up to ten times, so the way keeps to the middle of rooms
   and doors ([`ways.cpp`](explorer/src/ways.cpp)).

With every scan it tries out about 40 commands in its head, and looks where each would bring it in a second. Those on
which its body would hit something are out, and of the others it takes the best: a small version of the dynamic window
approach (Fox, Burgard and Thrun, 1997; [`follower.cpp`](explorer/src/follower.cpp)).

In a tight place that is not enough: every single movement leads to a wall, or the robot goes to and fro. Then it
searches for a whole way out, over places and directions, as one parks a car: A* with the outline of its body
([`way_out.cpp`](explorer/src/way_out.cpp)). It follows that to its end.

When it has neither come nearer to a target than before nor seen anything new for 15 s, it gives something up: if there
is a tight place just ahead, it closes that and looks for another way, else it leaves the target. When no frontier is
left, it goes back to the start.

## How the SLAM works

For every scan it

1. takes the robot's own motion out of the scan, because the laser turns while the robot moves on
   ([`deskew.cpp`](lidar_slam/src/deskew.cpp)),
2. moves its position by what the odometry says ([`slam.cpp`](lidar_slam/src/slam.cpp)),
3. corrects it so that the scan lies on the walls it has drawn during the last 12 m: point-to-line ICP, with the
   odometry deciding where the walls say nothing, as along a corridor
   ([`scan_matcher.cpp`](lidar_slam/src/scan_matcher.cpp)),
4. looks whether it is back in a place it drew long ago ([below](#closing-loops)).

After every 20 cm or 10° it also draws the scan on the map, a log-odds occupancy grid
([`occupancy_grid.cpp`](lidar_slam/src/occupancy_grid.cpp)). Drawing every scan would add the small errors of a standing
robot again and again.

A typical scan takes less than half a millisecond on one core, because the nearest walls are searched only where points
of the scan fall ([`nearby_walls.cpp`](lidar_slam/src/nearby_walls.cpp)). Once a metre it takes about 25 ms, to look for a
known place. When a loop closes in a large building, that takes 0.1 s, and drawing the map again 0.3 s.

### Closing loops

On a long way round, small errors add up. When the robot comes back, it thinks that it is half a metre beside the place
it knows, and would draw the same walls twice. So once a metre it

1. draws a small map from the old scans around, and tries out where its scan fits on it
   ([`wide_search.cpp`](lidar_slam/src/wide_search.cpp)),
2. believes the best place only if three quarters of the scan lie on the old walls, if no other place fits nearly as
   well, if the robot can be that far off after the way it has driven since, and if the next two scans say the same
   ([`loop_closer.cpp`](lidar_slam/src/loop_closer.cpp)),
3. moves all the scans it has drawn so that every step between them and every loop fits as well as possible: a pose graph,
   solved with Gauss-Newton on a sparse system ([`pose_graph.cpp`](lidar_slam/src/pose_graph.cpp)),
4. draws the map again.

Step 2 matters most, because one wrong loop bends the whole map. In the MIT building a scan fits at one pillar as well as
at the next, 1.6 m farther on, and between equal shelves one aisle looks just like the other.

### How exact it is

The [ROS 2 node](lidar_slam/src/lidar_slam_node.cpp) has the topics and frames of `slam_toolbox`, so either can be used.
Both on the 12 walks of section 2, over ROS topics:

| | Off on average | Worst floor | Most at any moment |
|---|---|---|---|
| Odometry alone | 2.2 m | 5.0 m | 13.4 m |
| `slam_toolbox` 2.8.5, default settings | 5.7 cm | 11.0 cm | 19.7 cm |
| **`lidar_slam`** | **1.8 cm** | **3.3 cm** | **6.6 cm** |

The averages are root mean squares over a walk. I tuned `lidar_slam`, also with these floors in view, and `slam_toolbox`
not at all. The simulated laser is a good one (1.5 cm noise). With the noise of a cheap one (1 cm plus 1 % of the
distance) `lidar_slam` was 12 cm off, on 12 drives recorded with [`make_lidar_log.py`](scripts/make_lidar_log.py).

The laser of these walks measures all rays at once. A real one needs about 0.1 s for a turn. On the 12 recorded drives
with such a laser (`make_lidar_log.py --turning`), `lidar_slam` was 3.7 cm off, and 17 cm without step 1. With a laser
that measures all rays at once it was 3.4 cm.

Some drivers list the rays the wrong way round and do not say so; `rplidar_ros` does. With such a laser
(`--turning backwards`) step 1 would do harm: 1.4 m instead of 18 cm. So at first two SLAMs run side by side, one for
each order, until the robot turns and the scans of one of them do not fit its map
([`turning_laser_slam.cpp`](lidar_slam/src/turning_laser_slam.cpp)). That gives 4 cm here, too.

The ROS 2 node also notices drivers that stamp a scan when it is complete, not at its first ray, as `ldlidar_stl_ros2`
does, and it does not believe times that cannot be. This was tested with simulated scans that look like those of these
drivers, not yet with a real laser.

It cannot do one thing yet: find itself again after being carried away.

## Without Isaac Lab

In any environment with Python 3.12, for example `vision`:

```bash
sudo apt install cmake g++ libeigen3-dev libgtest-dev
python -m pip install numpy scipy matplotlib pytest
python indoor/scripts/make_lidar_log.py --seed 200 --out logs      # records a simulated drive
scripts/check.sh lidar_slam explorer indoor                        # builds the C++ parts and runs the tests
indoor/lidar_slam/build/run_log logs/floor_200.log --trajectory logs/slam.tum --map logs/slam.pgm
python indoor/scripts/evaluate_trajectory.py logs/floor_200.truth.tum logs/slam.tum
python indoor/scripts/draw_map.py logs/floor_200.log logs/slam.tum logs/slam.pgm \
    --truth logs/floor_200.truth.tum --floor 200 --out logs/slam.png
```

On this drive the SLAM is about 4 cm off on average. The table above is about the walks of the four-legged robot.

In ROS 2, after the `colcon build` of section 1,
`ros2 launch lidar_slam demo.launch.py log:=$PWD/logs/floor_200.log rate:=3.0 rviz:=true` plays the drive. To compare
with `slam_toolbox`, use two terminals with both `setup.bash` files of section 1:

```bash
# terminal 1
sudo apt install ros-$ROS_DISTRO-slam-toolbox
sed 's/base_frame: .*/base_frame: base_link/' \
    /opt/ros/$ROS_DISTRO/share/slam_toolbox/config/mapper_params_online_sync.yaml > logs/toolbox.yaml
ros2 launch slam_toolbox online_sync_launch.py use_sim_time:=true slam_params_file:=$PWD/logs/toolbox.yaml

# terminal 2
ros2 run lidar_slam play_log --ros-args -p log:=$PWD/logs/floor_200.log -p rate:=3.0 -p trajectory:=$PWD/logs/toolbox.tum
python indoor/scripts/evaluate_trajectory.py logs/floor_200.truth.tum logs/slam.tum logs/toolbox.tum
```
