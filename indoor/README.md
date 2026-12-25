# Search inside a building

The goal is a walking robot that searches a damaged building without a map: it draws one with a laser and finds its place
on it. The parts exist one by one; they are not connected yet.

| Part | State |
|---|---|
| Where to look next: [frontier exploration](indoor_sar/frontier.py) | works |
| Where am I: [LiDAR SLAM](lidar_slam) in C++, with a ROS 2 node | works, also on [a recording of a real robot](#2-the-slam-on-a-recording-of-a-real-robot); does not close loops yet |
| A building and a laser for the robot in Isaac Lab: [scene](indoor_sar/isaac/scene.py) | works on the physics engine of Isaac Sim; not tried in Isaac Sim itself yet |
| Through rooms and doors with the laser: [training task](indoor_sar/isaac/navigation.py) | ready to train |
| All of it together, and people on the map | next |

<p align="center">
  <img src="docs/slam.png" width="900"
       alt="Three floor plans. Drawn by the odometry alone, the building is bent and the path ends in the wrong place. Drawn by the SLAM, walls and path match the real floor next to it">
</p>

The walking robot on floor 202, 98 m on foot. Left: what its odometry alone would draw. Middle: the map of the SLAM.
Right: the real floor.

## Set-up

Run all commands from the root of the repository, in `env_isaaclab` unless a line says otherwise. Once:

```bash
scripts/download_assets.sh
python -m pip install --no-deps -e quadruped -e indoor
sudo apt install cmake g++ libeigen3-dev libgtest-dev
scripts/check.sh lidar_slam     # builds and tests the SLAM; it needs no ROS
```

## 1. The SLAM on the walking robot

```bash
python indoor/scripts/isaac_slam.py --seed 202 --out runs/isaac --video     # the walk; the video is in runs/isaac
indoor/lidar_slam/build/run_log runs/isaac/floor_202.log --trajectory runs/isaac/slam.tum
python indoor/scripts/evaluate_trajectory.py runs/isaac/floor_202.truth.tum runs/isaac/slam.tum   # how far off it was
```

With `--map runs/isaac/slam.pgm` on the second line, this makes the picture above:

```bash
python indoor/scripts/draw_map.py runs/isaac/floor_202.log runs/isaac/slam.tum runs/isaac/slam.pgm \
    --truth runs/isaac/floor_202.truth.tum --floor 202 --out runs/isaac/slam.png
```

The way is planned beforehand on the floor plan, and the robot is steered by its exact position from the simulator. The
SLAM gets only the laser and the odometry. On floors 200 to 211 (734 m) it was 1.6 cm off on average and never more than
3.3 cm; the odometry alone was up to 13 m off.

Two things are simpler than on a real robot. The odometry is the true motion with a speed error of about 3 %, a small
gyroscope error and noise. And the laser always stays level, although this walking policy leans the body 10 to 30° to one
side. On a real robot that takes a gimbal, or a 3-D LiDAR and the IMU.

With the laser fixed to the body (`--fixed-laser`) the SLAM got lost. So the robot now learns to
[walk upright](../quadruped/README.md#walking-upright). After a short test training the SLAM was 5 cm off on average with a
fixed laser. `--policy model_N.pt` walks with another policy.

These walks were made on a CPU without Isaac Sim: Isaac Lab can also run PhysX, the physics engine of Isaac Sim, by itself
(the Python package `ovphysx`). The small changes this needed are not in the repository.

## 2. The SLAM on a recording of a real robot

<p align="center">
  <img src="docs/real-robot.png" width="900"
       alt="Two maps of one floor of an office building. By the odometry alone the walls lie in a tangle and the path runs off. With the SLAM the rooms, the corridors and the path through them are clear">
</p>

The recording is a [public one](http://hdl.handle.net/1721.1/62287), not mine: a robot drove for 45 minutes and about 500 m
through the Intel Research Lab in Seattle. The SLAM ran on it with the settings of the simulated walks and mapped the
whole floor. By the SLAM the robot ended 4 cm from where it had started; by the odometry alone it would have been 62 m
away.

There is no ground truth, so I checked 252 moments when the robot was back where it had been before. In half of them the
old and the new walls are less than 2 cm apart, in a quarter more than 20 cm, and never more than 39 cm. With 2 mm of
noise on the ranges, in five more runs, the worst was between 25 and 63 cm. That is what closing loops would repair.

A [second recording](http://hdl.handle.net/1721.1/62274), from MIT, fails. The robot leaves the map, which is 60 m wide,
for 20 seconds, and after that the corridors are drawn twice. With a map of 120 m they are drawn once.

To repeat it, make a folder `logs/` and download `intel.script.gz` into it, in a browser, from the page of the recording:

```bash
python indoor/scripts/convert_recording.py logs/intel.script.gz logs/intel.log
indoor/lidar_slam/build/run_log logs/intel.log --trajectory logs/intel.tum --map logs/intel.pgm
python indoor/scripts/check_returns.py logs/intel.log logs/intel.tum --pairs 1000    # where the robot came back
python indoor/scripts/draw_map.py logs/intel.log logs/intel.tum logs/intel.pgm --out logs/intel.png
```

The video on the [front page](../README.md#inside-search-a-building) needs ffmpeg and OpenCV, which `vision` has:

```bash
mkdir -p logs/movie && indoor/lidar_slam/build/run_log logs/intel.log --trajectory logs/intel.tum --movie logs/movie
python indoor/scripts/draw_movie.py logs/intel.log logs/intel.tum logs/movie --out logs/intel.mkv
scripts/make_gif.sh logs/intel.mkv docs/media/slam.gif --dashboard --no-denoise --width 744 --fps 12 --hold 2 --colors 64
```

Both recordings are in the public domain (CC0): Dieter Fox, *intel_lab*, and Cyrill Stachniss, *mit-csail-3rd-floor*,
Radish data sets, DSpace@MIT, 2010.

## 3. Training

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

## 4. Live in ROS 2

The simulator writes into a pipe and ROS 2 reads from it, so the simulator needs no ROS. For Ubuntu 22.04 that is
`ros-humble-desktop` and `ros-dev-tools`
([how to install them](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)); Jazzy works too.

```bash
# terminal 1, without conda
source /opt/ros/humble/setup.bash
colcon build --base-paths indoor/lidar_slam --cmake-args -DCMAKE_BUILD_TYPE=Release && source install/setup.bash
mkdir -p runs/live && mkfifo runs/live/floor_202.log
ros2 launch lidar_slam demo.launch.py log:=$PWD/runs/live/floor_202.log rate:=1000.0 rviz:=true

# terminal 2, in env_isaaclab
python indoor/scripts/isaac_slam.py --seed 202 --out runs/live
```

`rate:=1000.0` shows every scan as soon as it comes. Ctrl+C ends terminal 1.

## How it decides where to go

A frontier is the border between floor the map knows and what nobody has seen. The robot goes to the nearest one it can
reach, looks around and picks again. When none is left, it has seen everything it can get to. On 12 random floors in a
simple 2-D simulator it mapped all of it; there it knew its exact position, and the laser made no mistakes.

<p align="center">
  <img src="docs/explore.png" width="900"
       alt="Six moments of one exploration: the robot's map grows from one room to the whole floor, with the path driven, the frontier chosen at each moment and the other frontiers">
</p>

## How the SLAM works

For every scan it

1. takes the robot's own motion out of the scan, because the laser turns while the robot moves on
   ([`deskew.cpp`](lidar_slam/src/deskew.cpp)),
2. moves its position by what the odometry says ([`slam.cpp`](lidar_slam/src/slam.cpp)),
3. corrects it so that the scan lies on the walls of the map: point-to-line ICP, with the odometry deciding where the
   walls say nothing, as along a corridor ([`scan_matcher.cpp`](lidar_slam/src/scan_matcher.cpp)).

After every 20 cm or 10° it also draws the scan on the map, a log-odds occupancy grid
([`occupancy_grid.cpp`](lidar_slam/src/occupancy_grid.cpp)). Drawing every scan would add the small errors of a standing
robot again and again.

A typical scan takes less than half a millisecond on one core, because the nearest walls are searched only where points
of the scan fall ([`nearby_walls.cpp`](lidar_slam/src/nearby_walls.cpp)).

The [ROS 2 node](lidar_slam/src/lidar_slam_node.cpp) has the topics and frames of `slam_toolbox`, so either can be used.
Both on the 12 walks of section 1, over ROS topics:

| | Off on average | Worst floor | Most at any moment |
|---|---|---|---|
| Odometry alone | 2.2 m | 5.0 m | 13.4 m |
| `slam_toolbox` 2.8.5, default settings | 5.7 cm | 11.0 cm | 19.7 cm |
| **`lidar_slam`** | **1.6 cm** | **2.0 cm** | **3.3 cm** |

The averages are root mean squares over a walk. The settings of `lidar_slam` were chosen on other floors; `slam_toolbox`
was not tuned. The simulated laser is a good one (1.5 cm noise). With the noise of a cheap one (1 cm plus 1 % of the
distance) `lidar_slam` was 11 cm off, on 12 drives in the 2-D simulator below.

The laser of these walks measures all rays at once. A real one needs about 0.1 s for a turn. On 12 drives in the 2-D
simulator below, with such a laser (`make_lidar_log.py --turning`), `lidar_slam` was 3.5 cm off, and 21 cm without
step 1. With a laser that measures all rays at once it was 2.8 cm.

Some drivers list the rays the wrong way round and do not say so; `rplidar_ros` does. With such a laser
(`--turning backwards`) step 1 would do harm: 1.6 m instead of 20 cm. So at first two SLAMs run side by side, one for
each order, until the robot turns and the scans of one of them do not fit its map
([`turning_laser_slam.cpp`](lidar_slam/src/turning_laser_slam.cpp)). That gives 3.5 cm, too.

The ROS 2 node also notices drivers that stamp a scan when it is complete, not at its first ray, as `ldlidar_stl_ros2`
does, and it does not believe times that cannot be. This was tested with simulated scans that look like those of these
drivers, not yet with a real laser.

It cannot do two things yet: close loops, and find itself again after being carried away.

## Without Isaac Lab

In any environment with Python 3.12, for example `vision`:

```bash
sudo apt install cmake g++ libeigen3-dev libgtest-dev
python -m pip install numpy scipy matplotlib pytest
python indoor/scripts/make_lidar_log.py --seed 200 --out logs      # a drive in a simple 2-D simulator
scripts/check.sh indoor lidar_slam                                 # the tests; also builds the SLAM
indoor/lidar_slam/build/run_log logs/floor_200.log --trajectory logs/slam.tum --map logs/slam.pgm
python indoor/scripts/evaluate_trajectory.py logs/floor_200.truth.tum logs/slam.tum
python indoor/scripts/draw_map.py logs/floor_200.log logs/slam.tum logs/slam.pgm \
    --truth logs/floor_200.truth.tum --floor 200 --out logs/slam.png
python indoor/scripts/explore_demo.py --seed 3 --out logs/explore.png   # the picture of the exploration
```

On this drive the SLAM is about 3 cm off on average. The table above is about the walks of the four-legged robot.

In ROS 2, after the `colcon build` of section 4,
`ros2 launch lidar_slam demo.launch.py log:=$PWD/logs/floor_200.log rate:=3.0 rviz:=true` plays the drive. To compare
with `slam_toolbox`, use two terminals with both `setup.bash` files of section 4:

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
