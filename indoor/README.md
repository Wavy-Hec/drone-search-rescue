# indoor_sar: indoor search and rescue with SLAM

The sister project of the drone mission, **in progress**. A ground robot explores a damaged building with no GPS
and no true pose: it finds its own position and builds the map with SLAM, drives to the edges of what it has
mapped, and pins the people it finds on its own map. Isaac Sim knows the truth, so every error can be measured.

| Piece | State |
|---|---|
| Frontier exploration ([`indoor_sar/frontier.py`](indoor_sar/frontier.py)): where to drive next on an occupancy grid | done, tested in the stand-in |
| 2-D stand-in ([`indoor_sar/standin.py`](indoor_sar/standin.py)): a floor plan, a range sensor and the explore loop, planned with drone_lab's A* | done |
| LiDAR SLAM in C++ with a ROS 2 node ([`lidar_slam/`](lidar_slam)) | first version: maps and localises in the stand-in; no loop closure yet |
| The Isaac Sim building, people pinned on the SLAM map | not started |

<p align="center">
  <img src="docs/explore.png" width="900"
       alt="Six moments of one exploration: the robot's map grows from one room to the whole floor, with the path driven, the frontier chosen at each moment and the other frontiers">
</p>

## Frontier exploration

A frontier is the border between what the map knows is free and what it has not seen. The robot drives to the
nearest one it can reach, looks, and picks again; when no frontier is left, everything it can reach is mapped.
The steps, and why each is there, are in the docstring of [`frontier.py`](indoor_sar/frontier.py). The grid is a
`nav_msgs/OccupancyGrid` (-1 unknown, 0 to 100 occupancy) as the SLAM below and Nav2 publish it, so the same code
will run on the SLAM map.

In the stand-in, on 12 random floors of 24 × 16 m with rubble (seeds 100 to 111), the robot mapped all of the
floor it could stand on, on every floor, with no wrong cell, and drove 90 m on average.

The stand-in gives the robot its exact cell and a sensor that makes no mistakes. It tests the exploration logic
alone; wrong poses and a noisy map are what the SLAM below brings.

## LiDAR SLAM

[`lidar_slam/`](lidar_slam) is a 2-D LiDAR SLAM written from scratch in C++17. With every scan it

1. **predicts** the pose from the odometry, and how uncertain that is ([`slam.cpp`](lidar_slam/src/slam.cpp));
2. **matches** the scan with the map: point-to-line ICP, in which the odometry decides what the walls do not, as the
   way along a bare corridor ([`scan_matcher.cpp`](lidar_slam/src/scan_matcher.cpp));
3. **draws** the scan on a log-odds occupancy grid once the robot has moved
   ([`occupancy_grid.cpp`](lidar_slam/src/occupancy_grid.cpp)).

These three have no ROS in them. The [node](lidar_slam/include/lidar_slam/lidar_slam_node.hpp) around them takes
`/scan` and the odometry from tf and gives `/map`, `/pose` and tf `map` → `odom`, as `slam_toolbox` does, so the two
can be swapped.

On 12 random floors of the stand-in (seeds 200 to 211, 1,050 m driven), each recorded once and played to every SLAM
over the same ROS topics:

| | Position error, average | Worst floor | Largest at any moment | Heading, largest |
|---|---|---|---|---|
| Odometry alone | 3.2 m | 7.2 m | 18.5 m | 101° |
| `slam_toolbox` 2.8.5, default settings | 7.8 cm | 20.8 cm | 41 cm | 3.5° |
| `slam_toolbox`, adding a scan as often as this one | 8.7 cm | 22.4 cm | 43 cm | 2.8° |
| **`lidar_slam`** | **2.9 cm** | **6.7 cm** | **12 cm** | **0.7°** |

The first two columns are root mean squares per floor. The settings of `lidar_slam` were chosen on other floors (0 to
11), those of `slam_toolbox` not tuned at all. A scan takes 3.4 ms on one core. The laser of the stand-in is a kind one
(10 Hz, 360 rays, 1.5 cm noise): with noise that grows with the distance (1 cm + 1 %), as cheap lasers have, the
average error is 11 cm.

What it cannot do yet: close loops, find itself again after being carried away, or undo the bending of a scan that a
real laser takes while the robot turns. All of this is simulation; it has not run on a real robot.

## Run it

From the repository root, with the CI dependencies (`python -m pip install -r .github/requirements-ci.txt`):

```bash
scripts/check.sh indoor                                           # the Python tests, about a minute
scripts/check.sh lidar_slam                                       # the C++ tests; needs libeigen3-dev, libgtest-dev
python indoor/scripts/explore_demo.py --seed 3 --out explore.png  # the figure above
python indoor/scripts/make_lidar_log.py --seed 200 --out logs     # a drive to try the SLAM on
```

The SLAM on that drive, with its map in RViz, on ROS 2 Jazzy (or in the `osrf/ros:jazzy-desktop` Docker image):

```bash
colcon build --base-paths indoor/lidar_slam --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
ros2 launch lidar_slam demo.launch.py log:=$PWD/logs/floor_200.log rate:=3.0 rviz:=true trajectory:=$PWD/slam.tum
python indoor/scripts/evaluate_trajectory.py logs/floor_200.truth.tum slam.tum  # afterwards: how far off it was
```

For `slam_toolbox` start its `online_sync_launch.py` with `use_sim_time:=true` and `base_frame: base_link`, then
`ros2 run lidar_slam play_log --ros-args -p log:=... -p rate:=3.0 -p trajectory:=...`.

The Python scripts find `drone_lab` in `../sim/src` by themselves; numpy, scipy and matplotlib are all they need.
