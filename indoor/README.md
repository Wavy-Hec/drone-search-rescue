# Search inside a building

A walking robot searches a damaged building on its own and without a map. It draws one with a laser, finds its place on
it, and decides where to look next. With a camera it looks for people, puts them on the map and walks round them. When
nothing is left that it can get to, it walks back to the start.

<p align="center">
  <img src="../docs/media/explore_walking.gif" width="900"
       alt="A four-legged robot walks from room to room through a building with rubble in it. Next to it its map grows with every door it passes, until all rooms are on it and it is back where it started">
</p>

The robot in a building it has never seen, simulated in Isaac Lab, 5 minutes in 25 seconds. Left: drawn from the
recorded walk, not by Isaac Sim. Right: what it knows, in white. Orange is the way it has walked. Green are the places
where its map ends, and the way it wants to go next.

| Part | State |
|---|---|
| Where am I: [LiDAR SLAM](#how-the-slam-works) in C++, with a ROS 2 node | works, also on [recordings of real robots](#3-the-slam-on-recordings-of-real-robots) |
| Where to look next, and how to get there: [explorer](#how-it-decides-where-to-go) in C++, with a ROS 2 node | works together with the SLAM |
| Who is there: [people on the map](#how-it-finds-people), in C++, in the same node | works with a [real detector on rendered pictures](#looking-for-people); does not always keep away from people yet |
| All of it on the walking robot in Isaac Lab: [`isaac_explore.py`](scripts/isaac_explore.py) | works on the physics engine of Isaac Sim; not tried in Isaac Sim itself yet |
| Through rooms and doors with the laser: [training task](indoor_sar/isaac/navigation.py) | ready to train |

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
python indoor/scripts/isaac_explore.py --floors 202 --out runs/explore --video       # one robot, with a video from above
python indoor/scripts/isaac_explore.py --floors 200-231 --out runs/explore_32        # 32 robots, each on a floor of its own
python indoor/scripts/isaac_explore.py --floors 200-231 --people --out runs/people   # and they look for people
```

Ten times a second the C++ program [`pilot`](explorer/src/pilot_main.cpp) gets what the robot could measure itself:
laser, odometry and, with `--people`, what its camera shows. It answers how fast to go, and the walking policy of
[`quadruped/`](../quadruped/README.md) turns that into steps. The robot starts in any direction and does not know which.

I tested it once on 48 new floors of 24 m x 16 m (`--floors 2100-2147`). All 48 robots saw everything they could get to
through passages of 1.1 m, and came back. None fell, and none touched a wall with its trunk, hips or thighs. That took
3.1 minutes and 86 m on average, and the SLAM was 2 cm off. On 12 of the floors rubble closes doors, and there are only
one or two rooms to see.

With `--people` I tested it on 16 more new floors (`--floors 1916-1931`), with a [simulated
camera](#looking-for-people). All 16 robots came back, and none fell or walked onto anybody. They found 31 of the 37
people they could get near. One more is on their maps as "maybe", and once they took something else for a person. One of
them turned back at a tight door, and so missed 60 of the 90 m² it could have seen. That took 4.2 minutes and 100 m on
average.

A robot with legs does not do exactly as it is told: it takes a moment to start, and drifts a little to the side.
[`SpeedControl`](indoor_sar/speed_control.py) makes up for that. While it walks it needs 1.15 m x 0.65 m, legs included.
In a doorway every movement can seem to lead into the frame; then it [plans a way out](#how-it-decides-where-to-go),
like somebody who parks a car.

Some things are simpler than on a real robot:

- The floor is flat, and the walking policy is told so. Its height scan would show a wall beside it as a step of 1.2 m.
- It knows its own speed and tilt exactly, and its odometry has only [small errors](#2-the-slam-on-the-walking-robot).
- The laser stays level, as on a gimbal. For the SLAM that makes [no difference](#2-the-slam-on-the-walking-robot) any
  more, because the robot leans by only 1°. Exploring with the laser fixed to its back (`--fixed-laser`) I have not
  tested on enough floors yet.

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

The last line needs OpenCV, which the environment `vision` has. The robot is as large as the trunk of the walking one.
Its laser turns while it drives, its odometry drifts, and it takes 0.3 s until it drives as it is told.

On 100 new floors (seeds 1100 to 1199 of [`make_floor.py`](scripts/make_floor.py)) it saw everything it could get to
through passages of 0.9 m, never touched a wall, and came back every time. That took 3.8 minutes and 107 m on average,
and the SLAM was 3 cm off. On 16 of them there is hardly more than one room to see.

Large halls are too much for it. Where the laser, which sees 8 m far, reaches no wall, the SLAM has nothing to hold on
to: of a hall of 24 m x 16 m it saw only about 80 % in 15 minutes.

### Looking for people

<p align="center">
  <img src="docs/people.png" width="900" alt="Two maps of the same building, after 4 and after 7 minutes. On the second
  one all rooms that can be reached are white, and red discs lie on four of the five people">
</p>

The robot on floor 202, after 4 and after 7 minutes. Its camera has searched the white floor; the yellow one only its
laser has seen. The dark bars are people, where they really lie and sit. A red disc is somebody it has found, a ring
somebody who may be there. In the end it has found four of the five. It is not sure about the one in the doorway,
because it cannot climb over them to look from the other side.

```bash
indoor/explorer/build/explore_floor indoor/explorer/floors/floor_202.pgm --people indoor/explorer/floors/people_202.txt \
    --seed 202 --film logs/film
python indoor/scripts/draw_exploration.py indoor/explorer/floors/floor_202.pgm logs/film \
    --people indoor/explorer/floors/people_202.txt --out logs/people.png
```

The robot has a camera that looks ahead, 87° wide, and measures depth. It goes on until the camera has looked at every
place well enough, not only the laser.

<p align="center">
  <img src="../docs/media/find_people.gif" width="780"
       alt="Left, the camera of the robot: somebody lies on the floor of a damaged room, and a detector draws a box around them. Right, the map: a red disc appears where they lie, and the robot walks round them">
</p>

I tried that with a real detector: while a simulated robot explored, YOLO26n looked at rendered pictures of damaged
rooms with people in them. The film shows 30 seconds of it in 10. On 10 new floors the robot found 21 of the 22 people
it could get near, all 12 who lay on the floor among them. The last one is on its map as "maybe". It touched nobody, and
once it took a heap of rubble for a person that looks like somebody with a hood.

Then the walking robot did the same on 8 more new floors. It found 20 of the 29 people it could get near, and 4 of the
others are on its maps as "maybe": it could look at them from one side only, through a door or a gap in the rubble. It
took nothing else for a person. For 0.2 s its outline, legs included, was 2 cm over somebody. It came back from 7 of the
floors, after 5.4 minutes and 129 m on average, and on one it fell.

It fell when the pilot changed its mind: it was turning to the right on the spot, and from one moment to the next had to
go on and turn to the left. In Isaac Lab I repeated that 1,400 times, and it fell 15 times. Now
[`SpeedControl`](indoor_sar/speed_control.py) lets it stop at once but start gently. In 1,400 more it did not fall, and
neither did any of the 64 robots in the [tests above](#the-walking-robot).

An earlier version walked onto somebody who lay beside a door. It had seen them a moment before, and forgot them after a
second, when its camera had turned away. Now it does not walk where the camera has seen something until a new picture
shows the place empty, or 20 s have gone by ([`navigator.cpp`](explorer/src/navigator.cpp)). What lies right in front of
its feet, the camera does not show.

[`depth_camera.py`](indoor_sar/depth_camera.py) turns the depth and the boxes of the detector into points on the floor.
YOLO runs in a program of its own, [`find_people.py`](../gcs/scripts/find_people.py). What is missing is the camera of
Isaac Sim: `isaac_explore.py --people` still has the simulated one.

The detector is YOLO26n as it comes. It hardly ever misses people who sit. Of those who lie on the floor it finds 89 %
from 2 m away, but only 58 % from 4 m and 26 % from 6 m, and whom it misses in one picture it mostly misses in the next
one, too. In 8 of 100 pictures it takes rubble or a part of a wall for a person. The rendered people are not in this
repository, and for many tests that is too slow. So [`simulated_camera.cpp`](explorer/src/simulated_camera.cpp) makes
the same mistakes, as often and as stubbornly.

With it the robot searched 100 floors (seeds 1200 to 1299 of `make_floor.py --people`), and came back every time. It
found 236 of the 260 people it could get near: 118 of the 122 who sat, and 118 of the 138 who lay on the floor. Those it
misses mostly lie beside others or at a wall, where it cannot look from enough sides. 4 times it took something else for
a person. A floor took 5.7 minutes and 140 m on average, and 3.8 minutes without looking for people. On two floors the
robot touched somebody: what lies right in front of its feet, its camera does not show.

### In ROS 2

ROS 2 on Ubuntu 22.04 is `ros-humble-desktop` and `ros-dev-tools` ([how to install
them](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)); Jazzy works too. In a terminal without
conda:

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths indoor/lidar_slam indoor/explorer --ignore-src
colcon build --base-paths indoor/lidar_slam indoor/explorer --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
ros2 launch explorer demo.launch.py rviz:=true rate:=3.0
```

With `people:=$PWD/indoor/explorer/floors/people_202.txt` the simulated robot has a camera and looks for people.

On another robot start `explorer.launch.py`, with `camera:=true` if it has one. Then its detector has to publish
`detections` (`vision_msgs/Detection3DArray`): one message for every picture, also when it shows nobody. A depth camera
can add `obstacles` (`sensor_msgs/PointCloud2`): what stands or lies on the floor. The people it finds are in `people`.
[`explorer_node.hpp`](explorer/src/explorer_node.hpp) lists all topics. Without a camera it also explores with
`slam_toolbox`: `ros2 run explorer explorer_node`.

## 2. The SLAM on the walking robot

<p align="center">
  <img src="docs/slam.png" width="900"
       alt="Three floor plans. Drawn by the odometry alone, the building is bent and the path ends in the wrong place. Drawn by the SLAM, walls and path match the real floor next to it">
</p>

The walking robot on floor 202, 98 m on foot. Left: what its odometry alone would draw. Middle: the map of the SLAM.
Right: the real floor.

```bash
python indoor/scripts/isaac_slam.py --seed 202 --out runs/isaac --video     # the walk; the video is in runs/isaac
indoor/lidar_slam/build/run_log runs/isaac/floor_202.log --trajectory runs/isaac/slam.tum --map runs/isaac/slam.pgm
python indoor/scripts/evaluate_trajectory.py runs/isaac/floor_202.truth.tum runs/isaac/slam.tum   # how far off it was
python indoor/scripts/draw_map.py runs/isaac/floor_202.log runs/isaac/slam.tum runs/isaac/slam.pgm \
    --truth runs/isaac/floor_202.truth.tum --floor 202 --out runs/isaac/slam.png
```

Here the way is planned beforehand on the floor plan, and the robot is steered by its exact position from the simulator.
The SLAM gets only the laser and the odometry: the true motion with a speed error of about 3 %, a small gyroscope error
and noise. On floors 200 to 211 (733 m) it was 2.1 cm off on average and never more than 7.6 cm. The odometry alone
was up to 12 m off.

The laser stays level here, as on a gimbal. Fixed to the body (`--fixed-laser`) it is just as good: 2.0 cm off on
average and 7.2 cm at most, because the robot leans by only 1°. Its earlier walk leaned by 10 to 30°, and the SLAM got
lost that way. `--policy model_N.pt` walks with another policy.

All walks here were made on a CPU, with PhysX, the physics engine of Isaac Sim, but without Isaac Sim itself. The small
changes this needs are not in the repository. For speed, the laser of section 1 was worked out on the floor plan; it
agrees with Isaac Lab's ray caster to 1 cm ([`test_isaac.py`](tests/test_isaac.py)).

## 3. The SLAM on recordings of real robots

<p align="center">
  <img src="docs/real-robot.png" width="900"
       alt="Two maps of one floor of an office building. By the odometry alone the walls lie in a tangle and the path runs off. With the SLAM the rooms, the corridors and the path through them are clear">
</p>

The recording is a [public one](http://hdl.handle.net/1721.1/62287), not mine: a robot drove for 45 minutes and about
500 m through the Intel Research Lab in Seattle. The SLAM ran on it with the settings of the simulated walks and mapped
the whole floor.

There is no ground truth, so I checked 242 moments when the robot was back where it had been before. In half of them the
old and the new walls are about 1 cm apart, in nine out of ten less than 3 cm, and never more than 5 cm. In five more
runs with 2 mm of noise on the ranges the worst was between 4 and 8 cm. Before the SLAM [closed loops](#closing-loops),
the worst was 39 cm.

A [second recording](http://hdl.handle.net/1721.1/62274), from MIT, is harder: 370 m on a floor of 50 m x 60 m, and once
the odometry jumps by 50°. The SLAM maps the whole floor here, too, but less exactly: when the robot comes back to its
first room, the walls are 29 cm apart, and 5 to 30 cm in five more runs.

To repeat it, make a folder `logs/` and download `intel.script.gz` into it, in a browser, from the page of the
recording:

```bash
python indoor/scripts/convert_recording.py logs/intel.script.gz logs/intel.log
indoor/lidar_slam/build/run_log logs/intel.log --corrected logs/intel.tum --map logs/intel.pgm
python indoor/scripts/check_returns.py logs/intel.log logs/intel.tum --pairs 1000    # where the robot came back
python indoor/scripts/draw_map.py logs/intel.log logs/intel.tum logs/intel.pgm --out logs/intel.png
```

`--corrected` is the way of the robot as the SLAM knows it in the end; `--trajectory` is where it thought it was at
every moment. The docstring of [`draw_movie.py`](scripts/draw_movie.py) says how the video on the [front
page](../README.md) is made.

Both recordings are in the public domain (CC0): Dieter Fox, *intel_lab*, and Cyrill Stachniss, *mit-csail-3rd-floor*,
Radish data sets, DSpace@MIT, 2010.

## 4. Training

The robot learns to walk to a goal in a building it does not know, without bumping into anything. It has no map: it sees
its laser, its own motion, and where the goal is, and decides how fast to walk and turn. The walking itself is the
[policy it already has](../quadruped/README.md).

```bash
isaaclab train --rl_library rsl_rl --task Indoor-Navigation-Custom-Quad-v0
isaaclab play --rl_library rsl_rl --task Indoor-Navigation-Custom-Quad-v0 --num_envs 16 --checkpoint latest --viz kit
python indoor/scripts/eval_navigation.py --checkpoint "$(ls -v logs/rsl_rl/indoor_navigation/*/model_*.pt | tail -1)"
python indoor/scripts/eval_navigation.py --policy shortest
```

The training opens no window and writes to `logs/rsl_rl/indoor_navigation/`. It should take about an hour on an RTX
5080; watch `Episode_Termination/reached`, the share of robots that got to their goal. The third line measures the
newest policy on 48 floors it was not trained on, the last one a robot that knows the floor plan, for comparison.

The full training has not been run yet. After 20 of the 300 rounds, on a CPU with 512 robots and the walking policy of
that time, the policy reached 156 of 200 goals on those floors. The robot that knows the floor plan reached 198.

## How it decides where to go

A frontier is the border between floor the map knows and what nobody has seen (Yamauchi, 1997). Once a second the robot
drives to the nearest one it can get to, and keeps its target until another one is a metre nearer
([`explorer.cpp`](explorer/src/explorer.cpp), [`frontiers.cpp`](explorer/src/frontiers.cpp)). It plans the way with
Dijkstra. A metre close to a wall counts up to ten times, so the way keeps to the middle of rooms and doors
([`ways.cpp`](explorer/src/ways.cpp)).

With every scan it tries out about 40 commands in its head, and looks where each would bring it in a second. Those on
which its body would hit something are out, and of the others it takes the best: trajectory rollout
([`follower.cpp`](explorer/src/follower.cpp)). It is like the dynamic window approach, but does not ask how fast the
robot is at the moment.

In a tight place every single movement can lead to a wall. Then it searches for a whole way out, over places and
directions, as one parks a car: A* with the outline of its body ([`way_out.cpp`](explorer/src/way_out.cpp)).

When it has neither come nearer to a target than before nor seen anything new for 15 s, it gives something up: if there
is a tight place just ahead, it closes that and looks for another way, else it leaves the target. When no frontier is
left, it goes back to the start.

## How it finds people

The robot explores as before, but by another map. Once a second it asks three questions
([`search.cpp`](explorer/src/search.cpp)):

1. **Where has the camera looked?** For every place it works out the chance that somebody who lies there has been missed
   in all pictures so far ([`camera.cpp`](explorer/src/camera.cpp)). Where that is more than 10 %, the map says
   "unknown". So the explorer, which goes where its map ends, goes on until the camera has looked into every corner.
2. **Which pictures show the same person?** With its depth, every box of the detector becomes a patch on the map.
   Patches belong together when they are close compared with their own size (Mahalanobis distance), and candidates that
   are never in one picture together are one person ([`people.cpp`](explorer/src/people.cpp)).
3. **Is it sure?** Pictures from about the same side and distance show the same and make the same mistakes, so they
   count as one view, by the best score in them. A high score speaks for a person, no box where there should be one
   against it. As long as the robot is not sure, it walks to a side from which it has not looked yet.

All this is worked out anew every time, from every picture and from the whole way as the SLAM knows it now. So when a
loop closes, the people move along with the map. It also gets slower: after 8 minutes it takes 0.08 s, after half an
hour 0.3 s.

The robot does not rely on the detector to keep from walking onto somebody. The laser looks over people who lie on the
floor, but the depth image shows that something is there, whatever the detector says, and the robot walks round it. But
it forgets [too fast](#looking-for-people) what it has seen only for a moment.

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
([`occupancy_grid.cpp`](lidar_slam/src/occupancy_grid.cpp)). A typical scan takes less than half a millisecond on one
core, because the nearest walls are searched only where points of the scan fall
([`nearby_walls.cpp`](lidar_slam/src/nearby_walls.cpp)). Once a metre it takes about 25 ms, to look for a known place.
When a loop closes in a large building, that takes 0.1 s, and drawing the map again 0.3 s.

### Closing loops

On a long way round, small errors add up. When the robot comes back, it thinks that it is half a metre beside the place
it knows, and would draw the same walls twice. So once a metre it

1. draws a small map from the old scans around, and tries out where its scan fits on it
   ([`wide_search.cpp`](lidar_slam/src/wide_search.cpp)),
2. believes the best place only if three quarters of the scan lie on the old walls, if no other place fits nearly as
   well, if the robot can be that far off after the way it has driven since, and if the next two scans say the same
   ([`loop_closer.cpp`](lidar_slam/src/loop_closer.cpp)),
3. moves all the scans it has drawn so that every step between them and every loop fits as well as possible: a pose
   graph, solved with Gauss-Newton on a sparse system ([`pose_graph.cpp`](lidar_slam/src/pose_graph.cpp)), and draws the
   map again.

Step 2 matters most, because one wrong loop bends the whole map. In the MIT building a scan fits at one pillar as well
as at the next, 1.6 m farther on, and between equal shelves one aisle looks just like the other.

### How exact it is

The [ROS 2 node](lidar_slam/src/lidar_slam_node.cpp) has the topics and frames of `slam_toolbox`, so either can be used.
Both on the 12 walks of section 2, over ROS topics:

| | Off on average | Worst floor | Most at any moment |
|---|---|---|---|
| Odometry alone | 2.2 m | 5.0 m | 13.4 m |
| `slam_toolbox` 2.8.5, default settings | 5.7 cm | 11.0 cm | 19.7 cm |
| **`lidar_slam`** | **1.8 cm** | **3.3 cm** | **6.6 cm** |

The averages are root mean squares over a walk. I tuned `lidar_slam`, also with these floors in view, and `slam_toolbox`
not at all.

That laser is a good one (1.5 cm noise), and measures all rays at once. A real one needs about 0.1 s for a turn. On 12
drives of `make_lidar_log.py` `lidar_slam` was 3.4 cm off, with a turning laser (`--turning`) 3.7 cm, and 17 cm without
step 1. With the noise of a cheap laser (1 cm plus 1 % of the distance) it was 12 cm off.

Some drivers list the rays backwards, or stamp a scan at its end. The ROS 2 node notices both: at first two SLAMs run
side by side, one for each order, until the scans of one of them do not fit its map
([`turning_laser_slam.cpp`](lidar_slam/src/turning_laser_slam.cpp)). I tested that with simulated scans, not yet with a
real laser.

It closes a loop only if it is at most 1.5 m off, and it cannot find itself again after being carried away.

## Without Isaac Lab

In any environment with Python 3.12, for example `vision`:

```bash
python -m pip install numpy scipy matplotlib pytest
python indoor/scripts/make_lidar_log.py --seed 200 --out logs      # a drive in a simple 2-D simulator
scripts/check.sh lidar_slam explorer indoor                        # builds the C++ parts and runs the tests
indoor/lidar_slam/build/run_log logs/floor_200.log --trajectory logs/slam.tum --map logs/slam.pgm
python indoor/scripts/evaluate_trajectory.py logs/floor_200.truth.tum logs/slam.tum
python indoor/scripts/draw_map.py logs/floor_200.log logs/slam.tum logs/slam.pgm \
    --truth logs/floor_200.truth.tum --floor 200 --out logs/slam.png
```

On this drive the SLAM is about 4 cm off on average.

In ROS 2, after the `colcon build` of section 1, `ros2 launch lidar_slam demo.launch.py log:=$PWD/logs/floor_200.log
rate:=3.0 rviz:=true` plays the drive. To compare with `slam_toolbox`, use two terminals with both `setup.bash` files of
section 1:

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
