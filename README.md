# Drone Search & Rescue

Two robots for the search after a disaster, in NVIDIA Isaac Sim. A drone maps the site and finds the people, and a
custom four-legged robot walks over the rubble to one of them. Inside damaged buildings, where there is no GPS, that
robot explores on its own and looks for people, with a LiDAR SLAM and an explorer in C++ that also run as ROS 2 nodes.
They use no SLAM or navigation library, only Eigen.

[![tests](https://github.com/Wavy-Hec/drone-search-rescue/actions/workflows/tests.yml/badge.svg)](https://github.com/Wavy-Hec/drone-search-rescue/actions/workflows/tests.yml)
![Isaac Sim 6.2](https://img.shields.io/badge/Isaac%20Sim-6.2-76B900?logo=nvidia&logoColor=white)
![Isaac Lab 3.0](https://img.shields.io/badge/Isaac%20Lab-3.0-76B900?logo=nvidia&logoColor=white)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Jazzy-22314E?logo=ros&logoColor=white)
[![License: MIT / AGPL-3.0](https://img.shields.io/badge/license-MIT%20%2F%20AGPL--3.0-blue)](#licensing)

<p align="center">
  <img src="docs/media/hero.gif" height="430"
       alt="The ground station's map filling in during the mission: the elevation map, the flown path and a pin on every person and object the drone finds, until it lands back on its pad">
  <img src="docs/media/slam.gif" height="430"
       alt="The SLAM draws the floor of an office building: corridors and rooms appear one after the other while the robot drives through them">
</p>

Left: the drone maps the disaster site in the simulator and marks the people it finds. Right: the SLAM maps a real
office building from a [public recording](indoor/README.md#3-the-slam-on-recordings-of-real-robots), 45 minutes in 14
seconds.

[Demo video of the drone](https://github.com/Wavy-Hec/drone-search-rescue/releases/latest/download/drone-sar-demo.mp4)

## Outside: find the people and walk to them

1. A quadrotor flies back and forth over a 40 × 40 m disaster site. Its pilot is a PPO policy that only learned to fly
   to a point and hover there. A target that moves along the path makes it fly the whole survey.
2. A ground station receives its scans and camera images live, builds a height map, and marks every person a YOLO
   detector finds.
3. The four-legged robot gets that map, plans a way over the rubble, and walks to a person. It has one walking policy
   for level ground and one for slopes and rubble, both trained by reinforcement learning too.

<p align="center">
  <img src="docs/media/flight.gif" height="280"
       alt="Isaac Sim chase view: the drone leaves its landing pad and flies over the rubble yard, its mapping rays on the ground, past the forklift and the people around it">
  <img src="docs/media/detection.gif" height="280"
       alt="The drone camera in the ground station: the fine-tuned detector boxes people, the forklift and barrels, each with its map coordinates">
  <br>
  <img src="docs/media/finale.gif" width="884"
       alt="The walking robot follows the route planned on the drone's map and stops in front of the person sitting at the foot of the hill, facing them">
</p>

These films are from Isaac Sim. The last one still shows an earlier walk of the robot. This is how it walks now:

<p align="center">
  <img src="docs/media/walk_to_person.gif" width="720"
       alt="The four-legged robot trots calmly off the drone's landing pad, walks down into a crater and up the other side, and stops in front of somebody who lies on the ground">
</p>

Four moments of a walk on another site, in real time, recorded in Isaac Lab and drawn with three.js. Where the ground is
level the robot trots calmly, and on slopes it takes quicker steps. [How it learned to
walk](quadruped/README.md#from-a-shuffle-to-a-walk)

## Inside: search a building

Inside there is no GPS and no map. The robot carries a laser, and the SLAM draws a map from it and finds the robot's
place on that map. When the robot comes back to a place it knows, the SLAM
[closes the loop](indoor/README.md#closing-loops) and corrects the whole map. The explorer looks where the map still
ends, plans the way and goes there, until nothing is left that it can get to. In simulation the four-legged robot
searches a building like this on its own.

<p align="center">
  <img src="docs/media/explore_walking.gif" width="900"
       alt="A four-legged robot walks from room to room through a building with rubble in it, with calm, even steps. Next to it its map grows with every door it passes, until all rooms are on it and it is back where it started">
</p>

The robot in a building it has never seen: four scenes from a walk of four minutes in Isaac Lab, twice as fast as real.
Left: drawn from the recorded walk, not by Isaac Sim. Right: the map the robot draws. [How it
decides](indoor/README.md#how-it-decides-where-to-go)

With a camera it also looks for people. It goes on until the camera has looked into every corner, puts everybody it finds
on the map, and walks round them. That last part [does not always work yet](indoor/README.md#looking-for-people). A
detector makes the same mistake again and again, so the robot looks from several sides before it is sure. [How it finds
people](indoor/README.md#how-it-finds-people)

<p align="center">
  <img src="docs/media/find_people_walking.gif" width="900"
       alt="Left, the walking robot from outside, walking calmly, with a cone of light where its camera looks. Right, what the camera sees, with a box around everybody the detector finds, and the map of the robot, on which a red disc appears for each of them">
</p>

The same robot in another building: six scenes from a search of 11 minutes, twice as fast as real. It found all five
people. Left: drawn from the recorded walk. Right, above: what its camera sees, with the boxes of a real detector,
YOLO26n. The picture comes from another renderer; the camera of Isaac Sim is the next step. Below: the map of the robot.
White is floor its camera has searched, yellow only its laser has seen. A red disc is somebody it has found, a ring
somebody who may be there. The dark bars are where the people really are.

<p align="center">
  <img src="indoor/docs/real-robot.png" width="900"
       alt="Two maps of one floor of an office building. By the odometry alone the walls lie in a tangle and the path runs off. With the SLAM the rooms, the corridors and the path through them are clear">
</p>

The same SLAM on the [public recording of a real robot](indoor/README.md#3-the-slam-on-recordings-of-real-robots): 45
minutes and about 500 m through the Intel Research Lab in Seattle.

## Results

| | |
|---|---|
| People found by the drone, one flight | all 10 in the survey area, no false alarm, placed 6 cm off on average |
| Detector, on 7 simulated layouts it was not trained on | 255 of 256 people; the stock YOLO26n: 107. On [real drone photos](gcs/README.md#on-real-photos) it finds fewer people than the stock model |
| Walking to a person on ten layouts of the site, 32 robots each | 320 of 320 arrived, with routes planned on the simulator's own map. One of them fell on the way, was put back on the route, and arrived as well; on the drone's map 160 of 160 with the [walk before](sim/src/drone_lab/teaming/README.md#results) |
| LiDAR SLAM on the walking robot, 12 floors, 733 m | 2.0 cm off on average, with a laser on its back that measures all rays at once. In recordings of its [earlier walk](indoor/README.md#how-exact-it-is), with a level laser, 1.8 cm; `slam_toolbox` with its default settings 5.7 cm; the odometry alone 2.2 m |
| Exploring with the SLAM on the walking robot, 48 new floors | all 48 robots saw everything they could get to and came back; none fell or touched a wall with its trunk, hips or thighs; 3.9 minutes and 104 m on average |
| The same with a simple robot in a 2-D simulator, 100 new floors | on all of them it saw everything it could get to, touched no wall and came back; 3.8 minutes and 107 m on average |
| Looking for people with a [real detector on rendered pictures](indoor/README.md#looking-for-people), the simple robot, 10 new floors | found 21 of the 22 people it could get near, touched nobody, and took one heap of rubble for a person |
| The walking robot with the same detector and pictures, 8 new floors | found 20 of the 29 people it could get near, and is not sure about 4 more; took nothing else for a person; came back from 7 of them after 5.4 minutes and 129 m on average, and fell on one ([the cause is repaired](indoor/README.md#looking-for-people)) |
| The simple robot with a simulated camera that makes the same mistakes, 100 floors | found 236 of the 260 people it could get near; 5.7 minutes and 140 m on average |
| LiDAR SLAM on a public recording of a real robot, 45 minutes | maps the whole floor; where the robot came back, the old and new walls are 1 cm apart (median), 5 cm at most |

Everything else is simulation. None of it has run on a real robot yet.

Worth a look: why the walking policy got worse in Isaac Lab 3.0, and [what the cause was](quadruped/PORT_NOTES.md).

## Run it

The drone and the walk over the rubble were made and tested on Ubuntu 22.04 with an RTX 5080 (16 GB). The indoor walks
have only run on a CPU so far, on PhysX, the physics engine of Isaac Sim.

```bash
sudo apt install git-lfs ffmpeg && git lfs install   # Git LFS holds the robot model, ffmpeg writes the videos
git clone https://github.com/Wavy-Hec/drone-search-rescue.git
cd drone-search-rescue
scripts/download_assets.sh                           # the trained policies and the detector
```

There are two conda environments:

| Environment | Set-up |
|---|---|
| `env_isaaclab` | Isaac Sim 6.2 and Isaac Lab 3.0 ([guide](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)), then `python -m pip install --no-deps -e quadruped -e indoor` |
| `vision` | `conda create -n vision python=3.12 && conda activate vision`, [PyTorch](https://pytorch.org/get-started/locally/), then `python -m pip install -e "gcs[gcs]"` |

```bash
scripts/run_demo.sh                      # the drone and the ground station, about 6 minutes
scripts/run_demo.sh --finale             # the same, then the robot walks to a person the drone found
scripts/run_demo.sh --headless --video   # no windows, records a video
```

Every run gets its own folder in `gcs/runs/` and `sim/runs/`; the script prints which.

The search inside, with the training and the SLAM: [indoor/README.md](indoor/README.md).

**Without a GPU** a simple robot explores a building in a 2-D simulator, and the ground station runs with a simulated
drone. That needs Ubuntu with Python 3.12 and about 150 MB of packages, but no conda. First the robot:

```bash
sudo apt install cmake g++ libeigen3-dev libgtest-dev python3-venv
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e gcs opencv-python pillow
scripts/check.sh lidar_slam explorer                             # builds and tests the SLAM and the explorer
mkdir -p logs/film
indoor/explorer/build/explore_floor indoor/explorer/floors/floor_202.pgm --seed 202 --film logs/film
python indoor/scripts/draw_exploration.py indoor/explorer/floors/floor_202.pgm logs/film --out logs/explore.png
```

`logs/explore.png` shows six moments of the drive.
[More about it, and ROS 2](indoor/README.md#in-a-simple-2-d-simulator). Then the ground station:

```bash
python gcs/scripts/gcs.py --detector blob --name first_look &
python gcs/scripts/fake_drone.py --speedup 4                     # 1 to 3 minutes, as fast as the computer can
```

When the drone has landed, press `q` in the window. The report is in `gcs/runs/first_look/report.md`.

**The tests** need an environment of their own, because their pinned packages would replace those of the other two:

```bash
sudo apt install cmake g++ libeigen3-dev libgtest-dev
conda create -n tests python=3.12 && conda activate tests
python -m pip install -r .github/requirements-ci.txt
scripts/check.sh
```

## What is where

| Folder | |
|---|---|
| [`sim/`](sim/README.md) | the disaster site, the drone's mission, and [the walk to a person](sim/src/drone_lab/teaming/README.md) |
| [`gcs/`](gcs/README.md) | the ground station: mapping, detection, dashboard, report, recording and replay |
| [`quadruped/`](quadruped/README.md) | the walking robot and its training |
| [`indoor/`](indoor/README.md) | the search inside: the SLAM and the explorer in C++, the walking robot with both, a training task |
| `scripts/` | the demo, [benchmarks over many sites](sim/README.md), downloads, tests, the GIFs above |

## Licensing

- **MIT** ([LICENSE](LICENSE)): everything in this repository, except as noted below.
- **AGPL-3.0** ([gcs/LICENSE](gcs/LICENSE)): the ground-control station in `gcs/`, because it uses
  [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0. The fine-tuned detector
  weights published with the releases are derived from YOLO weights and are AGPL-3.0 as well. The sender side of
  the link that the simulator imports (in `gcs/drone_gcs/`: `__init__.py`, `link.py`, `message_queue.py`,
  `protocol.py`, `geometry.py` and `isaac_bridge.py`; NumPy only, no YOLO) is MIT, so `sim/` does not depend on AGPL
  code. Nor does `indoor/`: it starts the detector, `gcs/scripts/find_people.py`, as a program of its own.
- **BSD-3-Clause** ([LICENSE-ISAACLAB](LICENSE-ISAACLAB)): files that come from Isaac Lab keep its license and say so in
  their headers: files from its project template, and the quadruped's robot, task and agent configurations, which
  started from its Unitree A1 example.

Isaac Sim and the robot and scene assets it loads at run time keep their own licenses; none of them is
redistributed here.

## Acknowledgements

- [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim) and [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
  (BSD-3-Clause): the simulator, the RL environments, the terrain generator, ray casters and cameras; the people
  and props of the disaster site come from the Isaac Sim asset library.
- The **ARL-Robot-1** quadrotor, Isaac Lab's multirotor support and the position-tracking task the pilot was
  trained on were contributed to Isaac Lab by the [NTNU Autonomous Robots Lab](https://www.autonomousrobotslab.com/)
  (Mihir Kulkarni, Welf Rehberg, Kostas Alexis; *Aerial Gym Simulator*). Robot asset: BSD-3-Clause, © 2025 NTNU
  Autonomous Robots Lab ([license](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/docs/licenses/assets/arl-robot-1-license.txt)).
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl) (BSD-3-Clause): the PPO implementation used for training.
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0): the YOLO26n detector and its training
  code.
- The Unitree Go2 and its rough-terrain task from Isaac Lab: another robot for the walk to a person (`--robot go2`).
- The recording of the Intel Research Lab in Seattle: Dieter Fox, *intel_lab*, Radish data sets, public domain (CC0).

Made by Hector Lugo ([@Wavy-Hec](https://github.com/Wavy-Hec)).
