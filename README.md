# Drone Search & Rescue

Two robots for the search after a disaster, in NVIDIA Isaac Sim. A drone maps the site and finds the people, and a
custom four-legged robot walks over the rubble to one of them. The next step is a search inside damaged buildings, where
there is no GPS. For that there is a LiDAR SLAM in C++ with a ROS 2 node. It uses no SLAM library, only Eigen.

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
office building from a [public recording](indoor/README.md#2-the-slam-on-recordings-of-real-robots), 45 minutes in 14
seconds.

[Demo video of the drone](https://github.com/Wavy-Hec/drone-search-rescue/releases/latest/download/drone-sar-demo.mp4)

## Outside: find the people and walk to them

1. A quadrotor flies back and forth over a 40 × 40 m disaster site. Its pilot is a PPO policy that only learned to fly
   to a point and hover there. A target that moves along the path makes it fly the whole survey.
2. A ground station receives its scans and camera images live, builds a height map, and marks every person a YOLO
   detector finds.
3. The four-legged robot gets that map, plans a way over the rubble, and walks to a person. Its walking policy was
   trained by reinforcement learning too.

<p align="center">
  <img src="docs/media/flight.gif" height="280"
       alt="Isaac Sim chase view: the drone leaves its landing pad and flies over the rubble yard, its mapping rays on the ground, past the forklift and the people around it">
  <img src="docs/media/detection.gif" height="280"
       alt="The drone camera in the ground station: the fine-tuned detector boxes people, the forklift and barrels, each with its map coordinates">
  <br>
  <img src="docs/media/finale.gif" width="884"
       alt="The walking robot follows the route planned on the drone's map and stops in front of the person sitting at the foot of the hill, facing them">
</p>

## Inside: search a building

The robot carries a laser. The SLAM draws a map from it and finds the robot's place on that map. When the robot comes
back to a place it knows, the SLAM [closes the loop](indoor/README.md#closing-loops) and corrects the whole map. The
search picks the next place to look: where the map still ends. Each part works by itself in simulation. Connecting them,
and finding people on the way, comes next.

<p align="center">
  <img src="indoor/docs/slam.png" width="900"
       alt="Three floor plans. Drawn by the odometry alone, the building is bent and the path ends in the wrong place. Drawn by the SLAM, walls and path match the real floor next to it">
</p>

The walking robot on one of the test floors, 98 m on foot. Left: what its odometry alone would draw. Middle: the map of
the SLAM. Right: the real floor.

<p align="center">
  <img src="indoor/docs/real-robot.png" width="900"
       alt="Two maps of one floor of an office building. By the odometry alone the walls lie in a tangle and the path runs off. With the SLAM the rooms, the corridors and the path through them are clear">
</p>

The same SLAM on the [public recording of a real robot](indoor/README.md#2-the-slam-on-recordings-of-real-robots): 45
minutes and about 500 m through the Intel Research Lab in Seattle.

## Results

| | |
|---|---|
| People found by the drone, one flight | all 10 in the survey area, no false alarm, placed 6 cm off on average |
| Detector, on 7 simulated layouts it was not trained on | 255 of 256 people; the stock YOLO26n: 107 |
| Walking to a person, 32 robots at a time | on the drone's map 160 of 160 arrived, on routes to five people; on ten layouts of the site, with the simulator's own map, 320 of 320 |
| LiDAR SLAM on the walking robot, 12 floors, 734 m | 1.8 cm off on average, with a laser that stays level and measures all rays at once; `slam_toolbox` with its default settings 5.7 cm; the odometry alone 2.2 m |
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
| `env_isaaclab` | Isaac Sim 6.2 and Isaac Lab 3.0 ([guide](https://isaac-sim.github.io/IsaacLab/)), then `python -m pip install --no-deps -e quadruped -e indoor` |
| `vision` | `conda create -n vision python=3.12 && conda activate vision`, [PyTorch](https://pytorch.org/get-started/locally/), then `python -m pip install -e "gcs[gcs]"` |

```bash
scripts/run_demo.sh                      # the drone and the ground station, about 6 minutes
scripts/run_demo.sh --finale             # the same, then the robot walks to a person the drone found
scripts/run_demo.sh --headless --video   # no windows, records a video
```

Every run gets its own folder in `gcs/runs/` and `sim/runs/`; the script prints which.

The search inside, with the training and the SLAM: [indoor/README.md](indoor/README.md).

**Without a GPU** the SLAM runs on drives from a simple 2-D simulator, and the ground station with a simulated drone.
That needs Ubuntu with Python 3.12 and about 150 MB of packages, but no conda. First the SLAM:

```bash
sudo apt install cmake g++ libeigen3-dev libgtest-dev python3-venv
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e gcs opencv-python pillow scipy matplotlib
scripts/check.sh lidar_slam                                      # builds and tests the SLAM
python indoor/scripts/make_lidar_log.py --seed 200 --out logs    # a drive through a building, half a minute
indoor/lidar_slam/build/run_log logs/floor_200.log --trajectory logs/slam.tum --map logs/slam.pgm
python indoor/scripts/draw_map.py logs/floor_200.log logs/slam.tum logs/slam.pgm \
    --truth logs/floor_200.truth.tum --floor 200 --out logs/slam.png
```

`logs/slam.png` shows what the odometry alone would draw, the map of the SLAM and the real floor, as in the picture
[above](#inside-search-a-building). [More about it, and ROS 2](indoor/README.md#without-isaac-lab). Then the ground
station:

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
| [`indoor/`](indoor/README.md) | the search inside: the C++ SLAM, exploration, a training task |
| `scripts/` | the demo, [benchmarks over many sites](sim/README.md), downloads, tests, the GIFs above |

## Licensing

- **MIT** ([LICENSE](LICENSE)): everything in this repository, except as noted below.
- **AGPL-3.0** ([gcs/LICENSE](gcs/LICENSE)): the ground-control station in `gcs/`, because it uses
  [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0. The fine-tuned detector
  weights published with the releases are derived from YOLO weights and are AGPL-3.0 as well. The sender side of
  the link that the simulator imports (in `gcs/drone_gcs/`: `__init__.py`, `link.py`, `message_queue.py`,
  `protocol.py`, `geometry.py` and `isaac_bridge.py`; NumPy only, no YOLO) is MIT, so `sim/` does not depend on AGPL
  code.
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
- The Unitree Go2 and its rough-terrain task from Isaac Lab: the fallback robot of the rescue finale.

Made by Hector Lugo ([@Wavy-Hec](https://github.com/Wavy-Hec)).
