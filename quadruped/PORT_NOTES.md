# Moving the walking policy to Isaac Lab 3.0

I trained the first walking policy in Isaac Lab 2.3.2 on Isaac Sim 5.1. In Isaac Lab 3.0 on Isaac Sim 6.2 the same
policy on the same robot walked worse: its errors against the commanded speeds were a third to a half larger. This page
tells how I found the causes, and what else turned up on the way.

| What broke | Why | What I did |
|---|---|---|
| [The policy follows its commands worse](#two-settings-that-cost-a-quarter-of-the-reward) | the motor model gets old joint positions, and the solver applies external forces differently | the settings of 2.3.2, on PhysX |
| [A reward for lifting the feet never paid anything](#the-feet-never-touch-the-ground) | the feet sit inside the calves; it was like that in 2.3.2 too | a second robot model with real feet |
| [The joints of the robot stick](#the-joints-stick) | the robot file has a friction that Isaac Lab neither shows nor changes; it was like that in 2.3.2 too | it is 0 in the second robot model |
| [The robot does not load on Newton, and then does not walk](#newton) | Newton skips its 17 collision shapes, and numbers the joints differently | a second layer over the robot file, and a fixed joint order |
| [The depth camera shows the same picture forever](#the-depth-camera-stood-still) | without the Kit renderer nothing moves it along with the robot | its pose is written before every picture |

Measured on 2026-11-01 on an RTX 5080, with Isaac Lab `release/3.0.0` at commit `44044b096`.

## Is it still the same policy?

First I had to rule out my own mistakes. rsl-rl 5 stores its networks differently from rsl-rl 3, so
[`convert_rslrl_checkpoint.py`](scripts/convert_rslrl_checkpoint.py) renames the weights and carries the optimizer
state over. On 4096 random inputs the old and the converted network give the same actions and values, to the last bit.

Then I compared the two task configurations by script, all 214 values the old one sets: observations, rewards, events,
terrain, motors. Three new defaults of Isaac Lab 3.0 had to be set back:

- The base task now runs on Newton. This one stays on PhysX, where the policy was trained.
- The random extra mass of the trunk is now a factor. The task still adds -1 to 3 kg.
- The solver now keeps the joints' own torque limit, where 2.3.2 raised it out of the way. It is set to the 45 N·m of
  the motors.

After that the robot, the task and the network were the same. The walking still was not.

## How I measured it

`isaaclab play` shows a robot but prints no numbers, so I wrote [`eval_policy.py`](scripts/eval_policy.py). It builds
the same environment, runs 128 robots for two whole episodes each and counts falls, the error against the commanded
speed and every reward. On PhysX the simulation is deterministic: the same seed gives the same episodes. So two runs
that differ in one setting show the effect of that setting. Each row below is three seeds, 768 episodes.

The yardstick is the original policy in Isaac Lab 2.3.2: 18.8 % of its first 128 episodes end in a fall, with errors
of 0.187 m/s and 0.103 rad/s.

## Two settings that cost a quarter of the reward

| Settings | Falls | Speed error | Turning error | Reward per episode |
|---|---|---|---|---|
| Isaac Lab 3.0 as it comes | 21.7 % | 0.258 m/s | 0.157 rad/s | 1.117 |
| with the old motor path | 18.5 % | 0.226 m/s | 0.134 rad/s | 1.312 |
| with the new motor path, its joint positions refreshed | 18.1 % | 0.225 m/s | 0.133 rad/s | 1.302 |
| with the old setting for external forces | 19.8 % | 0.193 m/s | 0.105 rad/s | 1.435 |
| **with both old settings (the default here)** | 18.9 % | 0.196 m/s | 0.102 rad/s | **1.471** |

Falls alone would not have settled it, because they vary from 15 to 24 % between seeds. The errors do. With both old
settings they are in the range of 2.3.2 again.

### The motor model reads old joint positions

The physics runs at 200 Hz and the policy at 50 Hz, so there are four physics steps for each action. In every one of
them the motor model computes torques from the joint positions and speeds. Isaac Lab 3.0 does this in new native code
by default. On PhysX that code reads the buffers of the simulation directly. The speeds in them are refreshed at every
physics step. The positions are not, unless the joints are reordered.

`eval_policy.py --native_refresh measure` records how far off they are. In the second, third and fourth step the motor
model sees positions that are wrong by 0.0095, 0.019 and 0.028 rad on average. The worst case is 0.19 rad, which at a
stiffness of 60 N·m/rad is about 11 of the motor's 45 N·m.

The third row of the table is the proof. There the new code runs with its positions refreshed at every step, by a
patch in the script, and the policy walks as it does with the old code. The repair in Isaac Lab would be to refresh
the buffers always, in `PhysxActuatorControl.compute_native_actuators`.

### External forces in every solver iteration

PhysX solves the contacts and joints in several iterations per step. Isaac Lab 3.0 applies the external forces in each
of them by default (`enable_external_forces_every_iteration`), 2.3.2 did it once per step. With the old setting the
errors against the commands fall by a quarter to a third. The penalties for bouncing and for rolling and pitching
shrink to a third and a fifth. The cause inside the solver is still open.

### What the tasks do now

On PhysX they use both old settings, on Newton the new defaults. Isaac Lab 3.0 marks both old settings as deprecated.
To get its defaults back, add this to any command:

```
env.sim.use_newton_actuators=true env.sim.physics.enable_external_forces_every_iteration=true
```

## The feet never touch the ground

The table of rewards had a line that was exactly zero in every training run: `feet_air_time`, which pays for lifting
the feet. The reason is in the robot model. Each foot is a ball with a radius of 1.5 cm, and the collision shape of
the calf ends in a wheel of about 3.7 cm around the same point. All 27,072 corners of a foot's shape lie inside the
calf's, at least 6 mm deep. The robot walks on its calves, and the feet never feel anything.

It was the same in Isaac Lab 2.3.2: in 1100 steps with 128 robots the largest force on a foot was 0.0 N, while a calf
touched the ground 98.9 % of the time. So this does not explain the worse walking, and the first policy keeps the
model it was trained with. It walks on nearly straight legs, with the trunk 0.69 m up instead of the 0.45 m of its
default pose, and 94 % of its falls are a thigh hitting something.

For new training [`make_feet_asset.py`](scripts/make_feet_asset.py) writes `robot_feet.usd`, a layer over the
untouched robot file that replaces each foot by a ball with a radius of 4.5 cm. The ball sticks out of the calf by at
least 7.9 mm as long as the calf is not nearly flat on the ground. The script checks this over the whole range of the
joints: in all 17,844 leg positions with the calf within 85° of vertical, the foot is the lowest point of its leg.

At first the balls had 4 cm and stuck out by 2.9 mm. That was not enough: PhysX makes the calf a few millimetres thicker
than its mesh, and the rear legs still stood on their calves, with 106 to 114 N next to a foot that felt 0 to 5 N. So
half of the rewards for the feet never saw the rear legs. With 4.5 cm all of the load is on the feet.

## The joints stick

When I moved one joint of a robot in free fall, the others did not move at all. In MuJoCo, with the same masses, motors
and commands, they shake, as they have to: a thigh that swings also pulls at the hip and the calf. The robot file sets
`physxJoint:jointFriction = 0.1` on every joint, and the configuration of the motors says `friction=0.0`. But since
Isaac Sim 5.0 that writes another kind of friction, and the old one from the file stays. Isaac Lab even reports 0. It
grows with the load on the joint, so it is strongest in the leg that carries the robot.

With 0 in the file the two simulators agree to the second decimal, in all seven tests with single joints and with
several at once. `make_feet_asset.py` now writes that 0 into `robot_feet.usd`. I measured this on the PhysX that comes
with Isaac Lab 3.0, without Isaac Sim, which uses the same engine and the same file.

## Newton

Isaac Lab 3.0 can also run on Newton, a second physics engine. Two things stood in the way.

**The collision shapes.** The robot file marks the group above each mesh as the collision shape, not the mesh itself.
PhysX accepts that. Newton skips all 17 of them, and the error that follows is about a contact sensor.
[`make_newton_asset.py`](scripts/make_newton_asset.py) writes a layer that moves the marks to the meshes and makes the
shapes convex hulls. The robot file asks for a finer split, which on Newton gave 191 parts and a quarter of the speed.

**The joint order.** Newton counts joints leg by leg. PhysX counts all hips, then all thighs, then all calves, and
that is the order the policy learned. The task now fixes the order for Newton. The first policy on both engines, with
256 episodes in each row:

| | Falls | Speed error | Turning error | Reward per episode |
|---|---|---|---|---|
| PhysX | 18.0 % | 0.187 m/s | 0.101 rad/s | 1.491 |
| Newton, joints in the order of PhysX | 16.0 % | 0.246 m/s | 0.157 rad/s | 1.285 |
| Newton, joints in its own order | 99.6 % | 0.884 m/s | 1.288 rad/s | -0.099 |

So a policy trained on PhysX walks on Newton without retraining, but follows its commands less closely. What Newton
gives is speed. Training with 1024 robots runs at 56,000 steps per second with 1.4 GB of GPU memory, against 14,000
and 4.0 GB on PhysX. Unlike PhysX, it does not repeat exactly with the same seed.

## The depth camera stood still

The depth task gives the policy a camera image instead of the heights around it. With the light Newton renderer on
PhysX, the camera drew from the place where the robot had started, for the whole run. In 150 steps the robot walked
3.4 m away and turned by 136°, the camera moved by 0 m, and in the end the robot walked into its own picture. Of 78
pairs of consecutive frames none differed.

The camera takes its pose from a matrix in the scene that only the renderer of Isaac Sim keeps up to date. The task
now computes the pose from the trunk and writes it before every picture (`body_mounted_image_depth` in
[`rough_env_depth_cfg.py`](src/quadruped_lab/tasks/locomotion/config/custom_quad/rough_env_depth_cfg.py)). After that
all 78 pairs differ, and at least 99.998 % of the pixels agree with a ray cast against the terrain.

The camera also moved. On the mast of the old task a third of the image was the robot itself. On the front of the
trunk it sees no part of the robot in its default pose ([`depth_camera_study.py`](scripts/depth_camera_study.py)).

## Repeat it

From this folder, in the environment of the [README](README.md#run-it). The first four need no GPU:

```bash
python scripts/convert_rslrl_checkpoint.py checkpoints_2x/height_scanner_model.pt \
    checkpoints_2x/height_scanner_model_rslrl5.pt --verify-only
python scripts/make_feet_asset.py --check
CUDA_VISIBLE_DEVICES= python scripts/make_newton_asset.py --check --newton
python scripts/depth_camera_study.py --markdown

# seed 42 with the settings used here: 18.0 % falls, 0.187 m/s, reward 1.491
python scripts/eval_policy.py --task Isaac-Velocity-Rough-Custom-Quad-v0 --num_envs 128 --episodes 2 --seed 42 \
    --policy checkpoint --checkpoint "$PWD/checkpoints_2x/height_scanner_model_rslrl5.pt" --out logs/eval/rough_s42.json
```

Each row of [the settings table](#two-settings-that-cost-a-quarter-of-the-reward) is the seeds 42, 43 and 44 together.
Add both settings from [above](#what-the-tasks-do-now) for its first row, only the one for the external forces for the
second, and only the one for the motors for the fourth. The third is both with `--native_refresh fix`. With `measure`
instead of `fix` it prints how far off the joint positions are. `physics=newton_mjwarp` runs the policy on Newton.

## Still open

- With no action the robot sits down within 0.6 s, because the joints are too soft to hold its default pose. A stiffer
  robot would need a new policy.
- The rubble task runs on PhysX only: the robot with real feet has no Newton version yet.
- The depth task has not been trained beyond a test of 10 iterations.
