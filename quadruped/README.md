# The walking robot

A custom four-legged robot, 22 kg with 12 joints, that learned to walk on rough ground by reinforcement learning. It
trains in Isaac Lab 3.0 on Isaac Sim 6.2. In this project it walks over the rubble to the people the drone found, and
through buildings with a [laser on its back](../indoor/README.md).

<p align="center">
  <img src="docs/media/quadruped_followcam.jpg" width="720"
       alt="The robot in Isaac Sim, starting down a flight of stairs, with the arrows of its commanded and its real speed above it">
</p>

There are two walking policies in [`checkpoints`](checkpoints):

| Policy | Where it walks |
|---|---|
| `walk_flat.pt` | through [buildings](../indoor/README.md), and on the disaster site where the ground is level |
| `walk_rubble.pt` | on the slopes and the rubble of the disaster site |

On the disaster site the robot has both, and [the ground around it](../sim/src/drone_lab/policy.py) decides: where it is
level within 1 cm `walk_flat.pt` walks, from 3 cm on `walk_rubble.pt`, and in between a mix of both. `walk_flat.pt` is
the calmer one: its trunk leans by 0.6° instead of 3°. But it has only practised on level ground.

These two replace two older ones that also reached the people, but [did not really walk](#from-a-shuffle-to-a-walk). The
first of those was trained in Isaac Lab 2.3, and did worse in Isaac Lab 3.0. [PORT_NOTES.md](PORT_NOTES.md) tells how I
found the causes.

## Run it

Set up the environment `env_isaaclab` as in the [main README](../README.md#run-it). The first command is part of that,
so skip it if you followed it. From this folder:

```bash
python -m pip install --no-deps -e .    # so that Isaac Lab finds the tasks

# watch it on the rubble; Ctrl+C ends it
isaaclab play --rl_library rsl_rl --task Isaac-Velocity-Rubble-Custom-Quad-v0 --num_envs 32 \
    --checkpoint "$PWD/checkpoints/walk_rubble.pt" --viz kit --real-time

# measure it: falls, how well it follows its commands, how far it leans
python scripts/eval_policy.py --task Isaac-Velocity-Rubble-Custom-Quad-v0 --num_envs 128 --episodes 2 \
    --policy checkpoint --checkpoint "$PWD/checkpoints/walk_rubble.pt" --seed 42 --out logs/eval/rubble_s42.json

# train a policy from nothing on the rough terrain; without a window, into logs/rsl_rl/
isaaclab train --rl_library rsl_rl --task Isaac-Velocity-Rough-Custom-Quad-v0 --num_envs 1024 --max_iterations 1500

# the tests; they need no GPU
python -m pip install pytest && python -m pytest
```

With 1024 robots the training takes 4 GB of GPU memory. With `physics=newton_mjwarp` at the end it runs on Newton
instead of PhysX, about four times as fast and with 1.4 GB.

## How it works

50 times a second the policy gets 235 numbers: the robot's speed and tilt, the speed it should walk, its joint
positions and speeds, its last action, and the height of the ground at 187 points around it. It answers with a target
position for each of the 12 joints. A model of the motors turns those into torques.

| Task | What the policy sees | |
|---|---|---|
| `Isaac-Velocity-Rubble-Custom-Quad-v0` | body and ground | rubble, slopes, boxes and stairs, with the rewards for a proper walk |
| `Isaac-Velocity-Rough-Custom-Quad-v0` | body and ground | Isaac Lab's rough terrain, the task of the very first policy |
| `Isaac-Velocity-Flat-Custom-Quad-v0` | body only | flat ground; there is no trained policy |
| `Isaac-Velocity-Rough-Depth-Custom-Quad-v0` | body and a 64 × 48 depth image | an experiment, not trained yet |

Each has its own file in
[`src/quadruped_lab/tasks/locomotion/config/custom_quad`](src/quadruped_lab/tasks/locomotion/config/custom_quad). The
robot itself is in [`custom_quad.py`](src/quadruped_lab/assets/custom_quad.py).

## Results

On flat ground, told to walk at 0.5 m/s, next to the policy that walked over the rubble before:

| | Before | `walk_flat.pt` | `walk_rubble.pt` |
|---|---|---|---|
| Feet lifted | 0.8 cm | 8 cm | 13 cm |
| Steps per second and leg | 5.8 | 1.5 | 1.8 |
| The trunk leans | 6 to 20° | 0.6° | 3° |

Told to stand, the two new ones stand still.

- **Inside**, 48 of 48 robots searched [buildings](../indoor/README.md#the-walking-robot) they had never seen and came
  back. None fell.
- **Outside**, 320 of 320 robots reached a person on [ten disaster
  sites](../sim/src/drone_lab/teaming/README.md#results). One of them fell on the way.
- **On stairs, boxes and debris** `walk_rubble.pt` is not good yet: in MuJoCo every fifth walk of 10 seconds there ended
  with a fall. It has mostly practised on ground like that of the disaster site, which has none of them on its routes.

Everything else was measured on PhysX, the physics engine of Isaac Sim, but on a CPU and without Isaac Sim itself.

## From a shuffle to a walk

<p align="center">
  <img src="docs/media/old-and-new-walk.gif" width="1000"
       alt="The robot from the side, twice. Left it hurries along on straight legs, with tiny steps. Right it trots calmly on bent legs and lifts its feet">
</p>

Both are told to walk at 0.5 m/s, first straight on and then on an arc. Recorded in Isaac Lab, drawn with three.js, in
real time.

The first two policies kept the robot on its feet, but it did not look like walking: it took six tiny steps a second on
straight legs, hardly lifted its feet, and leaned to one side. Three things were wrong, and longer training would not
have helped with any of them:

- **The joints stuck.** A hidden setting in the robot file braked every joint, most of all in the legs that carry the
  robot. Isaac Lab reports it as 0. [How I found it](PORT_NOTES.md#the-joints-stick)
- **The rear legs stood on their calves**, because the feet were a few millimetres too small. So the rewards for the
  feet never saw those legs. [More](PORT_NOTES.md#the-feet-never-touch-the-ground)
- **Nothing asked for steps.** The rewards were for the right speed and for staying up, and shuffling does both.

These rewards of the [rubble task](src/quadruped_lab/tasks/locomotion/config/custom_quad/rubble_env_cfg.py) now ask for
them:

| Reward | What it is for |
|---|---|
| `trot` | the legs move in diagonal pairs that take turns; Isaac Lab uses it for Spot |
| `hasty_steps` | a foot that is in the air or on the ground for less than 0.28 s costs |
| `step_height` | a step that is not 9 cm high costs |
| `stands_still` | standing when told to pays as much as walking; as long as marching on the spot only cost something, the robot marched |
| `base_height_l2`, `lean_l2` | a level trunk at 0.55 m, so the knees stay bent |

Both policies learned in MuJoCo, on a copy of the robot with the same masses, motors, inputs and outputs: 1,024 robots
at once, about 2,000 rounds each. On a CPU that is ten times as fast as Isaac Lab, and a walk that holds in two
simulators does not live off the mistakes of one. The MuJoCo part is not in this repository.

`walk_flat.pt` had two teachers in the end. One version followed every speed but marched on the spot when it was told to
stand; another stood still but ignored slow speeds. More training always gave one or the other. So a third network
learned to imitate the second one when told to stand, and the first one otherwise
([DAgger](https://arxiv.org/abs/1011.0686)).

I also made one network for level ground and rubble in this way. In MuJoCo it fell in 7 % of the walks over rubble,
`walk_rubble.pt` in none, and the two policies with the rule that chooses between them in 1 %. So I kept the rule.

## Train it further

`walk_rubble.pt` still has to learn boxes, debris and stairs. The rubble task has all of them, and can go on from it.
Where the ground is level `walk_flat.pt` keeps walking, so the training only has to make the other one better on rough
ground:

```bash
isaaclab train --rl_library rsl_rl --task Isaac-Velocity-Rubble-Custom-Quad-v0 --num_envs 4096 --max_iterations 2000 \
    --seed 42 --run_name stairs --checkpoint "$PWD/checkpoints/walk_rubble.pt"
NEW=$PWD/$(ls -v logs/rsl_rl/custom_quad_rubble/*_stairs/model_*.pt | tail -1)
```

That should take about an hour on an RTX 5080. So far I have only tried that it starts, on a CPU. Compare the result
with the present one before you use it, and above all on the ten sites, where that one arrives 320 of 320 times:

```bash
python scripts/eval_policy.py --task Isaac-Velocity-Rubble-Custom-Quad-v0 --num_envs 128 --episodes 2 \
    --policy checkpoint --checkpoint "$NEW" --seed 42          # frac_base_contact: falls; lean_deg: how far it leans
../scripts/run_rescue_benchmark.sh --seeds 0-9 --name stairs -- --checkpoint "$NEW"
```

## Limits

All of this is simulation; there is no real robot yet. The rubble task runs on PhysX only. The commands of the policy
come from outside: finding the way is the job of [the planner](../sim/src/drone_lab/teaming/README.md) and, inside
buildings, of [the search](../indoor/README.md).

## License

MIT ([LICENSE](../LICENSE)). The files that come from Isaac Lab keep its BSD-3-Clause license
([LICENSE-ISAACLAB](../LICENSE-ISAACLAB)) and say so at the top. The robot, task and agent settings started from its
example for the Unitree A1.
