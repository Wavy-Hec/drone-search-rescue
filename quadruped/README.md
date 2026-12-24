# The walking robot

A custom four-legged robot, 22 kg with 12 joints, that learned to walk on rough ground by reinforcement learning. It
trains in Isaac Lab 3.0 on Isaac Sim 6.2. In this project it walks over the rubble to the people the drone found, and
through buildings with a [laser on its back](../indoor/README.md).

<p align="center">
  <img src="docs/media/quadruped_followcam.jpg" width="720"
       alt="The robot in Isaac Sim, starting down a flight of stairs, with the arrows of its commanded and its real speed above it">
</p>

There are two walking policies. The first was trained in Isaac Lab 2.3 on rough terrain. The second, the rubble policy,
continues its training for the disaster site, and is the one the project uses. When I moved the first one to Isaac Lab
3.0 it walked worse. [PORT_NOTES.md](PORT_NOTES.md) tells how I found the causes.

## Run it

Set up the environment `env_isaaclab` as in the [main README](../README.md#run-it). The first two commands are part of
that, so skip them if you followed it. From this folder:

```bash
python -m pip install --no-deps -e .    # so that Isaac Lab finds the tasks
../scripts/download_assets.sh           # the policies

# watch the rubble policy; Ctrl+C ends it
isaaclab play --rl_library rsl_rl --task Isaac-Velocity-Rubble-Custom-Quad-v0 --num_envs 32 \
    --checkpoint "$PWD/checkpoints/rubble_policy.pt" --viz kit --real-time

# measure it: falls, how well it follows its commands, what touches the ground
python scripts/eval_policy.py --task Isaac-Velocity-Rubble-Custom-Quad-v0 --num_envs 128 --episodes 2 \
    --policy checkpoint --checkpoint "$PWD/checkpoints/rubble_policy.pt" --seed 42 --out logs/eval/rubble_s42.json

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
| `Isaac-Velocity-Rough-Custom-Quad-v0` | body and ground | the task of the first policy: Isaac Lab's rough terrain |
| `Isaac-Velocity-Rubble-Custom-Quad-v0` | body and ground | the task of the rubble policy |
| `Isaac-Velocity-Flat-Custom-Quad-v0` | body only | flat ground; there is no trained policy |
| `Isaac-Velocity-Rough-Depth-Custom-Quad-v0` | body and a 64 × 48 depth image | an experiment, not trained yet |

Each has its own file in
[`src/quadruped_lab/tasks/locomotion/config/custom_quad`](src/quadruped_lab/tasks/locomotion/config/custom_quad). The
robot itself is in [`custom_quad.py`](src/quadruped_lab/assets/custom_quad.py).

## Results

Each row is 768 episodes of up to 20 seconds, on ground of every difficulty (2026-11-29).

| Terrain | Policy | Falls | Speed error | Turning error | Foot / calf on the ground |
|---|---|---|---|---|---|
| rubble | first | 6.2 % | 0.144 m/s | 0.098 rad/s | 21 % / 42 % of the time |
| rubble | **rubble** | **0.5 %** | **0.110 m/s** | 0.113 rad/s | **43 % / 12 %** |
| rough | first | 18.9 % | 0.195 m/s | 0.102 rad/s | 0 % / 54 % |
| rough | rubble | 22.1 % | 0.210 m/s | 0.136 rad/s | 0 % / 47 % |

On the way to a person, on ten layouts of the disaster site with 32 robots each, the rubble policy arrived 320 of 320
times without a fall. The first policy also arrives, as long as the planner keeps it off steep climbs. Without that limit,
on five layouts, it arrived 135 of 160 times and the rubble policy 160 of 160.

On the rough terrain the rubble policy falls a little more often than the first one. There it walks the old model of the
robot, whose feet cannot touch the ground, with commands it hardly trained on.

## Retraining for the rescue finale

The rescue finale is the walk to a person after the drone's flight. The rubble task changes what the first policy did
wrong there:

| The first policy | The rubble task |
|---|---|
| walks on its calves, because the feet of the robot model [never touch the ground](PORT_NOTES.md#the-feet-never-touch-the-ground) | a model with 4 cm balls as feet, a reward for lifting them, a penalty for calves and hips on the ground |
| runs away downhill when it turns on slopes of 17° and more | slopes up to 28° with turns on them, a penalty for walking faster than commanded |
| trained on random commands in all directions | commands like those on a planned path: mostly 0.3 to 0.7 m/s forward, turning on the spot, standing still |
| walks tall on nearly straight legs | a target of 0.55 m for the height of the trunk; it did not work, the trunk stays at 0.68 m |

Trained from nothing, the robot learned to fall at once: as long as it could not walk, the penalties of every second
standing cost more than the rewards gave. So it now gets a point for every second it stays up, and starts from the
first policy. Two more things changed on the way. The terrain now gets harder when a robot lasts its episode and
follows its commands, not when it gets far from its start. And following the commands counts twice as much, because
the robots drifted off their routes into objects.

The released policy took 3,700 iterations in three runs, with those two changes made between them. This repeats it in
one run of about two hours on an RTX 5080, and puts the result in the place of the released one:

```bash
isaaclab train --rl_library rsl_rl --task Isaac-Velocity-Rubble-Custom-Quad-v0 --num_envs 4096 --max_iterations 3700 \
    --seed 42 --run_name finetune --checkpoint "$PWD/checkpoints_2x/height_scanner_model_rslrl5.pt" \
    env.rewards.lean_l2.weight=0.0    # this penalty came later, see below
cp "$(ls -v logs/rsl_rl/custom_quad_rubble/*_finetune/model_*.pt | tail -1)" checkpoints/rubble_policy.pt
```

### Walking upright

The released rubble policy leans the trunk 10 to 30 degrees to one side when it walks, because nothing in its reward spoke
against that. A laser fixed to its back then looks at the ground, and the [search inside](../indoor/README.md) needs one.
The task now has a penalty for the angle between the trunk and the ground under it, `lean_l2`. My first version measured
against gravity. It made 21 of 32 robots stop on a slope, because following a slope counted as leaning.

I tried it with a short training on a CPU, 152 rounds with 256 robots, on PhysX without Isaac Sim:

| | Released | Short training |
|---|---|---|
| Lean on the training terrain | 19° | 8° |
| Falls there | 2 of 128 | 4 of 128 |
| Walks to a person on ten sites | 320 of 320 arrived (in Isaac Sim) | 208 of 208 |
| SLAM with the laser fixed to the trunk | gets lost | 5 cm off on average, 24 cm at most, on 12 floors |

The full training is still to do. Run it from this folder:

```bash
isaaclab train --rl_library rsl_rl --task Isaac-Velocity-Rubble-Custom-Quad-v0 --num_envs 4096 --max_iterations 500 \
    --seed 42 --run_name upright --checkpoint "$PWD/checkpoints/rubble_policy.pt"
NEW=$PWD/$(ls -v logs/rsl_rl/custom_quad_rubble/*_upright/model_*.pt | tail -1)
```

That should take about 15 minutes on an RTX 5080. Then compare it with the released one, on the task and on the walks to a
person, where the released one arrived with 320 of 320 robots:

```bash
python scripts/eval_policy.py --task Isaac-Velocity-Rubble-Custom-Quad-v0 --num_envs 128 --episodes 2 \
    --policy checkpoint --checkpoint "$NEW" --seed 42          # frac_base_contact: falls; lean_deg: how far it leans
../scripts/run_rescue_benchmark.sh --seeds 0-9 --name upright -- --checkpoint "$NEW"
```

If it is as good, put it where everything looks for the walking policy:

```bash
cp checkpoints/rubble_policy.pt checkpoints/rubble_policy_leaning.pt && cp "$NEW" checkpoints/rubble_policy.pt
```

`../scripts/download_assets.sh` brings the released one back and writes over yours, so keep yours under another name too.

## Limits

All of this is simulation; there is no real robot yet. The rubble task runs on PhysX only. The commands of the policy
come from outside: finding the way is the job of [the planner](../sim/src/drone_lab/teaming/README.md) and, inside
buildings, of [the search](../indoor/README.md).

## License

MIT ([LICENSE](../LICENSE)). The files that come from Isaac Lab keep its BSD-3-Clause license
([LICENSE-ISAACLAB](../LICENSE-ISAACLAB)) and say so at the top. The robot, task and agent settings started from its
example for the Unitree A1.
