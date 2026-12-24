# quadruped_lab

Rough-terrain locomotion for a custom 12-DOF quadruped in **Isaac Lab 3.0 / Isaac Sim 6.2**, ported from Isaac Lab
2.3. The height-scan policy trained in Isaac Lab 2.x walks again at its original level: on Isaac Sim PhysX, and
through a generated Newton asset on Newton MJWarp.

<p align="center">
  <img src="docs/media/quadruped_followcam.jpg" width="720"
       alt="The custom quadruped starting down a flight of stairs in Isaac Lab 3.0">
</p>
<p align="center"><em>The converted 2.x policy in Isaac Lab 3.0: rough terrain, flat ground, then down a flight of
stairs (follow-cam on one of 32 robots).</em></p>

## Highlights

* **Four tasks** on the Isaac Lab 3.0 velocity base: rough terrain with a 187-ray height scan, flat ground, an
  experimental depth-camera task with a CNN actor, and a rubble task that retrains the height-scan policy for the
  rescue finale, on a copy of the robot whose feet touch the ground.
* **The 2.x policy, converted** from rsl-rl 3.x to the rsl-rl 5.5 checkpoint format with bit-identical actions,
  values and TorchScript export.
* **Walking parity, measured.** Two execution changes in Isaac Lab 3.0 cost the converted policy a quarter of its
  reward. Isaac Sim PhysX runs with the 2.x settings by default here; the 3.0 defaults are one override away.
* **Newton support.** A generated Newton-compatible asset and a joint-order remap let the same policy walk on Newton
  MJWarp, which trains 3.9x faster than Isaac Sim PhysX on this robot.
* **Tooling** for the port: a static 2.x/3.0 configuration parity check (214 settings), a checkpoint converter with
  verification, a joint-order check, a play-mode evaluator and a depth-camera self-occlusion study.

## Results

The converted 2.x checkpoint on the rough task, play mode, 768 episodes (seeds 42-44), Isaac Sim PhysX:

| Execution settings | Falls | Tilt > 60° | Tracking error lin / yaw | Reward / episode |
|---|---|---|---|---|
| Isaac Lab 3.0 defaults | 21.7 % | 5.9 % | 0.258 m/s / 0.157 rad/s | 1.117 |
| **Isaac Lab 2.x (default here)** | **18.9 %** | **3.6 %** | **0.196 / 0.102** | **1.471** |

In Isaac Lab 2.3.2 the same checkpoint falls in 18.8 % of its first episodes, with tracking errors 0.187 / 0.103.
On Newton MJWarp it walks zero-shot (reward 1.285 vs 1.491 on PhysX, seed 42), and training runs at 56k env-steps/s
with 1.4 GB of GPU memory vs 14k and 4.0 GB on Isaac Sim PhysX (1024 envs, RTX 5080). The method, the Isaac Lab 3.0
differences behind these numbers and the full validation are in [PORT_NOTES.md](PORT_NOTES.md).

## Tasks

| Task ID | Policy input | Agents | Status |
|---|---|---|---|
| `Isaac-Velocity-Rough-Custom-Quad-v0` | 48 proprioceptive + 187 height-scan values | rsl-rl (MLP), skrl | converted 2.x policy, validated |
| `Isaac-Velocity-Flat-Custom-Quad-v0` | 48 proprioceptive values | rsl-rl (MLP), skrl | trains; no 2.x checkpoint |
| `Isaac-Velocity-Rough-Depth-Custom-Quad-v0` | 48 proprioceptive values + 64x48 depth image | rsl-rl (CNN) | experimental, train from scratch |
| `Isaac-Velocity-Rubble-Custom-Quad-v0` | 48 proprioceptive + 187 height-scan values | rsl-rl (MLP) | for the rescue finale: sphere feet, rubble terrain; fine-tunes the 2.x policy |

`isaaclab play` applies each task's play mode itself, so there are no separate `-Play` task IDs.

## Quick start

Requirements: Isaac Lab 3.0 with Isaac Sim 6.2 (Python 3.12) and an NVIDIA RTX GPU. Validated on an RTX 5080 (16 GB).
Run everything from this folder.

```bash
git lfs pull                            # the robot USD files are Git LFS objects
python -m pip install --no-deps -e .    # registers the tasks with the isaaclab CLI (Isaac Lab is already installed)
isaaclab list_envs                      # the four Custom-Quad tasks
```

The policies are release assets: `../scripts/download_assets.sh` puts them in `checkpoints_2x/` (see
[Checkpoints](#checkpoints)).

The pip install uses the Isaac Lab that is already installed. The template's uv setup works differently:
`[tool.uv.sources]` in `pyproject.toml` expects an Isaac Lab checkout two folders up (`../../IsaacLab`), and without
one `uv sync` stops with "Distribution not found".

```bash
# watch the converted policy walk (Kit window, real time; close the window or Ctrl+C to stop)
isaaclab play --rl_library rsl_rl --task Isaac-Velocity-Rough-Custom-Quad-v0 --num_envs 32 \
    --checkpoint "$PWD/checkpoints_2x/height_scanner_model_rslrl5.pt" --viz kit --real-time

# record the demo clip headless, follow-cam on one robot (checkpoints_2x/videos/play/clip_<n>.mp4)
isaaclab play --rl_library rsl_rl --task Isaac-Velocity-Rough-Custom-Quad-v0 --num_envs 32 --seed 42 \
    --checkpoint "$PWD/checkpoints_2x/height_scanner_model_rslrl5.pt" --video --video_length 990 \
    env.viewer.origin_type=asset_root env.viewer.asset_name=robot env.viewer.env_index=30 \
    'env.viewer.eye=(1.9,-1.9,1.0)' 'env.viewer.lookat=(0.0,0.0,-0.2)'

# measure it: falls vs time-outs, tracking error, rewards per term (about a minute)
python scripts/eval_policy.py --task Isaac-Velocity-Rough-Custom-Quad-v0 --num_envs 128 --episodes 2 \
    --policy checkpoint --checkpoint "$PWD/checkpoints_2x/height_scanner_model_rslrl5.pt" --seed 42 \
    --out logs/eval/rough_s42.json
#   expect: base_contact 0.180, lin_vel_err 0.187 m/s, episode_reward_total 1.491 (deterministic)

# fine-tune the 2.x policy (resumes with its optimizer state), or train from scratch on either backend
isaaclab train --task Isaac-Velocity-Rough-Custom-Quad-v0 --num_envs 1024 --max_iterations 100 \
    --checkpoint "$PWD/checkpoints_2x/height_scanner_model_rslrl5.pt"
isaaclab train --task Isaac-Velocity-Rough-Custom-Quad-v0 --num_envs 1024 --max_iterations 1500
isaaclab train --task Isaac-Velocity-Rough-Custom-Quad-v0 --num_envs 1024 --max_iterations 1500 physics=newton_mjwarp

# experimental depth task (Newton Warp depth renderer; renderer=isaacsim_rtx for RTX)
isaaclab train --task Isaac-Velocity-Rough-Depth-Custom-Quad-v0 --num_envs 1024 --max_iterations 1500 \
    agent.check_for_nan=false
```

Logs and checkpoints of training runs go to `logs/rsl_rl/<experiment>/<run>/`. `train` and `play` run headless
unless `--viz` is given; `zero_agent` and `random_agent` open a window unless `--viz none`. Windowed runs need a
display. Training with 1024 envs needs about 4 GB of GPU memory on Isaac Sim PhysX and 1.4 GB on Newton.

### Physics backends and execution settings

* **Isaac Sim PhysX** is the default (the backend of the 2.x checkpoints). It runs with Isaac Lab's actuator path and
  the 2.3.2 TGS setting, under which the converted policy walks as it did in 2.x. For the Isaac Lab 3.0 execution
  defaults, add `env.sim.use_newton_actuators=true env.sim.physics.enable_external_forces_every_iteration=true`.
* **Newton** (`physics=newton_mjwarp` or `physics=newton_kamino`) keeps the Isaac Lab 3.0 defaults and loads
  `robot_newton.usd` with joints and bodies in the PhysX order, so a policy sees the same observation and action
  layout on both backends.
* `physics=physx` is aliased to Isaac Sim PhysX, so headless training and windowed play never switch backends.

## Retraining for the rescue finale

The rescue finale ([`../sim/src/drone_lab/teaming/README.md`](../sim/src/drone_lab/teaming/README.md)) walks the
converted 2.x policy across the drone mission's disaster site. `Isaac-Velocity-Rubble-Custom-Quad-v0` trains the same
network for that job. It keeps the rough task's 235 observations, so the finale drives the new policy as
it drives the old one (`--robot custom_rubble`), and changes what the 2.x policy does wrong there:

| The 2.x policy | The rubble task |
|---|---|
| walks on its calves: the feet never touch the ground ([PORT_NOTES.md](PORT_NOTES.md), section 6) | `robot_feet.usd`: 4 cm sphere feet that stick out of the calf tips; feet air time on them; calf and hip contacts penalized |
| walks tall on nearly straight legs (trunk 0.69 m up), and 94 % of its falls are thigh contacts | trunk height target of 0.55 m above the terrain; half the torque penalty |
| runs away downhill when it turns on descents of 17° and steeper | slopes and pits up to 28° with turns on them; a penalty for running faster than commanded |
| trained on Isaac Lab's rough terrain with uniform commands in every direction | terrain like the SAR site (rubble, slopes, boxes and debris up to 0.18 m, few stairs); commands like the path follower's: mostly 0.3-0.7 m/s forward, turns on the spot, standing still |
| every reset drops it 0.27 m; the asset caps the joints at 10 rad/s | spawned 0.5-0.7 m up; joint speed bounded by the motor's 21 rad/s torque-speed curve |

It runs on Isaac Sim PhysX only, the finale's backend, with the rough task's execution settings. Trained from
scratch it did not learn to walk: a robot that could not yet stand paid more in penalties per second than the tracking
terms gave it, so falling at once paid best (over the first 108 iterations of 4,096 envs the episodes shrank from 59
to 13 policy steps, every one ending in a fall). So the task pays one point per second alive and fine-tunes the
converted 2.x policy, which walks from the first iteration (same network, observations and actions), at 1.8 s per
iteration with 4,096 envs. `checkpoints/rubble_policy.pt` came from three such runs, 3,700 iterations in all:

1. 700 iterations with Isaac Lab's terrain curriculum, which promotes a robot by how far it ends from its start. Under
   commands that turn and stand on the spot the robots' mean terrain level fell from 3.5 to 3.1, so the task now
   moves a robot up when it lasts its episode while tracking the command and down when it falls.
2. 1,500 iterations with that curriculum: level 6.1 of 9, falls in 2.0 % of the evaluation episodes (below), but the
   tracking error rose to 0.20 m/s and in the rescue finale the robots drifted off their routes into objects on 4 of
   the 5 sites (32 / 160 strict successes).
3. 1,500 iterations with the tracking weights doubled. This is the released policy; the penalty of
   [Walking upright](#walking-upright) came later.

```bash
# the task of the released policy, fine-tuned from the 2.x policy (the iteration count goes on from the checkpoint's);
# then put the newest checkpoint where the finale's `--robot custom_rubble` looks for it
isaaclab train --task Isaac-Velocity-Rubble-Custom-Quad-v0 --num_envs 4096 --max_iterations 3700 --seed 42 \
    --run_name finetune --checkpoint "$PWD/checkpoints_2x/height_scanner_model_rslrl5.pt" \
    env.rewards.lean_l2.weight=0.0
mkdir -p checkpoints
cp "$(ls -t "$(ls -d logs/rsl_rl/custom_quad_rubble/*_finetune | tail -1)"/model_*.pt | head -1)" checkpoints/rubble_policy.pt
# measure it like section 5 of PORT_NOTES.md; the same with the 2.x checkpoint, and on the rough task, compares them
python scripts/eval_policy.py --task Isaac-Velocity-Rubble-Custom-Quad-v0 --num_envs 128 --episodes 2 \
    --policy checkpoint --checkpoint "$PWD/checkpoints/rubble_policy.pt" --seed 42 --out logs/eval/rubble_s42.json
```

**Results** (2026-11-29, RTX 5080; play mode, the protocol of PORT_NOTES.md section 5: 128 envs x 2 episodes, seeds
42-44, 768 episodes per row):

| Task | Policy | Falls | Tracking error lin / yaw | Foot / calf contact | Trunk height |
|---|---|---|---|---|---|
| rubble | 2.x | 48 (6.2 %) | 0.144 m/s / 0.098 rad/s | 0.21 / 0.42 | 0.70 m |
| rubble | rubble policy | **4 (0.5 %)** | **0.110 m/s** / 0.113 rad/s | **0.43 / 0.12** | 0.68 m |
| rough (`robot.usd`) | 2.x | 145 (18.9 %) | 0.195 m/s / 0.102 rad/s | 0.00 / 0.54 | 0.69 m |
| rough (`robot.usd`) | rubble policy | 170 (22.1 %) | 0.210 m/s / 0.136 rad/s | 0.00 / 0.47 | 0.66 m |

On its own task it falls a twelfth as often, tracks the commands more closely and walks on its feet. On the rough task
it walks `robot.usd`, whose feet cannot touch the ground, under uniform commands it trained little on, and falls a
little more often than the 2.x policy. The trunk stays tall: the 0.55 m target did not take. In the rescue finale, 32
robots on each of five sites: 160 / 160 strict successes and no fall (the 2.x policy: 160 / 160, one fall); without
the planner's climb limit, which keeps the 2.x policy off the crater's 21 deg walls, also 160 / 160 and no fall (the
2.x policy: 135 / 160). With the final approach, its stop a metre from the person and facing them, on ten sites:
320 / 320 and no fall.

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

## Project structure

```
src/quadruped_lab/
  assets/custom_quad.py                    robot config: DC motors, PhysX and Newton variants
  assets/data/robots/custom_quad/          robot.usd (+ configuration/), robot_feb23.usd; generated: robot_newton.usd,
                                           robot_feet.usd
  tasks/locomotion/mdp/                    mixed velocity command (modes like the path follower's), overspeed penalty
  tasks/locomotion/config/custom_quad/
    __init__.py                            task registration
    rough_env_cfg.py, flat_env_cfg.py      height-scan rough task and flat task; robot and actuator presets per backend
    rough_env_depth_cfg.py                 experimental depth-camera task
    rubble_env_cfg.py                      rubble task for the rescue finale: sphere feet, terrain like the SAR site
    agents/                                rsl-rl 5.5 runners (MLP; CNN for depth) and skrl configs
scripts/
  eval_policy.py                           play-mode metrics for a policy (GPU)
  convert_rslrl_checkpoint.py              rsl-rl 3.x -> 5.x checkpoint converter with CPU verification
  check_obs_parity.py                      2.x vs 3.0 configuration parity, read statically from the 2.x sources
  check_joint_order.py                     joint order of a run log vs the order the 2.x policy expects
  make_newton_asset.py                     writes and checks robot_newton.usd
  make_feet_asset.py                       writes and checks robot_feet.usd (sphere feet that touch the ground)
  depth_camera_study.py                    depth-camera self-occlusion and ground coverage (CPU ray cast)
  list_envs.py                             the template's wrapper for isaaclab list_envs
checkpoints_2x/                            the 2.x policy and the converted one (release assets)
checkpoints/                               the rubble policy, once trained (rubble_policy.pt)
docs/media/                                README media
tests/                                     CPU tests (no Isaac Sim launch)
  data/                                    excerpt of an --info run log for the joint-order check test
PORT_NOTES.md                              engineering notes: port, measurements, findings, validation
```

## Checkpoints

| File | Contents |
|---|---|
| `checkpoints_2x/height_scanner_model_rslrl5.pt` | the rough-terrain policy in rsl-rl 5.5 format (use this one) |
| `checkpoints_2x/height_scanner_model.pt` | the original Isaac Lab 2.x checkpoint (rsl-rl 3.x, iteration 13,900) |
| `checkpoints/rubble_policy.pt` | the rubble task's policy (rsl-rl 5.5), written by the commands of [Retraining for the rescue finale](#retraining-for-the-rescue-finale); a release asset (`../scripts/download_assets.sh`) |

`../scripts/download_assets.sh` downloads both from the repository's releases. The 2.x depth checkpoint is not
published: its input matches no recorded camera config (see PORT_NOTES.md).

Re-run the conversion and its verification on the CPU:

```bash
python scripts/convert_rslrl_checkpoint.py checkpoints_2x/height_scanner_model.pt \
    checkpoints_2x/height_scanner_model_rslrl5.pt --force --verify
```

## Development

```bash
python -m pip install pytest pre-commit
python -m pytest              # CPU only; without Isaac Lab installed the pure-Python tests run and the rest skip
pre-commit run --all-files    # ruff check + format, codespell, file hygiene
```

Other checks that run on the CPU: `python scripts/check_obs_parity.py` (needs the 2.x sources),
`python scripts/make_newton_asset.py --check --newton`, `python scripts/make_feet_asset.py --check` and
`python scripts/depth_camera_study.py --markdown`.

## Acknowledgements

Built on [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab) and Isaac Sim, with
[rsl-rl](https://github.com/leggedrobotics/rsl_rl), [skrl](https://github.com/Toni-SM/skrl) and
[Newton](https://github.com/newton-physics/newton). The project layout comes from the Isaac Lab external-project
template.

## License

MIT ([LICENSE](LICENSE)), except for the files that come from Isaac Lab, which keep its
[BSD-3-Clause license](https://github.com/isaac-sim/IsaacLab/blob/main/LICENSE): the files generated from the Isaac Lab
project template, and the robot, task and agent configurations, which started from Isaac Lab's Unitree A1 example.
The header of each source file names its license.
