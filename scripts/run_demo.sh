#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

usage() {
  cat <<'END'
Fly the search in Isaac Sim with the ground station next to it, then let the walking robot go to a person.
scripts/download_assets.sh has to run once before, for the trained models.

  scripts/run_demo.sh                      # with windows
  scripts/run_demo.sh --headless --video   # no windows, records a video
  scripts/run_demo.sh --finale             # the drone, then the walk to a person

  --name NAME         run folder in gcs/runs/ and sim/runs/ (default demo)
  --seed N            layout of the site (default 0)
  --terrain-seed N    another terrain under the site (not with --finale)
  --headless          no windows
  --video             record the simulator and compose a video with the ground station next to it
  --record            the ground station saves everything it receives, for a replay
  --finale            the walk after the flight, always with a video
  --policy FILE       another flight policy (default: the released one)
  --pilot NAME        what that policy was trained for: hover (default) or trajectory
  --dry-run           only print the commands

Environment: SIM_ENV and GCS_ENV, the conda environments (default env_isaaclab and vision), and CONDA_SH, the path of
conda.sh if conda is not found.
END
}

NAME=demo SEED=0 HEADLESS=0 VIDEO=0 FINALE=0 DRY=0 TERRAIN_SEED="" RECORD=0 PILOT="" POLICY=""
while (($#)); do
  case $1 in
    --name) NAME=${2:?--name needs a value}; shift ;;
    --seed) SEED=${2:?--seed needs a value}; shift ;;
    --terrain-seed) TERRAIN_SEED=${2:?--terrain-seed needs a value}; shift ;;
    --pilot) PILOT=${2:?--pilot needs hover or trajectory}; shift ;;
    --policy) POLICY=${2:?--policy needs a file}; shift ;;
    --record) RECORD=1 ;;
    --headless) HEADLESS=1 ;;
    --video) VIDEO=1 ;;
    --finale) FINALE=1 ;;
    --dry-run) DRY=1 ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" 2 ;;
  esac
  shift
done
if ((FINALE)) && [[ -n $TERRAIN_SEED ]]; then
  die "--finale walks on the standard terrain: it cannot follow a mission flown with --terrain-seed" 2
fi

[[ -n $POLICY && $POLICY != /* ]] && POLICY=$PWD/$POLICY # the mission runs in another folder
POLICY=${POLICY:-$ROOT/downloads/arl-robot-1_policy.pt}
WEIGHTS=$ROOT/downloads/drone_sar_yolo26n.pt
QUAD_POLICY=$ROOT/quadruped/checkpoints/rubble_policy.pt

if ((!DRY)); then
  find_conda
  needed=("$POLICY" "$WEIGHTS") missing=()
  ((FINALE)) && needed+=("$QUAD_POLICY")
  for f in "${needed[@]}"; do [[ -f $f ]] || missing+=("${f#"$ROOT"/}"); done
  ((${#missing[@]} == 0)) || die "missing: ${missing[*]}; run scripts/download_assets.sh first"
fi

# If the run folder exists, the ground station would take NAME_2, NAME_3, ... The other steps need that name too.
base=$NAME k=2
while [[ -n $(ls -A "$ROOT/gcs/runs/$NAME" 2>/dev/null) ]]; do NAME=${base}_$((k++)); done

gcs_cmd=(python scripts/gcs.py --name "$NAME" --weights "$WEIGHTS" --exit-on-end)
sim_cmd=(python scripts/sar_mission.py --checkpoint "$POLICY" --seed "$SEED" --out "$NAME")
if ((HEADLESS)); then gcs_cmd+=(--headless); else sim_cmd+=(--viz kit); fi
((VIDEO)) && sim_cmd+=(--video)
((RECORD)) && gcs_cmd+=(--record)
[[ -n $TERRAIN_SEED ]] && sim_cmd+=(--terrain_seed "$TERRAIN_SEED")
[[ -n $PILOT ]] && sim_cmd+=(--pilot "$PILOT")

# Ctrl+C reaches the flight and the ground station too, and both save what they have. The video is still made of that,
# but the walk does not start.
interrupted=0
trap 'interrupted=1' INT

echo "== 1/3 ground station ($GCS_ENV): waits for the drone, writes gcs/runs/$NAME/ after the landing"
if ((DRY)); then
  (in_env "$GCS_ENV" "$ROOT/gcs" "${gcs_cmd[@]}")
else
  in_env "$GCS_ENV" "$ROOT/gcs" "${gcs_cmd[@]}" &
  gcs_pid=$!
  # if the mission fails, no ground station may stay behind: it would take the next run's connection
  trap 'kill "$gcs_pid" 2>/dev/null || true' EXIT
fi

echo "== 2/3 mission in Isaac Sim ($SIM_ENV): take-off, survey, landing (about 6 minutes of flight)"
(in_env "$SIM_ENV" "$ROOT/sim" "${sim_cmd[@]}")
if ((!DRY)); then
  wait "$gcs_pid"
  trap - EXIT
  echo "   report: gcs/runs/$NAME/report.md"
fi

if ((VIDEO)); then
  echo "== demo video: both recordings side by side, in step"
  (in_env "$GCS_ENV" "$ROOT/gcs" python scripts/compose_video.py --gcs "runs/$NAME" --sim "$ROOT/sim/runs/$NAME")
fi

((!interrupted)) || die "== stopped (Ctrl+C)" 130
if ((FINALE)); then
  echo "== 3/3 rescue finale ($SIM_ENV): the custom quadruped walks to a person the drone found"
  (in_env "$SIM_ENV" "$ROOT/sim" python scripts/rescue_finale.py --report "$ROOT/gcs/runs/$NAME" --sar_seed "$SEED" \
    --checkpoint "$QUAD_POLICY" --video --out "finale_$NAME")
fi
