#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

usage() {
  cat <<'END'
Walk to a person on several sites, one after another without windows, and put the results in one table.
The robots walk on the simulator's own map of each site, so no flight is needed.

  scripts/run_rescue_benchmark.sh --seeds 0-4                      # one person on each of five sites
  scripts/run_rescue_benchmark.sh --seeds 0,3 --pins person_04     # and person_04 on each of them
  scripts/run_rescue_benchmark.sh --seeds 0-4 -- --max_slope 22    # what follows -- goes to every walk

  --seeds LIST     layouts of the site, such as 0-4 or 0,3,7 (required)
  --pins LIST      more people to walk to, such as person_04,person_08
  --num-envs N     robots in each walk (default 32)
  --name NAME      start of the run folders' names (default rescue)
  --dry-run        only print the commands

The walks are sim/runs/NAME_s<seed>, with _<pin> behind it for --pins; console.log is what they printed. The table is
in sim/runs/NAME_benchmark, as benchmark.md, .csv and .json. If a walk fails, the others still run.
Environment: SIM_ENV, the conda environment (default env_isaaclab), and CONDA_SH, the path of conda.sh if conda is not
found.
END
}

NAME=rescue SEEDS="" PINS="" NUM_ENVS=32 DRY=0 EXTRA=()
while (($#)); do
  case $1 in
    --seeds) SEEDS=${2:?--seeds needs a list}; shift ;;
    --pins) PINS=${2:?--pins needs a list}; shift ;;
    --num-envs) NUM_ENVS=${2:?--num-envs needs a number}; shift ;;
    --name) NAME=${2:?--name needs a value}; shift ;;
    --dry-run) DRY=1 ;;
    --) shift; EXTRA=("$@"); break ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" 2 ;;
  esac
  shift
done
[[ -n $SEEDS ]] || { usage >&2; die "--seeds is required" 2; }
# rescue_finale.py takes a name with a / for a path
[[ $NAME =~ ^[A-Za-z0-9_.-]+$ ]] || die "--name takes letters, digits, '.', '_' and '-' only" 2
[[ $NUM_ENVS =~ ^[1-9][0-9]*$ ]] || die "--num-envs must be a positive number" 2
seeds=$(expand_seeds "$SEEDS")
goals=("") # "": the person the planner picks
if [[ -n $PINS ]]; then
  IFS=, read -ra pins <<<"$PINS"
  for p in "${pins[@]}"; do [[ $p =~ ^[A-Za-z0-9_.-]+$ ]] || die "bad pin id '$p'" 2; done
  no_repeats pin "${pins[@]}"
  goals+=("${pins[@]}")
fi

names=() sites=() pin_of=()
for s in $seeds; do
  for g in "${goals[@]}"; do
    name=${NAME}_s$s${g:+_$g}
    if ((!DRY)) && [[ -e $ROOT/sim/runs/$name/summary.json ]]; then
      die "sim/runs/$name has a summary.json already: choose another --name or remove it"
    fi
    names+=("$name") sites+=("$s") pin_of+=("$g")
  done
done
((DRY)) || find_conda

# Ctrl+C reaches the walk too, which then saves what it has. The benchmark waits for that and stops.
interrupted=0
trap 'interrupted=1' INT

echo "== rescue benchmark '$NAME': ${#names[@]} walks of $NUM_ENVS robots" \
  "(site seeds $seeds; goals: default${PINS:+ $PINS})"
failed=()
for k in "${!names[@]}"; do
  name=${names[k]} run_dir=$ROOT/sim/runs/${names[k]}
  cmd=(python scripts/rescue_finale.py --num_envs "$NUM_ENVS" --sar_seed "${sites[k]}" --out "$name")
  [[ -n ${pin_of[k]} ]] && cmd+=(--goal_pin "${pin_of[k]}")
  cmd+=("${EXTRA[@]}")
  echo "== walk $((k + 1))/${#names[@]}: $name"
  if ((DRY)); then
    (in_env "$SIM_ENV" "$ROOT/sim" "${cmd[@]}")
    continue
  fi
  mkdir -p "$run_dir"
  rc=0
  # tee ignores Ctrl+C, so that it still gets the walk's last lines
  in_env "$SIM_ENV" "$ROOT/sim" "${cmd[@]}" 2>&1 | (trap '' INT && exec tee "$run_dir/console.log") || rc=$?
  if [[ ! -f $run_dir/summary.json ]]; then
    echo "== $name FAILED (exit $rc, no summary.json; see sim/runs/$name/console.log)"
    failed+=("$name")
  elif ((rc)); then
    echo "== $name: exit $rc, but it wrote its summary.json (see console.log)"
  fi
  if ((interrupted)); then
    echo "== interrupted (Ctrl+C) during $name: no further walks"
    break
  fi
done

run_dirs=("${names[@]/#/"$ROOT/sim/runs/"}") # puts the path in front of every name
table=(python3 "$ROOT/sim/scripts/aggregate_rescue.py" "${run_dirs[@]}" --out "$ROOT/sim/runs/${NAME}_benchmark")
if ((DRY)); then
  printf '%q ' "${table[@]}"
  echo
  exit 0
fi
((${#failed[@]})) && echo "== failed walks: ${failed[*]}"
"${table[@]}"
