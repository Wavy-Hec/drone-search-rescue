#!/usr/bin/env bash
# Walk the rescue finale on several sites, one headless run each, and put the results in one table.
# One route walked by 32 robots says little about other sites: this gives the arrival and strict success rates
# over many routes, with their spread.
#
#   scripts/run_rescue_benchmark.sh --seeds 0-4                          # the default person of five sites
#   scripts/run_rescue_benchmark.sh --seeds 0,3 --pins person_04         # also person_04 of every site
#   scripts/run_rescue_benchmark.sh --seeds 0-4 --dry-run                # print the commands only
#   scripts/run_rescue_benchmark.sh --seeds 0-4 -- --max_slope 22        # options after -- go to every walk
#   scripts/run_rescue_benchmark.sh --seeds 0-9 -- --standoff 0          # the walks without the final approach
#
# Options: --seeds LIST (site seeds, e.g. 0-4 or 0,3,7; required), --pins LIST (goal pin ids walked on every site
# besides the default person, e.g. person_04,person_08), --num-envs N (robots per walk, default 32), --name NAME
# (prefix of the run folders, default rescue), --dry-run.
#
# Every walk is one sim/scripts/rescue_finale.py run on the ground truth of its site, headless (the script opens no
# window without --viz), named <name>_s<seed> (the default person) or <name>_s<seed>_<pin>, in sim/runs/; its
# console output goes to console.log there. A walk that ends without a summary.json is reported and the benchmark
# goes on. At the end sim/scripts/aggregate_rescue.py writes sim/runs/<name>_benchmark/benchmark.md, .csv and .json.
# Environment: SIM_ENV (conda env with Isaac Sim + Isaac Lab, default env_isaaclab), CONDA_SH (conda's profile
# script, found automatically).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SIM_ENV=${SIM_ENV:-env_isaaclab}
NAME=rescue SEEDS="" PINS="" NUM_ENVS=32 DRY=0 EXTRA=()

usage() { sed -n '2,21s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; }
while (($#)); do
  case $1 in
    --seeds) SEEDS=${2:?--seeds needs a list}; shift ;;
    --pins) PINS=${2:?--pins needs a list}; shift ;;
    --num-envs) NUM_ENVS=${2:?--num-envs needs a number}; shift ;;
    --name) NAME=${2:?--name needs a value}; shift ;;
    --dry-run) DRY=1 ;;
    --) shift; EXTRA=("$@"); break ;;
    -h | --help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

# expand_list "0-2,7" -> "0 1 2 7"
expand_list() {
  local part parts lo hi i out=()
  IFS=, read -ra parts <<<"$1"
  for part in "${parts[@]}"; do
    if [[ $part =~ ^([0-9]+)-([0-9]+)$ ]]; then
      lo=$((10#${BASH_REMATCH[1]})) hi=$((10#${BASH_REMATCH[2]}))
      ((lo <= hi)) || { echo "bad range '$part'" >&2; return 1; }
      for ((i = lo; i <= hi; i++)); do out+=("$i"); done
    elif [[ $part =~ ^[0-9]+$ ]]; then
      out+=("$((10#$part))")
    else
      echo "bad seed '$part' (use e.g. 0-4 or 0,3,7)" >&2
      return 1
    fi
  done
  local twice
  twice=$(printf '%s\n' "${out[@]}" | sort -n | uniq -d)
  if [[ -n $twice ]]; then
    echo "seed listed twice: ${twice//$'\n'/ }" >&2
    return 1
  fi
  echo "${out[*]}"
}

[[ -n $SEEDS ]] || { echo "--seeds is required" >&2; usage >&2; exit 2; }
# a run folder name, not a path: rescue_finale.py would treat a name with '/' as a path of its own
[[ $NAME =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "--name takes letters, digits, '.', '_' and '-' only" >&2; exit 2; }
[[ $NUM_ENVS =~ ^[1-9][0-9]*$ ]] || { echo "--num-envs must be a positive number" >&2; exit 2; }
list=$(expand_list "$SEEDS") || exit 2
read -ra seeds <<<"$list"
goals=("") # "" = the default person
if [[ -n $PINS ]]; then
  IFS=, read -ra pins <<<"$PINS"
  for p in "${pins[@]}"; do
    [[ $p =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad pin id '$p'" >&2; exit 2; }
  done
  twice=$(printf '%s\n' "${pins[@]}" | sort | uniq -d)
  [[ -z $twice ]] || { echo "pin listed twice: ${twice//$'\n'/ }" >&2; exit 2; }
  goals+=("${pins[@]}")
fi

names=() run_seeds=() run_goals=()
for s in "${seeds[@]}"; do
  for g in "${goals[@]}"; do
    names+=("${NAME}_s${s}${g:+_$g}") run_seeds+=("$s") run_goals+=("$g")
  done
done

if ((!DRY)); then
  for n in "${names[@]}"; do
    # rescue_finale.py writes into an existing folder: the table would mix an old walk with the new one
    if [[ -e $ROOT/sim/runs/$n/summary.json ]]; then
      echo "sim/runs/$n has a summary.json already: choose another --name or remove it" >&2
      exit 1
    fi
  done
  if [[ -z ${CONDA_SH:-} ]]; then
    for c in "$(conda info --base 2>/dev/null || true)" "$HOME/anaconda3" "$HOME/miniconda3" "$HOME/miniforge3"; do
      [[ -n $c && -f $c/etc/profile.d/conda.sh ]] && CONDA_SH=$c/etc/profile.d/conda.sh && break
    done
  fi
  [[ -n ${CONDA_SH:-} && -f $CONDA_SH ]] || { echo "conda not found: set CONDA_SH=<conda>/etc/profile.d/conda.sh" >&2; exit 1; }
fi

# A fresh bash that activates the conda env and runs the command in sim/: bash -c "$IN_ENV" _ CONDA_SH ENV DIR CMD...
IN_ENV='source "$1" && conda activate "$2" && cd "$3" && shift 3 && exec "$@"'

# Ctrl+C reaches every process of the walk: rescue_finale.py saves what it walked so far, the console copy (tee)
# ignores the signal so that it can still write it, and the benchmark stops after that walk
interrupted=0
trap 'interrupted=1' INT

echo "== rescue benchmark '$NAME': ${#names[@]} walks of $NUM_ENVS robots (site seeds ${seeds[*]}; goals: default${PINS:+ $PINS})"
failed=()
for k in "${!names[@]}"; do
  name=${names[$k]} s=${run_seeds[$k]} g=${run_goals[$k]}
  cmd=(python scripts/rescue_finale.py --num_envs "$NUM_ENVS" --sar_seed "$s" --out "$name")
  [[ -n $g ]] && cmd+=(--goal_pin "$g")
  cmd+=("${EXTRA[@]}")
  echo "== walk $((k + 1))/${#names[@]}: $name"
  if ((DRY)); then
    line=$(printf '%q ' "${cmd[@]}")
    printf '(cd %q && conda activate %q && %s)\n' "$ROOT/sim" "$SIM_ENV" "${line% }"
    continue
  fi
  mkdir -p "$ROOT/sim/runs/$name"
  rc=0
  bash -c "$IN_ENV" _ "$CONDA_SH" "$SIM_ENV" "$ROOT/sim" "${cmd[@]}" 2>&1 |
    (trap '' INT && exec tee "$ROOT/sim/runs/$name/console.log") || rc=$?
  if [[ ! -f $ROOT/sim/runs/$name/summary.json ]]; then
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

run_dirs=()
for n in "${names[@]}"; do run_dirs+=("$ROOT/sim/runs/$n"); done
table=(python3 "$ROOT/sim/scripts/aggregate_rescue.py" "${run_dirs[@]}" --out "$ROOT/sim/runs/${NAME}_benchmark")
if ((DRY)); then
  printf '%q ' "${table[@]}"
  echo
  exit 0
fi
((${#failed[@]})) && echo "== failed walks: ${failed[*]}"
"${table[@]}"
