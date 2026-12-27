#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

usage() {
  cat <<'END'
Fly the drone's mission on several sites, one after another without windows, and put the results in one table.

  scripts/run_benchmark.sh --seeds 0-9                         # ten layouts of the site
  scripts/run_benchmark.sh --seeds 0-4 --terrain-seeds 17,3,5  # each of five layouts on three terrains

  --seeds LIST           layouts of the site, such as 0-9 or 0,3,7 (required)
  --terrain-seeds LIST   terrains under them (default: the standard one)
  --name NAME            start of the run folders' names (default bench)
  --record               keep what the ground station receives, for replays
  --dry-run              only print the commands

The runs are gcs/runs/NAME_s<seed>, with _t<terrain seed> behind it if terrains are given. The table is in
gcs/runs/NAME_benchmark, as benchmark.md, .csv and .json. If a mission fails, the others still run.
END
}

NAME=bench SEEDS="" TERRAIN_SEEDS="" RECORD=0 DRY=0
while (($#)); do
  case $1 in
    --seeds) SEEDS=${2:?--seeds needs a list}; shift ;;
    --terrain-seeds) TERRAIN_SEEDS=${2:?--terrain-seeds needs a list}; shift ;;
    --name) NAME=${2:?--name needs a value}; shift ;;
    --record) RECORD=1 ;;
    --dry-run) DRY=1 ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" 2 ;;
  esac
  shift
done
[[ -n $SEEDS ]] || { usage >&2; die "--seeds is required" 2; }
seeds=$(expand_seeds "$SEEDS")
terrain_seeds=("") # "": the standard terrain
if [[ -n $TERRAIN_SEEDS ]]; then
  list=$(expand_seeds "$TERRAIN_SEEDS")
  terrain_seeds=($list)
fi

names=() sites=() terrains=()
for t in "${terrain_seeds[@]}"; do
  for s in $seeds; do
    name=${NAME}_s$s${t:+_t$t}
    # the ground station would write into NAME_2, and the table would read the old run
    if ((!DRY)) && [[ -n $(ls -A "$ROOT/gcs/runs/$name" 2>/dev/null) ]]; then
      die "gcs/runs/$name exists already: choose another --name or remove it"
    fi
    names+=("$name") sites+=("$s") terrains+=("$t")
  done
done

# Ctrl+C reaches the mission too, which then saves what it has. The benchmark waits for that and stops.
interrupted=0
trap 'interrupted=1' INT

echo "== benchmark '$NAME': ${#names[@]} missions (site seeds $seeds; terrain seeds ${TERRAIN_SEEDS:-standard})"
failed=()
for k in "${!names[@]}"; do
  args=(--headless --seed "${sites[k]}" --name "${names[k]}")
  [[ -n ${terrains[k]} ]] && args+=(--terrain-seed "${terrains[k]}")
  ((RECORD)) && args+=(--record)
  ((DRY)) && args+=(--dry-run)
  echo "== mission $((k + 1))/${#names[@]}: ${names[k]}"
  rc=0
  "$ROOT/scripts/run_demo.sh" "${args[@]}" || rc=$?
  if ((interrupted)); then
    echo "== interrupted (Ctrl+C) during ${names[k]}: no further missions, and this one is not in the table"
    ((k)) || exit 130
    names=("${names[@]:0:k}")
    break
  fi
  ((rc == 0)) || failed+=("${names[k]}")
done

run_dirs=("${names[@]/#/"$ROOT/gcs/runs/"}") # puts the path in front of every name
table=(python3 "$ROOT/gcs/scripts/aggregate_runs.py" "${run_dirs[@]}" --out "$ROOT/gcs/runs/${NAME}_benchmark")
if ((DRY)); then
  printf '%q ' "${table[@]}"
  echo
  exit 0
fi
((${#failed[@]})) && echo "== failed missions: ${failed[*]}"
"${table[@]}"
