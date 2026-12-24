# Shared by the scripts next to it, which source it.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SIM_ENV=${SIM_ENV:-env_isaaclab}
GCS_ENV=${GCS_ENV:-vision}

# die MESSAGE [EXIT_CODE]
die() {
  echo "$1" >&2
  exit "${2:-1}"
}

# no_repeats WHAT ITEM...: stop if an item is listed twice, because both runs would share a folder
no_repeats() {
  local twice
  twice=$(printf '%s\n' "${@:2}" | sort | uniq -d)
  [[ -z $twice ]] || die "$1 listed twice: ${twice//$'\n'/ }" 2
}

# expand_seeds "0-2,7" prints "0 1 2 7"
expand_seeds() {
  local part parts first last seeds=()
  IFS=, read -ra parts <<<"$1"
  for part in "${parts[@]}"; do
    [[ $part =~ ^([0-9]+)(-([0-9]+))?$ ]] || die "bad seed '$part' (use e.g. 0-9 or 0,3,7)" 2
    first=$((10#${BASH_REMATCH[1]})) # 10#: bash reads 08 as an octal number otherwise
    last=$((10#${BASH_REMATCH[3]:-$first}))
    ((first <= last)) || die "bad range '$part'" 2
    seeds+=($(seq "$first" "$last"))
  done
  no_repeats seed "${seeds[@]}"
  echo "${seeds[*]}"
}

# Set CONDA_SH, the script that makes `conda activate` work in a shell.
find_conda() {
  local base
  if [[ -z ${CONDA_SH:-} ]]; then
    for base in "$(conda info --base 2>/dev/null || true)" "$HOME"/{anaconda3,miniconda3,miniforge3}; do
      [[ -n $base && -f $base/etc/profile.d/conda.sh ]] && CONDA_SH=$base/etc/profile.d/conda.sh && break
    done
  fi
  [[ -f ${CONDA_SH:-} ]] || die "conda not found: set CONDA_SH=<conda>/etc/profile.d/conda.sh"
}

# in_env ENV DIR COMMAND...: run COMMAND in DIR with the conda environment ENV, or print it if DRY is 1.
# It ends the shell it runs in: call it as (in_env ...), in_env ... & or in_env ... | ...
in_env() {
  local env=$1 dir=$2
  shift 2
  if ((DRY)); then
    printf '(cd %q && conda activate %q &&' "$dir" "$env"
    printf ' %q' "$@"
    echo ")"
    exit
  fi
  set +euo pipefail # the activation scripts of the environments do not expect these options
  source "$CONDA_SH" && conda activate "$env" && cd "$dir" && exec "$@"
}
