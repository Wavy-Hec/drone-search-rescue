#!/usr/bin/env bash
# The checks that also run on GitHub: ruff, the tests of the four projects, and the C++ packages. None needs a GPU.
#
#   python -m pip install -r .github/requirements-ci.txt   # Python 3.12
#   scripts/check.sh                                       # everything
#   scripts/check.sh lint gcs                              # or some: lint sim gcs quadruped lidar_slam explorer indoor
#
# Tests that need PyTorch, Isaac Lab or Ultralytics are skipped where these are not installed.
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
PYTHON=${PYTHON:-python}
STEPS=(lint sim gcs quadruped lidar_slam explorer indoor)  # the tests of `indoor` use the programs of the two before

run_pytest() { (cd "$1" && "$PYTHON" -m pytest -q -rs -p no:cacheprovider tests); }

run_lint() { ruff check . && ruff format --check .; }
run_sim() { run_pytest sim; }
run_gcs() { run_pytest gcs; }
run_indoor() { run_pytest indoor; }

run_quadruped() {
  local rc=0
  run_pytest quadruped || rc=$?
  ((rc == 5)) || return "$rc"
  # pytest exits with 5 when it runs no test at all
  echo "quadruped: every test was skipped (they need Isaac Lab)"
}

# Needs CMake, a C++17 compiler, libeigen3-dev and libgtest-dev. The ROS 2 nodes are left out: colcon builds those.
run_cpp() {
  local build=indoor/$1/build
  cmake -S "indoor/$1" -B "$build" -DCMAKE_DISABLE_FIND_PACKAGE_ament_cmake=ON >/dev/null &&
    cmake --build "$build" -j 4 &&
    ctest --test-dir "$build" --output-on-failure -j 4
}
run_lidar_slam() { run_cpp lidar_slam; }
run_explorer() { run_cpp explorer; }

(($#)) || set -- "${STEPS[@]}"
failed=()
for step in "$@"; do
  [[ " ${STEPS[*]} " == *" $step "* ]] || { echo "unknown step '$step' (choose from: ${STEPS[*]})" >&2; exit 2; }
  printf '\n== %s\n' "$step"
  if "run_$step"; then
    echo "== $step: passed"
  else
    echo "== $step: FAILED"
    failed+=("$step")
  fi
done
if ((${#failed[@]})); then
  printf '\nFailed: %s\n' "${failed[*]}"
  exit 1
fi
printf '\nAll passed: %s\n' "$*"
