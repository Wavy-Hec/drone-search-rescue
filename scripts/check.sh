#!/usr/bin/env bash
# Lint and CPU tests of the four projects: the same checks as CI (.github/workflows/tests.yml).
#
#   python -m pip install -r .github/requirements-ci.txt   # Python 3.12
#   scripts/check.sh                                       # every step
#   scripts/check.sh lint gcs                              # selected steps: lint, sim, gcs, quadruped, indoor,
#                                                          # lidar_slam
#
# Isaac Lab, PyTorch and Ultralytics are optional: the tests that need them skip when they cannot be imported,
# and run in the full environments of the README.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
PYTHON=${PYTHON:-python}

run_lint() {
  ruff check .
  ruff format --check .
}

run_sim() { (cd sim && "$PYTHON" -m pytest -q -rs -p no:cacheprovider tests); }

run_gcs() { (cd gcs && "$PYTHON" -m pytest -q -rs -p no:cacheprovider tests); }

run_quadruped() {
  # Every quadruped test needs Isaac Lab. Without it pytest skips them all and exits with 5 ("no tests ran").
  local rc=0
  (cd quadruped && PYTHONPATH=src "$PYTHON" -m pytest -q -rs -p no:cacheprovider tests) || rc=$?
  if ((rc == 5)); then
    echo "quadruped: every test was skipped (they need Isaac Lab)"
    rc=0
  fi
  return "$rc"
}

# indoor/ finds drone_lab (the A*) in ../sim/src by itself (indoor/tests/conftest.py).
run_indoor() { (cd indoor && "$PYTHON" -m pytest -q -rs -p no:cacheprovider tests); }

# The C++ SLAM without its ROS 2 node, which colcon builds and tests (indoor/README.md). Needs CMake, a C++17 compiler
# and two packages: sudo apt install libeigen3-dev libgtest-dev
run_lidar_slam() {
  local build=indoor/lidar_slam/build
  cmake -S indoor/lidar_slam -B "$build" -DCMAKE_DISABLE_FIND_PACKAGE_ament_cmake=ON > /dev/null &&
    cmake --build "$build" -j 4 &&
    ctest --test-dir "$build" --output-on-failure -j 4
}

steps=("$@")
((${#steps[@]})) || steps=(lint sim gcs quadruped indoor lidar_slam)
failed=()
for step in "${steps[@]}"; do
  case $step in
    lint | sim | gcs | quadruped | indoor | lidar_slam) ;;
    *) echo "unknown step '$step' (choose from: lint sim gcs quadruped indoor lidar_slam)" >&2 && exit 2 ;;
  esac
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
printf '\nAll passed: %s\n' "${steps[*]}"
