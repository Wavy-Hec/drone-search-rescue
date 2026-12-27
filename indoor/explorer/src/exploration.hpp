// The simulated robot, the SLAM and the explorer together: a robot that explores a building on its own.
#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "explorer/explorer.hpp"
#include "explorer/pilot.hpp"
#include "film.hpp"
#include "lidar_slam/occupancy_grid.hpp"
#include "simulated_robot.hpp"

namespace explorer {

struct Exploration {
  bool finished = false;          ///< nothing was left that the robot could get to, and it is back at the start
  double explored = 0.0;          ///< share of the floor the robot could get to that is on its map
  double time = 0.0;              ///< [s]
  double driven = 0.0;            ///< [m]
  int bumps = 0;                  ///< into walls
  std::size_t given_up = 0;       ///< places the robot did not get to
  std::vector<Pose> really;       ///< where the robot was, at the beginning of every step
  std::vector<Pose> thought;      ///< where the SLAM saw it then
  lidar_slam::OccupancyGrid map;  ///< at the end, seen from the start as the robot does
};

/// Let the robot explore a floor. It knows only what its laser and its odometry say: it drives on the map of the SLAM,
/// by the pose of the SLAM. It stops after `most` seconds at the latest. `watch` is called at every new plan.
Exploration explore(const Floor& floor, const Pose& start, unsigned seed, double most = 1800.0,
                    const ExplorerConfig& config = {}, const std::function<void(const Moment&)>& watch = {});

}  // namespace explorer
