// The simulated robot, the SLAM and the explorer together: a robot that explores a building on its own.
#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "explorer/explorer.hpp"
#include "lidar_slam/occupancy_grid.hpp"
#include "simulated_robot.hpp"

namespace explorer {

/// What the explorer needs of the map of the SLAM.
GridMap grid_map(const lidar_slam::OccupancyGrid& map);

struct Exploration {
  bool finished = false;          ///< nothing was left that the robot could get to, and it is back at the start
  double explored = 0.0;          ///< share of the floor the robot could get to that is on its map
  double time = 0.0;              ///< [s]
  double driven = 0.0;            ///< [m]
  int bumps = 0;                  ///< into walls
  std::size_t given_up = 0;       ///< places the robot did not get to
  std::vector<Pose> really;       ///< where the robot was, at the beginning of every step
  std::vector<Pose> thought;      ///< where the SLAM saw it then
  lidar_slam::OccupancyGrid map;  ///< at the end
};

/// What the robot knows at one moment, for a film.
struct Moment {
  double time;  ///< [s]
  const lidar_slam::OccupancyGrid& map;
  Pose robot;                    ///< on this map, as everything here
  std::vector<Point> hits;       ///< what the laser sees
  const std::vector<Pose>& way;  ///< where it has been
  const Explorer::Plan& plan;
};

/// Let the robot explore a floor. It knows only what its laser and its odometry say: it drives on the map of the SLAM,
/// by the pose of the SLAM. It stops after `most` seconds at the latest. `watch` is called at every new plan.
Exploration explore(const Floor& floor, const Pose& start, unsigned seed, double most = 1800.0,
                    const ExplorerConfig& config = {}, const std::function<void(const Moment&)>& watch = {});

}  // namespace explorer
