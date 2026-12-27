// What the robot knows, written into a folder. indoor/scripts/draw_exploration.py makes a film or a picture of it.
#pragma once

#include <string>
#include <vector>

#include "explorer/explorer.hpp"
#include "lidar_slam/occupancy_grid.hpp"

namespace explorer {

/// What the robot knows at one moment.
struct Moment {
  double time;  ///< [s]
  const lidar_slam::OccupancyGrid& map;
  Pose robot;                    ///< on this map, as everything here
  std::vector<Point> hits;       ///< what the laser sees
  const std::vector<Pose>& way;  ///< where it has been
  const Explorer::Plan& plan;
};

/// FOLDER/000123.pgm is the part of the map the robot knows at second 123, seen from its start as all of this. The
/// lines of FOLDER/000123.txt begin with what they are, then come x and y of points [m]: the `corner` of that map, the
/// `robot` with where it looks, the `hits` of its laser, its `way` so far, its `plan`, and every `frontier`, the one it
/// drives to first.
void write_moment(const std::string& folder, const Moment& moment);

}  // namespace explorer
