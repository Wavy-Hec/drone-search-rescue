// What the robot knows, written into a folder. indoor/scripts/draw_exploration.py makes a film or a picture of it.
#pragma once

#include <string>
#include <vector>

#include "explorer/explorer.hpp"
#include "explorer/search.hpp"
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
  const Searched& searched;  ///< empty for a robot without a camera
};

/// FOLDER/000123.pgm is the part of the map the robot knows at second 123, seen from its start as all of this. 0 is a
/// wall, 254 free, 205 unknown, and 230 is free but the camera has not searched it yet. The lines of FOLDER/000123.txt
/// begin with what they are, then come x and y of points [m]: the `corner` of that map, the `robot` with where it
/// looks, the `hits` of its laser, its `way` so far, its `plan`, every `frontier`, the one it drives to first, every
/// `person` it is sure about, and what is `maybe` one.
void write_moment(const std::string& folder, const Moment& moment);

}  // namespace explorer
