// The scans that make up the map. They are kept, so that it can be drawn again after a correction.
#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "lidar_slam/geometry.hpp"
#include "lidar_slam/occupancy_grid.hpp"

namespace lidar_slam {

/// A scan that was drawn on the map.
struct Keyframe {
  Pose pose;  ///< of the robot on the map
  Scan scan;
  double driven = 0.0;  ///< how far the robot had come until then [m]
};

/// The keyframes of the last `before` metres of driving before the one at `middle`, and of the `after` metres after it:
/// from the first one of the result to the one before the second. On either side there are at most `most`, because a
/// robot that turns on the spot adds many without driving.
std::pair<std::size_t, std::size_t> around(const std::vector<Keyframe>& keyframes, std::size_t middle, double before,
                                           double after, std::size_t most);

/// Add a keyframe to a map.
void insert(OccupancyGrid& map, const Keyframe& keyframe);

/// Draw the keyframes from `first` to the one before `end` on a map of their own. It reaches `reach` [m] farther than
/// the places they were taken from.
OccupancyGrid draw_map(const std::vector<Keyframe>& keyframes, std::size_t first, std::size_t end, double resolution,
                       double reach);

}  // namespace lidar_slam
