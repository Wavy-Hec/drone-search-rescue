// Where was a scan taken, if the robot may be far from where it thinks it is?
#pragma once

#include <vector>

#include "lidar_slam/geometry.hpp"
#include "lidar_slam/occupancy_grid.hpp"
#include "lidar_slam/scan_matcher.hpp"

namespace lidar_slam {

/// match() finds the way to the right pose from about 20 cm off. This finds it from anywhere within `reach` [m] in x
/// and y, and `reach_yaw` [rad], of the guess.
///
/// It puts a part of the points on the map at every 10 cm and 0.1 rad, and counts how many of them fall next to a
/// wall. Then match() goes on from the best few of these poses. Returns what it finds there, the closest fit first;
/// nothing if the scan does not fit anywhere. A place a little farther away can be among it.
std::vector<MatchResult> search(const OccupancyGrid& map, const std::vector<Point>& points, const Pose& guess,
                                double reach, double reach_yaw, const MatcherConfig& config = {});

}  // namespace lidar_slam
