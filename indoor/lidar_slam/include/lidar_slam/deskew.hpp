// The robot drives on while its laser turns. This takes that motion out of a scan again.
#pragma once

#include "lidar_slam/geometry.hpp"

namespace lidar_slam {

/// The scan as the robot would have seen it standing still where it was at the start of the turn.
///
/// `start` and `end` are the odometry at the first and at the last ray. In between, the robot is taken to have moved
/// evenly. Throws if a hit has no time in `scan.when`.
Scan deskew(const Scan& scan, const Pose& start, const Pose& end);

}  // namespace lidar_slam
