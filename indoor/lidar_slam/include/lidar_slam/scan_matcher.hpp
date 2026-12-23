// Where was the robot when it took this scan? The answer comes from laying the scan on the map.
#pragma once

#include <Eigen/Core>
#include <vector>

#include "lidar_slam/geometry.hpp"
#include "lidar_slam/occupancy_grid.hpp"

namespace lidar_slam {

struct MatcherConfig {
  double kernel = 0.10;         ///< a point farther than this from its wall pulls less and less [m]
  double scan_error = 0.005;    ///< the weight of a scan against the odometry: as if it were this exact [m]
  int max_iterations = 20;      ///< of the ICP
  double min_overlap = 0.40;    ///< a match is refused when fewer of the points on known ground lie near a wall
  std::size_t min_points = 20;  ///< and when fewer points than this do, or the whole scan has fewer
};

struct MatchResult {
  enum class Verdict {
    kFits,       ///< the scan lies on the walls of the map
    kNewGround,  ///< it lies where the map is still empty: there is nothing to compare it with
    kRefused     ///< it contradicts the map, or is too small to tell
  };
  Verdict verdict = Verdict::kRefused;
  Pose pose;  ///< the robot in the map frame: corrected if the scan fits, else the prediction. So is `covariance`
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();  ///< of `pose`: x, y [m], yaw [rad]
  double overlap = 0.0;                                  ///< share of the points on known ground near a wall
};

/// Match a scan against the map.
///
/// At the right pose the points of the scan lie on the walls of the map. The best pose x = (x, y, yaw) minimises
///
///     cost(x) = mean over the points of rho(d) / scan_error^2                     do the points lie on walls?
///             + (x - prediction)^T prediction_covariance^-1 (x - prediction)      is it where the odometry says?
///
/// d is the distance of a point to its nearest wall, and rho(d) = 2 k^2 (1 - exp(-d^2 / (2 k^2))), with k the kernel,
/// is a robust square: d^2 for a point next to a wall, but never more than 2 k^2 for one that hit something new.
///
/// The second line matters where the scan says nothing. In a bare corridor every position along it fits equally
/// well: there the odometry decides, while the walls still fix the side and the heading.
///
/// Point-to-line ICP finds the minimum: from the prediction on, take the nearest wall of every point, move the pose so
/// that the points come to lie on those walls (one Gauss-Newton step), and repeat until it stands still. The distance
/// is measured at right angles to the wall, so the points may slide along it; at corners and on small things it is
/// measured to the nearest spot. Where so little wall has been seen that it could be either, the points are left out.
/// This finds the way from about 20 cm and 0.2 rad off; from farther it may not.
///
/// The covariance is that of the pose on the map as it is drawn. The errors of the map itself are not in it.
///
/// @param points the hits of the scan, in the robot's frame
/// @param prediction_covariance of (x, y, yaw); positive definite
MatchResult match(const OccupancyGrid& map, const std::vector<Point>& points, const Pose& prediction,
                  const Eigen::Matrix3d& prediction_covariance, const MatcherConfig& config = {});

}  // namespace lidar_slam
