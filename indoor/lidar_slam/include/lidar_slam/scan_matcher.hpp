// Where was the robot when it took this scan? The answer comes from laying the scan on the map.
#pragma once

#include <Eigen/Core>
#include <limits>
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
  Pose pose;  ///< of the robot on the map: corrected if the scan fits, else the prediction
  /// Of `pose`, in x, y [m] and yaw [rad]. The errors of the map itself are not in it.
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
  /// What the walls alone say about the pose, without the prediction: again the inverse of a covariance, but one that
  /// may be endless, like along a bare corridor. Zero if the scan does not fit.
  Eigen::Matrix3d from_walls = Eigen::Matrix3d::Zero();
  double overlap = 0.0;   ///< share of the points on known ground that lie near a wall
  double on_walls = 0.0;  ///< the same of all points: those on unknown ground count against it
  /// How far the points on known ground lie from the walls: the root mean square, each counted as `kernel` at most [m].
  /// NaN if nothing could be compared.
  double misfit = std::numeric_limits<double>::quiet_NaN();
};

/// Find the pose at which the points of a scan, given in the robot's frame, lie on the walls of the map.
///
/// The best pose x = (x, y, yaw) minimises
///
///     cost(x) = mean over the points of rho(d) / scan_error^2                     do the points lie on walls?
///             + (x - prediction)^T prediction_covariance^-1 (x - prediction)      is it where the odometry says?
///
/// d is the distance of a point to its nearest wall, and rho(d) = 2 k^2 (1 - exp(-d^2 / (2 k^2))) with the kernel k:
/// like d^2 next to a wall, but never more than 2 k^2, so that a point on something new cannot pull the scan away. The
/// second line decides where the scan says nothing. In a bare corridor every position along it fits equally well.
///
/// Point-to-line ICP finds the minimum. From the prediction on, take the nearest wall of every point, move the pose so
/// that the points come to lie on those walls (one Gauss-Newton step), and repeat until it stands still. The distance
/// is measured at right angles to the wall, so the points may slide along it. This finds the way from about 20 cm and
/// 0.2 rad off; from farther it may not.
///
/// `prediction_covariance` is that of (x, y, yaw), and must be positive definite.
MatchResult match(const OccupancyGrid& map, const std::vector<Point>& points, const Pose& prediction,
                  const Eigen::Matrix3d& prediction_covariance, const MatcherConfig& config = {});

}  // namespace lidar_slam
