// Many poses, and what was measured between them: how do they lie so that everything fits together?
#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <vector>

#include "lidar_slam/geometry.hpp"

namespace lidar_slam {

/// What was measured between two poses: how `to` lies, seen from `from`.
struct Link {
  std::size_t from = 0;
  std::size_t to = 0;
  Pose motion;
  /// How sure that is: the inverse of the covariance of `motion`, in x, y [m] and yaw [rad].
  Eigen::Matrix3d information = Eigen::Matrix3d::Identity();
};

/// Move the poses so that they fit the links as well as possible. The first one stays where it is.
///
/// A robot that is back in a known place measures that it is, say, 30 cm beside the point its steps have led it to.
/// Then the steps must have been a little wrong, but nobody knows which ones. So the 30 cm are spread over all of them,
/// most over those that are least sure. In numbers, this minimises
///
///     cost = sum over the links of e^2,   e^2 = gap^T information gap
///
/// where the gap is the difference between how the two poses lie and what the link says. It is Gauss-Newton again, as
/// in the scan matcher: take the gaps for straight lines, solve for the best moves, repeat.
///
/// If a link still does not fit then, others contradict it, and it may be a mistake. So all this is done once more with
/// 100 log(1 + e^2 / 100) in place of e^2. For a small gap that is the same, but a link that is 10 standard deviations
/// off pulls only half as much, and one that is farther off less and less.
std::vector<Pose> optimise(std::vector<Pose> poses, const std::vector<Link>& links);

}  // namespace lidar_slam
