#include "lidar_slam/scan_matcher.hpp"

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <cmath>

#include "lidar_slam/nearby_walls.hpp"

namespace lidar_slam {
namespace {

/// The Gauss-Newton system h * step = -b: how to move the pose so that the points come to lie on their walls. h also
/// tells how firmly each direction is fixed.
struct System {
  Eigen::Matrix3d h;
  Eigen::Vector3d b;
};

/// Set up the system at `pose`. `information` is the inverse of the covariance of the prediction.
System linearise(NearbyWalls& walls, const std::vector<Point>& points, const Pose& pose, const Pose& prediction,
                 const Eigen::Matrix3d& information, const MatcherConfig& config) {
  // the pull of the odometry
  System s;
  s.h = information;
  s.b = information *
        Eigen::Vector3d(pose.x - prediction.x, pose.y - prediction.y, wrap_angle(pose.yaw - prediction.yaw));

  // the pull of the walls
  const double weight = 1.0 / (static_cast<double>(points.size()) * config.scan_error * config.scan_error);
  const Point centre(pose.x, pose.y);
  const std::vector<Point> moved = pose * points;
  for (const Point& p : moved) {
    const WallSpot* wall = walls.nearest(p);
    if (wall == nullptr || wall->kind == WallSpot::Kind::kUnclear) continue;  // says nothing about the pose
    const Point gap = p - wall->at, arm = p - centre;

    // make the gap along `direction` zero. exp() is the slope of rho over d^2: a point far off pulls less
    const auto pull = [&](const Point& direction) {
      const double d = direction.dot(gap);
      const double w = weight * std::exp(-0.5 * d * d / (config.kernel * config.kernel));
      // how d changes with x, y and yaw. Turning the robot moves the point at right angles to its arm
      const Eigen::Vector3d j(direction.x(), direction.y(), direction.y() * arm.x() - direction.x() * arm.y());
      s.h.noalias() += w * j * j.transpose();
      s.b.noalias() += w * d * j;
    };
    if (wall->kind == WallSpot::Kind::kLine) {
      pull(wall->normal);  // the point may slide along the wall
    } else {
      pull(Point::UnitX());
      pull(Point::UnitY());
    }
  }
  return s;
}

/// How many points of a scan lie near a wall, and how many on known ground away from walls. Points on unknown cells are
/// in neither: they are the new part of the building.
struct Agreement {
  std::size_t near = 0;
  std::size_t against = 0;
  double squares = 0.0;  ///< of the distances of both to the walls, a point away from walls counted as `near_enough`
};

Agreement compare(const OccupancyGrid& map, NearbyWalls& walls, const std::vector<Point>& points, const Pose& pose,
                  double near_enough) {
  Agreement count;
  const std::vector<Point> moved = pose * points;
  for (const Point& p : moved) {
    const WallSpot* wall = walls.nearest(p);
    const Cell c = map.cell_at(p);
    if (wall != nullptr && (p - wall->at).norm() < near_enough) {
      ++count.near;
      const Point gap = p - wall->at;
      const double distance = wall->kind == WallSpot::Kind::kLine ? wall->normal.dot(gap) : gap.norm();
      count.squares += distance * distance;
    } else if (map.contains(c) && map.known(c)) {
      ++count.against;
      count.squares += near_enough * near_enough;
    }
  }
  return count;
}

}  // namespace

MatchResult match(const OccupancyGrid& map, const std::vector<Point>& points, const Pose& prediction,
                  const Eigen::Matrix3d& prediction_covariance, const MatcherConfig& config) {
  MatchResult result;
  result.pose = prediction;
  result.covariance = prediction_covariance;
  if (points.size() < config.min_points) return result;

  NearbyWalls walls(map, 3.0 * config.kernel);  // farther away a wall would hardly pull any more
  const Eigen::Matrix3d information = prediction_covariance.inverse();
  Pose pose = prediction;
  System system = linearise(walls, points, pose, prediction, information, config);
  for (int i = 0; i < config.max_iterations; ++i) {
    const Eigen::Vector3d step = -system.h.ldlt().solve(system.b);
    pose = {pose.x + step.x(), pose.y + step.y(), wrap_angle(pose.yaw + step.z())};
    system = linearise(walls, points, pose, prediction, information, config);  // with the walls nearest to this pose
    if (step.head<2>().norm() < 1e-4 && std::abs(step.z()) < 1e-5) break;
  }

  // believe the new pose only if the scan really lies on the walls there
  const auto [near, against, squares] = compare(map, walls, points, pose, config.kernel);
  if (near + against < config.min_points) {
    result.verdict = MatchResult::Verdict::kNewGround;
    return result;
  }
  result.overlap = static_cast<double>(near) / static_cast<double>(near + against);
  result.on_walls = static_cast<double>(near) / static_cast<double>(points.size());
  result.misfit = std::sqrt(squares / static_cast<double>(near + against));
  if (near < config.min_points || result.overlap < config.min_overlap) return result;
  result.verdict = MatchResult::Verdict::kFits;
  result.pose = pose;
  result.covariance = system.h.inverse();  // the steeper the cost around the minimum, the better the pose is known
  result.from_walls = system.h - information;
  return result;
}

}  // namespace lidar_slam
