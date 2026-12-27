// Poses, points and laser scans in the plane.
#pragma once

#include <Eigen/Core>
#include <cmath>
#include <vector>

namespace lidar_slam {

using Point = Eigen::Vector2d;

/// The same angle in [-pi, pi].
inline double wrap_angle(double angle) { return std::remainder(angle, 2.0 * M_PI); }

/// Where something is and which way it faces, in metres and radians.
///
/// It is also a transform, from its own frame to the one it is given in: with the pose of a robot on the map, `robot *
/// p` is where the point p, as the robot sees it, lies on the map. `a * b` chains two poses.
struct Pose {
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;

  Point operator*(const Point& p) const {
    const double c = std::cos(yaw), s = std::sin(yaw);
    return {x + c * p.x() - s * p.y(), y + s * p.x() + c * p.y()};
  }

  /// The same for many points, with one sine and cosine for all of them.
  std::vector<Point> operator*(const std::vector<Point>& points) const {
    const double c = std::cos(yaw), s = std::sin(yaw);
    std::vector<Point> moved;
    moved.reserve(points.size());
    for (const Point& p : points) moved.emplace_back(x + c * p.x() - s * p.y(), y + s * p.x() + c * p.y());
    return moved;
  }

  Pose operator*(const Pose& other) const {
    const Point p = *this * Point(other.x, other.y);
    return {p.x(), p.y(), wrap_angle(yaw + other.yaw)};
  }

  Pose inverse() const {
    const double c = std::cos(yaw), s = std::sin(yaw);
    return {-c * x - s * y, s * x - c * y, wrap_angle(-yaw)};
  }
};

inline double distance(const Pose& a, const Pose& b) { return std::hypot(a.x - b.x, a.y - b.y); }

/// How far a robot has got after a share of a motion, 0 to 1, if it moves evenly.
inline Pose part_of(const Pose& motion, double share) {
  return {share * motion.x, share * motion.y, share * motion.yaw};
}

/// One turn of the laser, in the robot's frame.
struct Scan {
  Point sensor = Point::Zero();  ///< where the laser sits on the robot
  std::vector<Point> hits;       ///< where its rays ended on something
  std::vector<double> when;      ///< for a laser that turns: when each hit was measured, 0 the first ray, 1 the last
};

}  // namespace lidar_slam
