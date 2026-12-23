#include "lidar_slam/scan_matcher.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace lidar_slam {
namespace {

/// A spot on a wall of the map.
struct WallSpot {
  enum class Kind {
    kLine,    ///< on a straight wall
    kPoint,   ///< on a corner or on something small
    kUnclear  ///< hardly any wall around it: far away, where the rays are wide apart, a long wall looks like this too
  };
  Point at;
  Kind kind = Kind::kUnclear;
  Point normal = Point::Zero();  ///< at right angles to the wall, for kLine
};

/// The walls in the part of the map a scan can reach, prepared for one match: for every cell the nearest spot on a
/// wall, so that ICP can look it up instead of searching for it.
class NearbyWalls {
 public:
  /// The rectangle between two corners of the map; cells farther than `reach` from any wall have none.
  NearbyWalls(const OccupancyGrid& map, const Point& low, const Point& high, double reach)
      : resolution_(map.resolution()) {
    const Cell a = map.cell_at(low), b = map.cell_at(high);
    const Cell first{std::clamp(a.x, 0, map.width() - 1), std::clamp(a.y, 0, map.height() - 1)};
    width_ = std::clamp(b.x, 0, map.width() - 1) - first.x + 1;
    height_ = std::clamp(b.y, 0, map.height() - 1) - first.y + 1;
    origin_ = map.centre_of(first);
    const auto cells = static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_);
    nearest_.assign(cells, -1);
    std::vector<double> squared_distance(cells, reach * reach);

    const int n = static_cast<int>(std::ceil(reach / resolution_));
    for (int y = 0; y < height_; ++y) {
      for (int x = 0; x < width_; ++x) {
        const Cell c{first.x + x, first.y + y};
        if (!map.occupied(c)) continue;
        spots_.push_back(spot(map, c));
        // tell every cell around the spot that it is there; a cell keeps the closest one
        for (int j = std::max(0, y - n); j <= std::min(height_ - 1, y + n); ++j) {
          for (int i = std::max(0, x - n); i <= std::min(width_ - 1, x + n); ++i) {
            const double d2 = (origin_ + resolution_ * Point(i, j) - spots_.back().at).squaredNorm();
            const std::size_t k = index({i, j});
            if (d2 >= squared_distance[k]) continue;
            squared_distance[k] = d2;
            nearest_[k] = static_cast<std::int32_t>(spots_.size() - 1);
          }
        }
      }
    }
  }

  /// The spot on a wall that is nearest to the cell a point falls in; nullptr when there is none within reach.
  const WallSpot* nearest(const Point& p) const {
    const Cell c{static_cast<int>(std::lround((p.x() - origin_.x()) / resolution_)),
                 static_cast<int>(std::lround((p.y() - origin_.y()) / resolution_))};
    if (c.x < 0 || c.x >= width_ || c.y < 0 || c.y >= height_ || nearest_[index(c)] < 0) return nullptr;
    return &spots_[static_cast<std::size_t>(nearest_[index(c)])];
  }

 private:
  /// Which way the wall runs in an occupied cell: the longest direction of the wall cells around it.
  static WallSpot spot(const OccupancyGrid& map, const Cell& c) {
    const int around = std::max(2, static_cast<int>(std::lround(0.15 / map.resolution())));  // 15 cm to each side
    WallSpot s;
    s.at = map.surface(c);
    Point mean = Point::Zero();
    Eigen::Matrix2d squares = Eigen::Matrix2d::Zero();
    int n = 0;
    for (int y = c.y - around; y <= c.y + around; ++y) {
      for (int x = c.x - around; x <= c.x + around; ++x) {
        if (!map.contains({x, y}) || !map.occupied({x, y})) continue;
        const Point d = map.surface({x, y}) - s.at;
        mean += d;
        squares += d * d.transpose();
        ++n;
      }
    }
    if (n < 3) return s;
    mean /= n;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> axes;
    axes.computeDirect(squares / n - mean * mean.transpose());              // eigenvalues in increasing order
    const bool line = axes.eigenvalues()(0) < 0.1 * axes.eigenvalues()(1);  // three times as long as wide
    s.kind = line ? WallSpot::Kind::kLine : WallSpot::Kind::kPoint;
    s.normal = axes.eigenvectors().col(0);
    return s;
  }

  /// Cells are counted from the corner of the rectangle here, not from the corner of the map.
  std::size_t index(const Cell& c) const {
    return static_cast<std::size_t>(c.y) * static_cast<std::size_t>(width_) + static_cast<std::size_t>(c.x);
  }

  double resolution_;
  int width_ = 0, height_ = 0;
  Point origin_;                       ///< centre of the first cell
  std::vector<std::int32_t> nearest_;  ///< number of the nearest spot for every cell, -1 for none
  std::vector<WallSpot> spots_;
};

/// The Gauss-Newton system h * step = -b: how to move the pose so that the points come to lie on their walls. h also
/// tells how firmly each direction is fixed.
struct System {
  Eigen::Matrix3d h;
  Eigen::Vector3d b;
};

System linearise(const NearbyWalls& walls, const std::vector<Point>& points, const Pose& pose, const Pose& prediction,
                 const Eigen::Matrix3d& information, const MatcherConfig& config) {
  System s;
  s.h = information;
  s.b = information *
        Eigen::Vector3d(pose.x - prediction.x, pose.y - prediction.y, wrap_angle(pose.yaw - prediction.yaw));
  const double weight = 1.0 / (static_cast<double>(points.size()) * config.scan_error * config.scan_error);
  const Point centre(pose.x, pose.y);
  for (const Point& point : points) {
    const Point p = pose * point;
    const WallSpot* wall = walls.nearest(p);
    if (wall == nullptr || wall->kind == WallSpot::Kind::kUnclear) continue;  // says nothing about the pose
    const Point gap = p - wall->at, arm = p - centre;

    // make the gap along `direction` zero; exp() is the slope of rho: a point far off pulls less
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

}  // namespace

MatchResult match(const OccupancyGrid& map, const std::vector<Point>& points, const Pose& prediction,
                  const Eigen::Matrix3d& prediction_covariance, const MatcherConfig& config) {
  MatchResult result;
  result.pose = prediction;
  result.covariance = prediction_covariance;
  if (points.size() < config.min_points) return result;

  // the walls around, as far as the scan sees and a little more: the pose will change
  double farthest = 0.0;
  for (const Point& p : points) farthest = std::max(farthest, p.norm());
  const double reach = 3.0 * config.kernel;  // beyond it a wall would hardly pull any more
  const Point centre(prediction.x, prediction.y);
  const Point corner = Point::Constant(farthest + 1.0);
  const NearbyWalls walls(map, centre - corner, centre + corner, reach);
  const Eigen::Matrix3d information = prediction_covariance.inverse();

  Pose pose = prediction;
  System now = linearise(walls, points, pose, prediction, information, config);
  for (int i = 0; i < config.max_iterations; ++i) {
    const Eigen::Vector3d step = -now.h.ldlt().solve(now.b);
    pose = {pose.x + step.x(), pose.y + step.y(), wrap_angle(pose.yaw + step.z())};
    now = linearise(walls, points, pose, prediction, information, config);  // with the walls that are nearest now
    if (step.head<2>().norm() < 1e-4 && std::abs(step.z()) < 1e-5) break;
  }

  // believe it only if the scan really lies on the walls of the map. Points on unknown cells do not count either
  // way: they are the new part of the building. When nearly all of them do, there is nothing to compare
  std::size_t near = 0, against = 0;
  for (const Point& point : points) {
    const Point p = pose * point;
    const WallSpot* wall = walls.nearest(p);
    const Cell c = map.cell_at(p);
    if (wall != nullptr && (p - wall->at).norm() < config.kernel) {
      ++near;
    } else if (map.contains(c) && map.known(c)) {
      ++against;
    }
  }
  if (near + against < config.min_points) {
    result.verdict = MatchResult::Verdict::kNewGround;
    return result;
  }
  result.overlap = static_cast<double>(near) / static_cast<double>(near + against);
  if (near < config.min_points || result.overlap < config.min_overlap) return result;
  result.verdict = MatchResult::Verdict::kFits;
  result.pose = pose;
  result.covariance = now.h.inverse();  // of a least-squares problem: the flatter the cost, the less is known
  return result;
}

}  // namespace lidar_slam
