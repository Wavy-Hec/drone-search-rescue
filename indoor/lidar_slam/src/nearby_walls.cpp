#include "lidar_slam/nearby_walls.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace lidar_slam {
namespace {

/// The wall in an occupied cell. The occupied cells around it show which way it runs: where they are spread out most.
WallSpot wall_spot(const OccupancyGrid& map, const Cell& c) {
  // 15 cm to each side, but at least two cells
  const int around = std::max(2, static_cast<int>(std::lround(0.15 / map.resolution())));
  WallSpot spot;
  spot.at = map.surface(c);
  Point mean = Point::Zero();
  Eigen::Matrix2d squares = Eigen::Matrix2d::Zero();
  int n = 0;
  for (int y = c.y - around; y <= c.y + around; ++y) {
    for (int x = c.x - around; x <= c.x + around; ++x) {
      if (!map.contains({x, y}) || !map.occupied({x, y})) continue;
      const Point d = map.surface({x, y}) - spot.at;
      mean += d;
      squares += d * d.transpose();
      ++n;
    }
  }
  if (n < 3) return spot;
  mean /= n;
  // the eigenvalues of the covariance are the spread along its two axes, the smaller one first
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> axes;
  axes.computeDirect(squares / n - mean * mean.transpose());
  const bool line = axes.eigenvalues()(0) < 0.1 * axes.eigenvalues()(1);  // three times as long as wide
  spot.kind = line ? WallSpot::Kind::kLine : WallSpot::Kind::kPoint;
  spot.normal = axes.eigenvectors().col(0);
  return spot;
}

}  // namespace

NearbyWalls::NearbyWalls(const OccupancyGrid& map, double reach) : map_(map), reach_(reach) {
  const int n = static_cast<int>(std::ceil(reach / map.resolution()));
  // from the centre of a cell to the edge of another one, this many cells away
  const auto gap = [&](int cells) { return std::max(0.0, std::abs(cells) - 0.5) * map.resolution(); };
  for (int y = -n; y <= n; ++y) {
    for (int x = -n; x <= n; ++x) neighbours_.push_back({x, y, gap(x) * gap(x) + gap(y) * gap(y)});
  }
  std::sort(neighbours_.begin(), neighbours_.end(),
            [](const Neighbour& a, const Neighbour& b) { return a.at_least < b.at_least; });
}

const WallSpot* NearbyWalls::nearest(const Point& p) {
  const Cell c = map_.cell_at(p);
  if (!map_.contains(c)) return nullptr;
  const auto [cell, is_new] = found_.try_emplace(std::int64_t{c.y} * map_.width() + c.x);
  std::optional<WallSpot>& spot = cell->second;
  if (is_new) spot = search(c);
  return spot ? &*spot : nullptr;
}

std::optional<WallSpot> NearbyWalls::search(const Cell& from) const {
  const Point centre = map_.centre_of(from);
  double smallest = reach_ * reach_;  // squared distance to the nearest wall so far
  std::optional<Cell> wall;
  for (const Neighbour& n : neighbours_) {
    if (n.at_least >= smallest) break;  // a wall in this neighbour, or in any that follows, cannot be nearer
    const Cell c{from.x + n.x, from.y + n.y};
    if (!map_.contains(c) || !map_.occupied(c)) continue;
    const double squared_distance = (map_.surface(c) - centre).squaredNorm();
    if (squared_distance >= smallest) continue;
    smallest = squared_distance;
    wall = c;
  }
  if (!wall) return std::nullopt;
  return wall_spot(map_, *wall);
}

}  // namespace lidar_slam
