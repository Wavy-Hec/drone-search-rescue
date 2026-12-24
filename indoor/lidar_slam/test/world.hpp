// A small world of straight walls and an exact laser in it, for the tests.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "lidar_slam/geometry.hpp"

namespace lidar_slam::testing {

struct Wall {
  Point a, b;
};

/// The four walls of a room.
inline std::vector<Wall> box(double x0, double y0, double x1, double y1) {
  return {{{x0, y0}, {x1, y0}}, {{x1, y0}, {x1, y1}}, {{x1, y1}, {x0, y1}}, {{x0, y1}, {x0, y0}}};
}

/// Two rooms of different size with a door between them, and a pillar in each.
inline std::vector<Wall> two_rooms() {
  std::vector<Wall> walls = box(-3.0, -2.0, 7.0, 3.0);
  walls.push_back({{2.0, -2.0}, {2.0, 0.0}});  // the wall between the rooms, open from y = 0 to 1.2
  walls.push_back({{2.0, 1.2}, {2.0, 3.0}});
  for (const Wall& w : box(-1.5, 1.6, -1.0, 2.0)) walls.push_back(w);
  for (const Wall& w : box(4.6, -1.0, 5.2, -0.6)) walls.push_back(w);
  return walls;
}

/// What the laser of a robot at `robot` sees: 360 rays all round, each to the nearest wall within `range`.
inline Scan look(const std::vector<Wall>& walls, const Pose& robot, double range = 8.0, double noise = 0.0,
                 std::mt19937* random = nullptr) {
  Scan scan;
  std::normal_distribution<double> error(0.0, noise > 0.0 ? noise : 1.0);
  for (int i = 0; i < 360; ++i) {
    const double angle = i * M_PI / 180.0;
    const Point d(std::cos(robot.yaw + angle), std::sin(robot.yaw + angle));
    double nearest = std::numeric_limits<double>::infinity();
    for (const Wall& w : walls) {
      // robot + t d = a + s (b - a), solved for the distance t along the ray and the place s along the wall
      const Point e = w.b - w.a, to_a(w.a.x() - robot.x, w.a.y() - robot.y);
      const double det = d.y() * e.x() - d.x() * e.y();
      if (std::abs(det) < 1e-12) continue;  // parallel
      const double t = (to_a.y() * e.x() - to_a.x() * e.y()) / det;
      const double s = (d.x() * to_a.y() - d.y() * to_a.x()) / det;
      if (t > 1e-6 && s >= 0.0 && s <= 1.0) nearest = std::min(nearest, t);
    }
    if (nearest > range) continue;
    const double r = nearest + (noise > 0.0 && random != nullptr ? error(*random) : 0.0);
    scan.hits.emplace_back(r * std::cos(angle), r * std::sin(angle));
  }
  return scan;
}

}  // namespace lidar_slam::testing
