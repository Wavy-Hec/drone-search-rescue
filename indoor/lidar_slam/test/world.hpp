// A small world of straight walls and an exact laser in it, for the tests.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <random>
#include <vector>

#include "lidar_slam/geometry.hpp"
#include "lidar_slam/occupancy_grid.hpp"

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

/// A corridor, 2 m wide, round a block. Its long sides are 26 m long and bare. The building may lie askew on the map.
inline std::vector<Wall> round_a_block(double askew = 0.0) {
  std::vector<Wall> walls = box(-1.0, -1.0, 25.0, 15.0);
  for (const Wall& w : box(1.0, 1.0, 23.0, 13.0)) walls.push_back(w);
  for (Wall& w : walls) w = {Pose{0.0, 0.0, askew} * w.a, Pose{0.0, 0.0, askew} * w.b};
  return walls;
}

/// How far it is from `at` to the nearest wall in the direction `angle`, infinite if there is none.
inline double distance_to_wall(const std::vector<Wall>& walls, const Point& at, double angle) {
  const Point d(std::cos(angle), std::sin(angle));
  double nearest = std::numeric_limits<double>::infinity();
  for (const Wall& w : walls) {
    // at + t d = a + s (b - a), solved for the distance t along the ray and the place s along the wall
    const Point e = w.b - w.a, to_a = w.a - at;
    const double det = d.y() * e.x() - d.x() * e.y();
    if (std::abs(det) < 1e-12) continue;  // parallel
    const double t = (to_a.y() * e.x() - to_a.x() * e.y()) / det;
    const double s = (d.x() * to_a.y() - d.y() * to_a.x()) / det;
    if (t > 1e-6 && s >= 0.0 && s <= 1.0) nearest = std::min(nearest, t);
  }
  return nearest;
}

/// What the laser of a robot at `robot` sees: `rays` all round, each to the nearest wall within `range`.
///
/// The robot goes through `motion` from the first ray to the last. `backwards`: the last ray of the list is measured
/// first, as with a laser that turns clockwise.
inline Scan look(const std::vector<Wall>& walls, const Pose& robot, double range = 8.0, double noise = 0.0,
                 std::mt19937* random = nullptr, const Pose& motion = {}, bool backwards = false, int rays = 360) {
  Scan scan;
  std::normal_distribution<double> error(0.0, noise > 0.0 ? noise : 1.0);
  for (int i = 0; i < rays; ++i) {
    const double when = i / (rays - 1.0), share = backwards ? 1.0 - when : when, angle = i * 2.0 * M_PI / rays;
    const Pose now = robot * Pose{share * motion.x, share * motion.y, share * motion.yaw};
    const double distance = distance_to_wall(walls, {now.x, now.y}, now.yaw + angle);
    if (distance > range) continue;
    const double r = distance + (noise > 0.0 && random != nullptr ? error(*random) : 0.0);
    scan.hits.emplace_back(r * std::cos(angle), r * std::sin(angle));
    scan.when.push_back(when);
  }
  return scan;
}

/// A map of `walls` drawn from the true poses given.
inline OccupancyGrid map_of(const std::vector<Wall>& walls, const std::vector<Pose>& poses, double range = 8.0) {
  OccupancyGrid map(0.05, 1000, 1000, Point(-25.0, -25.0));
  for (int again = 0; again < 3; ++again) {
    for (const Pose& pose : poses) {
      std::vector<Point> hits;
      for (const Point& p : look(walls, pose, range).hits) hits.push_back(pose * p);
      map.insert({pose.x, pose.y}, hits);
    }
  }
  return map;
}

/// A robot that drives at 0.5 m/s and takes 10 scans a second. Its odometry measures too much, and turns by itself.
struct DrivingRobot {
  Pose truth, odometry;
  double too_much = 0.03;  ///< share of the way
  std::mt19937 random;

  /// Drive on through these points, and call `at_every_scan` with what the laser sees.
  void to(const std::vector<Wall>& walls, const std::vector<Point>& waypoints,
          const std::function<void(const Scan&)>& at_every_scan) {
    std::normal_distribution<double> jitter(0.0, 0.001);
    for (const Point& goal : waypoints) {
      for (int guard = 0; guard < 2000; ++guard) {
        const Point way = truth.inverse() * goal;
        if (way.norm() < 0.05) break;
        const double angle = std::atan2(way.y(), way.x()), turn = std::clamp(angle, -0.1, 0.1);
        const double forward = std::abs(angle) < 0.5 ? std::min(0.05, way.norm()) : 0.0;
        truth = truth * Pose{forward, 0.0, turn};
        odometry = odometry *
                   Pose{(1.0 + too_much) * forward + jitter(random), jitter(random), turn + 0.0008 + jitter(random)};
        at_every_scan(look(walls, truth, 8.0, 0.01, &random));
      }
    }
  }

  /// Round round_a_block() and a little farther. On the first side the wheels slip, and where the corridor is bare
  /// nothing else says how far the robot has come: so it comes back a metre beside the place it started from.
  void once_round(const std::function<void(const Scan&)>& at_every_scan, double askew = 0.0, double slip = 0.10) {
    const std::vector<Wall> walls = round_a_block(askew);
    const Pose turned{0.0, 0.0, askew};
    truth = odometry = turned;
    too_much = slip;
    to(walls, {turned * Point(24.0, 0.0)}, at_every_scan);
    too_much = 0.0;
    to(walls, turned * std::vector<Point>{{24.0, 14.0}, {0.0, 14.0}, {0.0, 0.0}, {4.0, 0.0}}, at_every_scan);
  }
};

}  // namespace lidar_slam::testing
