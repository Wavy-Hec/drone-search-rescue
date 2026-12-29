#include "explorer/navigator.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <utility>

namespace explorer {
namespace {

constexpr double kNear = 2.0;    // what is farther away than this is not in the way yet [m]
constexpr double kAtWall = 0.2;  // this near to a hit of the laser, what the camera sees is the same thing [m]
// What the camera has seen on the floor. At first it is like a wall. Later it is only a place where the robot does not
// walk. If it could not turn there either, it would back out, and not see what else is beside it.
constexpr double kJustSeen = 1.05;  // like a wall until the next plan [s],
constexpr double kMinds = 20.0;     // and then no longer than this, if no new picture shows the place [s]
constexpr double kCell = 0.05;      // it remembers one point in a square of this size [m]

std::pair<int, int> cell_of(const Point& place) {
  return {static_cast<int>(std::floor(place.x() / kCell)), static_cast<int>(std::floor(place.y() / kCell))};
}

Point place_of(const std::pair<int, int>& cell) { return kCell * Point(cell.first + 0.5, cell.second + 0.5); }

}  // namespace

Navigator::Navigator(const NavigatorConfig& config)
    : cell_(config.explorer.cell), explorer_(config.explorer), follower_(config.body), camera_(config.camera) {}

void Navigator::make_plan(const GridMap& map, const Pose& robot, double time, const std::vector<Pose>& path,
                          const std::vector<Picture>& pictures) {
  map_ = with_cells_of(cell_, map);
  if (camera_) searched_ = search(map_, path, pictures, *camera_);
  plan_ = explorer_.plan(camera_ ? searched_.map : map, robot, time, searched_.look_from);
}

void Navigator::notice(const std::vector<Point>& obstacles, const Pose& robot, double time) {
  if (camera_ && !map_.cells.empty()) {
    const Pose eye = robot * camera_->mount;
    for (auto seen = noticed_.begin(); seen != noticed_.end();) {
      const Point place = place_of(seen->first);
      // Not at once: one picture without depth, or one with an error, is no reason to walk on.
      const bool shown = time - seen->second > kJustSeen && (place - Point(eye.x, eye.y)).norm() < kDepth &&
                         shows_most({place}, eye, map_, *camera_);
      seen = shown ? noticed_.erase(seen) : std::next(seen);
    }
  }
  for (const Point& p : obstacles) {
    if (p.norm() < kDepth) noticed_[cell_of(robot * p)] = time;
  }
}

Command Navigator::steer(const Pose& robot, std::vector<Point> hits, double time) {
  const auto at_wall = [walls = hits](const Point& p) {
    return std::any_of(walls.begin(), walls.end(), [&](const Point& wall) { return (p - wall).norm() < kAtWall; });
  };
  const Pose from_map = robot.inverse();
  for (const Point& p : from_map* searched_.obstacles) {
    if (p.norm() < kNear) hits.push_back(p);
  }
  std::vector<Point> remembered;
  for (auto seen = noticed_.begin(); seen != noticed_.end();) {
    const double age = time - seen->second;
    if (age > kMinds) {
      seen = noticed_.erase(seen);
      continue;
    }
    const Point p = from_map * place_of(seen->first);
    ++seen;
    if (p.norm() < kKeepAway || p.norm() > kNear || at_wall(p)) continue;  // the laser sees walls better
    if (age <= kJustSeen) {
      hits.push_back(nearer(p));
    } else {
      remembered.push_back(p);
    }
  }
  return follower_.steer(plan_.way, robot, hits, remembered);
}

}  // namespace explorer
