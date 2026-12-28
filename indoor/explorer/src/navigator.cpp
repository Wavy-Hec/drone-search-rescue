#include "explorer/navigator.hpp"

#include <algorithm>
#include <utility>

namespace explorer {
namespace {

constexpr double kNear = 2.0;       // what is farther away than this is not in the way yet [m]
constexpr double kAtWall = 0.2;     // this near to a hit of the laser, what the camera sees is the same thing [m]
constexpr double kJustSeen = 1.05;  // this long the robot minds everything the camera shows: until the next plan [s]

}  // namespace

Navigator::Navigator(const NavigatorConfig& config)
    : cell_(config.explorer.cell), explorer_(config.explorer), follower_(config.body), camera_(config.camera) {}

void Navigator::make_plan(const GridMap& map, const Pose& robot, double time, const std::vector<Pose>& path,
                          const std::vector<Picture>& pictures) {
  if (camera_) searched_ = search(with_cells_of(cell_, map), path, pictures, *camera_);
  plan_ = explorer_.plan(camera_ ? searched_.map : map, robot, time, searched_.look_from);
}

void Navigator::notice(const std::vector<Point>& obstacles, const Pose& robot, double time) {
  noticed_.push_back({time, robot * obstacles});
}

Command Navigator::steer(const Pose& robot, std::vector<Point> hits, double time) {
  const auto at_wall = [walls = hits](const Point& p) {
    return std::any_of(walls.begin(), walls.end(), [&](const Point& wall) { return (p - wall).norm() < kAtWall; });
  };
  const Pose from_map = robot.inverse();
  for (const Point& p : from_map* searched_.obstacles) {
    if (p.norm() < kNear) hits.push_back(p);
  }
  noticed_.erase(std::remove_if(noticed_.begin(), noticed_.end(),
                                [&](const Noticed& seen) { return time - seen.time > kJustSeen; }),
                 noticed_.end());
  for (const Noticed& seen : noticed_) {
    for (const Point& p : from_map* seen.points) {
      if (p.norm() < kKeepAway || p.norm() > kNear || at_wall(p)) continue;
      hits.push_back(p - kKeepAway * p.normalized());
    }
  }
  return follower_.steer(plan_.way, robot, hits);
}

}  // namespace explorer
