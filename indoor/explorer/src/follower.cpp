#include "explorer/follower.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>

#include "explorer/people.hpp"
#include "explorer/way_out.hpp"

namespace explorer {
namespace {

constexpr double kAhead = 0.6;      // the robot steers for the point of the way that is this far ahead [m]
constexpr double kThere = 0.1;      // this near to the end of the way it is there [m]
constexpr double kGap = 0.05;       // it keeps this far from everything it sees [m]
constexpr double kLook = 1.0;       // it looks this far into the future [s],
constexpr double kStep = 0.1;       // in steps of this [s]
constexpr double kTurned = 0.3;     // to look past the goal by a radian is as bad as to be this far away from it [m],
constexpr double kStands = 0.3;     // and so is standing still
constexpr double kBackwards = 0.5;  // it backs out at this share of its top speed, because it sees less there

// If it does not leave a place, it searches for a way out.
constexpr double kLeft = 0.3, kLeftYaw = 0.5;  // it has left it after moving this far [m], or turning this far [rad]
constexpr int kPatience = 30;                  // it searches after this many scans in one place,
constexpr int kEvery = 10;                     // if there was none, again after this many more,
constexpr int kEnough = 120;                   // and gives up a way out when it is still there after this many
constexpr double kNear = 0.05;                 // this near to a pose of the way out it goes on to the next one [m]
constexpr double kGain = 4.0;                  // its speed on the way out for every metre to the next pose [1/s]
constexpr double kSoon = 0.3;                  // it stops if something will be in the way this soon [s],
constexpr double kNoise = 0.01;                // and closer by this than now: the laser is not exact [m]

/// Whether the body keeps its distance from everything for this time. What is closer already must not get any closer.
bool is_clear(const Command& command, double seconds, const std::vector<Point>& hits, const Body& body) {
  const int steps = static_cast<int>(seconds / kStep) + 1;
  for (int step = 1; step <= steps; ++step) {
    if (!keeps_away(hits, after(command, step * kStep).inverse() * hits, body, kGap)) return false;
  }
  return true;
}

/// From the point of the way that is nearest to the robot on to the first one that is far enough ahead.
Point point_ahead(const std::vector<Point>& way, const Point& here) {
  auto next = std::min_element(way.begin(), way.end(), [&](const Point& a, const Point& b) {
    return (a - here).squaredNorm() < (b - here).squaredNorm();
  });
  while (next + 1 != way.end() && (*next - here).norm() < kAhead) ++next;
  return *next;
}

}  // namespace

Command Follower::steer(const std::vector<Point>& way, const Pose& robot, const std::vector<Point>& hits,
                        const std::vector<Point>& remembered) {
  if (way.empty() || distance(robot, spot_) > kLeft ||
      std::abs(lidar_slam::wrap_angle(robot.yaw - spot_.yaw)) > kLeftYaw) {
    spot_ = robot;
    stays_ = 0;
  }
  ++stays_;
  if (way.empty()) return {};
  std::vector<Point> all = hits;  // the way out must not lead over what it remembers
  all.insert(all.end(), remembered.begin(), remembered.end());
  if (!way_out_.empty()) {
    const Command command = get_out(robot, all);
    if (!command.stands()) return command;
  }

  const Point here(robot.x, robot.y);
  if ((way.back() - here).norm() < kThere) {
    // It is there, but its map has not changed: look around.
    const Command around{0.0, 0.5 * body_.turn_rate};
    return is_clear(around, kLook, hits, body_) ? around : Command{};
  }
  const Point goal = robot.inverse() * point_ahead(way, here);  // as the robot sees it
  const double direction = std::atan2(goal.y(), goal.x());
  std::vector<Point> near;  // what it can touch while it looks ahead
  const double reach = std::hypot(body_.front, body_.side) + kGap + kLook * body_.speed;
  std::copy_if(hits.begin(), hits.end(), std::back_inserter(near), [&](const Point& p) { return p.norm() < reach; });
  std::vector<Point> not_there;  // and where it must not walk
  for (const Point& p : remembered) not_there.push_back(nearer(p));

  // On the spot it turns only if there is room for all of the turn. Else it would get stuck half way.
  const Command turn_round{0.0, std::copysign(body_.turn_rate, direction)};
  const bool can_turn = is_clear(turn_round, std::abs(direction) / body_.turn_rate, near, body_);
  const bool back = std::abs(direction) > 0.5 * M_PI;  // the goal is behind it
  if (back && can_turn) return turn_round;

  // The goal is ahead, or there is no room to turn round. Then it backs out, with its rear to the goal.
  const double nose = back ? lidar_slam::wrap_angle(direction + M_PI) : direction;
  Command best;
  double least = goal.norm() + kTurned * std::abs(nose) + kStands;  // of standing still
  for (const double share : {1.0, 0.7, 0.4, 0.2, 0.0}) {
    for (const double turn : {0.0, 0.15, -0.15, 0.3, -0.3, 0.6, -0.6, 1.0, -1.0}) {
      const Command command{(back ? -kBackwards : 1.0) * share * body_.speed, turn * body_.turn_rate};
      if (share == 0.0 && (back || !can_turn || turn * direction <= 0.0)) continue;
      const Pose end = after(command, kLook);
      const double cost =
          (goal - Point(end.x, end.y)).norm() + kTurned * std::abs(lidar_slam::wrap_angle(nose - end.yaw));
      if (cost >= least || !is_clear(command, kLook, near, body_)) continue;
      if (share > 0.0 && !is_clear(command, kLook, not_there, body_)) continue;
      least = cost;
      best = command;
    }
  }
  // That will do, unless the robot stands, or has been in this place for some time. The search takes a few hundredths
  // of a second, so not with every scan.
  if ((!best.stands() && stays_ <= kPatience) || stays_ % kEvery != 0) return best;
  for (const Pose& pose : way_out(all, goal, body_)) way_out_.push_back(robot * pose);
  std::reverse(way_out_.begin(), way_out_.end());
  const Command command = get_out(robot, all);
  return command.stands() ? best : command;
}

Command Follower::get_out(const Pose& robot, const std::vector<Point>& hits) {
  // As fast as the search has planned it. A robot without legs does not mind being a little to one side of its way.
  const auto towards = [](double away, double fastest) { return std::clamp(kGain * away, -fastest, fastest); };
  while (!way_out_.empty() && stays_ < kEnough) {
    const Pose next = robot.inverse() * way_out_.back();
    if (std::abs(next.x) < kNear && std::abs(next.yaw) < 2.0 * kNear &&
        (std::abs(next.y) < kNear || body_.sideways == 0.0)) {
      way_out_.pop_back();
      continue;
    }
    const Command command{towards(next.x, kSlowly * body_.speed), towards(next.yaw, kSlowly * body_.turn_rate),
                          towards(next.y, body_.sideways)};
    if (!keeps_away(hits, after(command, kSoon).inverse() * hits, body_, 0.0, kNoise)) break;
    return command;
  }
  way_out_.clear();
  spot_ = robot;
  stays_ = 0;
  return {};
}

}  // namespace explorer
