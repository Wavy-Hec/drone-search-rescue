#include "explorer/follower.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>

#include "explorer/way_out.hpp"

namespace explorer {
namespace {

constexpr double kAhead = 0.6;   // the robot steers for the point of the way that is so far ahead [m]
constexpr double kGap = 0.05;    // it keeps this far from everything it sees [m]
constexpr double kLook = 1.0;    // it looks so far into the future [s],
constexpr double kStep = 0.1;    // in steps of so much
constexpr double kTurned = 0.3;  // to look past the goal by a radian is as bad as to be so many metres away from it
constexpr double kStands = 0.3;  // and so is standing still
constexpr int kPatience = 30;    // after so many scans in one place it searches for a way out,
constexpr int kEvery = 10;       // and if there is none, again after so many
constexpr double kNear = 0.05;   // so near to a pose of the way out it goes on to the next one [m]

/// Whether the body keeps its distance from everything for so long. What is closer already must not get any closer.
bool is_clear(const Command& command, double seconds, const std::vector<Point>& hits, const Body& body) {
  for (double time = kStep; time < seconds + kStep; time += kStep) {
    const std::vector<Point> then = after(command, time).inverse() * hits;
    for (std::size_t i = 0; i < hits.size(); ++i) {
      if (away(then[i], body) < std::min(kGap, away(hits[i], body))) return false;
    }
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

Command Follower::steer(const std::vector<Point>& way, const Pose& robot, const std::vector<Point>& hits) {
  if (way.empty() || std::hypot(robot.x - spot_.x, robot.y - spot_.y) > 0.3 ||
      std::abs(lidar_slam::wrap_angle(robot.yaw - spot_.yaw)) > 0.5) {
    spot_ = robot;
    stays_ = 0;
  }
  ++stays_;
  if (way.empty()) return {};
  if (!way_out_.empty()) {
    const Command command = get_out(robot, hits);
    if (!command.stands()) return command;
  }

  const Point here(robot.x, robot.y);
  if ((way.back() - here).norm() < 0.1) {
    // It is there, but its map has not changed: look around.
    const Command around{0.0, 0.5 * body_.turn_rate};
    return is_clear(around, kLook, hits, body_) ? around : Command{};
  }
  const Point goal = robot.inverse() * point_ahead(way, here);  // as the robot sees it
  const double direction = std::atan2(goal.y(), goal.x());
  std::vector<Point> near;  // what it can touch while it looks ahead
  const double reach = std::hypot(body_.front, body_.side) + kGap + kLook * body_.speed;
  std::copy_if(hits.begin(), hits.end(), std::back_inserter(near), [&](const Point& p) { return p.norm() < reach; });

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
      const Command command{(back ? -0.5 : 1.0) * share * body_.speed, turn * body_.turn_rate};
      if (share == 0.0 && (back || !can_turn || turn * direction <= 0.0)) continue;
      const Pose end = after(command, kLook);
      const double cost =
          (goal - Point(end.x, end.y)).norm() + kTurned * std::abs(lidar_slam::wrap_angle(nose - end.yaw));
      if (cost >= least || !is_clear(command, kLook, near, body_)) continue;
      least = cost;
      best = command;
    }
  }
  // That will do, unless the robot stands, or has been in this place for some time. The search takes a few hundredths
  // of a second, so not with every scan.
  if ((!best.stands() && stays_ <= kPatience) || stays_ % kEvery != 0) return best;
  for (const Pose& pose : way_out(hits, goal, body_)) way_out_.push_back(robot * pose);
  std::reverse(way_out_.begin(), way_out_.end());
  const Command command = get_out(robot, hits);
  return command.stands() ? best : command;
}

Command Follower::get_out(const Pose& robot, const std::vector<Point>& hits) {
  // As fast as the search has planned it. A robot without legs does not mind being a little to one side of its way.
  const auto towards = [](double distance, double fastest) { return std::clamp(4.0 * distance, -fastest, fastest); };
  while (!way_out_.empty() && stays_ < 4 * kPatience) {
    const Pose next = robot.inverse() * way_out_.back();
    if (std::abs(next.x) < kNear && std::abs(next.yaw) < 2.0 * kNear &&
        (std::abs(next.y) < kNear || body_.sideways == 0.0)) {
      way_out_.pop_back();
      continue;
    }
    const Command command{towards(next.x, 0.4 * body_.speed), towards(next.yaw, 0.4 * body_.turn_rate),
                          towards(next.y, body_.sideways)};
    const double then = room(after(command, 0.3).inverse() * hits, body_);
    if (then < 0.0 && then < room(hits, body_) - 0.01) break;
    return command;
  }
  way_out_.clear();
  spot_ = robot;
  stays_ = 0;
  return {};
}

}  // namespace explorer
