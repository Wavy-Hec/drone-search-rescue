#include "explorer/follower.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace explorer {
namespace {

constexpr double kLook = 1.0;    // it looks so far into the future [s],
constexpr double kStep = 0.1;    // in steps of so much
constexpr double kTurned = 0.3;  // to look past the goal by a radian is as bad as to be so many metres away from it
constexpr double kStands = 0.3;  // and so is standing still
constexpr double kRunUp = 1.0;   // it backs off so far, if it cannot turn before [m]

/// Where the robot is after driving like this for some time, seen from where it is now.
Pose after(const Command& command, double time) {
  const double yaw = command.turn * time;
  if (std::abs(yaw) < 1e-6) return {command.forward * time, 0.0, yaw};
  const double radius = command.forward / command.turn;
  return {radius * std::sin(yaw), radius * (1.0 - std::cos(yaw)), yaw};
}

/// How far a point is from the body of the robot, along x or y, whichever is more. Below 0 it is inside.
double away(const Point& p, const FollowerConfig& config) {
  return std::max(std::abs(p.x()) - config.front, std::abs(p.y()) - config.side);
}

/// Whether the body keeps `gap` clear of everything for so long. What is closer already must at least not get closer.
bool is_clear(const Command& command, double seconds, const std::vector<Point>& hits, double gap,
              const FollowerConfig& config) {
  for (double time = kStep; time < seconds + kStep; time += kStep) {
    const std::vector<Point> then = after(command, time).inverse() * hits;
    for (std::size_t i = 0; i < hits.size(); ++i) {
      if (away(then[i], config) < std::min(gap, away(hits[i], config))) return false;
    }
  }
  return true;
}

/// From the point of the way that is nearest to the robot on to the first one that is so far ahead.
Point point_ahead(const std::vector<Point>& way, const Point& here, double ahead) {
  auto next = std::min_element(way.begin(), way.end(), [&](const Point& a, const Point& b) {
    return (a - here).squaredNorm() < (b - here).squaredNorm();
  });
  while (next + 1 != way.end() && (*next - here).norm() < ahead) ++next;
  return *next;
}

}  // namespace

Command Follower::steer(const std::vector<Point>& way, const Pose& robot, const std::vector<Point>& hits) {
  const Point here(robot.x, robot.y);
  if (way.empty()) return {};
  if ((way.back() - here).norm() < 0.1) {
    // It is there, but its map has not changed: look around.
    const Command around{0.0, 0.5 * config_.turn_rate};
    return is_clear(around, kLook, hits, config_.gap, config_) ? around : Command{};
  }
  const Point goal = robot.inverse() * point_ahead(way, here, config_.ahead);  // as the robot sees it
  const double direction = std::atan2(goal.y(), goal.x());

  // what it can touch in that time
  std::vector<Point> near;
  const double reach = std::hypot(config_.front, config_.side) + config_.gap + kLook * config_.speed;
  std::copy_if(hits.begin(), hits.end(), std::back_inserter(near), [&](const Point& p) { return p.norm() < reach; });

  // On the spot it turns only if there is room for all of the turn. Else it would get stuck half way.
  const Command turn_round{0.0, std::copysign(config_.turn_rate, direction)};
  const double seconds = std::abs(direction) / config_.turn_rate;
  const bool can_turn = is_clear(turn_round, seconds, near, config_.gap, config_);
  const bool back = std::abs(direction) > 0.5 * M_PI;  // the goal is behind it
  if (back && can_turn) return turn_round;

  // It is taking a run-up, and goes on with that.
  const Command off{-0.4 * config_.speed, 0.0};
  if (backs_off_from_) {
    const bool enough = can_turn || (here - *backs_off_from_).norm() > kRunUp;
    if (!enough && is_clear(off, kLook, near, config_.gap, config_)) return off;
    backs_off_from_.reset();
  }

  // The goal is ahead, or there is no room to turn round. Then it backs out, with its rear to the goal.
  const double nose = back ? lidar_slam::wrap_angle(direction + M_PI) : direction;
  Command best;
  double least = goal.norm() + kTurned * std::abs(nose) + kStands;  // of standing still
  for (const double share : {1.0, 0.7, 0.4, 0.2, 0.0}) {
    for (const double turn : {0.0, 0.15, -0.15, 0.3, -0.3, 0.6, -0.6, 1.0, -1.0}) {
      const Command command{(back ? -0.5 : 1.0) * share * config_.speed, turn * config_.turn_rate};
      if (share == 0.0 && (back || !can_turn || turn * direction <= 0.0)) continue;
      const Pose end = after(command, kLook);
      const double cost =
          (goal - Point(end.x, end.y)).norm() + kTurned * std::abs(lidar_slam::wrap_angle(nose - end.yaw));
      if (cost >= least || !is_clear(command, kLook, near, config_.gap, config_)) continue;
      least = cost;
      best = command;
    }
  }
  if (best.forward == 0.0 && best.turn == 0.0) {
    // Its nose is at a wall, and it backs off. If it cannot do that either, it is wedged in: then it makes do with less
    // room.
    for (const double gap : {config_.gap, 0.4 * config_.gap}) {
      if (is_clear(off, kLook, near, gap, config_)) {
        backs_off_from_ = here;
        return off;
      }
      if (is_clear(turn_round, seconds, near, gap, config_)) return turn_round;
    }
  }
  return best;
}

}  // namespace explorer
