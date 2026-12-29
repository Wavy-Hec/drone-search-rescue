#include "explorer/body.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace explorer {

Pose after(const Command& command, double time) {
  const double yaw = command.turn * time;
  if (std::abs(yaw) < 1e-6) return {command.forward * time, command.left * time, yaw};
  const double along = std::sin(yaw) / command.turn, across = (1.0 - std::cos(yaw)) / command.turn;
  return {along * command.forward - across * command.left, across * command.forward + along * command.left, yaw};
}

double away(const Point& p, const Body& body) {
  return std::max(std::abs(p.x()) - body.front, std::abs(p.y()) - body.side);
}

double room(const std::vector<Point>& points, const Body& body) {
  double least = std::numeric_limits<double>::infinity();
  for (const Point& p : points) least = std::min(least, away(p, body));
  return least;
}

bool keeps_away(const std::vector<Point>& now, const std::vector<Point>& then, const Body& body, double gap,
                double noise) {
  for (std::size_t i = 0; i < now.size(); ++i) {
    if (away(then[i], body) < std::min(gap, away(now[i], body) - noise)) return false;
  }
  return true;
}

}  // namespace explorer
