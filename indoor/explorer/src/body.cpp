#include "explorer/body.hpp"

#include <algorithm>
#include <cmath>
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

}  // namespace explorer
