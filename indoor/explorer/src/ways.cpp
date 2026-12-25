#include "explorer/ways.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <utility>

namespace explorer {
namespace {

constexpr double kEndless = std::numeric_limits<double>::infinity();
constexpr double kNarrowest = 10.0;  // in the narrowest places a metre counts as much as so many in the open

struct Step {
  int dx, dy;
  double length;
};

/// All steps from a cell to another one up to `most` away.
std::vector<Step> disc(double most, double resolution) {
  std::vector<Step> steps;
  const int reach = static_cast<int>(most / resolution);
  for (int dy = -reach; dy <= reach; ++dy) {
    for (int dx = -reach; dx <= reach; ++dx) {
      const double length = resolution * std::hypot(dx, dy);
      if (length <= most) steps.push_back({dx, dy, length});
    }
  }
  return steps;
}

}  // namespace

std::vector<double> distance_to_walls(const GridMap& map, double most) {
  std::vector<double> distance(map.cells.size(), most);
  const std::vector<Step> around = disc(most, map.resolution);
  for (int y = 0; y < map.height; ++y) {
    for (int x = 0; x < map.width; ++x) {
      if (!map.occupied(y * map.width + x)) continue;
      for (const Step& step : around) {  // tell the cells around how near this wall is
        const int to_x = x + step.dx, to_y = y + step.dy;
        if (to_x < 0 || to_x >= map.width || to_y < 0 || to_y >= map.height) continue;
        double& nearest = distance[static_cast<std::size_t>(to_y * map.width + to_x)];
        nearest = std::min(nearest, step.length);
      }
    }
  }
  return distance;
}

bool Ways::reach(int cell) const { return cell >= 0 && length[static_cast<std::size_t>(cell)] < kEndless; }

std::vector<int> Ways::to(int cell) const {
  if (!reach(cell)) return {};
  std::vector<int> way;
  for (; cell >= 0; cell = before[static_cast<std::size_t>(cell)]) way.push_back(cell);
  std::reverse(way.begin(), way.end());
  return way;
}

Ways ways_from(const GridMap& map, int start, double narrow, double room) {
  Ways ways{std::vector<double>(map.cells.size(), kEndless), std::vector<int>(map.cells.size(), -1)};
  if (start < 0) return ways;

  // how much a metre counts on each cell, 0 where the robot may not be
  const std::vector<double> distance = distance_to_walls(map, std::max(narrow, room) + map.resolution);
  std::vector<double> counts(map.cells.size(), 0.0);
  for (std::size_t i = 0; i < counts.size(); ++i) {
    if (!map.free(static_cast<int>(i)) || distance[i] <= narrow) continue;
    const double close = room > narrow ? std::clamp((room - distance[i]) / (room - narrow), 0.0, 1.0) : 0.0;
    counts[i] = 1.0 + (kNarrowest - 1.0) * close * close * close;
  }

  using Entry = std::pair<double, int>;  // length of the way, cell
  std::priority_queue<Entry, std::vector<Entry>, std::greater<>> next;
  if (counts[static_cast<std::size_t>(start)] > 0.0) {
    ways.length[static_cast<std::size_t>(start)] = 0.0;
    next.push({0.0, start});
  }
  while (!next.empty()) {
    const auto [length, cell] = next.top();
    next.pop();
    if (length > ways.length[static_cast<std::size_t>(cell)]) continue;  // an old entry, there was a better way since
    for (const Step& step : {Step{1, 0, 1.0}, Step{-1, 0, 1.0}, Step{0, 1, 1.0}, Step{0, -1, 1.0}, Step{1, 1, M_SQRT2},
                             Step{1, -1, M_SQRT2}, Step{-1, 1, M_SQRT2}, Step{-1, -1, M_SQRT2}}) {
      const auto to = static_cast<std::size_t>(cell + step.dy * map.width + step.dx);
      // the two cells beside a diagonal step: if one is closed, the robot would cut the corner of a wall
      const auto beside = static_cast<std::size_t>(cell + step.dx);
      const auto other = static_cast<std::size_t>(cell + step.dy * map.width);
      if (counts[to] == 0.0 || counts[beside] == 0.0 || counts[other] == 0.0) continue;
      const double count = 0.5 * (counts[static_cast<std::size_t>(cell)] + counts[to]);
      const double by_here = length + step.length * map.resolution * count;
      if (by_here >= ways.length[to]) continue;
      ways.length[to] = by_here;
      ways.before[to] = cell;
      next.push({by_here, static_cast<int>(to)});
    }
  }
  return ways;
}

int nearest_place(const GridMap& map, int cell, double narrow, double most) {
  if (cell < 0) return -1;
  const std::vector<double> distance = distance_to_walls(map, narrow + map.resolution);
  std::vector<char> seen(map.cells.size(), 0);
  std::vector<int> next = {cell};  // step by step outwards
  for (std::size_t i = 0; i < next.size(); ++i) {
    const int here = next[i];
    if (map.free(here) && distance[static_cast<std::size_t>(here)] > narrow) return here;
    for (const Step& step : {Step{1, 0, 1.0}, Step{-1, 0, 1.0}, Step{0, 1, 1.0}, Step{0, -1, 1.0}}) {
      const int x = here % map.width + step.dx, y = here / map.width + step.dy, to = y * map.width + x;
      if (x < 0 || x >= map.width || y < 0 || y >= map.height || !map.free(to) || seen[static_cast<std::size_t>(to)] ||
          (map.centre_of(to) - map.centre_of(cell)).norm() > most) {
        continue;
      }
      seen[static_cast<std::size_t>(to)] = 1;
      next.push_back(to);
    }
  }
  return -1;
}

}  // namespace explorer
