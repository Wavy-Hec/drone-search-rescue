#include "explorer/frontiers.hpp"

#include <algorithm>
#include <limits>
#include <tuple>

namespace explorer {
namespace {

constexpr double kNear = 1.5;  // a place the robot has given up on takes so much of the frontier with it [m]

}  // namespace

std::vector<Frontier> find_frontiers(const GridMap& map, const Ways& ways, double least,
                                     const std::vector<Point>& given_up) {
  const int up = map.width;
  std::vector<char> open(map.cells.size(), 0);  // cells of a frontier that no piece has taken yet
  for (int cell = 0; cell < map.width * map.height; ++cell) {
    if (!map.free(cell)) continue;
    const bool at_the_edge =
        map.unknown(cell - 1) || map.unknown(cell + 1) || map.unknown(cell - up) || map.unknown(cell + up);
    open[static_cast<std::size_t>(cell)] =
        at_the_edge && std::none_of(given_up.begin(), given_up.end(),
                                    [&](const Point& p) { return (map.centre_of(cell) - p).norm() < kNear; });
  }

  std::vector<Frontier> frontiers;
  for (int first = 0; first < map.width * map.height; ++first) {
    if (!open[static_cast<std::size_t>(first)]) continue;
    // from this cell on to all that hang together with it, also diagonally
    Frontier frontier;
    frontier.cells = {first};
    open[static_cast<std::size_t>(first)] = 0;
    Point middle = Point::Zero();
    for (std::size_t i = 0; i < frontier.cells.size(); ++i) {
      const int cell = frontier.cells[i];
      middle += map.centre_of(cell);
      for (const int to :
           {cell - 1, cell + 1, cell - up - 1, cell - up, cell - up + 1, cell + up - 1, cell + up, cell + up + 1}) {
        if (!open[static_cast<std::size_t>(to)]) continue;
        open[static_cast<std::size_t>(to)] = 0;
        frontier.cells.push_back(to);
      }
    }
    if (static_cast<double>(frontier.cells.size()) * map.resolution < least) continue;

    middle /= static_cast<double>(frontier.cells.size());
    double nearest = std::numeric_limits<double>::infinity();
    for (const int cell : frontier.cells) {
      const double away = (map.centre_of(cell) - middle).norm();
      if (!ways.reach(cell) || away >= nearest) continue;
      nearest = away;
      frontier.goal = cell;
    }
    if (frontier.goal < 0) continue;  // the robot cannot get there
    frontier.length = ways.length[static_cast<std::size_t>(frontier.goal)];
    frontiers.push_back(std::move(frontier));
  }
  std::sort(frontiers.begin(), frontiers.end(), [](const Frontier& a, const Frontier& b) {
    return std::tie(a.length, a.goal) < std::tie(b.length, b.goal);
  });
  return frontiers;
}

}  // namespace explorer
