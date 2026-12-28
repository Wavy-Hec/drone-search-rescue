#include "explorer/grid_map.hpp"

#include <algorithm>
#include <cmath>

namespace explorer {

int GridMap::cell_at(const Point& p) const {
  const double x = std::floor((p.x() - origin.x()) / resolution), y = std::floor((p.y() - origin.y()) / resolution);
  if (!(x >= 0.0 && x < width && y >= 0.0 && y < height)) return -1;
  return static_cast<int>(y) * width + static_cast<int>(x);
}

GridMap coarser(const GridMap& map, int times) {
  // the part that is known
  int low_x = map.width, low_y = map.height, high_x = -1, high_y = -1;
  for (int cell = 0; cell < map.width * map.height; ++cell) {
    if (map.unknown(cell)) continue;
    const int x = cell % map.width, y = cell / map.width;
    low_x = std::min(low_x, x);
    high_x = std::max(high_x, x);
    low_y = std::min(low_y, y);
    high_y = std::max(high_y, y);
  }
  if (high_x < 0) return {};

  GridMap out;
  const int first_x = low_x / times - 1, first_y = low_y / times - 1;  // the row of unknown cells
  out.resolution = times * map.resolution;
  out.width = high_x / times - first_x + 2;
  out.height = high_y / times - first_y + 2;
  out.origin = map.origin + out.resolution * Point(first_x, first_y);
  out.cells.assign(static_cast<std::size_t>(out.width) * static_cast<std::size_t>(out.height), -1);
  for (int y = low_y; y <= high_y; ++y) {
    for (int x = low_x; x <= high_x; ++x) {
      std::int8_t& large = out.cells[static_cast<std::size_t>((y / times - first_y) * out.width + x / times - first_x)];
      large = std::max(large, map.cells[static_cast<std::size_t>(y * map.width + x)]);
    }
  }
  return out;
}

GridMap with_cells_of(double size, const GridMap& map) {
  if (map.cells.empty()) return {};
  return coarser(map, std::max(1, static_cast<int>(std::lround(size / map.resolution))));
}

std::vector<Point> centres_of(const GridMap& map, const std::vector<int>& cells) {
  std::vector<Point> points;
  points.reserve(cells.size());
  for (const int cell : cells) points.push_back(map.centre_of(cell));
  return points;
}

}  // namespace explorer
