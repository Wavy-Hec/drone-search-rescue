// Maps of simple rooms, for the tests.
#pragma once

#include <cmath>
#include <cstddef>

#include "explorer/grid_map.hpp"

namespace explorer::testing {

/// Put a wall into the map: everything between two corners [m].
inline void wall(GridMap& map, const Point& from, const Point& to) {
  for (int cell = 0; cell < map.width * map.height; ++cell) {
    const Point p = map.centre_of(cell);
    if (p.x() > from.x() && p.x() < to.x() && p.y() > from.y() && p.y() < to.y()) {
      map.cells[static_cast<std::size_t>(cell)] = 100;
    }
  }
}

/// An empty room from (0, 0) on, so large [m], with walls all round and cells of 10 cm.
inline GridMap room(double width, double height) {
  GridMap map;
  map.resolution = 0.1;
  map.width = static_cast<int>(std::lround(width / 0.1)) + 4;
  map.height = static_cast<int>(std::lround(height / 0.1)) + 4;
  map.origin = {-0.2, -0.2};
  map.cells.assign(static_cast<std::size_t>(map.width) * static_cast<std::size_t>(map.height), 0);
  wall(map, {-0.2, -0.2}, {width + 0.2, 0.0});
  wall(map, {-0.2, height}, {width + 0.2, height + 0.2});
  wall(map, {-0.2, -0.2}, {0.0, height + 0.2});
  wall(map, {width, -0.2}, {width + 0.2, height + 0.2});
  return map;
}

}  // namespace explorer::testing
