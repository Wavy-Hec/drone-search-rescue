// Small maps drawn with letters, for the tests.
#pragma once

#include <string>
#include <vector>

#include "explorer/grid_map.hpp"

namespace explorer::testing {

/// '#' is a wall, '.' is free, anything else is unknown. The first row is the top of the map, with the largest y; the
/// lower left corner is (0, 0).
inline GridMap map_of(const std::vector<std::string>& rows, double resolution = 1.0) {
  GridMap map;
  map.resolution = resolution;
  map.width = static_cast<int>(rows.front().size());
  map.height = static_cast<int>(rows.size());
  for (auto row = rows.rbegin(); row != rows.rend(); ++row) {
    for (const char letter : *row) map.cells.push_back(letter == '#' ? 100 : letter == '.' ? 0 : -1);
  }
  return map;
}

}  // namespace explorer::testing
