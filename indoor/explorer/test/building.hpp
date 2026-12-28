// Small buildings for the tests.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "simulated_robot.hpp"

namespace explorer::testing {

/// One character is 50 cm x 50 cm, the walls are drawn as thick as that.
inline Floor floor_of(const std::vector<std::string>& plan) {
  Floor floor{0.1, 5 * static_cast<int>(plan[0].size()), 5 * static_cast<int>(plan.size()), {}};
  for (int y = floor.height - 1; y >= 0; --y) {
    for (int x = 0; x < floor.width; ++x) {
      floor.walls.push_back(plan[static_cast<std::size_t>(y / 5)][static_cast<std::size_t>(x / 5)] == '#');
    }
  }
  return floor;
}

/// Four rooms and a corridor, 12 m x 9 m.
inline Floor building() {
  return floor_of({"########################",  //
                   "#.......#......#.......#",  //
                   "#.......#......#.......#",  //
                   "#.......#......#.......#",  //
                   "#.......#......#.......#",  //
                   "#.......#......#.......#",  //
                   "###...#####...####...###",  //
                   "#......................#",  //
                   "#......................#",  //
                   "#......................#",  //
                   "######...###############",  //
                   "#..........#...........#",  //
                   "#..........#...........#",  //
                   "#......................#",  //
                   "#......................#",  //
                   "#......................#",  //
                   "#..........#...........#",  //
                   "########################"});
}

/// Two rooms next to each other, 8 m x 5 m.
inline Floor two_rooms() {
  return floor_of({"################",  //
                   "#.......#......#",  //
                   "#.......#......#",  //
                   "#.......#......#",  //
                   "#..............#",  //
                   "#..............#",  //
                   "#..............#",  //
                   "#.......#......#",  //
                   "#.......#......#",  //
                   "################"});
}

}  // namespace explorer::testing
