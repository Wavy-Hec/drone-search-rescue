// A small building for the tests.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "simulated_robot.hpp"

namespace explorer::testing {

/// Four rooms and a corridor, 12 m x 9 m. One character is 50 cm x 50 cm, the walls are drawn as thick as that.
inline Floor building() {
  const std::vector<std::string> plan = {"########################",  //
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
                                         "########################"};
  Floor floor{0.1, 5 * 24, 5 * 18, {}};
  for (int y = floor.height - 1; y >= 0; --y) {
    for (int x = 0; x < floor.width; ++x) {
      floor.walls.push_back(plan[static_cast<std::size_t>(y / 5)][static_cast<std::size_t>(x / 5)] == '#');
    }
  }
  return floor;
}

}  // namespace explorer::testing
