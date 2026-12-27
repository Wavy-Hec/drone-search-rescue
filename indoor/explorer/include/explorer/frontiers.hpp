// Where does the map end?
#pragma once

#include <vector>

#include "explorer/grid_map.hpp"
#include "explorer/ways.hpp"

namespace explorer {

/// A piece of the border between what the map knows is free and what nobody has seen yet (Yamauchi, 1997).
struct Frontier {
  std::vector<int> cells;  ///< free cells that touch an unknown one, and each other
  int goal = -1;           ///< of those the robot can get to, the one nearest to their middle
  double cost = 0.0;       ///< of the way there, see Ways
  bool wanted = false;     ///< it is no frontier, but a place somebody wants the robot to go to, see Explorer::plan()
};

/// The frontiers the robot can get to, the nearest one first. Shorter ones than `least` [m] are left out: gaps it could
/// not use, and noise. So is what lies near a place the robot has given up on. The map has to be one of coarser().
std::vector<Frontier> find_frontiers(const GridMap& map, const Ways& ways, double least,
                                     const std::vector<Point>& given_up = {});

}  // namespace explorer
