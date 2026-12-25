// How does the robot get from where it is to any other place on the map?
#pragma once

#include <vector>

#include "explorer/grid_map.hpp"

namespace explorer {

/// How far each cell is from the nearest occupied one [m], from middle to middle. Distances over `most` are cut there.
std::vector<double> distance_to_walls(const GridMap& map, double most);

/// The best ways from one cell to all the others.
struct Ways {
  std::vector<double> length;  ///< [m], but a metre close to a wall counts more. Endless where the robot cannot go
  std::vector<int> before;     ///< the cell before this one on the way, -1 at the start

  bool reach(int cell) const;
  /// The cells from the start to this one.
  std::vector<int> to(int cell) const;
};

/// Dijkstra over the free cells. The middle of the robot keeps farther than `narrow` from every wall. Up to `room` a
/// metre counts more, the closer the more, and in the narrowest places ten times. So the way keeps to the middle of
/// rooms and doors, and leads through a gap only when it is much longer round.
///
/// Unknown cells do not count as walls, or the robot could never get to the edge of the map. The map has to be one of
/// coarser().
Ways ways_from(const GridMap& map, int start, double narrow, double room);

/// The cell itself if the robot fits there, otherwise the nearest one within `most` [m] that it can get to over free
/// cells. -1 if there is none.
int nearest_place(const GridMap& map, int cell, double narrow, double most);

}  // namespace explorer
