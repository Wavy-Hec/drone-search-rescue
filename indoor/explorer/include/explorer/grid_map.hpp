// The map the explorer works on.
#pragma once

#include <cstdint>
#include <vector>

#include "lidar_slam/geometry.hpp"

namespace explorer {

using lidar_slam::Point;
using lidar_slam::Pose;

/// Cells in rows, as in nav_msgs/OccupancyGrid: -1 unknown, 0 free, 100 occupied. In between is the chance in percent
/// that something is there.
struct GridMap {
  double resolution = 0.0;  ///< size of a cell [m]
  int width = 0;
  int height = 0;
  Point origin = Point::Zero();  ///< the corner with the smallest x and y [m]
  std::vector<std::int8_t> cells;

  // `cell` is an index into `cells`
  bool unknown(int cell) const { return cells[static_cast<std::size_t>(cell)] < 0; }
  bool free(int cell) const { return !unknown(cell) && cells[static_cast<std::size_t>(cell)] <= 25; }
  bool occupied(int cell) const { return cells[static_cast<std::size_t>(cell)] >= 65; }

  Point centre_of(int cell) const { return origin + resolution * Point(cell % width + 0.5, cell / width + 0.5); }
  /// The cell of a point, -1 beside the map.
  int cell_at(const Point& p) const;
};

/// The middles of these cells.
std::vector<Point> centres_of(const GridMap& map, const std::vector<int>& cells);

/// The map to plan on: its cells are `times` as large, and it ends where the known part ends, with one row of unknown
/// cells all round. So a free cell has eight neighbours, always, and nobody has to check for the edge.
///
/// A large cell is a wall if any of its small ones is, else free if any is. That closes the gaps between the rays of
/// the laser, which are not worth a trip.
GridMap coarser(const GridMap& map, int times);
/// The same, with cells of about `size` [m].
GridMap with_cells_of(double size, const GridMap& map);

}  // namespace explorer
