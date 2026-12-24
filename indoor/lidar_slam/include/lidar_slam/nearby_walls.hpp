// Which wall of the map is nearest to a point?
#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "lidar_slam/geometry.hpp"
#include "lidar_slam/occupancy_grid.hpp"

namespace lidar_slam {

/// A spot on a wall of the map.
struct WallSpot {
  enum class Kind {
    kLine,    ///< on a straight wall
    kPoint,   ///< on a corner or on something small
    kUnclear  ///< hardly any wall around it: far away, where the rays are wide apart, a long wall looks like this too
  };
  Point at;
  Kind kind = Kind::kUnclear;
  Point normal = Point::Zero();  ///< at right angles to the wall, for kLine
};

/// Finds the nearest wall for the points of a scan.
///
/// It searches only around the cells the points fall into, and remembers what it found: from one step of the ICP to the
/// next, most points stay in their cells. A scan asks for a few hundred cells. Tens of thousands lie near a wall.
///
/// What it remembers is true for the map as it was. After a change of the map, make a new one.
class NearbyWalls {
 public:
  /// Walls farther than `reach` [m] do not count. The map has to outlive this object.
  NearbyWalls(const OccupancyGrid& map, double reach);

  /// The spot on a wall that is nearest to the centre of the cell `p` falls into; nullptr if there is none within
  /// reach, or if `p` is outside of the map. It stays valid as long as this object lives.
  const WallSpot* nearest(const Point& p);

 private:
  struct Neighbour {
    int x, y;         ///< how many cells away
    double at_least;  ///< squared distance [m^2] from the centre of the cell to the nearest edge of the neighbour
  };

  std::optional<WallSpot> search(const Cell& from) const;

  const OccupancyGrid& map_;
  double reach_;
  std::vector<Neighbour> neighbours_;                                ///< the cells around, the nearest first
  std::unordered_map<std::int64_t, std::optional<WallSpot>> found_;  ///< by the number of the cell
};

}  // namespace lidar_slam
