// The map: a grid of cells, each with the evidence that something is in it.
#pragma once

#include <cstdint>
#include <vector>

#include "lidar_slam/geometry.hpp"

namespace lidar_slam {

struct Cell {
  int x = 0;
  int y = 0;
};

/// An occupancy grid in log-odds.
///
/// Every cell holds l = log(p / (1 - p)), p being the chance that it is occupied. In this form a new observation is
/// an addition: a ray that ends in the cell adds kHit, a ray that passes through it adds kMiss. The value is clamped,
/// so that a cell that was a wall for a long time can still become free again (a door that opens).
///
/// A cell also remembers where inside it the hits were. Without that a wall would be known to half a cell only, and
/// walls that run along the edge of a row of cells, as in most buildings, would all be off to the same side.
class OccupancyGrid {
 public:
  static constexpr float kHit = 0.85F;    ///< log-odds of p = 0.70
  static constexpr float kMiss = -0.40F;  ///< log-odds of p = 0.40
  static constexpr float kMin = -2.0F;    ///< p = 0.12
  static constexpr float kMax = 3.5F;     ///< p = 0.97

  /// A map of width x height unknown cells. `origin` is the corner with the smallest x and y [m].
  OccupancyGrid(double resolution, int width, int height, const Point& origin);

  /// Add one scan: the cells along each ray (a line one cell wide) are free, the cell it ends in is occupied.
  ///
  /// A cell changes at most once per scan. Close to the sensor hundreds of rays cross the same cell, and that is one
  /// observation, not hundreds. Where one ray ends in a cell that others pass through (a wall seen at a shallow
  /// angle), the hit counts: otherwise walls would be eaten away.
  ///
  /// @param sensor where the rays start, in the map frame
  /// @param hits where they end, in the map frame; parts of a ray outside the map are ignored
  void insert(const Point& sensor, const std::vector<Point>& hits);

  Cell cell_at(const Point& p) const;
  Point centre_of(const Cell& c) const;
  bool contains(const Cell& c) const { return c.x >= 0 && c.x < width_ && c.y >= 0 && c.y < height_; }

  /// Whether any ray has touched the cell. The cell must be in the map, as for occupied().
  bool known(const Cell& c) const;
  /// Whether the cell is more likely occupied than free.
  bool occupied(const Cell& c) const { return log_odds_[index(c)] > 0.0F; }
  /// Where the wall in an occupied cell is: the mean of the hits it got since it was last free [m].
  Point surface(const Cell& c) const { return centre_of(c) + hits_[index(c)].mean_offset.cast<double>(); }

  /// The evidence in a cell; NaN when it is unknown.
  float log_odds(const Cell& c) const { return log_odds_[index(c)]; }

  /// All cells for nav_msgs/OccupancyGrid, row by row: -1 unknown, 0 free, 100 occupied. Not the chance in percent:
  /// Nav2 takes a cell for a wall only at 100, which the clamped evidence never reaches.
  std::vector<std::int8_t> to_message() const;

  double resolution() const { return resolution_; }
  int width() const { return width_; }
  int height() const { return height_; }
  const Point& origin() const { return origin_; }

 private:
  struct Hits {
    std::uint32_t count = 0;
    Eigen::Vector2f mean_offset = Eigen::Vector2f::Zero();  ///< from the centre of the cell [m]
  };

  std::size_t index(const Cell& c) const {
    return static_cast<std::size_t>(c.y) * static_cast<std::size_t>(width_) + static_cast<std::size_t>(c.x);
  }
  /// Add evidence to a cell unless this scan has changed it already.
  void observe(const Cell& c, float evidence);

  double resolution_;
  int width_;
  int height_;
  Point origin_;
  std::vector<float> log_odds_;            ///< NaN = unknown (and NaN > 0 is false: not occupied)
  std::vector<std::uint32_t> changed_by_;  ///< the last scan that changed each cell
  std::vector<Hits> hits_;                 ///< where inside each cell its hits were
  std::uint32_t scan_ = 0;                 ///< number of the current scan
};

}  // namespace lidar_slam
