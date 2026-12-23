#include "lidar_slam/occupancy_grid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace lidar_slam {

OccupancyGrid::OccupancyGrid(double resolution, int width, int height, const Point& origin)
    : resolution_(resolution), width_(width), height_(height), origin_(origin) {
  if (!(resolution > 0.0) || width <= 0 || height <= 0) {
    throw std::invalid_argument("OccupancyGrid: the resolution and the size must be positive");
  }
  const auto cells = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  log_odds_.assign(cells, std::numeric_limits<float>::quiet_NaN());
  changed_by_.assign(cells, 0);
  hits_.assign(cells, {});
}

Cell OccupancyGrid::cell_at(const Point& p) const {
  return {static_cast<int>(std::floor((p.x() - origin_.x()) / resolution_)),
          static_cast<int>(std::floor((p.y() - origin_.y()) / resolution_))};
}

Point OccupancyGrid::centre_of(const Cell& c) const {
  return {origin_.x() + (c.x + 0.5) * resolution_, origin_.y() + (c.y + 0.5) * resolution_};
}

bool OccupancyGrid::known(const Cell& c) const { return !std::isnan(log_odds_[index(c)]); }

void OccupancyGrid::observe(const Cell& c, float evidence) {
  if (!contains(c)) return;
  const std::size_t i = index(c);
  if (changed_by_[i] == scan_) return;
  changed_by_[i] = scan_;
  const float before = std::isnan(log_odds_[i]) ? 0.0F : log_odds_[i];
  log_odds_[i] = std::clamp(before + evidence, kMin, kMax);
  if (!(log_odds_[i] > 0.0F)) hits_[i] = {};  // no wall (any more): forget where it was
}

void OccupancyGrid::insert(const Point& sensor, const std::vector<Point>& hits) {
  ++scan_;
  // the hits first: observe() then keeps the rays that pass through those cells from changing them again
  for (const Point& hit : hits) {
    const Cell c = cell_at(hit);
    observe(c, kHit);
    if (!contains(c)) continue;
    Hits& h = hits_[index(c)];
    ++h.count;
    h.mean_offset += ((hit - centre_of(c)).cast<float>() - h.mean_offset) / static_cast<float>(h.count);
  }

  const Cell start = cell_at(sensor);
  for (const Point& hit : hits) {
    // Bresenham's line from the sensor's cell to the hit's: step along the longer axis, and along the other one
    // whenever the accumulated error says the line has moved into the next row
    const Cell end = cell_at(hit);
    const int dx = std::abs(end.x - start.x), dy = -std::abs(end.y - start.y);
    const int step_x = start.x < end.x ? 1 : -1, step_y = start.y < end.y ? 1 : -1;
    int error = dx + dy;
    Cell c = start;
    while (c.x != end.x || c.y != end.y) {
      observe(c, kMiss);
      const int twice = 2 * error;
      if (twice >= dy) {
        error += dy;
        c.x += step_x;
      }
      if (twice <= dx) {
        error += dx;
        c.y += step_y;
      }
    }
  }
}

std::vector<std::int8_t> OccupancyGrid::to_message() const {
  std::vector<std::int8_t> out(log_odds_.size());
  std::transform(log_odds_.begin(), log_odds_.end(), out.begin(), [](float l) -> std::int8_t {
    if (std::isnan(l)) return -1;
    return l > 0.0F ? 100 : 0;
  });
  return out;
}

}  // namespace lidar_slam
