#include "lidar_slam/keyframe.hpp"

#include <cmath>
#include <limits>

namespace lidar_slam {

std::pair<std::size_t, std::size_t> around(const std::vector<Keyframe>& keyframes, std::size_t middle, double before,
                                           double after, std::size_t most) {
  const double there = keyframes[middle].driven;
  std::size_t first = middle, end = middle + 1;
  while (first > 0 && middle - first < most && there - keyframes[first - 1].driven < before) --first;
  while (end < keyframes.size() && end - middle <= most && keyframes[end].driven - there < after) ++end;
  return {first, end};
}

void insert(OccupancyGrid& map, const Keyframe& keyframe) {
  map.insert(keyframe.pose * keyframe.scan.sensor, keyframe.pose * keyframe.scan.hits);
}

OccupancyGrid draw_map(const std::vector<Keyframe>& keyframes, std::size_t first, std::size_t end, double resolution,
                       double reach) {
  Point low = Point::Constant(std::numeric_limits<double>::infinity()), high = -low;
  for (std::size_t i = first; i < end; ++i) {
    const Point at(keyframes[i].pose.x, keyframes[i].pose.y);
    low = low.cwiseMin(at - Point::Constant(reach));
    high = high.cwiseMax(at + Point::Constant(reach));
  }
  const Point cells = (high - low) / resolution;
  OccupancyGrid map(resolution, static_cast<int>(std::ceil(cells.x())), static_cast<int>(std::ceil(cells.y())), low);
  for (std::size_t i = first; i < end; ++i) insert(map, keyframes[i]);
  return map;
}

}  // namespace lidar_slam
