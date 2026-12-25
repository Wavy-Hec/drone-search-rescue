#include "lidar_slam/deskew.hpp"

#include <stdexcept>

namespace lidar_slam {

Scan deskew(const Scan& scan, const Pose& start, const Pose& end) {
  if (scan.when.size() != scan.hits.size()) throw std::invalid_argument("deskew: every hit needs its time");
  const Pose motion = start.inverse() * end;  // of the whole turn, as seen from `start`
  Scan straight = scan;
  for (std::size_t i = 0; i < scan.hits.size(); ++i) {
    const double share = scan.when[i];
    const Pose robot{share * motion.x, share * motion.y, share * motion.yaw};  // when it measured hit i
    straight.hits[i] = robot * scan.hits[i];
  }
  return straight;
}

}  // namespace lidar_slam
