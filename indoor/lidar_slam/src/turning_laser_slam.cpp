#include "lidar_slam/turning_laser_slam.hpp"

#include <cmath>

#include "lidar_slam/deskew.hpp"

namespace lidar_slam {
namespace {

/// The same scan, if the last ray of the list was measured first.
Scan reversed(Scan scan) {
  for (double& when : scan.when) when = 1.0 - when;
  return scan;
}

}  // namespace

Pose TurningLaserSlam::process(const Scan& scan, const Pose& odometry, const Pose& odometry_after) {
  const Pose motion = odometry.inverse() * odometry_after;
  const double turned = std::abs(motion.yaw);

  // as long as the robot does not move during a scan, both SLAMs are the same: one is enough
  const bool moved = std::hypot(motion.x, motion.y) + turned > 1e-6;
  if (moved && votes_ == 0 && !slams_[1]) slams_[1] = slams_[0];

  scans_ = {deskew(scan, odometry, odometry_after), deskew(reversed(scan), odometry, odometry_after)};
  for (std::size_t i : {0, 1}) {
    if (slams_[i]) slams_[i]->process(scans_[i], odometry);
  }

  // which of the two scans lies closer to the walls of its own map?
  if (slams_[0] && slams_[1] && turned > 0.03) {
    const double as_listed = slams_[0]->misfit(), backwards = slams_[1]->misfit();
    if (as_listed < backwards) ++votes_;  // neither, if one of them is NaN
    if (backwards < as_listed) --votes_;
    if (votes_ >= 20) slams_[1].reset();
    if (votes_ <= -20) slams_[0].reset();
  }
  return best().pose();
}

}  // namespace lidar_slam
