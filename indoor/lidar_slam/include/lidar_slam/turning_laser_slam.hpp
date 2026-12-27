// SLAM with a real laser: it turns while the robot moves on, and nobody says for sure which ray it measured first.
#pragma once

#include <array>
#include <optional>

#include "lidar_slam/slam.hpp"

namespace lidar_slam {

/// The SLAM for a laser that turns while the robot moves on. It straightens every scan with deskew() first.
///
/// deskew() has to know when each ray was measured. The first one of the list should be the one measured first. But
/// many cheap lasers turn clockwise, and their drivers turn the list round without saying so. With the times the wrong
/// way round a scan ends up bent twice as much.
///
/// So at first two SLAMs run side by side: one takes the rays as they are listed, the other one takes them backwards.
/// While the robot turns, the scans of one of them do not lie well on its map. When it has lost by 20 scans, it is
/// dropped.
class TurningLaserSlam {
 public:
  explicit TurningLaserSlam(const SlamConfig& config = {}) { slams_[0].emplace(config); }

  /// Take in one scan, with the odometry when the laser measured its first ray and when it measured its last one.
  /// Returns the robot's pose on the map at the first one.
  Pose process(const Scan& scan, const Pose& odometry, const Pose& odometry_after);

  /// The last scan, straightened: as the robot would have seen it from where it was at the first ray.
  const Scan& scan() const { return scans_[backwards()]; }

  /// The SLAM whose scans fit better so far. The next process() may change that.
  const Slam& best() const { return backwards() ? *slams_[1] : *slams_[0]; }
  /// Whether that is the one that takes the rays backwards.
  bool backwards() const { return votes_ < 0; }

 private:
  std::array<std::optional<Slam>, 2> slams_;  ///< [0] takes the rays as they are listed, [1] backwards
  std::array<Scan, 2> scans_;                 ///< the last one, for each of them
  int votes_ = 0;                             ///< scans that fitted better in [0], minus those that did in [1]
};

}  // namespace lidar_slam
