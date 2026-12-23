// Simultaneous localisation and mapping: find the robot on the map it is drawing.
#pragma once

#include <Eigen/Core>
#include <optional>

#include "lidar_slam/geometry.hpp"
#include "lidar_slam/occupancy_grid.hpp"
#include "lidar_slam/scan_matcher.hpp"

namespace lidar_slam {

struct SlamConfig {
  double resolution = 0.05;         ///< size of a map cell [m]
  double map_size = 60.0;           ///< side of the square map, centred on the start [m]
  double keyframe_distance = 0.20;  ///< a scan is drawn on the map after driving this far [m]
  double keyframe_yaw = 0.17;       ///< or turning this much [rad]
  // how wrong one step of the odometry, from scan to scan, may be (std. dev.)
  double odometry_error = 0.10;      ///< share of the distance driven, and of the angle turned
  double odometry_error_yaw = 0.05;  ///< heading error per metre driven [rad/m]
  double min_error = 0.01;           ///< and always at least this much [m]
  double min_error_yaw = 0.005;      ///< [rad]
  MatcherConfig matcher;
};

/// One scan after the other:
///
/// 1. predict: move the pose by what the odometry says the robot drove since the last scan, and let the uncertainty
///    grow with it;
/// 2. match: correct that pose by laying the scan on the map (match());
/// 3. map: when the robot has moved enough, draw the scan on the map. Drawing every scan would write the small
///    errors of a standing robot into the map again and again.
///
/// A scan that contradicts the map is left out, and the robot goes by its odometry until one fits again. A scan of a
/// place the map does not reach yet, as on the far side of a hall wider than the laser can see, is drawn where the
/// odometry puts it.
///
/// The map frame is the odometry frame at the start.
///
/// What it cannot do yet: there is no loop closure, so what has been drawn is never moved again, and an error made on
/// the way round a long loop stays in the map. A robot that is carried away does not find itself again. And a scan is
/// taken for a snapshot, while a real laser turns on during it: driving fast bends the scan.
class Slam {
 public:
  /// Throws std::invalid_argument for settings no map can be made with.
  explicit Slam(const SlamConfig& config = {});

  /// Take in one scan and the odometry pose the robot had when it took it. Returns the robot's pose on the map.
  Pose process(const Scan& scan, const Pose& odometry);

  const Pose& pose() const { return pose_; }
  /// Of pose(), on the map as it is drawn: the errors of the map itself are not in it.
  const Eigen::Matrix3d& covariance() const { return covariance_; }
  /// The map; empty until the first scan that shows something.
  const std::optional<OccupancyGrid>& map() const { return map_; }

  std::size_t scans() const { return scans_; }          ///< scans taken in
  std::size_t keyframes() const { return keyframes_; }  ///< scans drawn on the map
  std::size_t refused() const { return refused_; }      ///< scans left out: too few points, or no match

 private:
  void predict(const Pose& odometry);
  void draw(const Scan& scan);

  SlamConfig config_;
  std::optional<OccupancyGrid> map_;
  Pose pose_;
  Eigen::Matrix3d covariance_;
  Pose last_odometry_;
  Pose last_drawn_;
  std::size_t scans_ = 0, keyframes_ = 0, refused_ = 0;
};

}  // namespace lidar_slam
