// Simultaneous localisation and mapping: find the robot on the map it is drawing.
#pragma once

#include <Eigen/Core>
#include <limits>
#include <optional>
#include <vector>

#include "lidar_slam/geometry.hpp"
#include "lidar_slam/keyframe.hpp"
#include "lidar_slam/loop_closer.hpp"
#include "lidar_slam/occupancy_grid.hpp"
#include "lidar_slam/pose_graph.hpp"
#include "lidar_slam/scan_matcher.hpp"

namespace lidar_slam {

struct SlamConfig {
  double resolution = 0.05;         ///< size of a map cell [m]
  double map_size = 60.0;           ///< side of the square map, centred on the start [m]; doubled when it is too small
  double keyframe_distance = 0.20;  ///< a scan is drawn on the map after driving this far [m]
  double keyframe_yaw = 0.17;       ///< or turning this much [rad]
  double recent = 12.0;             ///< a scan is matched with what the robot has drawn during the last so many metres
  double reach = 15.0;              ///< and with walls that are at most so far from its way [m]
  // how wrong one step of the odometry, from scan to scan, may be (standard deviations)
  double odometry_error = 0.10;      ///< share of the distance driven, and of the angle turned
  double odometry_error_yaw = 0.05;  ///< heading error per metre driven [rad/m]
  double min_error = 0.01;           ///< and always at least this much [m]
  double min_error_yaw = 0.005;      ///< [rad]
  MatcherConfig matcher;
};

/// For every scan:
///
/// 1. predict: move the pose by what the odometry says the robot drove since the last scan, and let the uncertainty
///    grow with it.
/// 2. match: correct the pose by laying the scan on the map of the last metres. A scan that contradicts it is left out,
///    and the robot goes by its odometry until one fits again. Where that map is still empty the odometry is all there
///    is.
/// 3. draw: add the scan to the map, but only when the robot has moved enough. Drawing every scan would write the small
///    errors of a standing robot into the map again and again.
/// 4. close loops: look whether the robot is back in a place it drew long ago. If so, move all scans that were drawn so
///    that everything fits together, and draw the map again.
///
/// Why does step 2 leave out what is older? After a long way round the old walls and the new ones do not fit together
/// yet. A scan matched with both would be pulled a little towards each, and the error would be hidden in the last steps
/// before anybody could measure it. Step 4 ties the two together.
///
/// The map frame is the odometry frame at the start.
///
/// A scan has to be a snapshot. For a real laser, which turns while the robot moves on, there is TurningLaserSlam.
///
/// It cannot do one thing: a robot that was carried away does not find itself again.
class Slam {
 public:
  /// Throws std::invalid_argument for settings no map can be made with.
  explicit Slam(const SlamConfig& config = {});

  /// Take in one scan and the odometry pose the robot had when it took it. Returns the robot's pose on the map.
  Pose process(const Scan& scan, const Pose& odometry);

  const Pose& pose() const { return pose_; }
  const Eigen::Matrix3d& covariance() const { return covariance_; }  ///< see MatchResult::covariance
  double misfit() const { return misfit_; }                          ///< of the last scan, see MatchResult::misfit
  /// Everything the robot has drawn. Empty until the first scan that shows something.
  ///
  /// It is drawn when somebody asks for it: only what is new, but all of it after a loop was closed. That can take half
  /// a second after 500 m of driving, and a whole one after a kilometre.
  const std::optional<OccupancyGrid>& map() const;

  /// Where the robot was at every scan so far, as far as it knows now: closing a loop also corrects the way behind it.
  std::vector<Pose> path() const;

  std::size_t scans() const { return taken_.size(); }          ///< scans taken in
  std::size_t keyframes() const { return keyframes_.size(); }  ///< scans drawn on the map
  std::size_t refused() const { return refused_; }             ///< scans left out: too few points, or no match
  std::size_t corrections() const { return corrections_; }     ///< how often a loop has moved the map

 private:
  /// Where a scan was taken, seen from the keyframe drawn last. Without one, on the map.
  struct Taken {
    std::optional<std::size_t> keyframe;
    Pose from_there;
  };

  void take(const Scan& scan, const Pose& odometry);
  void predict(const Pose& odometry);
  /// How wrong the odometry may be about a step: its covariance.
  Eigen::Matrix3d odometry_error(const Pose& step) const;
  /// `from_walls`: see MatchResult.
  void draw(const Scan& scan, const Eigen::Matrix3d& from_walls);
  /// Take in new loops. If they do not fit yet, move all keyframes and the robot so that they do, and return true.
  bool close(const std::vector<Link>& loops);

  SlamConfig config_;
  std::vector<Keyframe> keyframes_;
  std::vector<Link> links_;  ///< between them: every step, and every loop
  LoopCloser loops_;
  std::optional<OccupancyGrid> recent_;  ///< drawn from the keyframes of the last metres: here the scans are matched
  std::size_t first_recent_ = 0;         ///< the oldest of them
  mutable std::optional<OccupancyGrid> map_;
  mutable std::size_t on_map_ = 0;  ///< so many of the keyframes are drawn on `map_`

  Pose pose_;
  Eigen::Matrix3d covariance_ = Eigen::Matrix3d::Zero();
  Pose last_odometry_;
  std::vector<Taken> taken_;
  std::size_t refused_ = 0, corrections_ = 0;
  double misfit_ = std::numeric_limits<double>::quiet_NaN();
};

}  // namespace lidar_slam
