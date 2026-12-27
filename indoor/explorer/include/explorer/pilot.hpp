// The brain of the robot in one piece: what its sensors see goes in, what the robot has to do comes out.
#pragma once

#include <optional>
#include <vector>

#include "explorer/navigator.hpp"
#include "lidar_slam/turning_laser_slam.hpp"

namespace explorer {

/// What the explorer needs of the map of the SLAM.
GridMap grid_map(const lidar_slam::OccupancyGrid& map);

/// The SLAM and the navigator together, for simulators and for robots without ROS. In ROS 2 each is a node of its own.
class Pilot {
 public:
  explicit Pilot(const NavigatorConfig& config = {}) : navigator_(config) {}

  /// The next command. `scan` is what the laser has just measured, `odometry` where the robot was at its first ray,
  /// `odometry_after` at its last one, and `time` when that was [s]. It plans anew once a second. `shot` is what the
  /// camera has seen at the last ray, if it has taken a picture.
  Command steer(const lidar_slam::Scan& scan, const Pose& odometry, const Pose& odometry_after, double time,
                const Shot* shot = nullptr);

  const lidar_slam::Slam& slam() const { return slam_.best(); }
  const Navigator& navigator() const { return navigator_; }
  const Pose& robot() const { return robot_; }              ///< where it is, on the map of the SLAM
  const std::vector<Point>& hits() const { return hits_; }  ///< what its laser sees, seen from there
  bool has_new_plan() const { return has_new_plan_; }       ///< since the last command

 private:
  lidar_slam::TurningLaserSlam slam_;
  Navigator navigator_;
  std::vector<Picture> pictures_;
  Pose robot_;
  std::vector<Point> hits_;
  std::optional<double> planned_at_;  ///< [s]
  bool has_new_plan_ = false;
};

}  // namespace explorer
