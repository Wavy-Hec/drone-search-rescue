// The brain of the robot in one piece: what the laser sees goes in, what the robot has to do comes out.
#pragma once

#include <optional>

#include "explorer/explorer.hpp"
#include "explorer/follower.hpp"
#include "explorer/grid_map.hpp"
#include "lidar_slam/turning_laser_slam.hpp"

namespace explorer {

/// What the explorer needs of the map of the SLAM.
GridMap grid_map(const lidar_slam::OccupancyGrid& map);

/// The SLAM, the explorer and the follower together, for simulators and for robots without ROS. In ROS 2 the SLAM and
/// the other two are nodes of their own.
class Pilot {
 public:
  explicit Pilot(const ExplorerConfig& explorer = {}, const Body& body = {});

  /// The next command. `scan` is what the laser has just measured, `odometry` where the robot was at its first ray,
  /// `odometry_after` at its last one, and `time` when that was [s]. It plans anew once a second.
  Command steer(const lidar_slam::Scan& scan, const Pose& odometry, const Pose& odometry_after, double time);

  const lidar_slam::Slam& slam() const { return slam_.best(); }
  const Pose& robot() const { return robot_; }  ///< where it is, on the map of the SLAM
  const Explorer::Plan& plan() const { return plan_; }
  bool has_new_plan() const { return has_new_plan_; }  ///< since the last command
  /// Nothing is left that the robot can get to, and it is back at the start.
  bool finished() const { return plan_.explored && plan_.way.empty(); }

 private:
  lidar_slam::TurningLaserSlam slam_;
  Explorer explorer_;
  Follower follower_;
  Pose robot_;
  Explorer::Plan plan_;
  std::optional<double> planned_at_;  ///< [s]
  bool has_new_plan_ = false;
};

}  // namespace explorer
