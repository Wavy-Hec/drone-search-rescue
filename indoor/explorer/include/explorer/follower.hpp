// How does the robot drive along a way?
#pragma once

#include <optional>
#include <vector>

#include "lidar_slam/geometry.hpp"

namespace explorer {

using lidar_slam::Point;
using lidar_slam::Pose;

/// What geometry_msgs/Twist tells a robot.
struct Command {
  double forward = 0.0;  ///< [m/s]
  double turn = 0.0;     ///< to the left [rad/s]
};

struct FollowerConfig {
  double speed = 0.5;      ///< [m/s]
  double turn_rate = 1.0;  ///< [rad/s]
  double ahead = 0.6;      ///< the robot steers for the point of the way that is so far ahead [m]
  // the outline of the robot, from its middle [m]
  double front = 0.45;
  double side = 0.22;
  double gap = 0.05;  ///< it keeps this far from everything it sees [m]
};

/// Drives the robot along a way: a small version of the dynamic window approach (Fox, Burgard and Thrun, 1997).
///
/// The robot tries out about 40 commands in its head, and looks where each would bring it in a second. Those on which
/// its body would hit something are out. Of the others it takes the one that brings it nearest to a point a little
/// ahead on the way, and turned towards it. So it turns on the spot where there is room, and backs out where there is
/// not. At the end of the way it looks around.
class Follower {
 public:
  explicit Follower(const FollowerConfig& config = {}) : config_(config) {}

  /// The next command. `hits` is what the laser sees now, in the robot's frame. The map is up to a second old, and
  /// somebody may have stepped in front of the robot since.
  Command steer(const std::vector<Point>& way, const Pose& robot, const std::vector<Point>& hits);

 private:
  FollowerConfig config_;
  /// Where the robot began to back off, as long as it does. It takes a run-up of a metre. After a few centimetres
  /// driving on looks good again, and without this it would go to and fro for ever.
  std::optional<Point> backs_off_from_;
};

}  // namespace explorer
