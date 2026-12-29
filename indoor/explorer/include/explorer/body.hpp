// The body of the robot: how large it is, how fast it can move, and how much room it has.
#pragma once

#include <vector>

#include "lidar_slam/geometry.hpp"

namespace explorer {

using lidar_slam::Point;
using lidar_slam::Pose;

/// What geometry_msgs/Twist tells a robot.
struct Command {
  double forward = 0.0;  ///< [m/s]
  double turn = 0.0;     ///< to the left [rad/s]
  double left = 0.0;     ///< a step sideways [m/s]

  bool stands() const { return forward == 0.0 && turn == 0.0 && left == 0.0; }
};

struct Body {
  double speed = 0.5;      ///< [m/s]
  double turn_rate = 1.0;  ///< [rad/s]
  double sideways = 0.0;   ///< one with legs can also step sideways, so fast [m/s]
  // the outline, from the middle of the robot [m]
  double front = 0.45;
  double side = 0.22;
};

/// Where the robot is after moving like this for some time, seen from where it is now.
Pose after(const Command& command, double time);

/// How far a point is from the outline [m], along x or y, whichever is more. Below 0 it is inside.
double away(const Point& p, const Body& body);

/// How far the nearest of these points is from the outline [m].
double room(const std::vector<Point>& points, const Body& body);

/// Whether a movement keeps this gap [m] to every point. `now` is where the robot sees them, and `then` where it will.
/// What is nearer already must not get any nearer, up to `noise` [m]. That holds for every single point: something
/// inside the outline is no reason to touch something else.
bool keeps_away(const std::vector<Point>& now, const std::vector<Point>& then, const Body& body, double gap,
                double noise = 0.0);

}  // namespace explorer
