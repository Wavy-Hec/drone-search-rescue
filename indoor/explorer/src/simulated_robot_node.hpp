// The simulated robot as a ROS 2 node.
#pragma once

#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include <geometry_msgs/msg/twist.hpp>
#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>

#include "simulated_robot.hpp"

namespace explorer {

/// In:   `cmd_vel` (geometry_msgs/Twist). It stops when no command comes for half a second.
/// Out:  /clock, `scan`, tf odom -> base_link and base_link -> laser.
///
/// The parameter `rate` says how many times faster than a clock on the wall it runs. The other nodes need use_sim_time.
class SimulatedRobotNode : public rclcpp::Node {
 public:
  explicit SimulatedRobotNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

  const SimulatedRobot& robot() const { return *robot_; }

 private:
  void step();

  static constexpr double kBegin = 100.0;  ///< [s]; not 0, because that means "the latest" to tf

  SimulationConfig config_;
  std::unique_ptr<SimulatedRobot> robot_;
  Command command_;
  double time_ = kBegin, last_command_ = 0.0;  ///< [s]
  int bumps_ = 0;
  tf2_ros::TransformBroadcaster broadcaster_;
  tf2_ros::StaticTransformBroadcaster static_broadcaster_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr commands_;
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_;
  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr scans_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace explorer
