// The simulated robot as a ROS 2 node.
#pragma once

#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include <geometry_msgs/msg/twist.hpp>
#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <string>
#include <vision_msgs/msg/detection3_d_array.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "simulated_camera.hpp"
#include "simulated_robot.hpp"

namespace explorer {

/// In:   `cmd_vel` (geometry_msgs/Twist). It stops when no command comes for half a second.
/// Out:  /clock, `scan`, tf odom -> base_link and base_link -> laser.
///
/// The parameter `rate` says how many times faster than a clock on the wall it runs. The other nodes need use_sim_time.
///
/// With the parameter `people`, a file of indoor/scripts/make_floor.py, it has a camera and takes a picture with every
/// second scan:
///
/// Out:  `detections` (vision_msgs/Detection3DArray) and `obstacles` (sensor_msgs/PointCloud2), with the stamp of that
///       scan. And only to compare, `real_people` (visualization_msgs/MarkerArray, latched): where they really are, in
///       the frame `floor` of the true floor plan.
class SimulatedRobotNode : public rclcpp::Node {
 public:
  explicit SimulatedRobotNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

  const SimulatedRobot& robot() const { return *robot_; }

 private:
  void use_camera(const Floor& floor, const std::string& people, const Pose& start, unsigned seed);
  void step();
  /// `robot`: from where it was taken.
  void take_picture(const rclcpp::Time& time, const Pose& robot);

  static constexpr double kBegin = 100.0;  ///< [s]; not 0, because that means "the latest" to tf

  SimulationConfig config_;
  std::unique_ptr<SimulatedRobot> robot_;
  std::unique_ptr<SimulatedCamera> camera_;  ///< nullptr without people
  Command command_;
  double time_ = kBegin, last_command_ = 0.0;  ///< [s]
  int steps_ = 0;
  int bumps_ = 0;
  tf2_ros::TransformBroadcaster broadcaster_;
  tf2_ros::StaticTransformBroadcaster static_broadcaster_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr commands_;
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_;
  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr scans_;
  // only with people
  rclcpp::Publisher<vision_msgs::msg::Detection3DArray>::SharedPtr detections_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr obstacles_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr real_people_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace explorer
