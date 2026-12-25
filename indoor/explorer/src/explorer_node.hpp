// The explorer as a ROS 2 node.
#pragma once

#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <geometry_msgs/msg/twist.hpp>
#include <memory>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/path.hpp>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <std_msgs/msg/bool.hpp>
#include <string>
#include <vector>
#include <visualization_msgs/msg/marker.hpp>

#include "explorer/explorer.hpp"
#include "explorer/follower.hpp"

namespace explorer {

/// Drives a robot through a building it does not know, until nothing is left that it can get to, and back to the start.
///
/// In:   `map` (nav_msgs/OccupancyGrid) and tf map -> base_link, both from any SLAM, and `scan`
///       (sensor_msgs/LaserScan).
/// Out:  `cmd_vel` (geometry_msgs/Twist) and `explored` (std_msgs/Bool, latched): true when the robot is back.
///       For RViz also `plan` (nav_msgs/Path) and `frontiers` (visualization_msgs/Marker).
///
/// It plans once a second, and steers at every scan. When no scan comes for half a second, or nobody says any more
/// where the robot is, it stops the robot.
class ExplorerNode : public rclcpp::Node {
 public:
  explicit ExplorerNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

 private:
  void plan();
  void steer(const sensor_msgs::msg::LaserScan& scan);
  void stop_without_scans();
  void show(const Explorer::Plan& plan);
  /// Empty if nobody has said for two seconds where the robot is: then the SLAM or the odometry has failed.
  std::optional<Pose> robot_on_map() const;

  std::string map_frame_, base_frame_;
  Follower follower_;
  std::unique_ptr<Explorer> explorer_;
  nav_msgs::msg::OccupancyGrid::ConstSharedPtr map_;
  std::vector<Point> way_;
  bool explored_ = false;
  std::optional<rclcpp::Time> last_scan_;

  std::unique_ptr<tf2_ros::Buffer> tf_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr maps_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scans_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr commands_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr explored_publisher_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr plans_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr frontiers_;
  rclcpp::TimerBase::SharedPtr plan_timer_, stop_timer_;
};

}  // namespace explorer
