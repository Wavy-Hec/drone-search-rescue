// The SLAM as a ROS 2 node.
#pragma once

#include <message_filters/subscriber.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/message_filter.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <memory>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <string>

#include "lidar_slam/slam.hpp"

namespace lidar_slam {

/// Takes the laser and the odometry, gives the map and the robot's place on it.
///
/// In:   `scan` (sensor_msgs/LaserScan), and from tf the odometry (odom -> base_link) and the mount of the laser.
/// Out:  tf map -> odom, `map` (nav_msgs/OccupancyGrid, latched) and `pose` (with its covariance).
///
/// In tf every frame has one parent, and base_link has the odometry already. So the node publishes the correction
/// map -> odom instead of map -> base_link (REP 105): the odometry stays smooth, and only this transform jumps.
///
/// The parameters are read once, at the start. One that makes no sense stops the node there with an exception.
class LidarSlamNode : public rclcpp::Node {
 public:
  explicit LidarSlamNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

 private:
  void on_scan(const sensor_msgs::msg::LaserScan::ConstSharedPtr& message);
  /// Whether to take a scan: not when a later one has been taken already. Starts a new map when the clock was reset.
  bool in_order(const rclcpp::Time& stamp);
  /// Publish map -> odom so that map -> odom -> base_link comes out at `pose`.
  void publish_correction(const rclcpp::Time& stamp, const Pose& pose, const Pose& odometry);
  void publish_pose(const rclcpp::Time& stamp, const Pose& pose);
  void publish_map();

  SlamConfig config_;
  std::string map_frame_, odom_frame_, base_frame_;
  double max_range_ = 0.0;
  rclcpp::Duration transform_tolerance_{0, 0};
  std::unique_ptr<Slam> slam_;
  std::optional<rclcpp::Time> last_scan_;
  std::size_t published_keyframes_ = 0;

  std::shared_ptr<tf2_ros::Buffer> tf_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  message_filters::Subscriber<sensor_msgs::msg::LaserScan> scans_;
  std::unique_ptr<tf2_ros::MessageFilter<sensor_msgs::msg::LaserScan>> scans_with_odometry_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr map_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_publisher_;
  rclcpp::TimerBase::SharedPtr map_timer_;
};

}  // namespace lidar_slam
