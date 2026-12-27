// The SLAM as a ROS 2 node.
#pragma once

#include <tf2_ros/buffer.h>
#include <tf2_ros/message_filter.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <memory>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/path.hpp>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <string>
#include <vector>

#include "lidar_slam/turning_laser_slam.hpp"

namespace lidar_slam {

/// Takes the laser and the odometry, gives the map and the robot's place on it.
///
/// In:   `scan` (sensor_msgs/LaserScan), and from tf the odometry (odom -> base_link) and the mount of the laser.
/// Out:  tf map -> odom, `map` (nav_msgs/OccupancyGrid, latched), `pose` (with its covariance) and `path`
///       (nav_msgs/Path, latched).
///
/// `path` comes with every `map` and has the same stamp. It is where the robot was at every scan so far, as the SLAM
/// knows it now: closing a loop also corrects the way behind it. Every pose has the stamp of its scan.
///
/// A scan is stamped with the time of its first ray, and `time_increment` says how long the laser needs from one ray to
/// the next. Unless that is 0, the node waits for the odometry at the last ray, to straighten the scan.
///
/// In tf every frame has one parent, and base_link has the odometry already. So the node publishes the correction
/// map -> odom instead of map -> base_link (REP 105): the odometry stays smooth, and only this transform jumps. When a
/// loop closes, it can jump by a metre, and the next `map` shows the building corrected.
///
/// The parameters are read once, at the start. One that makes no sense stops the node there with an exception.
class LidarSlamNode : public rclcpp::Node {
 public:
  explicit LidarSlamNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

 private:
  /// A scan has come. It has to wait for the odometry at its last ray.
  void on_scan(const sensor_msgs::msg::LaserScan& message);
  /// The odometry has come, too.
  void on_scan_with_odometry(const sensor_msgs::msg::LaserScan::ConstSharedPtr& message);
  /// Whether to take a scan: not when a later one has been taken already. Starts a new map when the clock was reset.
  bool in_order(const rclcpp::Time& stamp);
  /// Publish map -> odom so that map -> odom -> base_link comes out at `pose`.
  void publish_correction(const rclcpp::Time& stamp, const Pose& pose, const Pose& odometry);
  void publish_pose(const rclcpp::Time& stamp, const Pose& pose);
  /// The map and the path, if there is something new on the map.
  void publish_map();

  SlamConfig config_;
  std::string map_frame_, odom_frame_, base_frame_;
  double max_range_ = 0.0;
  rclcpp::Duration transform_tolerance_{0, 0};
  std::unique_ptr<TurningLaserSlam> slam_;
  std::vector<rclcpp::Time> scan_stamps_;  ///< of all scans the SLAM has taken in: one for each pose of its path
  std::optional<rclcpp::Time> last_received_, last_scan_;  ///< stamps of the last scan that came, and that was taken
  int stamped_at_the_end_ = 0;  ///< scans that seem to be stamped at their last ray, minus the others; 10 at most
  std::size_t published_keyframes_ = 0;

  std::shared_ptr<tf2_ros::Buffer> tf_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scans_;
  std::unique_ptr<tf2_ros::MessageFilter<sensor_msgs::msg::LaserScan>> waiting_scans_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr map_publisher_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_publisher_;
  rclcpp::TimerBase::SharedPtr map_timer_;
};

}  // namespace lidar_slam
