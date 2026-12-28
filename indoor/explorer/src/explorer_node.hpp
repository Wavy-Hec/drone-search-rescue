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
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/header.hpp>
#include <string>
#include <vision_msgs/msg/detection3_d_array.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "album.hpp"
#include "explorer/navigator.hpp"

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
///
/// With the parameter `camera` it also looks for people, and is not done before the camera has looked everywhere:
///
/// In:   `detections` (vision_msgs/Detection3DArray): whom a detector has found in a picture. One message for every
///       picture, also when it shows nobody: an empty array is what says "nobody here". The stamp is when the picture
///       was taken. The boxes can be in any frame that tf knows, for example that of the camera.
///       `obstacles` (sensor_msgs/PointCloud2 with x, y and z as float32): points of all that stands or lies on the
///       floor in that picture, without the floor itself. It has the same stamp. Not every camera measures depth, so it
///       may be missing.
///       `path` (nav_msgs/Path) from LidarSlamNode: where the robot was at every scan. It has the stamp of its map.
/// Out:  `people` (vision_msgs/Detection3DArray, latched): everybody it has found, on the map. Also those it is not
///       sure about yet: it is from a score of 0.99 on.
///       For RViz also `people_markers` (visualization_msgs/MarkerArray) and `searched` (nav_msgs/OccupancyGrid): the
///       map, but free only where the camera has looked well enough.
class ExplorerNode : public rclcpp::Node {
 public:
  explicit ExplorerNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

 private:
  void use_camera();
  /// A map has come, or a path. With a camera the node needs both, and they have to belong together.
  void take_next_map();
  void take_people(const vision_msgs::msg::Detection3DArray& picture);
  void take_obstacles(const sensor_msgs::msg::PointCloud2& cloud);
  void plan();
  void steer(const sensor_msgs::msg::LaserScan& scan);
  void stop_without_scans();
  void show(const Explorer::Plan& plan);
  void show(const Searched& searched);
  /// Empty if nobody has said for two seconds where the robot is: then the SLAM or the odometry has failed.
  std::optional<Pose> robot_on_map() const;
  /// Where it was then. Empty if tf does not reach that far, yet or any more.
  std::optional<Pose> robot_at(const rclcpp::Time& time) const;
  /// From the frame of a message to that of the robot, when it was sent. The newest one if tf does not reach that far.
  tf2::Transform to_robot(const std_msgs::msg::Header& header) const;

  std::string map_frame_, base_frame_, person_class_;
  bool has_camera_ = false;
  std::unique_ptr<Navigator> navigator_;
  nav_msgs::msg::OccupancyGrid::ConstSharedPtr map_, next_map_;
  nav_msgs::msg::Path::ConstSharedPtr path_, next_path_;
  Album album_;
  bool has_plan_ = false;  ///< not if nobody could say where the robot was when it should have planned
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
  // only with a camera
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr paths_;
  rclcpp::Subscription<vision_msgs::msg::Detection3DArray>::SharedPtr detections_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr obstacles_;
  rclcpp::Publisher<vision_msgs::msg::Detection3DArray>::SharedPtr people_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr people_markers_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr searched_;
  rclcpp::TimerBase::SharedPtr plan_timer_, stop_timer_;
};

}  // namespace explorer
