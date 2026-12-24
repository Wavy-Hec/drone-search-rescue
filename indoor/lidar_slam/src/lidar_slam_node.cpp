#include "lidar_slam/lidar_slam_node.hpp"

#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Transform.h>
#include <tf2/utils.h>
#include <tf2_ros/create_timer_ros.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <stdexcept>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

namespace lidar_slam {
namespace {

Pose to_pose(const geometry_msgs::msg::Transform& t) {
  return {t.translation.x, t.translation.y, tf2::getYaw(t.rotation)};
}

geometry_msgs::msg::Quaternion to_quaternion(double yaw) {
  tf2::Quaternion q;
  q.setRPY(0.0, 0.0, yaw);
  return tf2::toMsg(q);
}

/// The hits of a scan in the robot's frame. It takes the whole transform of the laser, not only its yaw, because a
/// laser may be mounted upside down.
Scan to_scan(const sensor_msgs::msg::LaserScan& message, const tf2::Transform& mount, double max_range) {
  Scan scan;
  scan.sensor = {mount.getOrigin().x(), mount.getOrigin().y()};
  scan.hits.reserve(message.ranges.size());
  const double farthest = std::min(max_range, static_cast<double>(message.range_max));
  for (std::size_t i = 0; i < message.ranges.size(); ++i) {
    const double range = message.ranges[i];
    if (!(range >= message.range_min && range <= farthest)) continue;  // also drops inf and NaN
    const double angle = message.angle_min + static_cast<double>(i) * message.angle_increment;
    if (!std::isfinite(angle)) continue;
    const tf2::Vector3 p = mount * tf2::Vector3(range * std::cos(angle), range * std::sin(angle), 0.0);
    scan.hits.emplace_back(p.x(), p.y());
  }
  return scan;
}

}  // namespace

LidarSlamNode::LidarSlamNode(const rclcpp::NodeOptions& options) : rclcpp::Node("lidar_slam", options) {
  // read-only, so that `ros2 param set` fails instead of doing nothing
  rcl_interfaces::msg::ParameterDescriptor fixed;
  fixed.read_only = true;
  const auto text = [&](const char* name, const char* value) {
    return declare_parameter<std::string>(name, value, fixed);
  };
  const auto number = [&](const char* name, double value) { return declare_parameter<double>(name, value, fixed); };

  map_frame_ = text("map_frame", "map");
  odom_frame_ = text("odom_frame", "odom");
  base_frame_ = text("base_frame", "base_link");
  max_range_ = number("max_range", 12.0);  // [m]
  // The correction is dated this far ahead [s]. That has to be longer than the time between two scans, or whoever asks
  // for the pose "now" finds none.
  transform_tolerance_ = rclcpp::Duration::from_seconds(number("transform_tolerance", 0.3));
  const double map_period = number("map_period", 1.0);  // [s]
  if (!(map_period > 0.0)) throw std::invalid_argument("map_period must be positive");

  config_.resolution = number("resolution", config_.resolution);
  config_.map_size = number("map_size", config_.map_size);
  config_.keyframe_distance = number("keyframe_distance", config_.keyframe_distance);
  config_.keyframe_yaw = number("keyframe_yaw", config_.keyframe_yaw);
  config_.odometry_error = number("odometry_error", config_.odometry_error);
  config_.odometry_error_yaw = number("odometry_error_yaw", config_.odometry_error_yaw);
  config_.matcher.min_overlap = number("min_overlap", config_.matcher.min_overlap);
  slam_ = std::make_unique<Slam>(config_);

  // latched: a node that starts later still gets the last map
  map_publisher_ = create_publisher<nav_msgs::msg::OccupancyGrid>("map", rclcpp::QoS(1).reliable().transient_local());
  pose_publisher_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("pose", 10);
  map_timer_ =
      rclcpp::create_timer(this, get_clock(), std::chrono::duration<double>(map_period), [this] { publish_map(); });

  tf_ = std::make_shared<tf2_ros::Buffer>(get_clock());
  tf_->setCreateTimerInterface(
      std::make_shared<tf2_ros::CreateTimerROS>(get_node_base_interface(), get_node_timers_interface()));
  // `false`: no thread of its own. The filter below would call on_scan() from it when tf catches up with a scan, while
  // the map timer reads the same map from the thread of the executor.
  tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_, this, false);
  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(this);

  // a scan often arrives before the odometry of the same moment: the filter holds it back until tf has both
  scans_.subscribe(this, "scan", rclcpp::SensorDataQoS().get_rmw_qos_profile());
  scans_with_odometry_ = std::make_unique<tf2_ros::MessageFilter<sensor_msgs::msg::LaserScan>>(
      scans_, *tf_, odom_frame_, 20, get_node_logging_interface(), get_node_clock_interface(),
      std::chrono::milliseconds(500));
  scans_with_odometry_->registerCallback(&LidarSlamNode::on_scan, this);
}

bool LidarSlamNode::in_order(const rclcpp::Time& stamp) {
  if (last_scan_ && stamp <= *last_scan_) {
    // the filter can let waiting scans through in the wrong order: the robot has moved on, leave the older ones out
    if (*last_scan_ - stamp < rclcpp::Duration::from_seconds(1.0)) return false;
    RCLCPP_WARN(get_logger(), "the clock jumped back: starting a new map");  // a recording that is played again
    slam_ = std::make_unique<Slam>(config_);
    published_keyframes_ = 0;
  }
  last_scan_ = stamp;
  return true;
}

void LidarSlamNode::on_scan(const sensor_msgs::msg::LaserScan::ConstSharedPtr& message) {
  const auto stamp = tf2_ros::fromMsg(message->header.stamp);
  Pose odometry;
  tf2::Transform mount;
  try {
    odometry = to_pose(tf_->lookupTransform(odom_frame_, base_frame_, stamp).transform);
    tf2::fromMsg(tf_->lookupTransform(base_frame_, message->header.frame_id, stamp).transform, mount);
  } catch (const tf2::TransformException& e) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "scan skipped: %s", e.what());
    return;
  }
  if (!in_order(message->header.stamp)) return;

  const Scan scan = to_scan(*message, mount, max_range_);
  const std::size_t refused = slam_->refused();
  const Pose pose = slam_->process(scan, odometry);
  if (slam_->refused() > refused) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                         "going by the odometry: the scan has too few points (%zu) or does not fit the map; "
                         "%zu of %zu scans left out so far",
                         scan.hits.size(), slam_->refused(), slam_->scans());
  }

  publish_correction(message->header.stamp, pose, odometry);
  publish_pose(message->header.stamp, pose);
  if (published_keyframes_ == 0) publish_map();  // the first map at once, the others when the timer says so
}

void LidarSlamNode::publish_correction(const rclcpp::Time& stamp, const Pose& pose, const Pose& odometry) {
  const Pose correction = pose * odometry.inverse();
  geometry_msgs::msg::TransformStamped message;
  message.header.stamp = stamp + transform_tolerance_;
  message.header.frame_id = map_frame_;
  message.child_frame_id = odom_frame_;
  message.transform.translation.x = correction.x;
  message.transform.translation.y = correction.y;
  message.transform.rotation = to_quaternion(correction.yaw);
  tf_broadcaster_->sendTransform(message);
}

void LidarSlamNode::publish_pose(const rclcpp::Time& stamp, const Pose& pose) {
  geometry_msgs::msg::PoseWithCovarianceStamped message;
  message.header.stamp = stamp;
  message.header.frame_id = map_frame_;
  message.pose.pose.position.x = pose.x;
  message.pose.pose.position.y = pose.y;
  message.pose.pose.orientation = to_quaternion(pose.yaw);
  // ROS orders the 6 x 6 covariance x, y, z, roll, pitch, yaw
  constexpr std::size_t kRow[] = {0, 1, 5};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) message.pose.covariance[6 * kRow[r] + kRow[c]] = slam_->covariance()(r, c);
  }
  pose_publisher_->publish(message);
}

void LidarSlamNode::publish_map() {
  if (!slam_->map() || slam_->keyframes() == published_keyframes_) return;  // nothing new on it
  published_keyframes_ = slam_->keyframes();
  const OccupancyGrid& map = *slam_->map();
  auto message = std::make_unique<nav_msgs::msg::OccupancyGrid>();
  message->header.stamp = now();
  message->header.frame_id = map_frame_;
  message->info.map_load_time = message->header.stamp;
  message->info.resolution = static_cast<float>(map.resolution());
  message->info.width = static_cast<std::uint32_t>(map.width());
  message->info.height = static_cast<std::uint32_t>(map.height());
  message->info.origin.position.x = map.origin().x();
  message->info.origin.position.y = map.origin().y();
  message->info.origin.orientation.w = 1.0;
  message->data = map.to_message();
  map_publisher_->publish(std::move(message));
}

}  // namespace lidar_slam

RCLCPP_COMPONENTS_REGISTER_NODE(lidar_slam::LidarSlamNode)
