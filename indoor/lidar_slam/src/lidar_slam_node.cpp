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
#include <utility>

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

/// How long after the first ray of the list the last one was measured [s]: 0 for a laser that measures all at once.
double turn_of(const sensor_msgs::msg::LaserScan& scan) {
  if (scan.ranges.empty() || !std::isfinite(scan.time_increment)) return 0.0;
  return static_cast<double>(scan.time_increment) * static_cast<double>(scan.ranges.size() - 1);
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
    scan.when.push_back(static_cast<double>(i) / std::max(1.0, static_cast<double>(message.ranges.size()) - 1.0));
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
  const auto positive = [&](const char* name, double value) {
    value = declare_parameter<double>(name, value, fixed);
    if (!(value > 0.0)) throw std::invalid_argument(std::string(name) + " must be positive");
    return value;
  };
  const auto not_negative = [&](const char* name, double value) {
    value = declare_parameter<double>(name, value, fixed);
    if (!(value >= 0.0)) throw std::invalid_argument(std::string(name) + " must not be negative");
    return value;
  };

  map_frame_ = text("map_frame", "map");
  odom_frame_ = text("odom_frame", "odom");
  base_frame_ = text("base_frame", "base_link");
  max_range_ = positive("max_range", 12.0);  // [m]
  // The correction is dated this far ahead [s]. That has to be longer than the time between two scans, or whoever asks
  // for the pose "now" finds none.
  transform_tolerance_ = rclcpp::Duration::from_seconds(not_negative("transform_tolerance", 0.3));
  const double map_period = positive("map_period", 1.0);  // [s]

  config_.resolution = positive("resolution", config_.resolution);
  config_.map_size = positive("map_size", config_.map_size);
  config_.keyframe_distance = not_negative("keyframe_distance", config_.keyframe_distance);
  config_.keyframe_yaw = not_negative("keyframe_yaw", config_.keyframe_yaw);
  config_.odometry_error = not_negative("odometry_error", config_.odometry_error);
  config_.odometry_error_yaw = not_negative("odometry_error_yaw", config_.odometry_error_yaw);
  config_.matcher.min_overlap = not_negative("min_overlap", config_.matcher.min_overlap);
  if (config_.matcher.min_overlap > 1.0) throw std::invalid_argument("min_overlap must be at most 1");
  config_.reach = std::max(config_.reach, max_range_ + 1.0);  // all that the laser sees, wherever it sits on the robot
  slam_ = std::make_unique<TurningLaserSlam>(config_);

  const auto latched = rclcpp::QoS(1).reliable().transient_local();  // a node that starts later still gets the last map
  map_publisher_ = create_publisher<nav_msgs::msg::OccupancyGrid>("map", latched);
  path_publisher_ = create_publisher<nav_msgs::msg::Path>("path", latched);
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
  waiting_scans_ = std::make_unique<tf2_ros::MessageFilter<sensor_msgs::msg::LaserScan>>(
      *tf_, odom_frame_, 20, get_node_logging_interface(), get_node_clock_interface(), std::chrono::milliseconds(500));
  waiting_scans_->registerCallback(&LidarSlamNode::on_scan_with_odometry, this);
  scans_ = create_subscription<sensor_msgs::msg::LaserScan>(
      "scan", rclcpp::SensorDataQoS(), [this](const sensor_msgs::msg::LaserScan& scan) { on_scan(scan); });
}

bool LidarSlamNode::in_order(const rclcpp::Time& stamp) {
  if (last_scan_ && stamp <= *last_scan_) {
    // the filter can let waiting scans through in the wrong order: the robot has moved on, leave the older ones out
    if (*last_scan_ - stamp < rclcpp::Duration::from_seconds(1.0)) return false;
    RCLCPP_WARN(get_logger(), "the clock jumped back: starting a new map");  // a recording that is played again
    slam_ = std::make_unique<TurningLaserSlam>(config_);
    scan_stamps_.clear();
    published_keyframes_ = 0;
  }
  last_scan_ = stamp;
  return true;
}

void LidarSlamNode::on_scan(const sensor_msgs::msg::LaserScan& message) {
  const auto scan = std::make_shared<sensor_msgs::msg::LaserScan>(message);
  const rclcpp::Time stamp(message.header.stamp);
  const auto before = std::exchange(last_received_, stamp);

  // Some drivers get time_increment wrong, now and then or always. But a scan cannot take much longer than the time
  // until the next one. The very first scan cannot be checked like that, so it is left out.
  if (!before && turn_of(message) != 0.0) return;
  const double period = before ? (stamp - *before).seconds() : 0.0;
  if (period > 0.0 && std::abs(turn_of(message)) > 1.5 * period) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                         "by its time_increment the laser needs %.2f s for a scan, but this one came %.2f s after the "
                         "last: not correcting it for the motion of the robot",
                         turn_of(message), period);
    scan->time_increment = 0.0F;
  }
  const double turn = turn_of(*scan);

  // The stamp should be that of the first ray. But no scan arrives before its last ray was measured. If they seem to,
  // the driver stamps them when they are complete. The clock of a simulation is too coarse to tell.
  if (turn > 0.0 && !get_clock()->ros_time_is_active()) {
    const bool at_the_end = std::abs((now() - stamp).seconds()) < 0.5 * turn;
    stamped_at_the_end_ = std::clamp(stamped_at_the_end_ + (at_the_end ? 1 : -1), -10, 10);
  }
  if (stamped_at_the_end_ > 0) {
    RCLCPP_INFO_ONCE(get_logger(), "the driver of the laser stamps the scans at their end: taking that into account");
  } else {
    // the filter waits for the odometry at the stamp, but it is needed until the last ray: so stamp the scan with that
    scan->header.stamp = stamp + rclcpp::Duration::from_seconds(std::max(0.0, turn));
  }
  waiting_scans_->add(scan);
}

void LidarSlamNode::on_scan_with_odometry(const sensor_msgs::msg::LaserScan::ConstSharedPtr& message) {
  const double turn = turn_of(*message);
  const rclcpp::Time complete(message->header.stamp);  // on_scan() saw to that
  const rclcpp::Time first_ray = complete - rclcpp::Duration::from_seconds(std::max(0.0, turn));
  const auto odometry_at = [&](const rclcpp::Time& time) {
    return to_pose(tf_->lookupTransform(odom_frame_, base_frame_, tf2_ros::fromRclcpp(time)).transform);
  };
  Pose odometry, odometry_after;
  tf2::Transform mount;
  try {
    odometry = odometry_at(first_ray);
    odometry_after = odometry_at(first_ray + rclcpp::Duration::from_seconds(turn));
    const auto time = tf2_ros::fromRclcpp(first_ray);
    tf2::fromMsg(tf_->lookupTransform(base_frame_, message->header.frame_id, time).transform, mount);
  } catch (const tf2::TransformException& e) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "scan skipped: %s", e.what());
    return;
  }
  if (!in_order(first_ray)) return;

  const Scan scan = to_scan(*message, mount, max_range_);
  const std::size_t refused = slam_->best().refused();
  const Pose pose = slam_->process(scan, odometry, odometry_after);
  scan_stamps_.push_back(first_ray);
  if (slam_->best().refused() > refused) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                         "going by the odometry: the scan has too few points (%zu) or does not fit the map; "
                         "%zu of %zu scans left out so far",
                         scan.hits.size(), slam_->best().refused(), slam_->best().scans());
  }

  if (slam_->backwards()) {
    RCLCPP_INFO_ONCE(get_logger(), "the driver of the laser lists the rays backwards: taking that into account");
  }

  publish_correction(complete, pose, odometry);
  publish_pose(first_ray, pose);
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
    for (int c = 0; c < 3; ++c) message.pose.covariance[6 * kRow[r] + kRow[c]] = slam_->best().covariance()(r, c);
  }
  pose_publisher_->publish(message);
}

void LidarSlamNode::publish_map() {
  const Slam& slam = slam_->best();
  if (!slam.map() || slam.keyframes() == published_keyframes_) return;  // nothing new on it
  published_keyframes_ = slam.keyframes();
  const OccupancyGrid& map = *slam.map();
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

  nav_msgs::msg::Path path;
  path.header = message->header;
  for (const Pose& pose : slam.path()) {
    geometry_msgs::msg::PoseStamped at_scan;
    at_scan.header.stamp = scan_stamps_[path.poses.size()];
    at_scan.header.frame_id = map_frame_;
    at_scan.pose.position.x = pose.x;
    at_scan.pose.position.y = pose.y;
    at_scan.pose.orientation = to_quaternion(pose.yaw);
    path.poses.push_back(at_scan);
  }
  map_publisher_->publish(std::move(message));
  path_publisher_->publish(path);
}

}  // namespace lidar_slam

RCLCPP_COMPONENTS_REGISTER_NODE(lidar_slam::LidarSlamNode)
