#include "simulated_robot_node.hpp"

#include <chrono>
#include <cmath>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <stdexcept>
#include <string>

namespace explorer {
namespace {

rclcpp::Time stamp(double seconds) { return rclcpp::Time(static_cast<std::int64_t>(std::llround(1e9 * seconds))); }

geometry_msgs::msg::TransformStamped transform(double time, const std::string& parent, const std::string& child,
                                               const Pose& pose) {
  geometry_msgs::msg::TransformStamped t;
  t.header.stamp = stamp(time);
  t.header.frame_id = parent;
  t.child_frame_id = child;
  t.transform.translation.x = pose.x;
  t.transform.translation.y = pose.y;
  t.transform.rotation.z = std::sin(0.5 * pose.yaw);
  t.transform.rotation.w = std::cos(0.5 * pose.yaw);
  return t;
}

}  // namespace

SimulatedRobotNode::SimulatedRobotNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("simulated_robot", options), broadcaster_(this), static_broadcaster_(this) {
  const std::string floor = declare_parameter<std::string>("floor", "");  // a PGM image with a pixel for every 10 cm
  const Pose start{declare_parameter<double>("start_x", 1.25), declare_parameter<double>("start_y", 1.25), 0.0};  // [m]
  const auto seed = static_cast<unsigned>(declare_parameter<int>("seed", 0));
  const double rate = declare_parameter<double>("rate", 1.0);
  if (!(rate > 0.0)) throw std::invalid_argument("rate must be positive");
  robot_ = std::make_unique<SimulatedRobot>(read_floor(floor, 0.1), start, seed, config_);

  clock_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::ClockQoS());
  scans_ = create_publisher<sensor_msgs::msg::LaserScan>("scan", rclcpp::SensorDataQoS());
  commands_ = create_subscription<geometry_msgs::msg::Twist>("cmd_vel", 1, [this](const geometry_msgs::msg::Twist& c) {
    command_ = {c.linear.x, c.angular.z};
    last_command_ = time_;
  });
  static_broadcaster_.sendTransform(
      transform(time_, "base_link", "laser", {config_.laser.x(), config_.laser.y(), 0.0}));
  timer_ = create_wall_timer(std::chrono::duration<double>(config_.step / rate), [this] { step(); });
}

void SimulatedRobotNode::step() {
  if (time_ - last_command_ > 0.5) command_ = {};
  const double begin = time_;
  // the first scan also needs the odometry at its first ray
  if (begin == kBegin) broadcaster_.sendTransform(transform(begin, "odom", "base_link", robot_->odometry()));
  robot_->drive(command_);
  time_ += config_.step;
  if (robot_->bumps() > bumps_) RCLCPP_WARN(get_logger(), "the robot has run into a wall");
  bumps_ = robot_->bumps();

  rosgraph_msgs::msg::Clock clock;
  clock.clock = stamp(time_);
  clock_->publish(clock);
  broadcaster_.sendTransform(transform(time_, "odom", "base_link", robot_->odometry()));

  sensor_msgs::msg::LaserScan scan;  // stamped with its first ray; the last one is measured at the end of the step
  scan.header.stamp = stamp(begin);
  scan.header.frame_id = "laser";
  scan.angle_min = static_cast<float>(-M_PI);
  scan.angle_increment = static_cast<float>(2.0 * M_PI / config_.rays);
  scan.angle_max = scan.angle_min + static_cast<float>(config_.rays - 1) * scan.angle_increment;
  scan.time_increment = static_cast<float>(config_.step / (config_.rays - 1));
  scan.scan_time = static_cast<float>(config_.step);
  scan.range_min = 0.05F;
  scan.range_max = static_cast<float>(config_.range + 0.1);
  scan.ranges.assign(robot_->ranges().begin(), robot_->ranges().end());
  scans_->publish(scan);
}

}  // namespace explorer

RCLCPP_COMPONENTS_REGISTER_NODE(explorer::SimulatedRobotNode)
