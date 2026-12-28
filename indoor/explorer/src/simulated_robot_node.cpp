#include "simulated_robot_node.hpp"

#include <chrono>
#include <cmath>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <stdexcept>
#include <vector>

#include "detections.hpp"

namespace explorer {
namespace {

constexpr int kPictureEvery = 2;  // scans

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

/// Grey boxes, as large as the people.
visualization_msgs::msg::MarkerArray boxes(const std::vector<Somebody>& people) {
  visualization_msgs::msg::MarkerArray boxes;
  for (const Somebody& person : people) {
    visualization_msgs::msg::Marker box;
    box.header.frame_id = "floor";
    box.id = static_cast<int>(boxes.markers.size());
    box.type = visualization_msgs::msg::Marker::CUBE;
    box.pose.position.x = person.pose.x;
    box.pose.position.y = person.pose.y;
    box.pose.position.z = 0.5 * person.height;
    box.pose.orientation.z = std::sin(0.5 * person.pose.yaw);
    box.pose.orientation.w = std::cos(0.5 * person.pose.yaw);
    box.scale.x = person.length;
    box.scale.y = person.width;
    box.scale.z = person.height;
    box.color.r = box.color.g = box.color.b = box.color.a = 0.6F;
    boxes.markers.push_back(box);
  }
  return boxes;
}

}  // namespace

SimulatedRobotNode::SimulatedRobotNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("simulated_robot", options), broadcaster_(this), static_broadcaster_(this) {
  const std::string floor = declare_parameter<std::string>("floor", "");    // a PGM image with a pixel for every 10 cm
  const std::string people = declare_parameter<std::string>("people", "");  // who is there. "": it has no camera
  const Pose start{declare_parameter<double>("start_x", 1.25), declare_parameter<double>("start_y", 1.25), 0.0};  // [m]
  const auto seed = static_cast<unsigned>(declare_parameter<int>("seed", 0));
  const double rate = declare_parameter<double>("rate", 1.0);
  if (!(rate > 0.0)) throw std::invalid_argument("rate must be positive");
  robot_ = std::make_unique<SimulatedRobot>(read_floor(floor, 0.1), start, seed, config_);
  if (!people.empty()) use_camera(read_floor(floor, 0.1), people, start, seed);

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

void SimulatedRobotNode::use_camera(const Floor& floor, const std::string& people, const Pose& start, unsigned seed) {
  const std::vector<Somebody> everybody = read_people(people);
  camera_ = std::make_unique<SimulatedCamera>(floor, everybody, seed);
  detections_ = create_publisher<vision_msgs::msg::Detection3DArray>("detections", 10);
  obstacles_ = create_publisher<sensor_msgs::msg::PointCloud2>("obstacles", 10);
  real_people_ = create_publisher<visualization_msgs::msg::MarkerArray>("real_people",
                                                                        rclcpp::QoS(1).reliable().transient_local());
  real_people_->publish(boxes(everybody));
  static_broadcaster_.sendTransform(transform(time_, "map", "floor", start.inverse()));  // the map begins at the start
}

void SimulatedRobotNode::step() {
  if (time_ - last_command_ > 0.5) command_ = {};
  const double begin = time_;
  const Pose before = robot_->pose();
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
  if (camera_ && steps_++ % kPictureEvery == 0) take_picture(stamp(begin), before);
}

void SimulatedRobotNode::take_picture(const rclcpp::Time& time, const Pose& robot) {
  const Shot shot = camera_->look(robot);
  vision_msgs::msg::Detection3DArray picture;  // also of nobody
  picture.header.stamp = time;
  picture.header.frame_id = "base_link";
  for (const Sighting& person : shot.people) {
    picture.detections.push_back(detection(picture.header, "person", person.score, box_around(person.points)));
  }
  detections_->publish(picture);
  obstacles_->publish(cloud_of(picture.header, shot.obstacles));
}

}  // namespace explorer

RCLCPP_COMPONENTS_REGISTER_NODE(explorer::SimulatedRobotNode)
