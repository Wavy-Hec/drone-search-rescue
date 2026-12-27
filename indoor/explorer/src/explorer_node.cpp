#include "explorer_node.hpp"

#include <tf2/exceptions.h>
#include <tf2/utils.h>

#include <chrono>
#include <cmath>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <stdexcept>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

namespace explorer {

using namespace std::chrono_literals;

ExplorerNode::ExplorerNode(const rclcpp::NodeOptions& options) : rclcpp::Node("explorer", options) {
  // the parameters are read once, here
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
  map_frame_ = text("map_frame", "map");
  base_frame_ = text("base_frame", "base_link");
  // the robot: how fast it may be, and how far it reaches from its middle
  Body robot;
  robot.speed = positive("speed", robot.speed);                                   // [m/s]
  robot.turn_rate = positive("turn_rate", robot.turn_rate);                       // [rad/s]
  robot.front = positive("front", robot.front);                                   // [m]
  robot.side = positive("side", robot.side);                                      // [m]
  robot.sideways = declare_parameter<double>("sideways", robot.sideways, fixed);  // [m/s], 0 for one on wheels
  if (!(robot.sideways >= 0.0)) throw std::invalid_argument("sideways must not be negative");
  follower_ = Follower(robot);
  ExplorerConfig config;
  config.narrow = positive("narrow", config.narrow);   // [m]
  config.room = positive("room", config.room);         // [m]
  if (!(config.narrow >= robot.side + 0.06 - 1e-9)) {  // see ExplorerConfig
    throw std::invalid_argument("narrow must be at least 0.06 m more than side");
  }
  explorer_ = std::make_unique<Explorer>(config);

  const auto latched = rclcpp::QoS(1).reliable().transient_local();
  commands_ = create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 1);
  // whoever stops this node with Ctrl+C stops the robot, too
  get_node_base_interface()->get_context()->add_pre_shutdown_callback([commands = std::weak_ptr(commands_)] {
    if (const auto publisher = commands.lock()) publisher->publish(geometry_msgs::msg::Twist());
  });
  explored_publisher_ = create_publisher<std_msgs::msg::Bool>("explored", latched);
  explored_publisher_->publish(std_msgs::msg::Bool().set__data(false));
  plans_ = create_publisher<nav_msgs::msg::Path>("plan", 1);
  frontiers_ = create_publisher<visualization_msgs::msg::Marker>("frontiers", 1);

  tf_ = std::make_unique<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_, this, false);
  maps_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
      "map", latched, [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr map) { map_ = std::move(map); });
  scans_ = create_subscription<sensor_msgs::msg::LaserScan>(
      "scan", rclcpp::SensorDataQoS(), [this](const sensor_msgs::msg::LaserScan& scan) { steer(scan); });
  plan_timer_ = rclcpp::create_timer(this, get_clock(), 1s, [this] { plan(); });
  stop_timer_ = rclcpp::create_timer(this, get_clock(), 500ms, [this] { stop_without_scans(); });
}

std::optional<Pose> ExplorerNode::robot_on_map() const {
  try {
    const auto newest = tf_->lookupTransform(map_frame_, base_frame_, tf2::TimePointZero);
    if (now() - rclcpp::Time(newest.header.stamp) > rclcpp::Duration(2s)) return std::nullopt;
    const auto& t = newest.transform;
    return Pose{t.translation.x, t.translation.y, tf2::getYaw(t.rotation)};
  } catch (const tf2::TransformException&) {
    return std::nullopt;
  }
}

void ExplorerNode::plan() {
  const std::optional<Pose> robot = robot_on_map();
  if (!map_ || !robot) {
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000, "waiting for a map and for the robot's place on it");
    way_.clear();
    return;
  }
  const auto& info = map_->info;
  const GridMap map{info.resolution, static_cast<int>(info.width), static_cast<int>(info.height),
                    Point(info.origin.position.x, info.origin.position.y), map_->data};
  const Explorer::Plan plan = explorer_->plan(map, *robot, now().seconds());
  way_ = plan.way;
  show(plan);

  const bool back = plan.explored && plan.way.empty();
  if (back != explored_) {
    explored_publisher_->publish(std_msgs::msg::Bool().set__data(back));
    if (back) {
      RCLCPP_INFO(get_logger(),
                  "nothing is left that the robot can get to, and it is back at the start; places given up on: %zu",
                  plan.given_up.size());
    }
  }
  explored_ = back;
}

void ExplorerNode::steer(const sensor_msgs::msg::LaserScan& scan) {
  last_scan_ = now();
  const std::optional<Pose> robot = robot_on_map();
  geometry_msgs::msg::Twist message;  // of zeros: stop
  tf2::Transform mount;
  try {
    tf2::fromMsg(tf_->lookupTransform(base_frame_, scan.header.frame_id, tf2::TimePointZero).transform, mount);
  } catch (const tf2::TransformException& e) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "not driving: %s", e.what());
    commands_->publish(message);
    return;
  }
  std::vector<Point> hits;
  for (std::size_t i = 0; i < scan.ranges.size(); ++i) {
    const double range = scan.ranges[i], angle = scan.angle_min + static_cast<double>(i) * scan.angle_increment;
    if (!(range >= scan.range_min && range <= scan.range_max)) continue;  // also drops inf and NaN
    const tf2::Vector3 p = mount * tf2::Vector3(range * std::cos(angle), range * std::sin(angle), 0.0);
    hits.emplace_back(p.x(), p.y());
  }
  if (robot) {
    const Command command = follower_.steer(way_, *robot, hits);
    message.linear.x = command.forward;
    message.linear.y = command.left;
    message.angular.z = command.turn;
  }
  commands_->publish(message);
}

void ExplorerNode::stop_without_scans() {
  if (last_scan_ && now() - *last_scan_ < rclcpp::Duration(500ms)) return;
  commands_->publish(geometry_msgs::msg::Twist());
  if (last_scan_) RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "no scans any more: the robot has to stand");
}

void ExplorerNode::show(const Explorer::Plan& plan) {
  nav_msgs::msg::Path path;
  path.header.stamp = now();
  path.header.frame_id = map_frame_;
  for (const Point& p : plan.way) {
    geometry_msgs::msg::PoseStamped pose;
    pose.header = path.header;
    pose.pose.position.x = p.x();
    pose.pose.position.y = p.y();
    path.poses.push_back(pose);
  }
  plans_->publish(path);

  visualization_msgs::msg::Marker marker;
  marker.header = path.header;
  marker.type = visualization_msgs::msg::Marker::POINTS;
  marker.pose.orientation.w = 1.0;
  marker.scale.x = marker.scale.y = 0.1;
  marker.color.g = marker.color.a = 0.7F;
  for (const std::vector<Point>& frontier : plan.frontiers) {
    for (const Point& p : frontier) {
      geometry_msgs::msg::Point point;
      point.x = p.x();
      point.y = p.y();
      marker.points.push_back(point);
    }
  }
  if (marker.points.empty()) marker.action = visualization_msgs::msg::Marker::DELETE;
  frontiers_->publish(marker);
}

}  // namespace explorer

RCLCPP_COMPONENTS_REGISTER_NODE(explorer::ExplorerNode)
