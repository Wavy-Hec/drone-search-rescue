#include "explorer_node.hpp"

#include <tf2/exceptions.h>
#include <tf2/utils.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <stdexcept>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <utility>

#include "detections.hpp"

namespace explorer {
namespace {

// whoever starts later still gets the last message
const rclcpp::QoS kLatched = rclcpp::QoS(1).reliable().transient_local();
constexpr std::size_t kSilent = 50;  // after so many scans without a picture something is wrong with the detector

Pose to_pose(const geometry_msgs::msg::Transform& t) {
  return {t.translation.x, t.translation.y, tf2::getYaw(t.rotation)};
}

}  // namespace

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
  NavigatorConfig config;
  // the robot: how fast it may be, and how far it reaches from its middle
  Body& robot = config.body;
  robot.speed = positive("speed", robot.speed);                                   // [m/s]
  robot.turn_rate = positive("turn_rate", robot.turn_rate);                       // [rad/s]
  robot.front = positive("front", robot.front);                                   // [m]
  robot.side = positive("side", robot.side);                                      // [m]
  robot.sideways = declare_parameter<double>("sideways", robot.sideways, fixed);  // [m/s], 0 for one on wheels
  if (!(robot.sideways >= 0.0)) throw std::invalid_argument("sideways must not be negative");
  double& narrow = config.explorer.narrow;
  narrow = positive("narrow", narrow);                            // [m]
  config.explorer.room = positive("room", config.explorer.room);  // [m]
  if (!(narrow >= robot.side + 0.06 - 1e-9)) {                    // see ExplorerConfig
    throw std::invalid_argument("narrow must be at least 0.06 m more than side");
  }
  // the camera it looks for people with, if it has one
  Camera camera;
  camera.mount.x = declare_parameter<double>("camera_ahead", camera.mount.x, fixed);  // of the robot's middle [m]
  camera.wide = positive("camera_wide", camera.wide);                                 // the angle it sees [rad]
  person_class_ = text("person_class", "person");                                     // as the detector calls them
  has_camera_ = declare_parameter<bool>("camera", false, fixed);
  if (has_camera_) config.camera = camera;
  navigator_ = std::make_unique<Navigator>(config);

  commands_ = create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 1);
  // whoever stops this node with Ctrl+C stops the robot, too
  get_node_base_interface()->get_context()->add_pre_shutdown_callback([commands = std::weak_ptr(commands_)] {
    if (const auto publisher = commands.lock()) publisher->publish(geometry_msgs::msg::Twist());
  });
  explored_publisher_ = create_publisher<std_msgs::msg::Bool>("explored", kLatched);
  explored_publisher_->publish(std_msgs::msg::Bool().set__data(false));
  plans_ = create_publisher<nav_msgs::msg::Path>("plan", 1);
  frontiers_ = create_publisher<visualization_msgs::msg::Marker>("frontiers", 1);

  tf_ = std::make_unique<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_, this, false);
  if (has_camera_) use_camera();
  const auto take_map = [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr map) {
    next_map_ = std::move(map);
    take_next_map();
  };
  maps_ = create_subscription<nav_msgs::msg::OccupancyGrid>("map", kLatched, take_map);
  scans_ = create_subscription<sensor_msgs::msg::LaserScan>(
      "scan", rclcpp::SensorDataQoS(), [this](const sensor_msgs::msg::LaserScan& scan) { steer(scan); });
  plan_timer_ = rclcpp::create_timer(this, get_clock(), 1s, [this] { plan(); });
  stop_timer_ = rclcpp::create_timer(this, get_clock(), 500ms, [this] { stop_without_scans(); });
}

void ExplorerNode::use_camera() {
  people_ = create_publisher<vision_msgs::msg::Detection3DArray>("people", kLatched);
  people_markers_ = create_publisher<visualization_msgs::msg::MarkerArray>("people_markers", kLatched);
  searched_ = create_publisher<nav_msgs::msg::OccupancyGrid>("searched", kLatched);
  const auto take_path = [this](nav_msgs::msg::Path::ConstSharedPtr path) {
    next_path_ = std::move(path);
    take_next_map();
  };
  paths_ = create_subscription<nav_msgs::msg::Path>("path", kLatched, take_path);
  // best effort, because that gets on with every publisher, and enough of them for the time that a plan takes
  const auto pictures = rclcpp::QoS(50).best_effort();
  detections_ = create_subscription<vision_msgs::msg::Detection3DArray>(
      "detections", pictures, [this](const vision_msgs::msg::Detection3DArray& picture) { take_people(picture); });
  obstacles_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      "obstacles", pictures, [this](const sensor_msgs::msg::PointCloud2& cloud) { take_obstacles(cloud); });
}

void ExplorerNode::take_next_map() {
  // When the SLAM closes a loop both change. On a new map, people seen from an old path would be in the wrong places.
  if (has_camera_ && !(next_map_ && next_path_ && next_map_->header.stamp == next_path_->header.stamp)) return;
  map_ = next_map_;
  path_ = next_path_;
}

std::optional<Pose> ExplorerNode::robot_on_map() const {
  try {
    const auto newest = tf_->lookupTransform(map_frame_, base_frame_, tf2::TimePointZero);
    if (now() - rclcpp::Time(newest.header.stamp) > rclcpp::Duration(2s)) return std::nullopt;
    return to_pose(newest.transform);
  } catch (const tf2::TransformException&) {
    return std::nullopt;
  }
}

tf2::Transform ExplorerNode::to_robot(const std_msgs::msg::Header& header) const {
  geometry_msgs::msg::TransformStamped found;
  try {
    found = tf_->lookupTransform(base_frame_, header.frame_id, tf2_ros::fromMsg(header.stamp));
  } catch (const tf2::TransformException&) {
    found = tf_->lookupTransform(base_frame_, header.frame_id, tf2::TimePointZero);
  }
  tf2::Transform transform;
  tf2::fromMsg(found.transform, transform);
  return transform;
}

void ExplorerNode::take_people(const vision_msgs::msg::Detection3DArray& picture) {
  try {
    std::vector<Sighting> people;
    if (!picture.detections.empty()) people = people_in(picture, person_class_, to_robot(picture.header));
    album_.add_people(picture.header.stamp, people);
  } catch (const std::runtime_error& e) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "cannot use what the detector says: %s", e.what());
  }
}

void ExplorerNode::take_obstacles(const sensor_msgs::msg::PointCloud2& cloud) {
  try {
    const std::vector<Point> obstacles = obstacles_in(cloud, to_robot(cloud.header));
    album_.add_obstacles(cloud.header.stamp, obstacles);
    // They are in the robot's way at once, before the next plan knows about them.
    std::optional<Pose> robot = robot_at(cloud.header.stamp);
    if (!robot) robot = robot_on_map();  // tf does not reach that far yet: the newest pose has to do
    if (robot) navigator_->notice(obstacles, *robot, now().seconds());
  } catch (const std::runtime_error& e) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "cannot use the obstacles: %s", e.what());
  }
}

std::optional<Pose> ExplorerNode::robot_at(const rclcpp::Time& time) const {
  try {
    return to_pose(tf_->lookupTransform(map_frame_, base_frame_, tf2_ros::fromRclcpp(time)).transform);
  } catch (const tf2::TransformException&) {
    return std::nullopt;
  }
}

void ExplorerNode::plan() {
  const std::optional<Pose> robot = robot_on_map();
  has_plan_ = map_ && robot;
  if (!has_plan_) {
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000, "waiting for a map%s and for the robot's place on it",
                         has_camera_ ? ", for its path" : "");
    return;
  }
  const auto& info = map_->info;
  const GridMap map{info.resolution, static_cast<int>(info.width), static_cast<int>(info.height),
                    Point(info.origin.position.x, info.origin.position.y), map_->data};
  if (has_camera_) {
    const std::vector<Picture> pictures =
        album_.on(*path_, [this](const rclcpp::Time& time) { return robot_at(time); });
    if ((pictures.empty() ? 0 : pictures.back().scan) + kSilent < path_->poses.size()) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                           "no `detections` for some time: the robot goes only where its camera has looked");
    }
    navigator_->make_plan(map, *robot, now().seconds(), poses_of(*path_), pictures);
    show(navigator_->searched());
  } else {
    navigator_->make_plan(map, *robot, now().seconds());
  }
  show(navigator_->plan());

  const bool back = navigator_->finished();
  if (back != explored_) {
    explored_publisher_->publish(std_msgs::msg::Bool().set__data(back));
    if (back) {
      const std::vector<Person>& people = navigator_->searched().people;
      const auto sure = std::count_if(people.begin(), people.end(), [](const Person& person) { return person.sure(); });
      RCLCPP_INFO(get_logger(),
                  "nothing is left that the robot can get to, and it is back at the start; places given up on: %zu%s",
                  navigator_->plan().given_up.size(),
                  has_camera_ ? ("; people found: " + std::to_string(sure)).c_str() : "");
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
  if (robot && has_plan_) {
    const Command command = navigator_->steer(*robot, std::move(hits), now().seconds());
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

void ExplorerNode::show(const Searched& searched) {
  vision_msgs::msg::Detection3DArray people;
  people.header.stamp = now();
  people.header.frame_id = map_frame_;
  visualization_msgs::msg::MarkerArray markers;
  markers.markers.resize(1);
  markers.markers[0].header = people.header;
  markers.markers[0].action = visualization_msgs::msg::Marker::DELETEALL;
  for (const Person& person : searched.people) {
    vision_msgs::msg::BoundingBox3D box;  // its size stays 0: only the place is known
    box.center.position.x = person.place.x();
    box.center.position.y = person.place.y();
    people.detections.push_back(detection(people.header, person_class_, 1.0 / (1.0 + std::exp(-person.evidence)), box));

    visualization_msgs::msg::Marker disc;
    disc.header = people.header;
    disc.id = static_cast<int>(markers.markers.size());
    disc.type = visualization_msgs::msg::Marker::CYLINDER;
    disc.pose = box.center;
    disc.pose.position.z = 1.0;  // over all that lies there, to be seen from above
    disc.scale.x = disc.scale.y = 0.6;
    disc.scale.z = 0.05;
    disc.color.r = 0.9F;
    disc.color.a = person.sure() ? 1.0F : 0.35F;
    markers.markers.push_back(disc);
  }
  people_->publish(people);
  people_markers_->publish(markers);

  nav_msgs::msg::OccupancyGrid grid;
  grid.header = people.header;
  grid.info.map_load_time = people.header.stamp;
  grid.info.resolution = static_cast<float>(searched.map.resolution);
  grid.info.width = static_cast<std::uint32_t>(searched.map.width);
  grid.info.height = static_cast<std::uint32_t>(searched.map.height);
  grid.info.origin.position.x = searched.map.origin.x();
  grid.info.origin.position.y = searched.map.origin.y();
  grid.data = searched.map.cells;
  searched_->publish(grid);
}

}  // namespace explorer

RCLCPP_COMPONENTS_REGISTER_NODE(explorer::ExplorerNode)
