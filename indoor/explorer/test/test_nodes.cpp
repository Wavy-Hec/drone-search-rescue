// The nodes from the outside: what goes in and out over ROS.
#include <gtest/gtest.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Transform.h>
#include <tf2/utils.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include <algorithm>
#include <chrono>
#include <class_loader/class_loader.hpp>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <rclcpp_components/node_factory.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <stdexcept>
#include <string>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <thread>
#include <utility>
#include <vector>

#include "building.hpp"
#include "detections.hpp"
#include "explorer_node.hpp"
#include "simulated_robot_node.hpp"

using namespace explorer;
using namespace std::chrono_literals;

namespace {

geometry_msgs::msg::TransformStamped transform(const rclcpp::Time& stamp, const std::string& parent,
                                               const std::string& child, double x, double y) {
  geometry_msgs::msg::TransformStamped t;
  t.header.stamp = stamp;
  t.header.frame_id = parent;
  t.child_frame_id = child;
  t.transform.translation.x = x;
  t.transform.translation.y = y;
  t.transform.rotation.w = 1.0;
  return t;
}

rclcpp::Time at(double seconds) { return rclcpp::Time(std::llround(1e9 * seconds), RCL_ROS_TIME); }

/// Where the camera sits on the robot, and how it is turned: in its frame z is ahead, x to the right and y down.
tf2::Transform camera_mount() {
  tf2::Quaternion turned;
  turned.setRPY(-0.5 * M_PI - 0.3, 0.0, -0.5 * M_PI);
  return tf2::Transform(turned, {0.4, 0.0, 0.5});
}

/// What is around the explorer: a SLAM, a laser, a camera with a detector, and wheels that note what they are told.
class Surroundings : public rclcpp::Node {
 public:
  explicit Surroundings(const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
      : rclcpp::Node("surroundings", options), broadcaster_(this), static_(this) {
    const auto latched = rclcpp::QoS(1).reliable().transient_local();
    clock_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::ClockQoS());
    maps_ = create_publisher<nav_msgs::msg::OccupancyGrid>("map", latched);
    scans_ = create_publisher<sensor_msgs::msg::LaserScan>("scan", rclcpp::SensorDataQoS());
    commands_ =
        create_subscription<geometry_msgs::msg::Twist>("cmd_vel", 1, [this](const geometry_msgs::msg::Twist& c) {
          command = c;
          ++commands;
        });
    explored_ = create_subscription<std_msgs::msg::Bool>(
        "explored", latched, [this](const std_msgs::msg::Bool& message) { explored = message.data ? 1 : 0; });
    paths_ = create_publisher<nav_msgs::msg::Path>("path", latched);
    detections = create_publisher<vision_msgs::msg::Detection3DArray>("detections", 10);
    obstacles = create_publisher<sensor_msgs::msg::PointCloud2>("obstacles", 10);
    people_ = create_subscription<vision_msgs::msg::Detection3DArray>(
        "people", latched, [this](const vision_msgs::msg::Detection3DArray& message) { people = message; });
    markers_ = create_subscription<visualization_msgs::msg::MarkerArray>(
        "people_markers", latched, [this](const visualization_msgs::msg::MarkerArray& message) { markers = message; });
    searched_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
        "searched", latched, [this](const nav_msgs::msg::OccupancyGrid& message) { searched = message; });
    geometry_msgs::msg::TransformStamped camera = transform(now(), "base_link", "camera", 0.0, 0.0);
    camera.transform = tf2::toMsg(camera_mount());
    static_.sendTransform({transform(now(), "base_link", "laser", 0.1, 0.0), camera});
  }

  /// Set the clock of the nodes that go by /clock.
  void set_clock(double seconds) {
    rosgraph_msgs::msg::Clock message;
    message.clock = rclcpp::Time(std::llround(1e9 * seconds));
    clock_->publish(message);
  }

  /// A corridor of 10 m x 3 m along x. It is closed at the left end, and at the right one, too, if `closed`.
  void publish_corridor(bool closed, const rclcpp::Time& stamp = at(0.0)) {
    nav_msgs::msg::OccupancyGrid map;
    map.header.stamp = stamp;
    map.header.frame_id = "map";
    map.info.resolution = 0.05F;
    map.info.width = 260;
    map.info.height = 80;
    map.info.origin.position.x = -0.5;
    map.info.origin.position.y = -0.5;
    map.info.origin.orientation.w = 1.0;
    for (int y = 0; y < 80; ++y) {
      for (int x = 0; x < 260; ++x) {
        const bool inside = x > 10 && x < 210 && y > 10 && y < 70, around = x >= 10 && x <= 210 && y >= 10 && y <= 70;
        const bool open = !closed && x == 210;
        map.data.push_back(inside ? 0 : around && !open ? 100 : -1);
      }
    }
    maps_->publish(map);
  }

  /// Where the robot was at every scan, one a second from 90 s on. It belongs to the map with the same stamp.
  void publish_path(const std::vector<Pose>& poses, const rclcpp::Time& stamp) {
    nav_msgs::msg::Path path;
    path.header.stamp = stamp;
    path.header.frame_id = "map";
    for (const Pose& pose : poses) {
      geometry_msgs::msg::PoseStamped at_scan;
      at_scan.header.stamp = at(90.0 + static_cast<double>(path.poses.size()));
      at_scan.pose.position.x = pose.x;
      at_scan.pose.position.y = pose.y;
      at_scan.pose.orientation.z = std::sin(0.5 * pose.yaw);
      at_scan.pose.orientation.w = std::cos(0.5 * pose.yaw);
      path.poses.push_back(at_scan);
    }
    paths_->publish(path);
  }

  /// What the detector says about a picture that was taken with the robot here: these people lie there. It says so in
  /// the frame of the camera.
  void publish_people(double time, const Pose& robot, const std::vector<Pose>& lying) {
    vision_msgs::msg::Detection3DArray picture;
    picture.header.stamp = at(time);
    picture.header.frame_id = "camera";
    for (const Pose& person : lying) {
      const Pose seen = robot.inverse() * person;
      tf2::Quaternion turned;
      turned.setRPY(0.0, 0.0, seen.yaw);
      vision_msgs::msg::BoundingBox3D box;
      tf2::toMsg(camera_mount().inverse() * tf2::Transform(turned, {seen.x, seen.y, 0.15}), box.center);
      box.size.x = 1.7;
      box.size.y = 0.5;
      box.size.z = 0.3;
      picture.detections.push_back(detection(picture.header, "person", 0.7, box));
    }
    detections->publish(picture);
  }

  /// And what the camera itself sees on the floor.
  void publish_obstacles(double time, const Pose& robot, const std::vector<Point>& points) {
    std_msgs::msg::Header header;
    header.stamp = at(time);
    header.frame_id = "base_link";
    obstacles->publish(cloud_of(header, robot.inverse() * points));
  }

  /// Whether somebody listens to the camera.
  bool has_an_audience() const {
    return detections->get_subscription_count() > 0 && obstacles->get_subscription_count() > 0;
  }

  /// `searched` at a place: -1 unknown, 0 free, 100 occupied.
  int searched_at(double x, double y) const {
    const auto& info = searched.info;
    if (searched.data.empty()) return -1;
    const auto column = static_cast<std::size_t>((x - info.origin.position.x) / info.resolution);
    const auto row = static_cast<std::size_t>((y - info.origin.position.y) / info.resolution);
    return searched.data.at(row * info.width + column);
  }

  void publish_robot(double x, double y) { broadcaster_.sendTransform(transform(now(), "map", "base_link", x, y)); }

  /// The laser sees something at `ahead` [m] in front of it, over 1.2 m, or nothing at all.
  void publish_scan(double ahead = std::numeric_limits<double>::infinity()) {
    publish_ranges([&](double angle) {
      const double range = ahead / std::cos(angle);
      return std::cos(angle) > 0.0 && std::abs(range * std::sin(angle)) < 0.6 ? range : kNothing;
    });
  }

  /// The laser sees a wall along its left side.
  void publish_wall(double beside) {
    publish_ranges([&](double angle) { return std::sin(angle) > 0.1 ? beside / std::sin(angle) : kNothing; });
  }

  rclcpp::Publisher<vision_msgs::msg::Detection3DArray>::SharedPtr detections;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr obstacles;
  geometry_msgs::msg::Twist command;
  int commands = 0;
  int explored = -1;
  vision_msgs::msg::Detection3DArray people;
  visualization_msgs::msg::MarkerArray markers;
  nav_msgs::msg::OccupancyGrid searched;

 private:
  static constexpr double kNothing = std::numeric_limits<double>::infinity();

  void publish_ranges(const std::function<double(double angle)>& range) {
    sensor_msgs::msg::LaserScan scan;
    scan.header.stamp = now();
    scan.header.frame_id = "laser";
    scan.angle_min = static_cast<float>(-M_PI);
    scan.angle_increment = static_cast<float>(M_PI / 180.0);
    scan.range_min = 0.05F;
    scan.range_max = 8.0F;
    for (int i = 0; i < 360; ++i) scan.ranges.push_back(static_cast<float>(range((i - 180) * M_PI / 180.0)));
    scans_->publish(scan);
  }

  tf2_ros::TransformBroadcaster broadcaster_;
  tf2_ros::StaticTransformBroadcaster static_;
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr maps_;
  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr scans_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr commands_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr explored_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr paths_;
  rclcpp::Subscription<vision_msgs::msg::Detection3DArray>::SharedPtr people_;
  rclcpp::Subscription<visualization_msgs::msg::MarkerArray>::SharedPtr markers_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr searched_;
};

class NodesTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }

  /// Let the nodes run until something has happened. `every`: what to do ten times a second meanwhile.
  bool wait_for(const std::function<bool()>& condition, std::chrono::milliseconds limit,
                const std::function<void()>& every = {}) {
    const auto begin = std::chrono::steady_clock::now();
    auto next = begin;
    while (std::chrono::steady_clock::now() - begin < limit) {
      if (every && std::chrono::steady_clock::now() >= next) {
        every();
        next += 100ms;
      }
      executor_.spin_some(5ms);
      if (condition()) return true;
      std::this_thread::sleep_for(1ms);
    }
    return condition();
  }

  rclcpp::executors::SingleThreadedExecutor executor_;
};

/// The explorer by a clock that goes on as soon as it has answered to a scan: 0.1 s every time. It plans with every
/// full second. The robot does not move, whatever it is told.
class ExplorerStepTest : public NodesTest {
 protected:
  void start(bool camera) {
    const auto simulated = rclcpp::NodeOptions().append_parameter_override("use_sim_time", true);
    around_ = std::make_shared<Surroundings>(simulated);
    explorer_ =
        std::make_shared<ExplorerNode>(rclcpp::NodeOptions(simulated).append_parameter_override("camera", camera));
    executor_.add_node(explorer_);
    executor_.add_node(around_);
    if (camera) {
      ASSERT_TRUE(wait_for([&] { return around_->has_an_audience(); }, 5s));
    }
  }

  void step(bool slam_works = true) {
    if (HasFatalFailure()) return;
    time_ += 0.1;
    around_->set_clock(time_);
    ASSERT_TRUE(wait_for([&] { return explorer_->now() == at(time_) && around_->now() == at(time_); }, 5s));
    if (slam_works) around_->publish_robot(robot_.x, robot_.y);
    wait_for([] { return false; }, 5ms);
    const int before = around_->commands;
    around_->publish_scan();
    ASSERT_TRUE(wait_for([&] { return around_->commands > before; }, 5s));
  }

  /// Go on until something has happened, but not for longer than this [s].
  bool step_until(const std::function<bool()>& condition, double limit) {
    for (const double end = time_ + limit; time_ < end && !condition();) step();
    return condition();
  }

  std::shared_ptr<Surroundings> around_;
  std::shared_ptr<ExplorerNode> explorer_;
  double time_ = 100.0;
  Pose robot_{2.0, 1.5, 0.0};
};

/// The same with a camera. The robot has come 1 m along the corridor. Five pictures have shown nobody, so it drives on.
class ExplorerWithCameraTest : public ExplorerStepTest {
 protected:
  void SetUp() override {
    start(true);
    for (int i = 0; i < 5; ++i) {
      path_.push_back({1.0 + 0.25 * i, 1.5, 0.0});
      around_->publish_people(90.0 + i, path_.back(), {});
    }
    around_->publish_path(path_, at(99.0));
    around_->publish_corridor(false, at(99.0));
    for (double y = 0.15; y < 2.9; y += 0.1) thing_.emplace_back(2.75, y);
    ASSERT_TRUE(step_until([&] { return around_->command.linear.x > 0.3; }, 3.0));
  }

  bool stops_at_once() {
    return step_until([&] { return around_->command.linear.x <= 0.0; }, 0.5);
  }

  std::vector<Pose> path_;
  std::vector<Point> thing_;  ///< lies across the corridor, just in front of the robot
};

/// The file of a floor plan, or of people on it. It is gone at the end of the test.
class File {
 public:
  File(const std::string& name, const std::string& content) : path(::testing::TempDir() + name) {
    std::ofstream(path, std::ios::binary) << content;
  }
  ~File() { std::remove(path.c_str()); }
  File(const File&) = delete;
  File& operator=(const File&) = delete;

  const std::string path;
};

std::string image_of(const Floor& floor) {
  std::string image = "P5\n" + std::to_string(floor.width) + ' ' + std::to_string(floor.height) + "\n255\n";
  for (int y = floor.height - 1; y >= 0; --y) {
    for (int x = 0; x < floor.width; ++x) {
      image += floor.walls[static_cast<std::size_t>(y * floor.width + x)] ? '\0' : '\xff';
    }
  }
  return image;
}

/// The simulated robot with a camera, and somebody who writes down what it publishes. Somebody sits 2.1 m ahead of it
/// and 0.1 m to its left.
class SimulatedRobotTest : public NodesTest {
 protected:
  void SetUp() override {
    const File floor("floor.pgm", image_of(explorer::testing::building())),
        people("people.txt", "3.6 1.6 90 1.1 0.4 0.88\n");
    robot_ = std::make_shared<SimulatedRobotNode>(rclcpp::NodeOptions()
                                                      .append_parameter_override("floor", floor.path)
                                                      .append_parameter_override("people", people.path)
                                                      .append_parameter_override("start_x", 1.5)
                                                      .append_parameter_override("start_y", 1.5)
                                                      .append_parameter_override("rate", 4.0));
    scan_subscription_ = listener_->create_subscription<sensor_msgs::msg::LaserScan>(
        "scan", rclcpp::SensorDataQoS(),
        [this](const sensor_msgs::msg::LaserScan& scan) { scans_.emplace_back(scan.header.stamp); });
    picture_subscription_ = listener_->create_subscription<vision_msgs::msg::Detection3DArray>(
        "detections", 10, [this](const vision_msgs::msg::Detection3DArray& picture) { pictures_.push_back(picture); });
    cloud_subscription_ = listener_->create_subscription<sensor_msgs::msg::PointCloud2>(
        "obstacles", 10, [this](const sensor_msgs::msg::PointCloud2& cloud) { clouds_.push_back(cloud); });
    executor_.add_node(robot_);
    executor_.add_node(listener_);
  }

  std::shared_ptr<SimulatedRobotNode> robot_;
  std::shared_ptr<rclcpp::Node> listener_ = std::make_shared<rclcpp::Node>("listener");
  tf2_ros::Buffer tf_{listener_->get_clock()};
  tf2_ros::TransformListener tf_listener_{tf_, listener_, false};
  std::vector<rclcpp::Time> scans_;
  std::vector<vision_msgs::msg::Detection3DArray> pictures_;
  std::vector<sensor_msgs::msg::PointCloud2> clouds_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_subscription_;
  rclcpp::Subscription<vision_msgs::msg::Detection3DArray>::SharedPtr picture_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_subscription_;
};

/// The simulated robot, the SLAM from its own package, and the explorer.
class WholeRobotTest : public NodesTest {
 protected:
  /// The robot has a camera if there is a file of people.
  void start(const Floor& floor, const std::string& people = "") {
    const File image("floor.pgm", image_of(floor));
    robot_ = std::make_shared<SimulatedRobotNode>(rclcpp::NodeOptions()
                                                      .append_parameter_override("floor", image.path)
                                                      .append_parameter_override("people", people)
                                                      .append_parameter_override("start_x", 1.5)
                                                      .append_parameter_override("start_y", 1.5)
                                                      .append_parameter_override("rate", 8.0));
    const auto simulated = rclcpp::NodeOptions().append_parameter_override("use_sim_time", true);
    slam_ = factory_->create_node_instance(simulated);
    explorer_ = std::make_shared<ExplorerNode>(
        rclcpp::NodeOptions(simulated).append_parameter_override("camera", !people.empty()));
    around_ = std::make_shared<Surroundings>();  // only listens
    executor_.add_node(robot_);
    executor_.add_node(slam_.get_node_base_interface());
    executor_.add_node(explorer_);
    executor_.add_node(around_);
  }
  void TearDown() override { executor_.remove_node(slam_.get_node_base_interface()); }

  class_loader::ClassLoader library_{"liblidar_slam_component.so"};
  std::shared_ptr<rclcpp_components::NodeFactory> factory_ = library_.createInstance<rclcpp_components::NodeFactory>(
      "rclcpp_components::NodeFactoryTemplate<lidar_slam::LidarSlamNode>");
  std::shared_ptr<SimulatedRobotNode> robot_;
  rclcpp_components::NodeInstanceWrapper slam_;
  std::shared_ptr<ExplorerNode> explorer_;
  std::shared_ptr<Surroundings> around_;
};

}  // namespace

TEST_F(NodesTest, TheExplorerSteersAndStops) {
  const auto explorer = std::make_shared<ExplorerNode>();
  const auto around = std::make_shared<Surroundings>();
  executor_.add_node(explorer);
  executor_.add_node(around);

  // without a map it stands, and says that it is not done
  EXPECT_FALSE(wait_for([&] { return around->command.linear.x > 0.0; }, 1500ms, [&] { around->publish_scan(); }));
  EXPECT_GT(around->commands, 5);
  EXPECT_EQ(around->explored, 0);

  // the corridor is open at its right end: there it goes
  around->publish_corridor(false);
  double ahead = std::numeric_limits<double>::infinity();
  const auto drive = [&] {
    around->publish_robot(2.0, 1.5);
    around->publish_scan(ahead);
  };
  ASSERT_TRUE(wait_for([&] { return around->command.linear.x > 0.4; }, 5s, drive));
  EXPECT_NEAR(around->command.angular.z, 0.0, 0.2);

  // somebody steps in front of it
  ahead = 0.45;
  EXPECT_TRUE(wait_for([&] { return around->command.linear.x <= 0.0; }, 1s, drive));
  ahead = std::numeric_limits<double>::infinity();
  EXPECT_TRUE(wait_for([&] { return around->command.linear.x > 0.4; }, 1s, drive));

  // the laser fails
  EXPECT_TRUE(wait_for([&] { return around->command.linear.x == 0.0; }, 1500ms));
  EXPECT_TRUE(wait_for([&] { return around->command.linear.x > 0.4; }, 2s, drive));

  // the SLAM fails: nobody says any more where the robot is
  EXPECT_TRUE(wait_for([&] { return around->command.linear.x == 0.0; }, 3500ms, [&] { around->publish_scan(); }));

  // the whole corridor is known now: back to the start, and that is where it is
  around->publish_corridor(true);
  EXPECT_TRUE(wait_for([&] { return around->explored == 1; }, 5s, drive));
  EXPECT_TRUE(wait_for([&] { return around->command.linear.x == 0.0 && around->command.angular.z == 0.0; }, 1s, drive));

  // all of that without a camera
  for (const std::string topic : {"detections", "obstacles", "path"}) EXPECT_EQ(explorer->count_subscribers(topic), 0U);
  for (const std::string topic : {"people", "people_markers", "searched"}) {
    EXPECT_EQ(explorer->count_publishers(topic), 0U) << topic;
  }
}

TEST_F(ExplorerStepTest, WhenTheSlamIsBackItWaitsForItsNextPlan) {
  start(false);
  around_->publish_corridor(false);
  for (int i = 0; i < 25; ++i) step();
  EXPECT_GT(around_->command.linear.x, 0.4);
  for (int i = 0; i < 40; ++i) step(false);
  EXPECT_EQ(around_->command.linear.x, 0.0);
  for (int i = 0; i < 4; ++i) {  // until 106.9 s
    step();
    EXPECT_EQ(around_->command.linear.x, 0.0) << time_;
  }
  for (int i = 0; i < 3; ++i) step();
  EXPECT_GT(around_->command.linear.x, 0.4);
}

TEST_F(ExplorerStepTest, PutsPeopleOnTheMapAndMovesThemWithIt) {
  start(true);
  around_->publish_corridor(false, at(98.0));  // without its path it is of no use
  for (int i = 0; i < 12; ++i) step();
  EXPECT_EQ(around_->explored, 0);
  EXPECT_TRUE(around_->searched.data.empty());

  // The robot has come along the corridor, with a picture between any two scans. Somebody lies ahead. Somebody else
  // lies behind them, and the robot has always been far away from there.
  const Pose person{5.0, 1.5, 0.5 * M_PI}, other{8.0, 1.5, 0.5 * M_PI};
  std::vector<Pose> path;
  for (int i = 0; i < 9; ++i) path.push_back({1.0 + 0.25 * i, 1.5, 0.0});
  for (int i = 0; i < 8; ++i) {
    const std::vector<Pose> both = {person, other}, one = {person};
    around_->publish_people(90.5 + i, {1.125 + 0.25 * i, 1.5, 0.0}, i < 2 ? one : both);
  }
  around_->publish_path(path, at(99.0));
  around_->publish_corridor(false, at(99.0));
  ASSERT_TRUE(step_until([&] { return around_->people.detections.size() == 2; }, 3.0));
  EXPECT_EQ(around_->people.header.frame_id, "map");
  const auto place = [&](std::size_t i) {
    const auto& centre = around_->people.detections.at(i).bbox.center.position;
    return Point(centre.x, centre.y);
  };
  const auto sure = [&](std::size_t i) {
    const auto& hypothesis = around_->people.detections.at(i).results.at(0).hypothesis;
    EXPECT_EQ(hypothesis.class_id, "person");
    return hypothesis.score;
  };
  EXPECT_LT((place(0) - Point(5.0, 1.5)).norm(), 0.15);
  EXPECT_GT(sure(0), 0.99);
  EXPECT_LT((place(1) - Point(8.0, 1.5)).norm(), 0.15);
  EXPECT_GT(sure(1), 0.5);
  EXPECT_LT(sure(1), 0.99);

  // the same for RViz: first a marker that takes the old ones away
  ASSERT_TRUE(step_until([&] { return around_->markers.markers.size() == 3; }, 1.0));
  EXPECT_EQ(around_->markers.markers[0].action, visualization_msgs::msg::Marker::DELETEALL);
  EXPECT_EQ(around_->markers.markers[1].type, visualization_msgs::msg::Marker::CYLINDER);
  EXPECT_NEAR(around_->markers.markers[1].pose.position.x, 5.0, 0.15);
  EXPECT_EQ(around_->markers.markers[1].color.a, 1.0F);
  EXPECT_LT(around_->markers.markers[2].color.a, 0.5F);
  EXPECT_EQ(around_->searched_at(3.5, 1.5), 0);
  EXPECT_EQ(around_->searched_at(5.0, 1.5), 100);  // nobody walks over people
  EXPECT_EQ(around_->searched_at(9.5, 1.5), -1);   // the map knows it, but the camera has not looked there well enough

  // The SLAM closes a loop: it was somewhere else. The new path is of no use before its map has come.
  for (Pose& pose : path) pose.x += 0.5;
  around_->publish_path(path, at(100.0));
  for (int i = 0; i < 12; ++i) step();
  EXPECT_LT((place(0) - Point(5.0, 1.5)).norm(), 0.15);
  around_->publish_corridor(false, at(100.0));
  EXPECT_TRUE(step_until([&] { return (place(0) - Point(5.5, 1.5)).norm() < 0.15; }, 2.0)) << place(0).x();
}

TEST_F(ExplorerWithCameraTest, StopsAtOnceForWhatLiesOnTheFloor) {
  // tf does not reach this picture yet
  around_->publish_obstacles(time_ + 0.05, robot_, thing_);
  EXPECT_TRUE(stops_at_once());
}

TEST_F(ExplorerWithCameraTest, IsNotStoppedByWhatOnlyLooksLikeAPerson) {
  // The detector takes something for a person, but the camera shows nothing on the floor there.
  around_->publish_people(time_ + 0.05, robot_, {{2.9, 1.5, 0.5 * M_PI}});
  EXPECT_FALSE(step_until([&] { return around_->command.linear.x < 0.3; }, 2.0));
}

TEST_F(ExplorerWithCameraTest, KnowsPicturesThatThePathHasNotReachedYet) {
  // The path ends at 94 s, and only tf says where the robot was later.
  for (int i = 0; i < 3; ++i) {
    robot_.x += 0.3;
    for (int k = 0; k < 3; ++k) step();
    around_->publish_obstacles(time_, robot_, {{4.75, 1.5}});
    around_->publish_people(time_, robot_, {});
  }
  EXPECT_TRUE(step_until([&] { return around_->searched_at(4.75, 1.5) == 100; }, 1.5));
}

TEST_F(ExplorerWithCameraTest, KnowsWhereItWasInAPictureThatComesLate) {
  const Pose now = std::exchange(robot_, {1.5, 1.5, 0.0});
  for (int i = 0; i < 3; ++i) step();
  const double taken = time_;
  const Pose then = std::exchange(robot_, now);
  for (int i = 0; i < 3; ++i) step();
  EXPECT_GT(around_->command.linear.x, 0.3);
  around_->publish_obstacles(taken, then, thing_);
  EXPECT_TRUE(stops_at_once());
}

TEST_F(ExplorerWithCameraTest, KeepsAwayFromWhatOnlyTheCameraSees) {
  // pictures from three places are enough for the plan
  for (const std::size_t i : {2U, 3U, 4U}) around_->publish_obstacles(90.0 + static_cast<double>(i), path_[i], thing_);
  EXPECT_TRUE(step_until([&] { return around_->searched_at(2.75, 1.5) == 100; }, 3.0));
  for (int i = 0; i < 12; ++i) step();  // until it has forgotten the pictures themselves
  for (int i = 0; i < 12; ++i) {
    step();
    EXPECT_LE(around_->command.linear.x, 0.0) << time_;
  }
}

TEST_F(ExplorerStepTest, GoesOnAfterMessagesThatMakeNoSense) {
  start(true);
  around_->publish_path({{1.5, 1.5, 0.0}, {2.0, 1.5, 0.0}}, at(99.0));
  around_->publish_corridor(false, at(99.0));
  vision_msgs::msg::Detection3DArray picture;
  picture.header.frame_id = "nowhere";
  picture.detections.push_back(detection(picture.header, "person", 0.7, vision_msgs::msg::BoundingBox3D()));
  around_->detections->publish(picture);
  sensor_msgs::msg::PointCloud2 cloud = cloud_of(picture.header, {{1.0, 0.0}});
  around_->obstacles->publish(cloud);
  cloud.header.frame_id = "base_link";
  cloud.fields.clear();
  around_->obstacles->publish(cloud);
  for (int i = 0; i < 12; ++i) step();
  EXPECT_GT(around_->command.linear.x, 0.3);  // near its start there is nobody
}

TEST_F(NodesTest, ARobotWithLegsStepsAwayFromAWall) {
  const auto explorer =
      std::make_shared<ExplorerNode>(rclcpp::NodeOptions().append_parameter_override("sideways", 0.2));
  const auto around = std::make_shared<Surroundings>();
  executor_.add_node(explorer);
  executor_.add_node(around);
  around->publish_corridor(false);
  EXPECT_TRUE(wait_for([&] { return around->command.linear.y < -0.1; }, 5s,
                       [&] {
                         around->publish_robot(2.0, 1.5);
                         around->publish_wall(0.23);  // 1 cm beside its outline
                       }));
}

TEST_F(NodesTest, TheRobotStopsWhenTheExplorerIsStopped) {
  const auto context = std::make_shared<rclcpp::Context>();  // so that only the explorer gets the Ctrl+C
  context->init(0, nullptr);
  const auto explorer = std::make_shared<ExplorerNode>(rclcpp::NodeOptions().context(context));
  rclcpp::ExecutorOptions options;
  options.context = context;
  rclcpp::executors::SingleThreadedExecutor its_own(options);
  its_own.add_node(explorer);
  const auto around = std::make_shared<Surroundings>();
  executor_.add_node(around);
  around->publish_corridor(false);
  ASSERT_TRUE(wait_for([&] { return around->command.linear.x > 0.4; }, 5s,
                       [&] {
                         around->publish_robot(2.0, 1.5);
                         around->publish_scan();
                         its_own.spin_some(50ms);
                       }));
  context->shutdown("Ctrl+C");
  EXPECT_TRUE(wait_for([&] { return around->command.linear.x == 0.0; }, 1s));
}

TEST_F(NodesTest, TheExplorerRefusesARobotThatCannotMove) {
  for (const std::string name : {"speed", "turn_rate", "front", "side", "narrow", "room", "camera_wide"}) {
    EXPECT_THROW(ExplorerNode(rclcpp::NodeOptions().append_parameter_override(name, 0.0)), std::invalid_argument)
        << name;
  }
  EXPECT_THROW(ExplorerNode(rclcpp::NodeOptions().append_parameter_override("sideways", -0.1)), std::invalid_argument);
  // it keeps away from everything, so it does not fit where there is hardly more room than its sides need
  const auto start_with = [](double side, double narrow) {
    ExplorerNode(
        rclcpp::NodeOptions().append_parameter_override("side", side).append_parameter_override("narrow", narrow));
  };
  EXPECT_NO_THROW(start_with(0.36, 0.42));
  EXPECT_THROW(start_with(0.36, 0.41), std::invalid_argument);
}

TEST_F(SimulatedRobotTest, TakesAPictureWithEverySecondScan) {
  ASSERT_TRUE(wait_for([&] { return pictures_.size() > 5 && clouds_.size() > 5 && scans_.size() > 11; }, 10s));
  for (std::size_t i = 0; i < 5; ++i) {
    const rclcpp::Time taken(pictures_[i].header.stamp);
    EXPECT_NE(std::find(scans_.begin(), scans_.end(), taken), scans_.end()) << i;
    EXPECT_NEAR((rclcpp::Time(pictures_[i + 1].header.stamp) - taken).seconds(), 0.2, 1e-6) << i;
    EXPECT_EQ(pictures_[i].header.frame_id, "base_link");
    ASSERT_FALSE(pictures_[i].detections.empty()) << i;
    EXPECT_EQ(pictures_[i].detections[0].results.at(0).hypothesis.class_id, "person");
    EXPECT_NEAR(pictures_[i].detections[0].bbox.size.x, 1.0, 0.1) << i;

    const auto cloud =
        std::find_if(clouds_.begin(), clouds_.end(), [&](const auto& c) { return c.header == pictures_[i].header; });
    ASSERT_NE(cloud, clouds_.end()) << i;
    const std::vector<Point> points = obstacles_in(*cloud, tf2::Transform::getIdentity());
    const auto near_them = [](const Point& p) { return (p - Point(2.1, 0.1)).norm() < 1.0; };
    EXPECT_GT(std::count_if(points.begin(), points.end(), near_them), 20) << i;
    EXPECT_FALSE(std::all_of(points.begin(), points.end(), near_them)) << i;  // the walls are in the depth image, too
  }
}

TEST_F(SimulatedRobotTest, ItsPicturesFitTheirStampsAlsoWhileItTurns) {
  const auto wheels = listener_->create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 1);
  geometry_msgs::msg::Twist turn;
  turn.angular.z = 0.6;
  ASSERT_TRUE(wait_for([&] { return robot_->robot().pose().yaw > 0.4; }, 10s, [&] { wheels->publish(turn); }));
  double farthest = 0.0;  // that it had turned in a picture
  for (const auto& picture : pictures_) {
    const auto odometry = tf_.lookupTransform("odom", "base_link", tf2_ros::fromMsg(picture.header.stamp)).transform;
    const Pose then{odometry.translation.x, odometry.translation.y, tf2::getYaw(odometry.rotation)};
    if (then.yaw > 0.35) continue;  // the camera does not see all of them any more
    farthest = std::max(farthest, then.yaw);
    ASSERT_FALSE(picture.detections.empty());  // it may also take a thing for a person, but they come first
    const auto& place = picture.detections[0].bbox.center.position;
    const Point camera(0.4, 0.0);
    const Point seen = Point(place.x, place.y) - camera, really = then.inverse() * Point(2.1, 0.1) - camera;
    // the direction is exact, but not how far away they seem to be
    EXPECT_NEAR(std::atan2(seen.y(), seen.x()), std::atan2(really.y(), really.x()), 0.03) << then.yaw;
    EXPECT_NEAR(seen.norm(), really.norm(), 0.5) << then.yaw;
  }
  EXPECT_GT(farthest, 0.2);
}

TEST_F(SimulatedRobotTest, ShowsWhereThePeopleReallyAre) {
  ASSERT_TRUE(wait_for([&] { return scans_.size() > 3; }, 10s));
  visualization_msgs::msg::MarkerArray people;
  const auto late = listener_->create_subscription<visualization_msgs::msg::MarkerArray>(
      "real_people", rclcpp::QoS(1).transient_local(),
      [&](const visualization_msgs::msg::MarkerArray& message) { people = message; });
  ASSERT_TRUE(wait_for([&] { return people.markers.size() == 1; }, 5s));
  const auto& box = people.markers[0];
  EXPECT_EQ(box.header.frame_id, "floor");
  EXPECT_NEAR(box.scale.x, 1.1, 1e-6);
  geometry_msgs::msg::Pose on_map;  // the map of the SLAM begins where the robot starts
  tf2::doTransform(box.pose, on_map, tf_.lookupTransform("map", "floor", tf2::TimePointZero));
  EXPECT_NEAR(on_map.position.x, 2.1, 1e-6);
  EXPECT_NEAR(on_map.position.y, 0.1, 1e-6);
}

TEST_F(WholeRobotTest, ExploresABuilding) {
  start(explorer::testing::building());
  EXPECT_TRUE(wait_for([&] { return around_->explored == 1; }, 60s));
  EXPECT_GT(robot_->robot().driven(), 25.0);
  EXPECT_EQ(robot_->robot().bumps(), 0);
  EXPECT_NEAR(robot_->robot().pose().x, 1.5, 0.5);
  EXPECT_NEAR(robot_->robot().pose().y, 1.5, 0.5);
}

TEST_F(WholeRobotTest, FindsSomebodyInTheOtherRoom) {
  const File people("people.txt", "5.3 4.0 0 1.1 0.4 0.88\n");  // in the corner behind the door
  start(explorer::testing::two_rooms(), people.path);
  const Pose person{5.3, 4.0, 0.0};
  std::vector<Point> body;
  for (double x = -0.55; x < 0.56; x += 0.1) {
    for (const double y : {-0.2, 0.0, 0.2}) body.push_back(person * Point(x, y));
  }
  double least = 1e9;  // room between the robot and them [m]
  EXPECT_TRUE(wait_for(
      [&] {
        least = std::min(least, room(robot_->robot().pose().inverse() * body, Body()));
        return around_->explored == 1;
      },
      60s));
  EXPECT_EQ(robot_->robot().bumps(), 0);
  EXPECT_GT(least, 0.0);

  const Point on_map = Pose{1.5, 1.5, 0.0}.inverse() * Point(person.x, person.y);
  const auto& found = around_->people.detections;
  EXPECT_EQ(std::count_if(found.begin(), found.end(),
                          [&](const auto& somebody) {
                            const auto& place = somebody.bbox.center.position;
                            return somebody.results.at(0).hypothesis.score > 0.99 &&
                                   (Point(place.x, place.y) - on_map).norm() < 0.5;
                          }),
            1);
}
