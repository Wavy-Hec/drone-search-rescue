// The nodes from the outside: what goes in and out over ROS.
#include <gtest/gtest.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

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
#include <thread>
#include <utility>

#include "building.hpp"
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

/// What is around the explorer: a SLAM, a laser, and wheels that note what they are told.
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
    static_.sendTransform(transform(now(), "base_link", "laser", 0.1, 0.0));
  }

  /// Set the clock of the nodes that go by /clock.
  void set_clock(double seconds) {
    rosgraph_msgs::msg::Clock message;
    message.clock = rclcpp::Time(std::llround(1e9 * seconds));
    clock_->publish(message);
  }

  /// A corridor of 10 m x 3 m along x. It is closed at the left end, and at the right one, too, if `closed`.
  void publish_corridor(bool closed) {
    nav_msgs::msg::OccupancyGrid map;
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

  geometry_msgs::msg::Twist command;
  int commands = 0;
  int explored = -1;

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
}

TEST_F(NodesTest, WhenTheSlamIsBackTheExplorerWaitsForItsNextPlan) {
  const auto simulated = rclcpp::NodeOptions().append_parameter_override("use_sim_time", true);
  const auto explorer = std::make_shared<ExplorerNode>(simulated);
  const auto around = std::make_shared<Surroundings>(simulated);
  executor_.add_node(explorer);
  executor_.add_node(around);
  around->publish_corridor(false);
  double time = 100.0;
  const auto scan_and_answer = [&](bool slam_works) {  // one scan every 0.1 s. Plans come with every full second
    time += 0.1;
    around->set_clock(time);
    ASSERT_TRUE(
        wait_for([&] { return explorer->now() == around->now() && explorer->now().seconds() > time - 0.01; }, 2s));
    if (slam_works) around->publish_robot(2.0, 1.5);
    wait_for([] { return false; }, 5ms);
    const int before = around->commands;
    around->publish_scan();
    ASSERT_TRUE(wait_for([&] { return around->commands > before; }, 2s));
  };
  for (int i = 0; i < 25; ++i) scan_and_answer(true);
  EXPECT_GT(around->command.linear.x, 0.4);
  for (int i = 0; i < 40; ++i) scan_and_answer(false);
  EXPECT_EQ(around->command.linear.x, 0.0);
  for (int i = 0; i < 4; ++i) {  // until 106.9 s
    scan_and_answer(true);
    EXPECT_EQ(around->command.linear.x, 0.0) << time;
  }
  for (int i = 0; i < 3; ++i) scan_and_answer(true);
  EXPECT_GT(around->command.linear.x, 0.4);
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
  for (const std::string name : {"speed", "turn_rate", "front", "side", "narrow", "room"}) {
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

TEST_F(NodesTest, ARobotWithTheSlamExploresABuilding) {
  const Floor floor = explorer::testing::building();
  const std::string path = ::testing::TempDir() + "building.pgm";
  {
    std::ofstream image(path, std::ios::binary);
    image << "P5\n" << floor.width << ' ' << floor.height << "\n255\n";
    for (int y = floor.height - 1; y >= 0; --y) {
      for (int x = 0; x < floor.width; ++x) {
        image.put(floor.walls[static_cast<std::size_t>(y * floor.width + x)] ? '\0' : '\xff');
      }
    }
  }
  const auto options = [] { return rclcpp::NodeOptions().append_parameter_override("use_sim_time", true); };
  const auto robot = std::make_shared<SimulatedRobotNode>(rclcpp::NodeOptions()
                                                              .append_parameter_override("floor", path)
                                                              .append_parameter_override("start_x", 1.5)
                                                              .append_parameter_override("start_y", 1.5)
                                                              .append_parameter_override("rate", 8.0));
  std::remove(path.c_str());
  // the SLAM from its own package, as a component
  class_loader::ClassLoader library("liblidar_slam_component.so");
  auto factory = library.createInstance<rclcpp_components::NodeFactory>(
      "rclcpp_components::NodeFactoryTemplate<lidar_slam::LidarSlamNode>");
  {
    auto slam = factory->create_node_instance(options());
    const auto explorer = std::make_shared<ExplorerNode>(options());
    const auto around = std::make_shared<Surroundings>();  // only listens
    executor_.add_node(robot);
    executor_.add_node(slam.get_node_base_interface());
    executor_.add_node(explorer);
    executor_.add_node(around);

    EXPECT_TRUE(wait_for([&] { return around->explored == 1; }, 60s));
    EXPECT_GT(robot->robot().driven(), 25.0);
    EXPECT_EQ(robot->robot().bumps(), 0);
    EXPECT_NEAR(robot->robot().pose().x, 1.5, 0.5);
    EXPECT_NEAR(robot->robot().pose().y, 1.5, 0.5);
    executor_.remove_node(slam.get_node_base_interface());
  }
}
