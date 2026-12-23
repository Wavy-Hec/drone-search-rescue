// The node from the outside: scans and a drifting odometry go in over ROS, the pose and the map come out.
#include <gtest/gtest.h>
#include <tf2/utils.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include <chrono>
#include <limits>
#include <memory>
#include <rosgraph_msgs/msg/clock.hpp>
#include <string>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <thread>
#include <utility>

#include "lidar_slam/lidar_slam_node.hpp"
#include "world.hpp"

using namespace lidar_slam;           // NOLINT
using namespace lidar_slam::testing;  // NOLINT
using namespace std::chrono_literals;

namespace {

geometry_msgs::msg::TransformStamped transform(const rclcpp::Time& stamp, const std::string& parent,
                                               const std::string& child, const Pose& pose, double roll = 0.0) {
  geometry_msgs::msg::TransformStamped t;
  t.header.stamp = stamp;
  t.header.frame_id = parent;
  t.child_frame_id = child;
  t.transform.translation.x = pose.x;
  t.transform.translation.y = pose.y;
  tf2::Quaternion q;
  q.setRPY(roll, 0.0, pose.yaw);
  t.transform.rotation = tf2::toMsg(q);
  return t;
}

/// Everything around the SLAM node: a robot in the two rooms with a scan every 0.1 s of its time, and a listener.
class Robot : public rclcpp::Node {
 public:
  Robot() : rclcpp::Node("robot"), tf_(get_clock()), listener_(tf_, this, false), broadcaster_(this), static_(this) {
    scans_ = create_publisher<sensor_msgs::msg::LaserScan>("scan", rclcpp::SensorDataQoS());
    clock_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::ClockQoS());
    maps_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
        "map", rclcpp::QoS(1).reliable().transient_local(),
        [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr m) { map = std::move(m); });
    poses_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
        "pose", 50, [this](geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr p) {
          pose = std::move(p);
          ++poses;
        });
  }

  /// `upside_down`: the laser hangs under the robot, so its rays go round the other way.
  void mount_laser(const Pose& on_robot, bool upside_down) {
    laser_ = on_robot;
    upside_down_ = upside_down;
    static_.sendTransform(transform(time, "base_link", "laser", on_robot, upside_down ? M_PI : 0.0));
  }

  void step(const Pose& motion) {
    time += rclcpp::Duration(100ms);
    truth = truth * motion;
    odometry = odometry * Pose{1.05 * motion.x, motion.y, motion.yaw + 0.003};
    send(time);
  }

  /// Set the clock of the nodes that go by /clock.
  void tick() {
    rosgraph_msgs::msg::Clock message;
    message.clock = time;
    clock_->publish(message);
  }

  void send(const rclcpp::Time& stamp) {
    const Scan seen = look(two_rooms(), truth * laser_);  // from where the laser is
    sensor_msgs::msg::LaserScan scan;
    scan.header.stamp = stamp;
    scan.header.frame_id = "laser";
    scan.angle_min = 0.0F;
    scan.angle_increment = static_cast<float>(M_PI / 180.0);
    scan.range_min = 0.05F;
    scan.range_max = 8.0F;
    scan.ranges.assign(360, std::numeric_limits<float>::infinity());
    for (const Point& p : seen.hits) {
      const long degree = std::lround(std::atan2(p.y(), p.x()) * 180.0 / M_PI);
      scan.ranges[static_cast<std::size_t>(((upside_down_ ? -degree : degree) + 360) % 360)] =
          static_cast<float>(p.norm());
    }
    scans_->publish(scan);  // before its odometry, as on a real robot: the node has to wait for it
    std::this_thread::sleep_for(2ms);
    broadcaster_.sendTransform(transform(stamp, "odom", "base_link", odometry));
  }

  /// tf map -> odom as sent last.
  geometry_msgs::msg::TransformStamped correction() const {
    return tf_.lookupTransform("map", "odom", tf2::TimePointZero);
  }
  /// When that was valid from; 0 before there is one.
  rclcpp::Time correction_stamp() const {
    return tf_.canTransform("map", "odom", tf2::TimePointZero) ? rclcpp::Time(correction().header.stamp)
                                                               : rclcpp::Time(0, 0, RCL_ROS_TIME);
  }

  /// The map at a place: -1 unknown, 0 free, 100 occupied; the highest of the cells within 0.1 m.
  int map_at(double x, double y) const {
    const auto& info = map->info;
    int highest = -1;
    for (double dx = -0.1; dx < 0.11; dx += 0.05) {
      for (double dy = -0.1; dy < 0.11; dy += 0.05) {
        const auto cx = static_cast<std::size_t>((x + dx - info.origin.position.x) / info.resolution);
        const auto cy = static_cast<std::size_t>((y + dy - info.origin.position.y) / info.resolution);
        highest = std::max(highest, static_cast<int>(map->data[cy * info.width + cx]));
      }
    }
    return highest;
  }

  rclcpp::Time time{100, 0, RCL_ROS_TIME};
  Pose truth, odometry;
  nav_msgs::msg::OccupancyGrid::ConstSharedPtr map;
  geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr pose;
  int poses = 0;

 private:
  Pose laser_;
  bool upside_down_ = false;
  tf2_ros::Buffer tf_;
  tf2_ros::TransformListener listener_;
  tf2_ros::TransformBroadcaster broadcaster_;
  tf2_ros::StaticTransformBroadcaster static_;
  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr scans_;
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr maps_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr poses_;
};

class LidarSlamNodeTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }

  void start(double max_range = 12.0, bool upside_down = false, bool use_sim_time = false) {
    slam_ = std::make_shared<LidarSlamNode>(rclcpp::NodeOptions()
                                                .append_parameter_override("use_sim_time", use_sim_time)
                                                .append_parameter_override("map_period", 0.1)
                                                .append_parameter_override("map_size", 30.0)
                                                .append_parameter_override("max_range", max_range));
    robot_ = std::make_shared<Robot>();
    executor_.add_node(slam_);
    executor_.add_node(robot_);
    robot_->mount_laser({0.2, 0.1, M_PI / 2.0}, upside_down);
  }

  template <typename Condition>
  bool wait_for(Condition condition, std::chrono::milliseconds limit = 5s) {
    const auto end = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < end) {
      executor_.spin_some(5ms);
      if (condition()) return true;
      std::this_thread::sleep_for(1ms);
    }
    return condition();
  }

  /// Move `times` times and wait for the answer to each scan.
  void drive(const Pose& motion, int times) {
    for (int i = 0; i < times; ++i) {
      const int before = robot_->poses;
      robot_->step(motion);
      ASSERT_TRUE(wait_for([&] { return robot_->poses > before; })) << "no pose for scan " << i;
    }
  }

  std::shared_ptr<LidarSlamNode> slam_;
  std::shared_ptr<Robot> robot_;
  rclcpp::executors::SingleThreadedExecutor executor_;
};

class LaserMount : public LidarSlamNodeTest, public ::testing::WithParamInterface<bool> {};

}  // namespace

TEST_P(LaserMount, TheNodeCorrectsTheOdometryAndMapsBothRooms) {
  start(12.0, GetParam());
  drive({0.0, 0.0, 0.0}, 3);
  drive({0.05, 0.0, 0.01}, 60);
  drive({0.0, 0.0, -0.1}, 20);
  drive({0.05, 0.0, 0.0}, 30);
  EXPECT_GT(std::hypot(robot_->odometry.x - robot_->truth.x, robot_->odometry.y - robot_->truth.y), 0.3);

  const auto& p = *robot_->pose;
  EXPECT_NEAR(p.pose.pose.position.x, robot_->truth.x, 0.05);
  EXPECT_NEAR(p.pose.pose.position.y, robot_->truth.y, 0.05);
  EXPECT_NEAR(wrap_angle(tf2::getYaw(p.pose.pose.orientation) - robot_->truth.yaw), 0.0, 0.02);
  EXPECT_EQ(rclcpp::Time(p.header.stamp), robot_->time);
  EXPECT_GT(p.pose.covariance[0], 0.0);
  EXPECT_GT(p.pose.covariance[35], 0.0);

  // tf says the same: map -> odom -> base_link. The correction is dated ahead, to last until the next scan
  const rclcpp::Time ahead = robot_->time + rclcpp::Duration(300ms);
  ASSERT_TRUE(wait_for([&] { return robot_->correction_stamp() == ahead; }));
  const auto t = robot_->correction().transform;
  const Pose on_map = Pose{t.translation.x, t.translation.y, tf2::getYaw(t.rotation)} * robot_->odometry;
  EXPECT_NEAR(on_map.x, p.pose.pose.position.x, 1e-6);
  EXPECT_NEAR(on_map.y, p.pose.pose.position.y, 1e-6);

  // the last map, not only the first: from the start the wall between the rooms hides this corner
  ASSERT_TRUE(wait_for([&] { return robot_->map_at(6.5, -1.5) == 0; }));
  EXPECT_EQ(robot_->map->header.frame_id, "map");
  EXPECT_EQ(robot_->map->info.width, 600U);
  EXPECT_EQ(robot_->map_at(0.0, 0.0), 0);     // free where it started
  EXPECT_EQ(robot_->map_at(0.5, -2.0), 100);  // the south wall
  EXPECT_EQ(robot_->map_at(0.0, 10.0), -1);   // outside the building
}

INSTANTIATE_TEST_SUITE_P(Laser, LaserMount, ::testing::Values(false, true),
                         [](const auto& mount) { return mount.param ? "UpsideDown" : "Upright"; });

TEST_F(LidarSlamNodeTest, LeavesOutWhatIsFartherThanMaxRange) {
  start(2.6);
  drive({0.0, 0.0, 0.0}, 1);
  ASSERT_TRUE(wait_for([&] { return robot_->map != nullptr; }));
  EXPECT_EQ(robot_->map_at(0.2, -2.0), 100);  // the south wall, 2.1 m from the laser
  EXPECT_EQ(robot_->map_at(-3.0, 0.1), -1);   // the west wall, 3.2 m from it
}

TEST_F(LidarSlamNodeTest, LeavesOutAScanThatComesTooLate) {
  start();
  drive({0.05, 0.0, 0.0}, 5);
  const int before = robot_->poses;
  robot_->send(robot_->time - rclcpp::Duration(50ms));
  EXPECT_FALSE(wait_for([&] { return robot_->poses > before; }, 200ms));
  drive({0.05, 0.0, 0.0}, 1);  // and goes on with the next one
}

TEST_F(LidarSlamNodeTest, StartsANewMapWhenTheRecordingStartsAgain) {
  start(12.0, false, true);
  const auto set_clock = [&] {  // and wait until the node goes by it
    robot_->tick();
    return wait_for([&] { return slam_->now() == robot_->time; });
  };
  ASSERT_TRUE(set_clock());
  drive({0.05, 0.0, 0.0}, 25);
  robot_->time += rclcpp::Duration(100ms);
  ASSERT_TRUE(set_clock());

  robot_->time = rclcpp::Time(100, 0, RCL_ROS_TIME);
  robot_->truth = robot_->odometry = Pose{};
  ASSERT_TRUE(set_clock());
  drive({0.0, 0.0, 0.02}, 5);
  EXPECT_NEAR(robot_->pose->pose.pose.position.x, 0.0, 0.05);
  EXPECT_NEAR(tf2::getYaw(robot_->pose->pose.pose.orientation), 0.1, 0.02);
}

TEST_F(LidarSlamNodeTest, RefusesParametersThatMakeNoSense) {
  for (const char* name : {"resolution", "map_size", "map_period"}) {
    EXPECT_THROW(LidarSlamNode(rclcpp::NodeOptions().append_parameter_override(name, 0.0)), std::invalid_argument)
        << name;
  }
}
