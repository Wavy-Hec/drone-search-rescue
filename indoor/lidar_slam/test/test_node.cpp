// The node from the outside: scans and a drifting odometry go in over ROS, the pose and the map come out.
#include <gtest/gtest.h>
#include <tf2/utils.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include <chrono>
#include <functional>
#include <limits>
#include <memory>
#include <nav_msgs/msg/path.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <string>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <thread>
#include <utility>
#include <vector>

#include "lidar_slam/lidar_slam_node.hpp"
#include "world.hpp"

using namespace lidar_slam;
using namespace lidar_slam::testing;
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

/// Everything around the SLAM node: a robot with a scan every 0.1 s of its time, in two rooms or elsewhere, and a
/// listener.
class Robot : public rclcpp::Node {
 public:
  Robot() : rclcpp::Node("robot"), tf_(get_clock()), listener_(tf_, this, false), broadcaster_(this), static_(this) {
    scans_ = create_publisher<sensor_msgs::msg::LaserScan>("scan", rclcpp::SensorDataQoS());
    clock_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::ClockQoS());
    maps_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
        "map", rclcpp::QoS(1).reliable().transient_local(),
        [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr m) { map = std::move(m); });
    paths_ = create_subscription<nav_msgs::msg::Path>(
        "path", rclcpp::QoS(1).reliable().transient_local(),
        [this](nav_msgs::msg::Path::ConstSharedPtr p) { path = std::move(p); });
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
    move(motion);
    send(time);
  }
  void go_to(const Pose& place, const Pose& what_the_odometry_says) {
    time += rclcpp::Duration(100ms);
    truth = place;
    odometry = what_the_odometry_says;
    send(time);
  }

  /// The scan of a laser that needs 0.1 s for a turn, while the robot goes through `motion`. The odometry comes later.
  sensor_msgs::msg::LaserScan turn(const Pose& motion) {
    sensor_msgs::msg::LaserScan scan = seen(time, laser_.inverse() * motion * laser_);  // the motion of the laser
    scan.time_increment = 0.1F / 360.0F;
    time += rclcpp::Duration(100ms);
    move(motion);
    return scan;
  }
  void publish(const sensor_msgs::msg::LaserScan& scan) { scans_->publish(scan); }
  void publish_odometry() { broadcaster_.sendTransform(transform(time, "odom", "base_link", odometry)); }

  /// Set the clock of the nodes that go by /clock.
  void tick() {
    rosgraph_msgs::msg::Clock message;
    message.clock = time;
    clock_->publish(message);
  }

  void send(const rclcpp::Time& stamp) {
    publish(seen(stamp));  // before its odometry, as on a real robot: the node has to wait for it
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

  std::vector<Wall> walls = two_rooms();
  double range = 8.0;  ///< of the laser [m]
  int rays = 360;
  rclcpp::Time time{100, 0, RCL_ROS_TIME};
  Pose truth, odometry;
  bool lists_backwards = false;  ///< the last ray of the list is measured first
  nav_msgs::msg::OccupancyGrid::ConstSharedPtr map;
  nav_msgs::msg::Path::ConstSharedPtr path;
  geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr pose;
  int poses = 0;

 private:
  void move(const Pose& motion) {
    truth = truth * motion;
    odometry = odometry * Pose{1.05 * motion.x, motion.y, motion.yaw + 0.003};
  }

  /// What the laser sees from where it is, going through `motion` while it turns.
  sensor_msgs::msg::LaserScan seen(const rclcpp::Time& stamp, const Pose& motion = {}) const {
    sensor_msgs::msg::LaserScan scan;
    scan.header.stamp = stamp;
    scan.header.frame_id = "laser";
    scan.angle_min = 0.0F;
    scan.angle_increment = static_cast<float>(2.0 * M_PI / rays);
    scan.range_min = 0.05F;
    scan.range_max = static_cast<float>(range);
    scan.ranges.assign(static_cast<std::size_t>(rays), std::numeric_limits<float>::infinity());
    for (const Point& p : look(walls, truth * laser_, range, 0.0, nullptr, motion, lists_backwards, rays).hits) {
      const long ray = std::lround(std::atan2(p.y(), p.x()) / (2.0 * M_PI) * rays);
      scan.ranges[static_cast<std::size_t>(((upside_down_ ? -ray : ray) + rays) % rays)] = static_cast<float>(p.norm());
    }
    return scan;
  }

  Pose laser_;
  bool upside_down_ = false;
  tf2_ros::Buffer tf_;
  tf2_ros::TransformListener listener_;
  tf2_ros::TransformBroadcaster broadcaster_;
  tf2_ros::StaticTransformBroadcaster static_;
  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr scans_;
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr maps_;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr paths_;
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
    robot_->publish_odometry();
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

  /// The node says that the robot is where it is, in `pose` and, together with the odometry, in tf.
  void expect_the_right_pose(double tolerance, double tolerance_yaw) {
    const auto& p = robot_->pose->pose.pose;
    EXPECT_NEAR(p.position.x, robot_->truth.x, tolerance);
    EXPECT_NEAR(p.position.y, robot_->truth.y, tolerance);
    EXPECT_NEAR(wrap_angle(tf2::getYaw(p.orientation) - robot_->truth.yaw), 0.0, tolerance_yaw);
    // the correction is dated ahead, to last until the next scan
    const rclcpp::Time ahead = robot_->time + rclcpp::Duration(300ms);
    ASSERT_TRUE(wait_for([&] { return robot_->correction_stamp() == ahead; }));
    const auto t = robot_->correction().transform;
    const Pose on_map = Pose{t.translation.x, t.translation.y, tf2::getYaw(t.rotation)} * robot_->odometry;
    EXPECT_NEAR(on_map.x, p.position.x, 1e-6);
    EXPECT_NEAR(on_map.y, p.position.y, 1e-6);
  }

  /// Move and wait like drive(), and note down the way.
  void drive_and_note(const Pose& motion, int times) {
    for (int i = 0; i < times; ++i) {
      ASSERT_NO_FATAL_FAILURE(drive(motion, 1));
      way_.emplace_back(robot_->time, robot_->truth);
    }
  }

  /// `path` has a pose for every scan that was noted down, but for the last ones: it comes only with a new map.
  void expect_the_path(double tolerance = 0.05) {
    ASSERT_TRUE(wait_for([&] {
      const std::size_t poses = robot_->path ? robot_->path->poses.size() : 0;
      return poses <= way_.size() && poses + 5 > way_.size();
    }));
    for (std::size_t i = 0; i < robot_->path->poses.size(); ++i) {
      const auto& p = robot_->path->poses[i];
      const auto& [time, truth] = way_[i];
      ASSERT_EQ(rclcpp::Time(p.header.stamp), time) << i;
      EXPECT_LT(std::hypot(p.pose.position.x - truth.x, p.pose.position.y - truth.y), tolerance) << i;
      EXPECT_NEAR(wrap_angle(tf2::getYaw(p.pose.orientation) - truth.yaw), 0.0, 0.03) << i;
    }
  }

  /// How a robot moves during scan number i: it stands for a moment, then it swings to and fro.
  static Pose motion(int i) { return i < 5 ? Pose{} : Pose{0.03, 0.0, i % 40 < 20 ? 0.1 : -0.1}; }

  /// One scan of a laser that turns, after a `change`. The node sees it before the odometry of its last ray is there.
  void turn(int i, const std::function<void(sensor_msgs::msg::LaserScan&)>& change = {}) {
    sensor_msgs::msg::LaserScan scan = robot_->turn(motion(i));
    if (change) change(scan);
    robot_->publish(scan);
    wait_for([] { return false; }, 4ms);
    robot_->publish_odometry();
    wait_for([] { return false; }, 4ms);
  }

  /// After scan number `last`: the pose is that at its first ray.
  void expect_the_pose_at_scan(int last) {
    const rclcpp::Time first_ray = robot_->time - rclcpp::Duration(100ms);
    ASSERT_TRUE(wait_for([&] {
      return robot_->pose && std::abs((rclcpp::Time(robot_->pose->header.stamp) - first_ray).seconds()) < 0.001;
    }));
    const Pose truth = robot_->truth * motion(last).inverse();
    EXPECT_NEAR(robot_->pose->pose.pose.position.x, truth.x, 0.03);
    EXPECT_NEAR(robot_->pose->pose.pose.position.y, truth.y, 0.03);
    EXPECT_NEAR(wrap_angle(tf2::getYaw(robot_->pose->pose.pose.orientation) - truth.yaw), 0.0, 0.015);
  }

  std::shared_ptr<LidarSlamNode> slam_;
  std::shared_ptr<Robot> robot_;
  std::vector<std::pair<rclcpp::Time, Pose>> way_;  ///< where the robot was at every scan, to compare `path` with
  rclcpp::executors::SingleThreadedExecutor executor_;
};

class LaserMount : public LidarSlamNodeTest, public ::testing::WithParamInterface<bool> {};
class TurningLaser : public LidarSlamNodeTest, public ::testing::WithParamInterface<bool> {};

}  // namespace

TEST_P(LaserMount, TheNodeCorrectsTheOdometryAndMapsBothRooms) {
  start(12.0, GetParam());
  drive({0.0, 0.0, 0.0}, 3);
  drive({0.05, 0.0, 0.01}, 60);
  drive({0.0, 0.0, -0.1}, 20);
  drive({0.05, 0.0, 0.0}, 30);
  EXPECT_GT(std::hypot(robot_->odometry.x - robot_->truth.x, robot_->odometry.y - robot_->truth.y), 0.3);

  expect_the_right_pose(0.05, 0.02);
  EXPECT_EQ(rclcpp::Time(robot_->pose->header.stamp), robot_->time);
  EXPECT_GT(robot_->pose->pose.covariance[0], 0.0);
  EXPECT_GT(robot_->pose->pose.covariance[35], 0.0);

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

TEST_P(TurningLaser, TheNodeStraightensItsScans) {
  start();
  robot_->lists_backwards = GetParam();
  for (int i = 0; i < 80; ++i) {
    if (i > 0) way_.emplace_back(robot_->time, robot_->truth);  // at the first ray. The first scan is left out
    turn(i);
  }
  expect_the_pose_at_scan(79);
  expect_the_path();
  // it comes when the turn is complete, and has to last from then until the next one
  EXPECT_TRUE(wait_for([&] { return robot_->correction_stamp() > robot_->time + rclcpp::Duration(290ms); }, 1s));
}

INSTANTIATE_TEST_SUITE_P(RayOrder, TurningLaser, ::testing::Values(false, true),
                         [](const auto& order) { return order.param ? "Backwards" : "Forwards"; });

TEST_F(LidarSlamNodeTest, KeepsGoingWhenTheLaserHasTrouble) {
  // what a driver may send after a hiccup of the cable or of the computer
  start();
  turn(0);  // the first one is left out
  const auto once = [&](const auto& trouble) {
    const int before = robot_->poses;
    for (int i = 0; i < 10; ++i) turn(i);
    turn(10, trouble);
    for (int i = 11; i < 20; ++i) turn(i);
    EXPECT_TRUE(wait_for([&] { return robot_->poses >= before + 20; }, 1s)) << robot_->poses - before << " of 20";
  };
  once([](sensor_msgs::msg::LaserScan&) {});
  once([](sensor_msgs::msg::LaserScan& scan) { scan.time_increment = 1.0F / 360.0F; });  // ten times too long
  once([](sensor_msgs::msg::LaserScan& scan) { scan.time_increment = std::numeric_limits<float>::quiet_NaN(); });
  once([](sensor_msgs::msg::LaserScan& scan) { scan.ranges.clear(); });
  once([](sensor_msgs::msg::LaserScan& scan) { scan.ranges.resize(1); });
}

TEST_F(LidarSlamNodeTest, TakesEveryScanOfALaserThatSlowsDown) {
  start();
  for (int i = 0; i < 40; ++i) {
    turn(i, [&](sensor_msgs::msg::LaserScan& scan) { scan.time_increment *= 0.9F + 0.002F * static_cast<float>(i); });
  }
  EXPECT_TRUE(wait_for([&] { return robot_->poses == 39; }, 1s)) << robot_->poses << " of 39";  // without the first
}

TEST_F(LidarSlamNodeTest, DoesNotBelieveATimeIncrementThatCannotBe) {
  start();
  for (int i = 0; i < 20; ++i) {
    turn(i, [](sensor_msgs::msg::LaserScan& scan) { scan.time_increment *= 1000.0F; });
  }
  EXPECT_TRUE(wait_for([&] { return robot_->poses == 19; }, 1s)) << robot_->poses << " of 19";  // without the first
}

class Stamps : public LidarSlamNodeTest, public ::testing::WithParamInterface<bool> {};

TEST_P(Stamps, OfAScanMayBeThoseOfItsFirstRayOrOfItsLastOne) {
  // This has to run in real time: a scan that comes at the time of its stamp cannot be stamped with its first ray.
  const bool at_the_end = GetParam();
  start();
  robot_->time = slam_->now();
  robot_->publish_odometry();
  for (int i = 0; i < 20; ++i) {
    sensor_msgs::msg::LaserScan scan = robot_->turn(motion(i));
    if (at_the_end) scan.header.stamp = robot_->time;
    if (i == 8) scan.time_increment *= 1.4F;  // one that is wrong does not change its mind
    wait_for([&] { return slam_->now() >= robot_->time; });
    robot_->publish(scan);
    robot_->publish_odometry();
  }
  expect_the_pose_at_scan(19);
}

INSTANTIATE_TEST_SUITE_P(Laser, Stamps, ::testing::Values(false, true),
                         [](const auto& stamps) { return stamps.param ? "AtTheEnd" : "AtTheStart"; });

TEST_F(LidarSlamNodeTest, SaysWhereTheRobotWasAtEveryScan) {
  start();
  drive_and_note({0.05, 0.0, 0.01}, 30);
  const double range = std::exchange(robot_->range, 0.1);  // the SLAM cannot use the next scans, but the robot moves on
  drive_and_note({0.05, 0.0, 0.01}, 3);
  robot_->range = range;
  drive_and_note({0.05, 0.0, 0.01}, 30);
  ASSERT_NO_FATAL_FAILURE(expect_the_path());

  // it belongs to a map, and whoever comes late gets it, too
  EXPECT_EQ(robot_->path->header.frame_id, "map");
  EXPECT_TRUE(wait_for([&] { return robot_->path->header.stamp == robot_->map->header.stamp; }));
  bool came = false;
  const auto late = robot_->create_subscription<nav_msgs::msg::Path>(
      "path", rclcpp::QoS(1).reliable().transient_local(), [&](const nav_msgs::msg::Path&) { came = true; });
  EXPECT_TRUE(wait_for([&] { return came; }));
}

TEST_F(LidarSlamNodeTest, ClosesALoop) {
  start();
  robot_->walls = round_a_block();
  DrivingRobot way;
  way.random.seed(5);
  int scan = 0;
  double worst = 0.0;  // of the poses it said on the way [m]
  way.once_round([&](const Scan&) {
    if (++scan % 2 == 0) return;  // every other one is enough
    const int before = robot_->poses;
    robot_->go_to(way.truth, way.odometry);
    ASSERT_TRUE(wait_for([&] { return robot_->poses > before; })) << "no pose for scan " << scan;
    const auto& said = robot_->pose->pose.pose.position;
    worst = std::max(worst, std::hypot(said.x - way.truth.x, said.y - way.truth.y));
    way_.emplace_back(robot_->time, way.truth);
  });
  EXPECT_GT(std::hypot(way.odometry.x - way.truth.x, way.odometry.y - way.truth.y), 1.0);
  expect_the_right_pose(0.08, 0.02);

  // the wall at the west end is there once: the robot had come back thinking that it was a metre to the right of this
  ASSERT_TRUE(wait_for([&] { return robot_->map_at(-1.0, 0.5) == 100 && robot_->map_at(0.1, 0.5) == 0; }));
  EXPECT_EQ(robot_->map->info.width, 1200U);  // it began with 30 m x 30 m, and the building is too large for that

  // Now it also knows better where it was before. But it cannot know on which of the two long sides it went wrong.
  EXPECT_GT(worst, 1.0);
  expect_the_path(0.7);
}

TEST_F(LidarSlamNodeTest, FindsItsWayByWallsAsFarAsMaxRange) {
  start(30.0);
  robot_->walls = box(-21.0, -19.0, 23.0, 18.0);  // nothing is nearer than 18 m
  robot_->range = 30.0;
  robot_->rays = 1440;  // with 360, the points on such a wall are more than 30 cm apart
  drive({0.05, 0.0, 0.01}, 80);
  EXPECT_GT(std::abs(wrap_angle(robot_->odometry.yaw - robot_->truth.yaw)), 0.2);
  expect_the_right_pose(0.05, 0.02);
}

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
  drive_and_note({0.0, 0.0, 0.02}, 5);
  expect_the_path();
  EXPECT_NEAR(robot_->pose->pose.pose.position.x, 0.0, 0.05);
  EXPECT_NEAR(tf2::getYaw(robot_->pose->pose.pose.orientation), 0.1, 0.02);
}

TEST_F(LidarSlamNodeTest, RefusesParametersThatMakeNoSense) {
  const auto start_with = [](const char* name, double value) {
    LidarSlamNode(rclcpp::NodeOptions().append_parameter_override(name, value));
  };
  for (const char* name : {"resolution", "map_size", "map_period", "max_range"}) {
    EXPECT_THROW(start_with(name, 0.0), std::invalid_argument) << name;
  }
  for (const char* name : {"transform_tolerance", "keyframe_distance", "keyframe_yaw", "odometry_error",
                           "odometry_error_yaw", "min_overlap"}) {
    EXPECT_NO_THROW(start_with(name, 0.0)) << name;
    EXPECT_THROW(start_with(name, -0.1), std::invalid_argument) << name;
  }
  EXPECT_NO_THROW(start_with("min_overlap", 1.0));
  EXPECT_THROW(start_with("min_overlap", 1.1), std::invalid_argument);
}
