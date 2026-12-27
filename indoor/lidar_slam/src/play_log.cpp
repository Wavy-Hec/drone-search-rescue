// Play a recorded laser log into ROS 2 as a robot would publish it, and write down where the SLAM puts the robot.
//
//   ros2 run lidar_slam play_log --ros-args -p log:=floor_100.log -p rate:=3.0 -p trajectory:=mine.tum
//
// Out: /clock, `scan`, tf odom -> base_link and base_link -> laser. In: tf map -> odom, from any SLAM that runs with
// use_sim_time, so this package's node and slam_toolbox can be compared on the same log.

#include <tf2/exceptions.h>
#include <tf2/utils.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include <chrono>
#include <cmath>
#include <exception>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <stdexcept>
#include <string>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <thread>

#include "lidar_slam/laser_log.hpp"

namespace {

using lidar_slam::LaserLog;
using lidar_slam::Pose;
using lidar_slam::TrajectoryFile;

geometry_msgs::msg::TransformStamped transform(const rclcpp::Time& stamp, const std::string& parent,
                                               const std::string& child, const Pose& pose) {
  geometry_msgs::msg::TransformStamped t;
  t.header.stamp = stamp;
  t.header.frame_id = parent;
  t.child_frame_id = child;
  t.transform.translation.x = pose.x;
  t.transform.translation.y = pose.y;
  t.transform.rotation.z = std::sin(0.5 * pose.yaw);
  t.transform.rotation.w = std::cos(0.5 * pose.yaw);
  return t;
}

class LogPlayer : public rclcpp::Node {
 public:
  LogPlayer()
      : rclcpp::Node("play_log"),
        log_(declare_parameter<std::string>("log", "")),
        rate_(declare_parameter<double>("rate", 1.0)),
        tf_(get_clock()),
        listener_(tf_),
        broadcaster_(this),
        static_broadcaster_(this) {
    if (!(rate_ > 0.0)) throw std::invalid_argument("rate must be positive");
    trajectory_ = TrajectoryFile(declare_parameter<std::string>("trajectory", ""));
    clock_publisher_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::ClockQoS());
    scan_publisher_ = create_publisher<sensor_msgs::msg::LaserScan>("scan", rclcpp::SensorDataQoS());
  }

  void play() {
    wait_for_a_listener();
    using Clock = std::chrono::steady_clock;
    Clock::time_point begin;
    double first = 0.0;
    std::size_t scans = 0;
    LaserLog::Record record, before, sent;
    while (rclcpp::ok() && log_.next(record)) {
      if (before.ranges.empty()) {
        begin = Clock::now();
        first = record.time;
        static_broadcaster_.sendTransform(
            transform(stamp(first), "base_link", "laser", {log_.sensor.x(), log_.sensor.y(), 0.0}));
      }
      const std::chrono::duration<double> since_begin((record.time - first) / rate_);
      std::this_thread::sleep_until(begin + std::chrono::duration_cast<Clock::duration>(since_begin));
      if (scans > 0) note(sent);  // with what the SLAM knows by the time it gets the next scan
      publish_clock(record.time);
      broadcaster_.sendTransform(transform(stamp(record.time), "odom", "base_link", record.odometry));
      // A laser that turns has a scan complete when the next one begins. So the last one in the log is not played.
      sent = log_.time_step > 0.0 ? before : record;
      if (!sent.ranges.empty()) {
        publish_scan(sent);
        ++scans;
      }
      std::swap(before, record);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    if (scans > 0) note(sent);
    RCLCPP_INFO(get_logger(), "%zu scans played, %zu of them with a pose on the map", scans, noted_);
  }

 private:
  /// Robot time. Not from 0: a stamp of 0 means "the latest" to tf.
  static rclcpp::Time stamp(double time) {
    return rclcpp::Time(100, 0, RCL_ROS_TIME) + rclcpp::Duration::from_seconds(time);
  }

  void publish_clock(double time) {
    rosgraph_msgs::msg::Clock clock;
    clock.clock = stamp(time);
    clock_publisher_->publish(clock);
  }

  void wait_for_a_listener() {
    RCLCPP_INFO(get_logger(), "waiting for a SLAM to listen to `scan`");
    while (rclcpp::ok() && scan_publisher_->get_subscription_count() == 0) {
      publish_clock(0.0);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::this_thread::sleep_for(std::chrono::seconds(1));  // for tf and /clock to connect too
  }

  void publish_scan(const LaserLog::Record& record) {
    sensor_msgs::msg::LaserScan scan;
    scan.header.stamp = stamp(record.time);
    scan.header.frame_id = "laser";
    scan.angle_min = static_cast<float>(log_.angle_min);
    scan.angle_increment = static_cast<float>(log_.angle_step);
    scan.angle_max =
        static_cast<float>(log_.angle_min + log_.angle_step * static_cast<double>(record.ranges.size() - 1));
    scan.time_increment = static_cast<float>(log_.time_step);
    scan.range_min = static_cast<float>(log_.range_min);
    scan.range_max = static_cast<float>(log_.range_max);
    scan.ranges.assign(record.ranges.begin(), record.ranges.end());
    scan_publisher_->publish(scan);
  }

  /// The robot's pose on the map at a scan: the SLAM's latest correction, then the odometry.
  void note(const LaserLog::Record& record) {
    try {
      const auto t = tf_.lookupTransform("map", "odom", tf2::TimePointZero).transform;
      const Pose correction{t.translation.x, t.translation.y, tf2::getYaw(t.rotation)};
      trajectory_.add(record.time, correction * record.odometry);
      ++noted_;
    } catch (const tf2::TransformException&) {
      // no map yet
    }
  }

  LaserLog log_;
  double rate_;
  TrajectoryFile trajectory_;
  std::size_t noted_ = 0;
  tf2_ros::Buffer tf_;
  tf2_ros::TransformListener listener_;  // has its own thread, so this node needs no spin()
  tf2_ros::TransformBroadcaster broadcaster_;
  tf2_ros::StaticTransformBroadcaster static_broadcaster_;
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr scan_publisher_;
};

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  int code = EXIT_SUCCESS;
  try {
    LogPlayer().play();
  } catch (const std::exception& e) {
    RCLCPP_ERROR(rclcpp::get_logger("play_log"), "%s", e.what());
    code = EXIT_FAILURE;
  }
  rclcpp::shutdown();
  return code;
}
