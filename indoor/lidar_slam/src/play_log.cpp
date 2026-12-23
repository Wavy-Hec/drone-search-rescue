// Play a recorded laser log into ROS 2 as a robot would publish it, and write down where the SLAM puts the robot.
//
//   ros2 run lidar_slam play_log --ros-args -p log:=floor_100.log -p rate:=3.0 -p trajectory:=mine.tum
//
// Out: /clock, `scan`, tf odom -> base_link and base_link -> laser. In: tf map -> odom, from any SLAM. So the same log
// can be given to this package's node and to slam_toolbox, and the two trajectories compared. Run the SLAM with
// use_sim_time.

#include <tf2/exceptions.h>
#include <tf2/utils.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <stdexcept>
#include <string>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <thread>

#include "laser_log.hpp"

namespace {

using lidar_slam::LaserLog;
using lidar_slam::Pose;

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
    const std::string trajectory = declare_parameter<std::string>("trajectory", "");
    if (!trajectory.empty()) {
      trajectory_.open(trajectory);
      if (!trajectory_) throw std::runtime_error("cannot write " + trajectory);
      trajectory_.setf(std::ios::fixed);
      trajectory_.precision(6);
    }
    clock_publisher_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::ClockQoS());
    scan_publisher_ = create_publisher<sensor_msgs::msg::LaserScan>("scan", rclcpp::SensorDataQoS());
  }

  void play() {
    wait_for_a_listener();
    LaserLog::Record now, last;
    bool started = false;
    std::size_t scans = 0;
    double first = 0.0;
    std::chrono::steady_clock::time_point begin;
    while (rclcpp::ok() && log_.next(now)) {
      if (!started) {
        first = now.time;
        begin = std::chrono::steady_clock::now();
        static_broadcaster_.sendTransform(
            transform(stamp(now.time), "base_link", "laser", {log_.sensor.x(), log_.sensor.y(), 0.0}));
      }
      std::this_thread::sleep_until(begin + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                std::chrono::duration<double>((now.time - first) / rate_)));
      if (started) note(last);  // with what the SLAM knows by the time of the next scan
      publish(now);
      std::swap(last, now);
      started = true;
      ++scans;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    if (started) note(last);
    RCLCPP_INFO(get_logger(), "%zu scans played, %zu of them with a pose on the map", scans, noted_);
  }

 private:
  /// Robot time. Not from 0: a stamp of 0 means "the latest" to tf.
  static rclcpp::Time stamp(double time) {
    return rclcpp::Time(100, 0, RCL_ROS_TIME) + rclcpp::Duration::from_seconds(time);
  }

  void wait_for_a_listener() {
    rosgraph_msgs::msg::Clock clock;
    clock.clock = stamp(0.0);
    RCLCPP_INFO(get_logger(), "waiting for a SLAM to listen to `scan`");
    while (rclcpp::ok() && scan_publisher_->get_subscription_count() == 0) {
      clock_publisher_->publish(clock);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::this_thread::sleep_for(std::chrono::seconds(1));  // for tf and /clock to connect too
  }

  void publish(const LaserLog::Record& record) {
    const rclcpp::Time time = stamp(record.time);
    rosgraph_msgs::msg::Clock clock;
    clock.clock = time;
    clock_publisher_->publish(clock);
    broadcaster_.sendTransform(transform(time, "odom", "base_link", record.odometry));
    sensor_msgs::msg::LaserScan scan;
    scan.header.stamp = time;
    scan.header.frame_id = "laser";
    scan.angle_min = static_cast<float>(log_.angle_min);
    scan.angle_increment = static_cast<float>(log_.angle_step);
    scan.angle_max =
        static_cast<float>(log_.angle_min + log_.angle_step * static_cast<double>(record.ranges.size() - 1));
    scan.range_min = static_cast<float>(log_.range_min);
    scan.range_max = static_cast<float>(log_.range_max);
    scan.ranges.assign(record.ranges.begin(), record.ranges.end());
    scan_publisher_->publish(scan);
  }

  /// The robot's pose on the map at a scan: the SLAM's latest correction, then the odometry.
  void note(const LaserLog::Record& record) {
    try {
      const auto t = tf_.lookupTransform("map", "odom", tf2::TimePointZero).transform;
      const Pose pose = Pose{t.translation.x, t.translation.y, tf2::getYaw(t.rotation)} * record.odometry;
      if (trajectory_.is_open()) {
        trajectory_ << record.time << ' ' << pose.x << ' ' << pose.y << " 0 0 0 " << std::sin(0.5 * pose.yaw) << ' '
                    << std::cos(0.5 * pose.yaw) << '\n';
      }
      ++noted_;
    } catch (const tf2::TransformException&) {
      // no map yet
    }
  }

  LaserLog log_;
  double rate_;
  std::ofstream trajectory_;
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
