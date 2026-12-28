// All that the camera has seen so far, and from where.
#pragma once

#include <functional>
#include <map>
#include <nav_msgs/msg/path.hpp>
#include <optional>
#include <rclcpp/time.hpp>
#include <vector>

#include "explorer/search.hpp"

namespace explorer {

/// Where the robot was at every scan.
std::vector<Pose> poses_of(const nav_msgs::msg::Path& path);

/// Collects the pictures, and finds their places on the path of the SLAM.
///
/// Two messages with the same stamp belong to a picture: whom the detector has found, and what lies on the floor.
/// Either can come first. The second one may be missing, because not every camera measures depth.
class Album {
 public:
  void add_people(const rclcpp::Time& taken, std::vector<Sighting> people);
  void add_obstacles(const rclcpp::Time& taken, std::vector<Point> obstacles);

  /// Where the robot was at some time, on the map. Empty if nobody knows.
  using RobotAt = std::function<std::optional<Pose>(const rclcpp::Time&)>;

  /// Every picture that the detector has looked at. It was taken after the last scan that is not newer. From there the
  /// robot had gone as much of the way to the next scan as time had passed. A place is an index into the path, so
  /// people move along when the SLAM corrects it.
  ///
  /// Those from before the path have no place on it. Where the robot was at those that are newer than its end says
  /// `robot_at`, until the path has grown over them.
  std::vector<Picture> on(const nav_msgs::msg::Path& path, const RobotAt& robot_at) const;

 private:
  std::map<rclcpp::Time, Shot> shots_;
  std::map<rclcpp::Time, std::vector<Point>> early_;  ///< obstacles that came before the people in the same picture
};

}  // namespace explorer
