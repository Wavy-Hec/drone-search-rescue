#include "album.hpp"

#include <tf2/utils.h>

#include <cstddef>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <utility>

namespace explorer {
namespace {

constexpr std::size_t kEarly = 100;  // the obstacles of this many pictures can wait: the detector may leave out some

}  // namespace

std::vector<Pose> poses_of(const nav_msgs::msg::Path& path) {
  std::vector<Pose> poses;
  poses.reserve(path.poses.size());
  for (const geometry_msgs::msg::PoseStamped& at_scan : path.poses) {
    const geometry_msgs::msg::Pose& pose = at_scan.pose;
    poses.push_back({pose.position.x, pose.position.y, tf2::getYaw(pose.orientation)});
  }
  return poses;
}

void Album::add_people(const rclcpp::Time& taken, std::vector<Sighting> people) {
  Shot& shot = shots_[taken];
  shot.people = std::move(people);
  const auto obstacles = early_.find(taken);
  if (obstacles == early_.end()) return;
  shot.obstacles = std::move(obstacles->second);
  early_.erase(obstacles);
}

void Album::add_obstacles(const rclcpp::Time& taken, std::vector<Point> obstacles) {
  const auto shot = shots_.find(taken);
  if (shot != shots_.end()) {
    shot->second.obstacles = std::move(obstacles);
    return;
  }
  early_[taken] = std::move(obstacles);
  if (early_.size() > kEarly) early_.erase(early_.begin());
}

std::vector<Picture> Album::on(const nav_msgs::msg::Path& path, const RobotAt& robot_at) const {
  const std::vector<Pose> poses = poses_of(path);
  const auto time_of = [&](std::size_t scan) { return rclcpp::Time(path.poses[scan].header.stamp); };
  std::vector<Picture> pictures;
  std::size_t next = 0;  // the first scan after the picture
  for (const auto& [taken, shot] : shots_) {
    while (next < poses.size() && time_of(next) <= taken) ++next;
    if (next == 0) continue;
    const std::size_t scan = next - 1;
    Pose since;
    if (time_of(scan) < taken && next == poses.size()) {
      const std::optional<Pose> robot = robot_at(taken);
      if (!robot) break;
      since = poses[scan].inverse() * *robot;
    } else if (time_of(scan) < taken) {
      const double share = (taken - time_of(scan)).seconds() / (time_of(next) - time_of(scan)).seconds();
      const Pose motion = poses[scan].inverse() * poses[next];
      since = {share * motion.x, share * motion.y, share * motion.yaw};
    }
    pictures.push_back({scan, since, shot});
  }
  return pictures;
}

}  // namespace explorer
