#include "explorer/pilot.hpp"

namespace explorer {
namespace {

constexpr double kPlanEvery = 1.0;  // [s]

}  // namespace

GridMap grid_map(const lidar_slam::OccupancyGrid& map) {
  return {map.resolution(), map.width(), map.height(), map.origin(), map.to_message()};
}

Command Pilot::steer(const lidar_slam::Scan& scan, const Pose& odometry, const Pose& odometry_after, double time,
                     const Shot* shot) {
  // The SLAM says where the robot was at the first ray. It has moved on since.
  const Pose since = odometry.inverse() * odometry_after;
  robot_ = slam_.process(scan, odometry, odometry_after) * since;
  hits_ = since.inverse() * slam_.scan().hits;
  if (shot != nullptr) {
    pictures_.push_back({slam().scans() - 1, since, *shot});
    navigator_.notice(shot->obstacles, robot_, time);
  }

  has_new_plan_ = slam().map() && (!planned_at_ || time - *planned_at_ > kPlanEvery - 1e-6);
  if (has_new_plan_) {
    navigator_.make_plan(grid_map(*slam().map()), robot_, time, slam().path(), pictures_);
    planned_at_ = time;
  }
  return navigator_.steer(robot_, hits_, time);
}

}  // namespace explorer
