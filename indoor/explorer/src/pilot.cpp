#include "explorer/pilot.hpp"

namespace explorer {
namespace {

constexpr double kPlanEvery = 1.0;  // [s]

}  // namespace

GridMap grid_map(const lidar_slam::OccupancyGrid& map) {
  return {map.resolution(), map.width(), map.height(), map.origin(), map.to_message()};
}

Pilot::Pilot(const ExplorerConfig& explorer, const Body& body) : explorer_(explorer), follower_(body) {}

Command Pilot::steer(const lidar_slam::Scan& scan, const Pose& odometry, const Pose& odometry_after, double time) {
  // The SLAM says where the robot was at the first ray. It has moved on since.
  robot_ = slam_.process(scan, odometry, odometry_after) * (odometry.inverse() * odometry_after);
  has_new_plan_ = slam().map() && (!planned_at_ || time - *planned_at_ > kPlanEvery - 1e-6);
  if (has_new_plan_) {
    plan_ = explorer_.plan(grid_map(*slam().map()), robot_, time);
    planned_at_ = time;
  }
  return follower_.steer(plan_.way, robot_, scan.hits);
}

}  // namespace explorer
