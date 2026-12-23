#include "lidar_slam/slam.hpp"

#include <cmath>
#include <stdexcept>

namespace lidar_slam {

Slam::Slam(const SlamConfig& config) : config_(config), covariance_(Eigen::Matrix3d::Zero()) {
  if (!(config.resolution > 0.0) || !(config.map_size >= config.resolution)) {
    throw std::invalid_argument("Slam: resolution must be positive, and map_size at least as large");
  }
}

Pose Slam::process(const Scan& scan, const Pose& odometry) {
  ++scans_;
  if (map_) {
    predict(odometry);
  } else {
    pose_ = last_odometry_ = odometry;
  }
  if (scan.hits.size() < config_.matcher.min_points) {  // the laser sees next to nothing
    ++refused_;
    return pose_;
  }
  if (!map_) {
    const double half = 0.5 * config_.map_size;
    const int cells = static_cast<int>(std::ceil(config_.map_size / config_.resolution));
    map_.emplace(config_.resolution, cells, cells, Point(pose_.x - half, pose_.y - half));
    draw(scan);
    return pose_;
  }

  const MatchResult result = match(*map_, scan.hits, pose_, covariance_, config_.matcher);
  if (result.verdict == MatchResult::Verdict::kRefused) {
    ++refused_;
    return pose_;
  }
  pose_ = result.pose;
  covariance_ = result.covariance;

  const Pose moved = last_drawn_.inverse() * pose_;
  if (std::hypot(moved.x, moved.y) > config_.keyframe_distance || std::abs(moved.yaw) > config_.keyframe_yaw) {
    draw(scan);
  }
  return pose_;
}

void Slam::predict(const Pose& odometry) {
  // what the robot drove since the last scan, seen from where it was then: this holds in any frame
  const Pose step = last_odometry_.inverse() * odometry;
  last_odometry_ = odometry;
  const Pose before = pose_;
  pose_ = pose_ * step;

  // an error in the heading before the step turns the step: it moves the end point at right angles to it
  Eigen::Matrix3d f = Eigen::Matrix3d::Identity();
  f(0, 2) = -(pose_.y - before.y);
  f(1, 2) = pose_.x - before.x;
  const double driven = std::hypot(step.x, step.y);
  const double error = config_.min_error + config_.odometry_error * driven;
  const double error_yaw =
      config_.min_error_yaw + config_.odometry_error * std::abs(step.yaw) + config_.odometry_error_yaw * driven;
  const Eigen::Vector3d variance(error * error, error * error, error_yaw * error_yaw);
  covariance_ = f * covariance_ * f.transpose();
  covariance_ += variance.asDiagonal();
}

void Slam::draw(const Scan& scan) {
  std::vector<Point> hits;
  hits.reserve(scan.hits.size());
  for (const Point& p : scan.hits) hits.push_back(pose_ * p);
  map_->insert(pose_ * scan.sensor, hits);
  last_drawn_ = pose_;
  ++keyframes_;
}

}  // namespace lidar_slam
