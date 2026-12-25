#include "lidar_slam/slam.hpp"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace lidar_slam {
namespace {

// Both ends of a step were matched with nearly the same walls, so most of their error is the same and cancels out. The
// walls know a step better than a pose, and count so many times.
constexpr double kSameWalls = 16.0;
// a loop that is off by less than this is not worth drawing the map again
constexpr double kWorthIt = 0.03, kWorthItYaw = 0.01;  // [m], [rad]
// on the map of the last metres there are at most so many scans, and so many that are too old before it is drawn again
constexpr std::size_t kMostRecent = 200, kTooOld = 20;
// The map of everything grows up to this size [m]. It takes half a gigabyte then.
constexpr double kLargestMap = 250.0;

}  // namespace

Slam::Slam(const SlamConfig& config) : config_(config), loops_(config.recent, config.resolution, config.reach) {
  if (!(config.resolution > 0.0) || !(config.map_size >= config.resolution)) {
    throw std::invalid_argument("Slam: resolution must be positive, and map_size at least as large");
  }
  if (!(config.recent > 0.0) || !(config.reach > 0.0)) {
    throw std::invalid_argument("Slam: recent and reach must be positive");
  }
}

Pose Slam::process(const Scan& scan, const Pose& odometry) {
  take(scan, odometry);
  if (keyframes_.empty()) {
    taken_.push_back({std::nullopt, pose_});
  } else {
    taken_.push_back({keyframes_.size() - 1, keyframes_.back().pose.inverse() * pose_});
  }
  return pose_;
}

void Slam::take(const Scan& scan, const Pose& odometry) {
  misfit_ = std::numeric_limits<double>::quiet_NaN();
  if (!std::isfinite(odometry.x + odometry.y + odometry.yaw)) {
    ++refused_;
    return;
  }
  if (recent_) {
    predict(odometry);
  } else {
    pose_ = last_odometry_ = odometry;
  }
  if (scan.hits.size() < config_.matcher.min_points) {  // the laser sees next to nothing
    ++refused_;
    return;
  }
  if (!recent_) {
    draw(scan, Eigen::Matrix3d::Zero());
    return;
  }

  const MatchResult result = match(*recent_, scan.hits, pose_, covariance_, config_.matcher);
  misfit_ = result.misfit;
  if (result.verdict == MatchResult::Verdict::kRefused) {
    ++refused_;
    return;
  }
  pose_ = result.pose;
  covariance_ = result.covariance;

  const Pose moved = keyframes_.back().pose.inverse() * pose_;
  if (std::hypot(moved.x, moved.y) > config_.keyframe_distance || std::abs(moved.yaw) > config_.keyframe_yaw) {
    draw(scan, result.from_walls);
  }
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
  covariance_ = f * covariance_ * f.transpose() + odometry_error(step);
}

Eigen::Matrix3d Slam::odometry_error(const Pose& step) const {
  const double driven = std::hypot(step.x, step.y);
  const double error = config_.min_error + config_.odometry_error * driven;
  const double error_yaw =
      config_.min_error_yaw + config_.odometry_error * std::abs(step.yaw) + config_.odometry_error_yaw * driven;
  return Eigen::Vector3d(error, error, error_yaw).cwiseAbs2().asDiagonal();
}

void Slam::draw(const Scan& scan, const Eigen::Matrix3d& from_walls) {
  Keyframe next{pose_, scan, 0.0};
  next.scan.when.clear();  // nobody needs the times any more
  if (!keyframes_.empty()) {
    const Keyframe& last = keyframes_.back();
    const Pose step = last.pose.inverse() * pose_;
    next.driven = last.driven + std::hypot(step.x, step.y);
    // How sure is this step? The odometry knows it roughly, the walls very well, but only in the directions they fix.
    // `turn` takes what they say from the axes of the map to those of the robot.
    Eigen::Matrix3d turn = Eigen::Matrix3d::Identity();
    turn.topLeftCorner<2, 2>() = Eigen::Rotation2Dd(-last.pose.yaw).toRotationMatrix();
    const Eigen::Matrix3d information =
        odometry_error(step).inverse() + kSameWalls * turn * from_walls * turn.transpose();
    links_.push_back({keyframes_.size() - 1, keyframes_.size(), step, information});
  }
  keyframes_.push_back(std::move(next));
  const bool corrected = close(loops_.look(keyframes_));

  const std::size_t first = around(keyframes_, keyframes_.size() - 1, config_.recent, 0.0, kMostRecent).first;
  if (recent_ && !corrected && first - first_recent_ < kTooOld) {
    insert(*recent_, keyframes_.back());
    return;
  }
  first_recent_ = first;
  recent_ = draw_map(keyframes_, first, keyframes_.size(), config_.resolution, config_.reach);
}

bool Slam::close(const std::vector<Link>& loops) {
  links_.insert(links_.end(), loops.begin(), loops.end());
  const bool fit = std::none_of(loops.begin(), loops.end(), [&](const Link& loop) {
    const Pose seen = keyframes_[loop.from].pose.inverse() * keyframes_[loop.to].pose;
    return std::hypot(seen.x - loop.motion.x, seen.y - loop.motion.y) > kWorthIt ||
           std::abs(wrap_angle(seen.yaw - loop.motion.yaw)) > kWorthItYaw;
  });
  if (fit) return false;

  std::vector<Pose> poses;
  for (const Keyframe& keyframe : keyframes_) poses.push_back(keyframe.pose);
  poses = optimise(std::move(poses), links_);
  for (std::size_t i = 0; i < poses.size(); ++i) keyframes_[i].pose = poses[i];
  pose_ = poses.back();  // the last keyframe is where the robot is now
  map_.reset();
  ++corrections_;
  return true;
}

const std::optional<OccupancyGrid>& Slam::map() const {
  if (keyframes_.empty()) return map_;
  const Point start(keyframes_.front().pose.x, keyframes_.front().pose.y);
  double size = map_ ? map_->width() * map_->resolution() : config_.map_size;
  bool too_small = false;
  for (std::size_t i = map_ ? on_map_ : 0; i < keyframes_.size(); ++i) {
    const Keyframe& next = keyframes_[i];
    for (const Point& seen : next.scan.hits) {
      const double needed = 2.0 * (next.pose * seen - start).cwiseAbs().maxCoeff();
      if (seen.norm() > config_.reach || needed > kLargestMap) continue;
      for (; needed > size && 2.0 * size <= kLargestMap; size *= 2.0) too_small = true;
    }
  }
  if (!map_ || too_small) {
    const int cells = static_cast<int>(std::ceil(size / config_.resolution));
    map_.emplace(config_.resolution, cells, cells, start - Point::Constant(0.5 * size));
    on_map_ = 0;
  }
  for (; on_map_ < keyframes_.size(); ++on_map_) insert(*map_, keyframes_[on_map_]);
  return map_;
}

std::vector<Pose> Slam::path() const {
  std::vector<Pose> path;
  path.reserve(taken_.size());
  for (const Taken& taken : taken_) {
    path.push_back(taken.keyframe ? keyframes_[*taken.keyframe].pose * taken.from_there : taken.from_there);
  }
  return path;
}

}  // namespace lidar_slam
