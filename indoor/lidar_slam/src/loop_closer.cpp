#include "lidar_slam/loop_closer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

#include "lidar_slam/wide_search.hpp"

namespace lidar_slam {
namespace {

constexpr double kEvery = 1.0;  // look again after so many metres
constexpr double kNear = 3.0;   // the old keyframe may be this far away [m]
// The small map is drawn from the scans of so many metres before it and after it, but at most so many on either side.
// Before it are more, for a laser that looks ahead. On the way back it sees the other end of everything, and that was
// drawn from there, before the robot came by.
constexpr double kBefore = 12.0, kAfter = 4.0;
constexpr std::size_t kMost = 100;
constexpr double kOff = 1.5, kOffYaw = 0.3;          // the robot may be so wrong about where it is [m], [rad]
constexpr double kOffAtFirst = 0.2;                  // but only so much right after it was at the old place,
constexpr double kOffPerMetre = 0.02;                // and so much more for every metre it has driven since
constexpr double kOnWalls = 0.75;                    // share of the scan that has to lie on the old walls
constexpr double kBetter = 0.10;                     // and so much less of it at any other place
constexpr std::size_t kInARow = 3;                   // so many scans have to say the same
constexpr double kAgree = 0.10, kAgreeYaw = 0.05;    // up to this [m], [rad]
constexpr double kError = 0.01, kErrorYaw = 0.0035;  // of the match and the small map together [m], [rad]

double distance(const Pose& a, const Pose& b) { return std::hypot(a.x - b.x, a.y - b.y); }

}  // namespace

std::vector<Link> LoopCloser::look(const std::vector<Keyframe>& keyframes) {
  const Keyframe& last = keyframes.back();
  if (last.driven < next_look_) return {};

  if (const std::optional<Link> link = recognise(keyframes)) {
    const Pose found = keyframes[link->from].pose * link->motion;
    const Pose expected = correction_ * last.pose;  // if the matches before are right
    if (distance(found, expected) > kAgree || std::abs(wrap_angle(found.yaw - expected.yaw)) > kAgreeYaw) {
      agreeing_.clear();
    }
    agreeing_.push_back(*link);
    correction_ = found * last.pose.inverse();
    if (agreeing_.size() < kInARow) return {};  // look at the next keyframe, too
  } else {
    agreeing_.clear();
  }
  next_look_ = last.driven + kEvery;
  return std::exchange(agreeing_, {});
}

std::optional<Link> LoopCloser::recognise(const std::vector<Keyframe>& keyframes) const {
  const std::size_t now = keyframes.size() - 1;
  const Keyframe& last = keyframes[now];
  std::optional<std::size_t> nearest;
  std::size_t old = 0;  // so many of the keyframes are old
  for (; old < now && last.driven - keyframes[old].driven > recent_; ++old) {
    const double away = distance(keyframes[old].pose, last.pose);
    if (away < (nearest ? distance(keyframes[*nearest].pose, last.pose) : kNear)) nearest = old;
  }
  if (!nearest) return std::nullopt;

  const auto [first, end] = around(keyframes, *nearest, kBefore, kAfter, kMost);
  const OccupancyGrid then = draw_map(keyframes, first, std::min(end, old), resolution_, reach_);
  const std::vector<MatchResult> found = search(then, last.scan.hits, last.pose, kOff, kOffYaw);
  const auto best = std::find_if(found.begin(), found.end(),  // the first one is the closest fit
                                 [](const MatchResult& match) { return match.on_walls > kOnWalls; });
  if (best == found.end()) return std::nullopt;
  const double way = last.driven - keyframes[*nearest].driven;
  if (distance(best->pose, last.pose) > kOffAtFirst + kOffPerMetre * way) return std::nullopt;  // the next aisle
  const bool unclear = std::any_of(found.begin(), found.end(), [&](const MatchResult& other) {
    const bool elsewhere =
        distance(other.pose, best->pose) > 0.2 || std::abs(wrap_angle(other.pose.yaw - best->pose.yaw)) > 0.1;
    return elsewhere && other.on_walls > best->on_walls - kBetter;
  });
  if (unclear) return std::nullopt;  // like along a bare corridor, or between pillars that look alike
  const Eigen::Vector3d error(kError, kError, kErrorYaw);
  return Link{*nearest, now, keyframes[*nearest].pose.inverse() * best->pose,
              error.cwiseAbs2().cwiseInverse().asDiagonal()};
}

}  // namespace lidar_slam
