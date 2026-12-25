#include "lidar_slam/wide_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace lidar_slam {
namespace {

constexpr double kStep = 0.10, kStepYaw = 0.10;  // from pose to pose [m], [rad]
constexpr std::size_t kPoints = 90;              // so many points of the scan are enough for a rough look
constexpr std::size_t kStarts = 6;               // match() goes on from so many poses

/// For every cell, whether there is a wall in it or up to `around` cells beside it.
std::vector<char> next_to_a_wall(const OccupancyGrid& map, int around) {
  const int width = map.width(), height = map.height();
  std::vector<char> near(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 0);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      if (!map.occupied({x, y})) continue;
      for (int v = std::max(0, y - around); v <= std::min(height - 1, y + around); ++v) {
        const auto row = near.begin() + static_cast<std::ptrdiff_t>(v) * width;
        std::fill(row + std::max(0, x - around), row + std::min(width - 1, x + around) + 1, 1);
      }
    }
  }
  return near;
}

struct Try {
  int points_at_walls;
  Pose pose;
};

/// Put the points on the map at many poses around the guess, the most promising ones first.
std::vector<Try> look_around(const OccupancyGrid& map, const std::vector<Point>& points, const Pose& guess,
                             double reach, double reach_yaw) {
  const std::vector<char> near = next_to_a_wall(map, static_cast<int>(std::lround(kStep / map.resolution())));
  std::vector<Point> some;
  const std::size_t every = std::max<std::size_t>(1, points.size() / kPoints);
  for (std::size_t i = 0; i < points.size(); i += every) some.push_back(points[i]);

  // whole cells from pose to pose: then the points have to be turned only once for each yaw
  const int step = std::max(1, static_cast<int>(std::lround(kStep / map.resolution())));
  const int steps = static_cast<int>(std::lround(reach / (step * map.resolution())));
  const int steps_yaw = static_cast<int>(std::lround(reach_yaw / kStepYaw));
  std::vector<Try> tries;
  for (int turn = -steps_yaw; turn <= steps_yaw; ++turn) {
    const double yaw = wrap_angle(guess.yaw + turn * kStepYaw);
    std::vector<Cell> cells;
    for (const Point& p : Pose{guess.x, guess.y, yaw} * some) cells.push_back(map.cell_at(p));
    for (int y = -steps * step; y <= steps * step; y += step) {
      for (int x = -steps * step; x <= steps * step; x += step) {
        int count = 0;
        for (const Cell& c : cells) {
          const Cell moved{c.x + x, c.y + y};
          if (map.contains(moved)) count += near[static_cast<std::size_t>(moved.y * map.width() + moved.x)];
        }
        tries.push_back({count, {guess.x + x * map.resolution(), guess.y + y * map.resolution(), yaw}});
      }
    }
  }
  std::stable_sort(tries.begin(), tries.end(),
                   [](const Try& a, const Try& b) { return a.points_at_walls > b.points_at_walls; });
  return tries;
}

}  // namespace

std::vector<MatchResult> search(const OccupancyGrid& map, const std::vector<Point>& points, const Pose& guess,
                                double reach, double reach_yaw, const MatcherConfig& config) {
  if (points.size() < config.min_points) return {};
  std::vector<Pose> starts = {guess};
  for (const Try& next : look_around(map, points, guess, reach, reach_yaw)) {
    if (starts.size() > kStarts) break;
    const bool is_new = std::none_of(starts.begin(), starts.end(), [&](const Pose& start) {
      return std::hypot(next.pose.x - start.x, next.pose.y - start.y) < 0.25 &&
             std::abs(wrap_angle(next.pose.yaw - start.yaw)) < 0.1;
    });
    if (is_new) starts.push_back(next.pose);
  }

  std::vector<MatchResult> found;
  const Eigen::Matrix3d loose = Eigen::Vector3d(0.3 * 0.3, 0.3 * 0.3, 0.1 * 0.1).asDiagonal();
  for (const Pose& start : starts) {
    const MatchResult result = match(map, points, start, loose, config);
    if (result.verdict == MatchResult::Verdict::kFits) found.push_back(result);
  }
  std::sort(found.begin(), found.end(), [](const MatchResult& a, const MatchResult& b) { return a.misfit < b.misfit; });
  return found;
}

}  // namespace lidar_slam
