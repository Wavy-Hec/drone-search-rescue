#include "explorer/explorer.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace explorer {
namespace {

constexpr double kSnap = 1.5;     // a robot in too narrow a place begins at the next good one up to so far away [m]
constexpr double kSame = 1.0;     // a target up to so far from the old one is still the same [m]
constexpr double kAtStart = 0.3;  // near enough [m]
constexpr double kNearer = 0.1;   // the way to the target has to get so much shorter [m],
constexpr std::size_t kNew = 10;  // or so many more cells known, for the robot to get on
constexpr double kTight = 0.6;    // where a wall is nearer than this the robot may be unable to turn [m]
constexpr double kNext = 1.0;     // if it does not get on, that is because of the next metre of its way

std::vector<Point> centres_of(const GridMap& map, const std::vector<int>& cells) {
  std::vector<Point> points;
  points.reserve(cells.size());
  for (const int cell : cells) points.push_back(map.centre_of(cell));
  return points;
}

/// Put a wall there, in the robot's head.
void close(GridMap& map, const Point& place) {
  const int cell = map.cell_at(place);
  if (cell >= 0) map.cells[static_cast<std::size_t>(cell)] = 100;
}

}  // namespace

Explorer::Plan Explorer::plan(const GridMap& full, const Pose& robot, double time) {
  const Point here(robot.x, robot.y);
  if (!start_) start_ = here;
  const GridMap map = coarser(full, config_.coarser);
  const auto known = static_cast<std::size_t>(
      std::count_if(map.cells.begin(), map.cells.end(), [](std::int8_t cell) { return cell >= 0; }));
  known_ = std::min(known_, known);  // when the SLAM closes a loop it draws the map again, and some of it may be gone

  while (true) {
    GridMap passable = map;
    for (const Point& place : closed_) close(passable, place);
    Plan plan = next_plan(passable, here);
    if (plan.way.empty()) {
      if (plan.explored || closed_.empty()) return plan;
      closed_.clear();  // it cannot even get home: it has to try again
      continue;
    }

    const bool same = target_ && (plan.way.back() - *target_).norm() < kSame;
    if (!same || plan.length < nearest_ - kNearer || known > known_ + kNew) {
      nearest_ = plan.length;
      known_ = known;
      got_on_at_ = time;
    }
    target_ = plan.way.back();
    if (time - got_on_at_ < config_.patience) return plan;

    // It does not get on. If there is a tight place just ahead, it cannot get through or turn there, and has to find
    // another way. Else there is something wrong with the target.
    const std::vector<double> room = distance_to_walls(map, config_.room);
    const auto room_at = [&](const Point& p) { return room[static_cast<std::size_t>(map.cell_at(p))]; };
    const auto end = std::find_if(plan.way.begin(), plan.way.end(),
                                  [&](const Point& p) { return (p - plan.way.front()).norm() > kNext; });
    const Point tightest = *std::min_element(plan.way.begin(), end,
                                             [&](const Point& a, const Point& b) { return room_at(a) < room_at(b); });
    if (room_at(tightest) < kTight) {
      closed_.push_back(tightest);
    } else if (!plan.explored) {
      given_up_.push_back(*target_);
    }
    target_.reset();
  }
}

Explorer::Plan Explorer::next_plan(const GridMap& map, const Point& here) const {
  Plan plan;
  plan.given_up = given_up_;
  plan.given_up.insert(plan.given_up.end(), closed_.begin(), closed_.end());

  const Ways ways =
      ways_from(map, nearest_place(map, map.cell_at(here), config_.narrow, kSnap), config_.narrow, config_.room);
  std::vector<Frontier> frontiers = find_frontiers(map, ways, config_.least_frontier, given_up_);
  if (!frontiers.empty()) {
    const std::size_t old = find_target(map, frontiers);
    if (old < frontiers.size() && frontiers[old].length < frontiers.front().length + config_.nearer_by) {
      std::swap(frontiers.front(), frontiers[old]);
    }
    plan.way = centres_of(map, ways.to(frontiers.front().goal));
    plan.length = frontiers.front().length;
    for (const Frontier& frontier : frontiers) plan.frontiers.push_back(centres_of(map, frontier.cells));
    return plan;
  }

  // Nothing is left: back to the start. From close up a gap can look narrower than before. But the robot has come
  // through it, so if there is no other way it tries again.
  for (const double narrow : {config_.narrow, 0.7 * config_.narrow}) {
    const int start = nearest_place(map, map.cell_at(*start_), narrow, kSnap);
    const Ways back = ways_from(map, nearest_place(map, map.cell_at(here), narrow, kSnap), narrow, config_.room);
    plan.explored = back.reach(start);  // if not, it knows nothing yet, or stands where no way begins
    if (!plan.explored) continue;
    if ((here - map.centre_of(start)).norm() > kAtStart) {
      plan.way = centres_of(map, back.to(start));
      plan.length = back.length[static_cast<std::size_t>(start)];
    }
    break;
  }
  return plan;
}

std::size_t Explorer::find_target(const GridMap& map, const std::vector<Frontier>& frontiers) const {
  std::size_t found = frontiers.size();
  double nearest = kSame;
  for (std::size_t i = 0; target_ && i < frontiers.size(); ++i) {
    for (const int cell : frontiers[i].cells) {
      const double away = (map.centre_of(cell) - *target_).norm();
      if (away >= nearest) continue;
      nearest = away;
      found = i;
    }
  }
  return found;
}

}  // namespace explorer
