#include "explorer/explorer.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>

namespace explorer {
namespace {

constexpr double kSnap = 1.5;     // a robot in too narrow a place begins at the next good one up to so far away [m]
constexpr double kSame = 1.0;     // a target up to so far from the old one is still the same [m]
constexpr double kAtStart = 0.3;  // near enough [m]
constexpr double kNearer = 0.1;   // the way to the target has to get so much shorter [m],
constexpr std::size_t kNew = 50;  // or so many more cells known, for the robot to get on
constexpr double kTight = 0.25;   // with less than so much to spare the robot may be unable to turn [m]
constexpr double kNext = 1.0;     // if it does not get on, that is because of the next metre of its way
constexpr double kGoesOn = 0.85;  // so much of `narrow` is enough on the way to the target it already has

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

    // Has it got on? It knows more, or is nearer to this target than ever before. Another target alone is no progress:
    // the robot could go to and fro between two of them for ever.
    if (known > known_ + kNew) {
      known_ = known;
      got_on_at_ = time;
      targets_.clear();
    }
    target_ = plan.way.back();
    auto target = std::find_if(targets_.begin(), targets_.end(),
                               [&](const Target& old) { return (old.place - *target_).norm() < kSame; });
    if (target == targets_.end()) target = targets_.insert(target, {*target_, std::numeric_limits<double>::infinity()});
    if (plan.length < target->nearest - kNearer) {
      target->nearest = plan.length;
      got_on_at_ = time;
    }
    if (time - got_on_at_ < config_.patience) return plan;

    // It does not get on. If there is a tight place just ahead, it cannot get through or turn there, and has to find
    // another way. Else there is something wrong with the target.
    const std::vector<double> room = distance_to_walls(map, config_.room);
    const auto room_at = [&](const Point& p) { return room[static_cast<std::size_t>(map.cell_at(p))]; };
    const auto end = std::find_if(plan.way.begin(), plan.way.end(),
                                  [&](const Point& p) { return (p - plan.way.front()).norm() > kNext; });
    const Point tightest = *std::min_element(plan.way.begin(), end,
                                             [&](const Point& a, const Point& b) { return room_at(a) < room_at(b); });
    if (room_at(tightest) < config_.narrow + kTight) {
      closed_.push_back(tightest);
    } else if (!plan.explored) {
      given_up_.push_back(*target_);
    }
    target_.reset();
    targets_.clear();
    got_on_at_ = time;
  }
}

Explorer::Plan Explorer::next_plan(const GridMap& map, const Point& here) const {
  Plan plan;
  plan.given_up = given_up_;
  plan.given_up.insert(plan.given_up.end(), closed_.begin(), closed_.end());

  Ways ways;
  std::vector<Frontier> frontiers;
  const auto look = [&](double narrow) {
    ways = ways_from(map, nearest_place(map, map.cell_at(here), narrow, kSnap), narrow, config_.room);
    frontiers = find_frontiers(map, ways, config_.least_frontier, given_up_);
    return find_target(map, frontiers) < frontiers.size();
  };
  if (!look(config_.narrow) && target_) {
    // From close up a gap can look narrower than before. If the robot turned round then, the gap would look good again
    // from farther away, and so on for ever. So it goes on to its target.
    if (!look(kGoesOn * config_.narrow)) look(config_.narrow);
  }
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

  // Nothing is left: back to the start. A gap can look narrower now than it did before, and narrower than it is. But
  // the robot has come through, so if there is no other way it tries again.
  for (const double share : {1.0, 0.7, 0.5, 0.25}) {
    const double narrow = share * config_.narrow;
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
