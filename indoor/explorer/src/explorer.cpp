#include "explorer/explorer.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>

namespace explorer {
namespace {

constexpr double kSnap = 1.5;  // a robot in too narrow a place begins at the next good one, at most this far away [m]
constexpr double kSame = 1.0;  // a target up to this far from the old one is still the same [m]
constexpr double kAtStart = 0.3;    // near enough [m]
constexpr double kSamePlace = 0.3;  // it does not go again to a wanted place this near to one it has given up on [m]
constexpr double kNearer = 0.1;     // the way to the target has to cost this much less,
constexpr std::size_t kNew = 50;    // or this many more cells to be known, or the robot does not get on
constexpr double kTight = 0.25;     // with less than this to spare the robot may be unable to turn [m]
constexpr double kNext = 1.0;       // if it does not get on, that is because of the next metre of its way
constexpr double kGoesOn = 0.85;    // this share of `narrow` is enough on the way to the target it already has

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

Explorer::Plan Explorer::plan(const GridMap& full, const Pose& robot, double time, const std::vector<Point>& wanted) {
  const Point here(robot.x, robot.y);
  if (!start_) start_ = here;
  const GridMap map = with_cells_of(config_.cell, full);
  const auto known = static_cast<std::size_t>(
      std::count_if(map.cells.begin(), map.cells.end(), [](std::int8_t cell) { return cell >= 0; }));
  known_ = std::min(known_, known);  // when the SLAM closes a loop it draws the map again, and some of it may be gone

  while (true) {
    GridMap passable = map;
    for (const Point& place : closed_) close(passable, place);
    Plan plan = next_plan(passable, here, wanted);
    if (!plan.way.empty()) {
      if (gets_on(plan, known, time)) return plan;
      give_up(plan, map, time);
    } else if (plan.explored || closed_.empty()) {
      return plan;
    } else {
      closed_.clear();  // it cannot even get home: it has to try again
    }
  }
}

bool Explorer::gets_on(const Plan& plan, std::size_t known, double time) {
  if (known > known_ + kNew) {
    known_ = known;
    got_on_at_ = time;
    targets_.clear();
  }
  // Another target alone is no progress: the robot could go to and fro between two of them for ever.
  target_ = plan.way.back();
  auto target = std::find_if(targets_.begin(), targets_.end(),
                             [&](const Target& old) { return (old.place - *target_).norm() < kSame; });
  if (target == targets_.end()) target = targets_.insert(target, {*target_, std::numeric_limits<double>::infinity()});
  if (plan.cost < target->nearest - kNearer) {
    target->nearest = plan.cost;
    got_on_at_ = time;
  }
  return time - got_on_at_ < config_.patience;
}

void Explorer::give_up(const Plan& plan, const GridMap& map, double time) {
  // If there is a tight place just ahead, the robot cannot get through or turn there, and has to find another way. Else
  // there is something wrong with the target.
  const double tight = config_.narrow + kTight;
  const std::vector<double> room = distance_to_walls(map, tight);
  const auto room_at = [&](const Point& p) { return room[static_cast<std::size_t>(map.cell_at(p))]; };
  const auto end = std::find_if(plan.way.begin(), plan.way.end(),
                                [&](const Point& p) { return (p - plan.way.front()).norm() > kNext; });
  const Point tightest =
      *std::min_element(plan.way.begin(), end, [&](const Point& a, const Point& b) { return room_at(a) < room_at(b); });
  if (room_at(tightest) < tight) {
    closed_.push_back(tightest);
  } else if (!plan.explored) {
    (plan.wanted ? refused_ : given_up_).push_back(plan.way.back());
  }
  target_.reset();
  targets_.clear();
  got_on_at_ = time;
}

Explorer::Plan Explorer::next_plan(const GridMap& map, const Point& here, const std::vector<Point>& wanted) const {
  Plan plan;
  plan.given_up = given_up_;
  plan.given_up.insert(plan.given_up.end(), closed_.begin(), closed_.end());
  plan.given_up.insert(plan.given_up.end(), refused_.begin(), refused_.end());

  struct Choice {
    Ways ways;
    std::vector<Frontier> frontiers;
    std::size_t old;  // the one it was driving to. After all there are if it is gone
  };
  const auto look = [&](double narrow) {
    Choice choice;
    choice.ways = ways_from(map, nearest_place(map, map.cell_at(here), narrow, kSnap), narrow, config_.room);
    choice.frontiers = find_frontiers(map, choice.ways, config_.least_frontier, given_up_);
    add_wanted(choice.frontiers, map, choice.ways, wanted);
    choice.old = find_target(map, choice.frontiers);
    return choice;
  };
  Choice choice = look(config_.narrow);
  if (target_ && choice.old == choice.frontiers.size()) {
    // From close up a gap can look narrower than before. If the robot turned round then, the gap would look good again
    // from farther away, and so on for ever. So it goes on to its target.
    Choice closer = look(kGoesOn * config_.narrow);
    if (closer.old < closer.frontiers.size()) choice = std::move(closer);
  }
  if (!choice.frontiers.empty()) {
    std::vector<Frontier>& frontiers = choice.frontiers;
    if (choice.old < frontiers.size() && frontiers[choice.old].cost < frontiers.front().cost + config_.nearer_by) {
      std::swap(frontiers.front(), frontiers[choice.old]);
    }
    plan.way = centres_of(map, choice.ways.to(frontiers.front().goal));
    plan.cost = frontiers.front().cost;
    plan.wanted = frontiers.front().wanted;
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
      plan.cost = back.cost[static_cast<std::size_t>(start)];
    }
    break;
  }
  return plan;
}

void Explorer::add_wanted(std::vector<Frontier>& frontiers, const GridMap& map, const Ways& ways,
                          const std::vector<Point>& wanted) const {
  for (const Point& place : wanted) {
    const int cell = map.cell_at(place);
    const bool refused =
        std::any_of(refused_.begin(), refused_.end(), [&](const Point& p) { return (p - place).norm() < kSamePlace; });
    if (refused || !ways.reach(cell)) continue;
    const double cost = ways.cost[static_cast<std::size_t>(cell)];
    const auto next =
        std::find_if(frontiers.begin(), frontiers.end(), [&](const Frontier& f) { return f.cost > cost; });
    frontiers.insert(next, {{cell}, cell, cost, true});
  }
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
