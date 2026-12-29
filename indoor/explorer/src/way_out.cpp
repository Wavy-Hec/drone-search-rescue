#include "explorer/way_out.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <queue>
#include <set>
#include <utility>

namespace explorer {
namespace {

constexpr double kMove = 0.25;   // one movement [s]
constexpr double kClose = 0.02;  // the body may get this close to something [m]
constexpr double kNoise = 0.01;  // or, if it is closer already, this much closer than now: the laser is not exact [m]
constexpr double kRoomy = 0.1;   // with less room a movement counts more, with none twice [m]
constexpr double kMoreRoom = 0.05;    // if it cannot get to the goal, it is worth moving for this much more room [m]
constexpr double kArrived = 0.1;      // [m]
constexpr double kFar = 1.0;          // it does not look farther away from the robot than this [m]
constexpr std::size_t kMost = 20000;  // poses

struct Spot {
  Pose pose;
  std::size_t before;
  double cost;  // in movements
};

/// Two poses in the same cell count as one: the first way into it stays, although a cheaper one may come later. A robot
/// on wheels that gets away from a wall beside it moves only a few millimetres to the side with every movement, so the
/// cells are narrow.
std::array<int, 3> cell_of(const Pose& pose) {
  const auto round = [](double v) { return static_cast<int>(std::lround(v)); };
  return {round(pose.x / 0.05), round(pose.y / 0.01), round(pose.yaw / 0.1)};
}

}  // namespace

std::vector<Pose> way_out(const std::vector<Point>& hits, const Point& goal, const Body& body) {
  std::vector<Point> near;  // what the body can touch
  std::copy_if(hits.begin(), hits.end(), std::back_inserter(near),
               [&](const Point& p) { return p.norm() < kFar + std::hypot(body.front, body.side) + kRoomy; });
  std::vector<Command> movements;
  for (const double share : {kSlowly, -kSlowly}) {
    movements.push_back({share * body.speed, 0.0});
    movements.push_back({0.0, share * body.turn_rate});
    if (body.sideways > 0.0) movements.push_back({0.0, 0.0, std::copysign(body.sideways, share)});
  }
  const auto to_go = [&](const Pose& pose) {  // in movements
    return (goal - Point(pose.x, pose.y)).norm() / (kSlowly * body.speed * kMove);
  };

  std::vector<Spot> spots = {{{}, 0, 0.0}};
  std::set<std::array<int, 3>> seen = {cell_of({})};
  using Next = std::pair<double, std::size_t>;  // what the way costs by this spot, at least, and which one it is
  std::priority_queue<Next, std::vector<Next>, std::greater<>> open;
  open.push({to_go({}), 0});

  double most_room = room(near, body) + kMoreRoom;
  std::size_t end = 0;
  while (!open.empty() && spots.size() < kMost) {
    const std::size_t i = open.top().second;
    open.pop();
    if ((goal - Point(spots[i].pose.x, spots[i].pose.y)).norm() < kArrived) {
      end = i;
      break;
    }
    for (const Command& movement : movements) {
      const Pose pose = spots[i].pose * after(movement, kMove);
      if (std::hypot(pose.x, pose.y) > kFar || !seen.insert(cell_of(pose)).second) continue;
      const std::vector<Point> there = pose.inverse() * near;
      if (!keeps_away(near, there, body, kClose, kNoise)) continue;
      const double room_there = room(there, body);
      if (room_there > most_room) {
        most_room = room_there;
        end = spots.size();
      }
      const double cost = spots[i].cost + 1.0 + std::max(0.0, 1.0 - room_there / kRoomy);
      open.push({cost + to_go(pose), spots.size()});
      spots.push_back({pose, i, cost});
    }
  }

  std::vector<Pose> way;
  for (std::size_t i = end; i != 0; i = spots[i].before) way.push_back(spots[i].pose);
  std::reverse(way.begin(), way.end());
  return way;
}

}  // namespace explorer
