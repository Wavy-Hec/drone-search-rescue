#include "explorer/search.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <set>

#include "explorer/ways.hpp"

namespace explorer {
namespace {

constexpr double kMoved = 0.25;   // the robot has moved after this many metres,
constexpr double kTurned = 0.25;  // or after turning this far [rad]
constexpr int kEnough = 10;       // more pictures from the same place say nothing new
constexpr double kMissed = 0.1;   // a place is searched when a person there would be missed no more often
constexpr double kPerson = 0.2;   // a person reaches at least this far into the cells around [m]
constexpr double kHasBeen = 0.6;  // this near to where the robot has been there was nobody [m],
constexpr double kStart = 1.4;    // and this near to its start [m]

constexpr double kDepth = 3.0;   // from here on what a camera says about depth is not exact enough for a map [m]
constexpr int kLooks = 3;        // an obstacle has to be in at least this many looks,
constexpr double kOften = 0.3;   // and in this share of those that could show it
constexpr double kAtWall = 0.2;  // this near to a wall, what the camera sees is the wall [m]

bool has_moved(const Pose& before, const Pose& now) {
  const Pose moved = before.inverse() * now;
  return std::hypot(moved.x, moved.y) >= kMoved || std::abs(moved.yaw) >= kTurned;
}

/// The cells that can be seen from any of these places, up to `far` metres away.
std::vector<char> around(const GridMap& map, const std::vector<Pose>& places, double far) {
  Camera all_round;
  all_round.wide = 2.0 * M_PI;
  std::vector<char> seen;
  for (const int times : times_seen(map, places, all_round, far)) seen.push_back(times > 0);
  return seen;
}

/// The cells where the robot has hardly missed anybody: the camera has looked well enough, or the robot has been there.
/// `path` is where the robot was, and `eyes` where the camera was.
std::vector<char> searched_cells(const GridMap& map, const std::vector<Pose>& path, const std::vector<Pose>& robots,
                                 const std::vector<Pose>& eyes, const Camera& camera) {
  const std::vector<double> chance = missed(map, eyes, camera);
  const std::vector<char> has_been = around(map, robots, kHasBeen);
  const std::vector<char> start = around(map, path.empty() ? path : std::vector<Pose>{path.front()}, kStart);
  GridMap searched = map;  // for a moment those cells are its walls, to find out how far the others are from them
  for (std::size_t i = 0; i < searched.cells.size(); ++i) {
    searched.cells[i] = chance[i] < kMissed || has_been[i] || start[i] ? 100 : 0;
  }
  // Who lies in a cell reaches into those around it, so one of them is enough.
  std::vector<char> cells;
  for (const double away : distance_to_walls(searched, 2.0 * kPerson)) cells.push_back(away < kPerson + 1e-9);
  return cells;
}

/// Where the robot can stand to see somebody in another view, and most of them. From their head or feet it has to stand
/// farther away for that.
std::vector<Point> other_views(const GridMap& map, const Person& person, const Camera& camera) {
  constexpr int kSides = 12;
  constexpr double kMargin = 1.3;  // the robot does not get exactly there, and it has to be another view all the same
  std::vector<Point> places;
  for (int side = 0; side < kSides; ++side) {
    const double angle = side * 2.0 * M_PI / kSides;
    for (const double away : {1.3, 1.6, 1.9}) {  // [m]
      const Point place = person.place + away * Point(std::cos(angle), std::sin(angle));
      const Pose eye = Pose{place.x(), place.y(), angle + M_PI} * camera.mount;
      const View next{angle, (Point(eye.x, eye.y) - person.place).norm()};
      const bool old = std::any_of(person.views.begin(), person.views.end(),
                                   [&](const View& view) { return view.like(next, kMargin); });
      const int cell = map.cell_at(place);
      if (old || cell < 0 || !map.free(cell) || !shows_most(person.covers, eye, map, camera)) continue;
      places.push_back(place);
      break;
    }
  }
  return places;
}

/// Everything that is not farther than kKeepAway from one of these places.
std::vector<Point> around_all(const GridMap& map, const std::vector<Point>& places) {
  const double reached = kKeepAway / map.resolution + 1e-6;  // from here on in cells
  const int reach = static_cast<int>(reached);
  std::set<int> cells;
  for (const Point& place : places) {
    for (int dy = -reach; dy <= reach; ++dy) {
      for (int dx = -reach; dx <= reach; ++dx) {
        if (std::hypot(dx, dy) <= reached) cells.insert(map.cell_at(place + map.resolution * Point(dx, dy)));
      }
    }
  }
  cells.erase(-1);  // beside the map
  return centres_of(map, {cells.begin(), cells.end()});
}

/// The places on the floor where the camera often sees something when it looks there. A single look can be wrong,
/// because its depth has errors, and because the detector takes things for people. `shown` are the points of every look
/// on the map, and `eyes` where the camera was.
///
/// Not what is at a wall. That is the wall, and the laser sees it better.
std::vector<Point> find_obstacles(const GridMap& map, const std::vector<std::vector<Point>>& shown,
                                  const std::vector<Pose>& eyes, const Camera& camera) {
  std::map<int, int> looks;  // how many show something in a cell
  for (const std::vector<Point>& points : shown) {
    std::set<int> cells;
    for (const Point& p : points) cells.insert(map.cell_at(p));
    for (const int cell : cells) ++looks[cell];
  }
  looks.erase(-1);  // beside the map
  const std::vector<int> possible = times_seen(map, eyes, camera, kDepth);
  const std::vector<double> to_wall = distance_to_walls(map, 2.0 * kAtWall);
  std::vector<Point> obstacles;
  for (const auto& [cell, times] : looks) {
    if (times < kLooks || to_wall[static_cast<std::size_t>(cell)] <= kAtWall) continue;
    if (times >= kOften * possible[static_cast<std::size_t>(cell)]) obstacles.push_back(map.centre_of(cell));
  }
  return obstacles;
}

}  // namespace

Searched search(const GridMap& map, const std::vector<Pose>& path, const std::vector<Picture>& pictures,
                const Camera& camera) {
  std::vector<Look> looks;
  std::vector<Pose> robots, eyes;         // one for every place: the next picture from there shows the same,
  std::vector<std::vector<Point>> shown;  // on the floor near by
  int still = 0;                          // so many pictures since the robot has moved
  for (const Picture& picture : pictures) {
    const Pose robot = path[picture.scan] * picture.since;
    const bool moved = robots.empty() || has_moved(robots.back(), robot);
    still = moved ? 0 : still + 1;
    if (still > kEnough) continue;
    looks.push_back({robot, picture.shot.people});
    if (!moved) continue;
    robots.push_back(robot);
    eyes.push_back(robot * camera.mount);
    shown.emplace_back();
    const auto show = [&](const std::vector<Point>& points) {
      for (const Point& p : points) {
        if (p.norm() < kDepth) shown.back().push_back(robot * p);
      }
    };
    show(picture.shot.obstacles);
    for (const Sighting& person : picture.shot.people) show(person.points);
  }

  Searched result{map, find_people(map, looks, camera), find_obstacles(map, shown, eyes, camera), {}};
  const std::vector<char> searched = searched_cells(map, path, robots, eyes, camera);
  for (std::size_t i = 0; i < searched.size(); ++i) {
    if (map.free(static_cast<int>(i)) && !searched[i]) result.map.cells[i] = -1;
  }
  for (const Person& person : result.people) {
    // Around those it is not sure about there is no margin: it has to get past them, to look from the other side.
    const std::vector<Point> places = person.sure() ? around_all(map, person.covers) : other_views(map, person, camera);
    std::vector<Point>& all = person.sure() ? result.obstacles : result.look_from;
    all.insert(all.end(), places.begin(), places.end());
  }
  for (const Point& p : result.obstacles) result.map.cells[static_cast<std::size_t>(map.cell_at(p))] = 100;
  // Where no picture shows enough to tell, the robot looks again. But that is no "maybe" for the map.
  const auto no_evidence = [](const Person& person) { return person.evidence <= 0.0; };
  result.people.erase(std::remove_if(result.people.begin(), result.people.end(), no_evidence), result.people.end());
  return result;
}

}  // namespace explorer
