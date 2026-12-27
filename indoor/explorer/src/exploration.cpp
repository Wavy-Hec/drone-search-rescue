#include "exploration.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>

#include "explorer/pilot.hpp"
#include "explorer/ways.hpp"

namespace explorer {
namespace {

/// The places of the real floor the robot can get to through passages of 0.9 m, its own length. It cannot climb over
/// people.
std::vector<Point> places_in_reach(const Floor& floor, const std::vector<Somebody>& people, const Pose& start) {
  constexpr double radius = 0.45;
  GridMap plan{floor.resolution, floor.width, floor.height, Point::Zero(), {}};
  for (const char wall : floor.walls) plan.cells.push_back(wall ? 100 : 0);
  plan = coarser(plan, 1);
  for (int cell = 0; cell < plan.width * plan.height; ++cell) {
    const auto on = [&](const Somebody& somebody) { return somebody.away(plan.centre_of(cell)) < 0.0; };
    if (std::any_of(people.begin(), people.end(), on)) plan.cells[static_cast<std::size_t>(cell)] = 100;
  }
  const Ways ways = ways_from(plan, nearest_place(plan, plan.cell_at({start.x, start.y}), radius, 0.5), radius, radius);
  std::vector<Point> places;
  for (int cell = 0; cell < plan.width * plan.height; ++cell) {
    if (ways.reach(cell)) places.push_back(plan.centre_of(cell));
  }
  return places;
}

/// Whether most of somebody can be seen from one of these places, from 1 to 3 m away.
bool can_be_seen(const Somebody& somebody, const std::vector<Point>& places, const Floor& floor) {
  std::vector<Point> body;
  for (const double along : {-0.4, -0.2, 0.0, 0.2, 0.4}) {
    for (const double across : {-0.4, 0.0, 0.4}) {
      body.push_back(somebody.pose * Point(along * somebody.length, across * somebody.width));
    }
  }
  return std::any_of(places.begin(), places.end(), [&](const Point& place) {
    const double away = (place - Point(somebody.pose.x, somebody.pose.y)).norm();
    if (away < 1.0 || away > 3.0) return false;
    const auto seen = std::count_if(body.begin(), body.end(), [&](const Point& p) {
      const Point way = p - place;
      return std::isinf(floor.distance(place, std::atan2(way.y(), way.x()), way.norm()));
    });
    return seen * 10 >= static_cast<std::ptrdiff_t>(body.size()) * 7;
  });
}

/// Whether the body of the robot is on somebody.
bool touches(const Pose& robot, const SimulationConfig& body, const Somebody& person) {
  constexpr double kStep = 0.05;  // [m]
  for (double x = -body.front; x < body.front + kStep; x += kStep) {
    for (double y = -body.side; y < body.side + kStep; y += kStep) {
      if (person.away(robot * Point(std::min(x, body.front), std::min(y, body.side))) < 0.0) return true;
    }
  }
  return false;
}

}  // namespace

Exploration explore(const Task& task, const std::function<void(const Moment&)>& watch) {
  constexpr int kPictureEvery = 2;  // turns of the laser
  const SimulationConfig simulation;
  const std::vector<Somebody> people = task.people.value_or(std::vector<Somebody>());
  SimulatedRobot robot(task.floor, task.start, task.seed, simulation);
  SimulatedCamera camera(task.floor, people, task.seed, task.detector);
  NavigatorConfig config;
  if (task.people) config.camera = Camera();
  Pilot pilot(config);

  std::vector<Pose> really, way;
  std::vector<char> touching(people.size(), 0);
  int steps_on_people = 0;
  Command command;
  double time = 0.0;
  for (int step = 0; !pilot.navigator().finished() && time < task.most; ++step) {
    really.push_back(robot.pose());
    const Pose before = robot.odometry();
    const Scan scan = robot.drive(command);
    std::optional<Shot> shot;
    if (task.people && step % kPictureEvery == 0) shot = camera.look(robot.pose());
    command = pilot.steer(scan, before, robot.odometry(), time, shot ? &*shot : nullptr);
    way.push_back(pilot.slam().pose());
    for (std::size_t i = 0; i < people.size(); ++i) {
      const bool now = touches(robot.pose(), simulation, people[i]);
      steps_on_people += now && !touching[i];
      touching[i] = now;
    }
    if (watch && pilot.has_new_plan()) {
      const Navigator& navigator = pilot.navigator();
      watch({time, *pilot.slam().map(), pilot.robot(), pilot.robot() * pilot.hits(), way, navigator.plan(),
             navigator.searched()});
    }
    time = (step + 1) * simulation.step;
  }

  if (!pilot.slam().map()) throw std::runtime_error("no map: the laser never saw a wall");
  Exploration result;
  result.finished = pilot.navigator().finished();
  const std::vector<Point> places = places_in_reach(task.floor, people, task.start);
  const GridMap map = with_cells_of(config.explorer.cell, grid_map(*pilot.slam().map()));
  const auto known = std::count_if(places.begin(), places.end(), [&](const Point& place) {
    const int cell = map.cell_at(task.start.inverse() * place);
    return cell >= 0 && map.free(cell);
  });
  result.explored = static_cast<double>(known) / static_cast<double>(std::max<std::size_t>(1, places.size()));
  for (const Somebody& somebody : people) result.in_reach.push_back(can_be_seen(somebody, places, task.floor));
  result.time = time;
  result.driven = robot.driven();
  result.bumps = robot.bumps();
  result.given_up = pilot.navigator().plan().given_up.size();
  result.steps_on_people = steps_on_people;
  result.really = std::move(really);
  for (const Pose& pose : way) result.thought.push_back(task.start * pose);
  for (Person person : pilot.navigator().searched().people) {
    if (!person.sure()) continue;
    person.place = task.start * person.place;
    person.keep_out = task.start * person.keep_out;
    result.found.push_back(person);
  }
  return result;
}

}  // namespace explorer
