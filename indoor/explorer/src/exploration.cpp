#include "exploration.hpp"

#include <cstddef>
#include <stdexcept>
#include <utility>

#include "explorer/ways.hpp"

namespace explorer {
namespace {

/// Share of the floor that is on the robot's map: of the places it can get to through passages of 0.9 m, its own
/// length.
double share_explored(const Floor& floor, const Pose& start, const GridMap& map) {
  constexpr double radius = 0.45;
  GridMap plan{floor.resolution, floor.width, floor.height, Point::Zero(), {}};
  for (const char wall : floor.walls) plan.cells.push_back(wall ? 100 : 0);
  plan = coarser(plan, 1);
  const Ways ways = ways_from(plan, nearest_place(plan, plan.cell_at({start.x, start.y}), radius, 0.5), radius, radius);
  int places = 0, seen = 0;
  for (int cell = 0; cell < plan.width * plan.height; ++cell) {
    if (!ways.reach(cell)) continue;
    const int there = map.cell_at(start.inverse() * plan.centre_of(cell));
    ++places;
    seen += there >= 0 && map.free(there);
  }
  return places > 0 ? static_cast<double>(seen) / places : 0.0;
}

}  // namespace

Exploration explore(const Floor& floor, const Pose& start, unsigned seed, double most, const ExplorerConfig& config,
                    const std::function<void(const Moment&)>& watch) {
  const SimulationConfig simulation;
  SimulatedRobot robot(floor, start, seed, simulation);
  Pilot pilot(config);

  std::vector<Pose> really, way;
  Command command;
  double time = 0.0;
  for (int step = 0; !pilot.finished() && time < most; ++step) {
    really.push_back(robot.pose());
    const Pose before = robot.odometry();
    const Scan scan = robot.drive(command);
    command = pilot.steer(scan, before, robot.odometry(), time);
    way.push_back(pilot.slam().pose());
    if (watch && pilot.has_new_plan()) {
      watch({time, *pilot.slam().map(), pilot.robot(), pilot.robot() * scan.hits, way, pilot.plan()});
    }
    time = (step + 1) * simulation.step;
  }

  if (!pilot.slam().map()) throw std::runtime_error("no map: the laser never saw a wall");
  lidar_slam::OccupancyGrid map = *pilot.slam().map();
  const double explored = share_explored(floor, start, coarser(grid_map(map), config.coarser));
  std::vector<Pose> thought;
  for (const Pose& pose : way) thought.push_back(start * pose);
  return {pilot.finished(),  explored,           time,
          robot.driven(),    robot.bumps(),      pilot.plan().given_up.size(),
          std::move(really), std::move(thought), std::move(map)};
}

}  // namespace explorer
