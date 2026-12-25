#include "exploration.hpp"

#include <cstddef>
#include <stdexcept>
#include <utility>

#include "explorer/ways.hpp"
#include "lidar_slam/turning_laser_slam.hpp"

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
    const int there = map.cell_at(plan.centre_of(cell));
    ++places;
    seen += there >= 0 && map.free(there);
  }
  return places > 0 ? static_cast<double>(seen) / places : 0.0;
}

}  // namespace

GridMap grid_map(const lidar_slam::OccupancyGrid& map) {
  return {map.resolution(), map.width(), map.height(), map.origin(), map.to_message()};
}

Exploration explore(const Floor& floor, const Pose& start, unsigned seed, double most, const ExplorerConfig& config,
                    const std::function<void(const Moment&)>& watch) {
  constexpr int kPlanEvery = 10;  // steps, that is once a second
  const SimulationConfig simulation;
  SimulatedRobot robot(floor, start, seed, simulation);
  lidar_slam::TurningLaserSlam slam;
  Explorer explorer(config);
  Follower follower;

  bool finished = false;
  std::vector<Pose> really, thought;
  Explorer::Plan plan;
  Command command;
  double time = 0.0;
  for (int step = 0; !finished && time < most; ++step) {
    really.push_back(robot.pose());
    const Pose before = robot.odometry();
    const Scan scan = robot.drive(command);
    thought.push_back(slam.process(scan, before, robot.odometry()));
    // that is where it was at the first ray; it has moved on since
    const Pose now = thought.back() * (before.inverse() * robot.odometry());
    if (step % kPlanEvery == 0 && slam.best().map()) {
      plan = explorer.plan(grid_map(*slam.best().map()), now, time);
      if (watch) watch({time, *slam.best().map(), now, now * scan.hits, thought, plan});
      finished = plan.explored && plan.way.empty();
    }
    command = follower.steer(plan.way, now, scan.hits);
    time = (step + 1) * simulation.step;
  }

  if (!slam.best().map()) throw std::runtime_error("no map: the laser never saw a wall");
  lidar_slam::OccupancyGrid map = *slam.best().map();
  const double explored = share_explored(floor, start, coarser(grid_map(map), config.coarser));
  return {finished,          explored,           time,          robot.driven(), robot.bumps(), plan.given_up.size(),
          std::move(really), std::move(thought), std::move(map)};
}

}  // namespace explorer
