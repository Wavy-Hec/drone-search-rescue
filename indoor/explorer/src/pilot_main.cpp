// Steer a robot without ROS: read what it measures, and say at once what it has to do.
//
//   pilot [--front M] [--side M] [--narrow M] [--speed M/S] [--turn-rate RAD/S] [--sideways M/S]
//         [--film FOLDER [--every S]] < LOG
//
// LOG is a laser log as indoor/indoor_sar/lidar_log.py writes it, line by line while the robot moves. The answer to
// every scan is a line of eight numbers: how fast the robot has to go forwards and to the left [m/s] and to turn
// [rad/s], 1 when it is done and 0 before, how many places it has given up on, and where it is on its map, x, y [m] and
// yaw [rad].
//
// --front, --side: how far the robot reaches from its middle. --narrow: it fits where the walls are farther than this
// from its middle. --sideways: a robot with legs may step sideways. --film writes what it knows, once a second or every
// S seconds, and at the end, see film.hpp.

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "explorer/pilot.hpp"
#include "film.hpp"
#include "laser_log.hpp"

namespace {

using namespace explorer;

void run(const ExplorerConfig& explorer, const Body& body, const std::string& film, double every) {
  lidar_slam::LaserLog log("/dev/stdin");
  if (log.time_step > 0.0) throw std::runtime_error("pilot: needs scans whose rays were all measured in one moment");
  Pilot pilot(explorer, body);
  std::vector<Pose> way;
  lidar_slam::LaserLog::Record record;
  lidar_slam::Scan scan;
  double next_picture = 0.0;
  const auto take_picture = [&] {
    const Pose& robot = pilot.robot();
    write_moment(film, {record.time, *pilot.slam().map(), robot, robot * scan.hits, way, pilot.plan()});
    next_picture = record.time + every;
  };
  std::size_t rays = 0;
  while (log.next(record)) {
    if (rays == 0) rays = record.ranges.size();
    if (record.ranges.size() != rays) throw std::runtime_error("pilot: a scan is not complete");
    scan = log.scan_of(record);
    const Command command = pilot.steer(scan, record.odometry, record.odometry, record.time);
    const Pose& robot = pilot.robot();
    std::printf("%.3f %.3f %.3f %d %zu %.4f %.4f %.4f\n", command.forward, command.left, command.turn, pilot.finished(),
                pilot.plan().given_up.size(), robot.x, robot.y, robot.yaw);
    std::fflush(stdout);
    way.push_back(robot);
    if (!film.empty() && pilot.has_new_plan() && record.time > next_picture - 1e-6) take_picture();
  }
  if (!film.empty() && pilot.slam().map()) take_picture();
}

}  // namespace

int main(int argc, char** argv) {
  ExplorerConfig explorer;
  Body body;
  std::string film;
  double every = 1.0;
  const std::map<std::string, double*> numbers = {
      {"--front", &body.front}, {"--side", &body.side},           {"--narrow", &explorer.narrow},
      {"--speed", &body.speed}, {"--turn-rate", &body.turn_rate}, {"--sideways", &body.sideways},
      {"--every", &every}};
  bool understood = argc % 2 == 1;  // every option has a value
  for (int i = 1; understood && i < argc; i += 2) {
    const auto number = numbers.find(argv[i]);
    if (number != numbers.end()) {
      char* end = nullptr;
      *number->second = std::strtod(argv[i + 1], &end);
      const bool may_be_zero = number->second == &body.sideways;
      understood = *end == '\0' && std::isfinite(*number->second) &&
                   (*number->second > 0.0 || (may_be_zero && *number->second == 0.0));
    } else {
      understood = std::string(argv[i]) == "--film";
      film = argv[i + 1];
    }
  }
  if (!understood) {
    std::cerr << "usage: pilot [--front M] [--side M] [--narrow M] [--speed M/S] [--turn-rate RAD/S] "
                 "[--sideways M/S] [--film FOLDER [--every S]] < LOG\n";
    return EXIT_FAILURE;
  }
  try {
    run(explorer, body, film, every);
    return EXIT_SUCCESS;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
