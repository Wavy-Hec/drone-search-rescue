// Steer a robot without ROS: read what it measures, and say at once what it has to do.
//
//   pilot [--front M] [--side M] [--narrow M] [--speed M/S] [--turn-rate RAD/S] [--sideways M/S]
//         [--camera [--camera-ahead M]] [--film FOLDER [--every S]] < LOG
//
// LOG is a laser log as indoor/indoor_sar/lidar_log.py writes it, line by line while the robot moves. The answer to
// every scan is a line of nine numbers: how fast the robot has to go forwards and to the left [m/s] and to turn
// [rad/s], 1 when it is done and 0 before, how many places it has given up on, where it is on its map, x, y [m] and
// yaw [rad], and how many people it has found.
//
// --front, --side: how far the robot reaches from its middle. --narrow: it fits where the walls are farther than this
// from its middle. --sideways: a robot with legs may step sideways. --film writes what it knows, once a second or every
// S seconds, and at the end, see film.hpp.
//
// --camera: the robot looks for people, and goes only where its camera has looked. Before the scan that goes with a
// picture the log has a line `picture`. Then comes `person score x y x y ...` for everybody the detector has found: how
// sure it is, from 0 to 1, and points of them on the floor, as the robot sees them [m]. And `obstacles x y x y ...` are
// points of everything that lies on the floor, whether the detector knows it or not. --camera-ahead is how far ahead of
// the middle of the robot the camera sits, 0.4 m if nothing is said.

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "explorer/pilot.hpp"
#include "film.hpp"
#include "lidar_slam/laser_log.hpp"
#include "options.hpp"

namespace {

using namespace explorer;

/// What the picture shows that goes with a scan, if there is one.
std::optional<Shot> shot_in(const std::vector<std::string>& notes) {
  std::optional<Shot> shot;
  for (const std::string& note : notes) {
    if (note == "picture") shot.emplace();
    const bool person = note.rfind("person ", 0) == 0;
    if (!person && note.rfind("obstacles ", 0) != 0) continue;
    const std::vector<double> row = lidar_slam::numbers(note.substr(note.find(' ') + 1));
    const std::size_t first = person ? 1 : 0;  // of the points
    if (!shot || row.size() < first || (row.size() - first) % 2 != 0) {
      throw std::runtime_error("pilot: cannot read: " + note);
    }
    std::vector<Point> points;
    for (std::size_t i = first; i < row.size(); i += 2) points.emplace_back(row[i], row[i + 1]);
    if (person) {
      shot->people.push_back({row[0], points});
    } else {
      shot->obstacles = points;
    }
  }
  return shot;
}

void run(const NavigatorConfig& config, const std::string& film, double every) {
  lidar_slam::LaserLog log("/dev/stdin");
  if (log.time_step > 0.0) throw std::runtime_error("pilot: needs scans whose rays were all measured in one moment");
  Pilot pilot(config);
  const Navigator& navigator = pilot.navigator();
  std::vector<Pose> way;
  lidar_slam::LaserLog::Record record;
  double next_moment = 0.0;
  const auto film_it = [&] {
    write_moment(film, {record.time, *pilot.slam().map(), pilot.robot(), pilot.robot() * pilot.hits(), way,
                        navigator.plan(), navigator.searched()});
    next_moment = record.time + every;
  };
  std::size_t rays = 0;
  while (log.next(record)) {
    if (rays == 0) rays = record.ranges.size();
    if (record.ranges.size() != rays) throw std::runtime_error("pilot: a scan is not complete");
    const std::optional<Shot> shot = shot_in(record.notes);
    const Command command =
        pilot.steer(log.scan_of(record), record.odometry, record.odometry, record.time, shot ? &*shot : nullptr);
    const Pose& robot = pilot.robot();
    const std::vector<Person>& people = navigator.searched().people;
    const auto found = std::count_if(people.begin(), people.end(), [](const Person& person) { return person.sure(); });
    std::printf("%.3f %.3f %.3f %d %zu %.4f %.4f %.4f %td\n", command.forward, command.left, command.turn,
                navigator.finished(), navigator.plan().given_up.size(), robot.x, robot.y, robot.yaw, found);
    std::fflush(stdout);
    way.push_back(robot);
    if (!film.empty() && pilot.has_new_plan() && record.time > next_moment - 1e-6) film_it();
  }
  if (!film.empty() && pilot.slam().map()) film_it();
}

}  // namespace

int main(int argc, char** argv) {
  NavigatorConfig config;
  Body& body = config.body;
  Camera camera;
  std::string film;
  double every = 1.0;
  const std::map<std::string, double*> numbers = {{"--front", &body.front},
                                                  {"--side", &body.side},
                                                  {"--narrow", &config.explorer.narrow},
                                                  {"--speed", &body.speed},
                                                  {"--turn-rate", &body.turn_rate},
                                                  {"--sideways", &body.sideways},
                                                  {"--every", &every},
                                                  {"--camera-ahead", &camera.mount.x}};
  bool understood = true, with_camera = false;
  for (int i = 1; understood && i < argc; ++i) {
    const std::string arg = argv[i];
    const auto option = numbers.find(arg);
    if (arg == "--camera") {
      with_camera = true;
    } else if (i + 1 == argc) {
      understood = false;  // all others have a value
    } else if (option != numbers.end()) {
      const std::optional<double> value = number(argv[++i]);
      understood = value && (*value > 0.0 || arg == "--camera-ahead" || (*value == 0.0 && arg == "--sideways"));
      if (understood) *option->second = *value;
    } else {
      understood = arg == "--film";
      film = argv[++i];
    }
  }
  if (with_camera) config.camera = camera;  // only now: --camera-ahead may come after --camera
  if (!understood) {
    std::cerr << "usage: pilot [--front M] [--side M] [--narrow M] [--speed M/S] [--turn-rate RAD/S] "
                 "[--sideways M/S] [--camera [--camera-ahead M]] [--film FOLDER [--every S]] < LOG\n";
    return kWrongUsage;
  }
  try {
    run(config, film, every);
    return EXIT_SUCCESS;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
