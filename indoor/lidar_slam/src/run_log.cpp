// Run the SLAM on a recorded laser log, without ROS: as fast as it goes, and the same result every time.
//
//   run_log LOG [--trajectory OUT.tum] [--map OUT.pgm] [--movie FOLDER]
//
// --movie also writes the map every few metres of the drive: FOLDER/000123.pgm is the map after scan 123.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "laser_log.hpp"
#include "lidar_slam/slam.hpp"

namespace {

using lidar_slam::LaserLog;
using lidar_slam::Point;
using lidar_slam::Pose;
using lidar_slam::Scan;
using lidar_slam::TrajectoryFile;

Scan scan_of(const LaserLog& log, const std::vector<double>& ranges) {
  Scan scan;
  scan.sensor = log.sensor;
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    if (!(ranges[i] >= log.range_min && ranges[i] <= log.range_max)) continue;  // also drops inf and NaN
    const double angle = log.angle_min + static_cast<double>(i) * log.angle_step;
    scan.hits.push_back(log.sensor + ranges[i] * Point(std::cos(angle), std::sin(angle)));
  }
  return scan;
}

/// The grey of a cell in the image of the map: walls black, free ground white, unknown in between.
char grey_of(std::int8_t cell) {
  if (cell < 0) return static_cast<char>(205);
  return static_cast<char>(cell == 0 ? 254 : 0);
}

void write_pgm(const lidar_slam::OccupancyGrid& map, const std::string& path) {
  const std::vector<std::int8_t> cells = map.to_message();
  std::ofstream out(path, std::ios::binary);
  out << "P5\n" << map.width() << ' ' << map.height() << "\n255\n";
  for (int y = map.height() - 1; y >= 0; --y) {  // an image starts at the top
    for (int x = 0; x < map.width(); ++x) {
      out.put(grey_of(
          cells[static_cast<std::size_t>(y) * static_cast<std::size_t>(map.width()) + static_cast<std::size_t>(x)]));
    }
  }
  if (!out) throw std::runtime_error("cannot write " + path);
}

/// The name of a map in the folder of the movie.
std::string numbered(const std::string& folder, std::size_t scan) {
  const std::string number = std::to_string(scan);
  return folder + "/" + std::string(number.size() < 6 ? 6 - number.size() : 0, '0') + number + ".pgm";
}

void run(const std::string& log_path, const std::string& trajectory_path, const std::string& map_path,
         const std::string& movie_folder) {
  LaserLog log(log_path);
  TrajectoryFile trajectory(trajectory_path);
  lidar_slam::Slam slam;
  LaserLog::Record record;
  std::vector<double> milliseconds;
  constexpr double kMovieStep = 3.6;  // from picture to picture [m]; turning by 1 rad counts as 0.3 m
  double until_picture = 0.0;
  Pose last;
  while (log.next(record)) {
    const Scan scan = scan_of(log, record.ranges);
    const auto start = std::chrono::steady_clock::now();
    const Pose pose = slam.process(scan, record.odometry);
    milliseconds.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    trajectory.add(record.time, pose);

    const Pose moved = last.inverse() * pose;
    until_picture -= std::hypot(moved.x, moved.y) + 0.3 * std::abs(moved.yaw);
    last = pose;
    if (!movie_folder.empty() && until_picture <= 0.0 && slam.map()) {
      write_pgm(*slam.map(), numbered(movie_folder, slam.scans() - 1));
      until_picture = kMovieStep;
    }
  }
  if (milliseconds.empty()) throw std::runtime_error(log_path + ": no scans");
  if (!map_path.empty()) write_pgm(*slam.map(), map_path);

  std::sort(milliseconds.begin(), milliseconds.end());
  std::cout << slam.scans() << " scans, " << slam.keyframes() << " drawn, " << slam.refused() << " refused; "
            << milliseconds[milliseconds.size() / 2] << " ms per scan (median), "
            << milliseconds[milliseconds.size() * 99 / 100] << " ms (99 %)\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string log, trajectory, map, movie;
  bool understood = true;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--trajectory" && i + 1 < argc) {
      trajectory = argv[++i];
    } else if (arg == "--map" && i + 1 < argc) {
      map = argv[++i];
    } else if (arg == "--movie" && i + 1 < argc) {
      movie = argv[++i];
    } else if (log.empty() && arg.rfind("--", 0) != 0) {
      log = arg;
    } else {
      understood = false;
    }
  }
  if (log.empty() || !understood) {
    std::cerr << "usage: run_log LOG [--trajectory OUT.tum] [--map OUT.pgm] [--movie FOLDER]\n";
    return 2;
  }
  try {
    run(log, trajectory, map, movie);
  } catch (const std::exception& e) {
    std::cerr << "run_log: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
