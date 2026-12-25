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
#include "lidar_slam/turning_laser_slam.hpp"

namespace {

using lidar_slam::LaserLog;
using lidar_slam::Pose;
using lidar_slam::TrajectoryFile;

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
  lidar_slam::TurningLaserSlam slam;
  LaserLog::Record record, next;
  std::vector<double> milliseconds;
  constexpr double kMovieStep = 3.6;  // from picture to picture [m]; turning by 1 rad counts as 0.3 m
  double until_picture = 0.0;
  Pose last;
  bool more = log.next(record);
  while (more) {
    more = log.next(next);
    if (!more && log.time_step > 0.0) break;  // how the robot moved during the last scan is not in the log
    const Pose odometry_after = more ? log.odometry_after(record, next) : record.odometry;
    const lidar_slam::Scan scan = log.scan_of(record);
    const auto start = std::chrono::steady_clock::now();
    const Pose pose = slam.process(scan, record.odometry, odometry_after);
    milliseconds.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    trajectory.add(record.time, pose);

    const Pose moved = last.inverse() * pose;
    until_picture -= std::hypot(moved.x, moved.y) + 0.3 * std::abs(moved.yaw);
    last = pose;
    if (!movie_folder.empty() && until_picture <= 0.0 && slam.best().map()) {
      write_pgm(*slam.best().map(), numbered(movie_folder, slam.best().scans() - 1));
      until_picture = kMovieStep;
    }
    std::swap(record, next);
  }
  if (milliseconds.empty()) throw std::runtime_error(log_path + ": no scans");
  const lidar_slam::Slam& best = slam.best();
  if (!map_path.empty()) {
    if (!best.map()) throw std::runtime_error(log_path + ": no scan to begin a map with");
    write_pgm(*best.map(), map_path);
  }

  std::sort(milliseconds.begin(), milliseconds.end());
  std::cout << best.scans() << " scans, " << best.keyframes() << " drawn, " << best.refused() << " refused; "
            << milliseconds[milliseconds.size() / 2] << " ms per scan (median), "
            << milliseconds[milliseconds.size() * 99 / 100] << " ms (99 %)"
            << (slam.backwards() ? "; the rays are listed backwards" : "") << "\n";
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
