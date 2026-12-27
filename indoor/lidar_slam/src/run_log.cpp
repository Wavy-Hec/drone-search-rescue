// Run the SLAM on a recorded laser log, without ROS: as fast as it goes, and the same result every time.
//
//   run_log LOG [--trajectory OUT.tum] [--corrected OUT.tum] [--map OUT.pgm] [--movie FOLDER]
//
// --trajectory: where the robot thought it was, at every scan. --corrected: the same as it knows it in the end, because
// closing a loop also corrects the way behind it. That one fits the map.
//
// --movie writes the map every few metres of the drive: FOLDER/000123.pgm is the map after scan 123, and
// FOLDER/000123.tum the way until then.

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

#include "lidar_slam/laser_log.hpp"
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

void write_path(const std::vector<double>& times, const std::vector<Pose>& path, const std::string& file) {
  TrajectoryFile out(file);
  for (std::size_t i = 0; i < path.size(); ++i) out.add(times[i], path[i]);
}

/// The files of the movie for one scan, without their endings.
std::string numbered(const std::string& folder, std::size_t scan) {
  const std::string number = std::to_string(scan);
  return folder + "/" + std::string(number.size() < 6 ? 6 - number.size() : 0, '0') + number;
}

struct Files {
  std::string log, trajectory, corrected, map, movie;  ///< the first is read, the others are written if not empty
};

void run(const Files& files) {
  LaserLog log(files.log);
  TrajectoryFile trajectory(files.trajectory);
  lidar_slam::TurningLaserSlam slam;
  LaserLog::Record record, next;
  std::vector<double> times, milliseconds;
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
    times.push_back(record.time);

    const Pose moved = last.inverse() * pose;
    until_picture -= std::hypot(moved.x, moved.y) + 0.3 * std::abs(moved.yaw);
    last = pose;
    if (!files.movie.empty() && until_picture <= 0.0 && slam.best().map()) {
      const std::string name = numbered(files.movie, slam.best().scans() - 1);
      write_pgm(*slam.best().map(), name + ".pgm");
      write_path(times, slam.best().path(), name + ".tum");
      until_picture = kMovieStep;
    }
    std::swap(record, next);
  }
  if (milliseconds.empty()) throw std::runtime_error(files.log + ": no scans");
  const lidar_slam::Slam& best = slam.best();
  if (!files.corrected.empty()) write_path(times, best.path(), files.corrected);
  if (!files.map.empty()) {
    if (!best.map()) throw std::runtime_error(files.log + ": no scan to begin a map with");
    write_pgm(*best.map(), files.map);
  }

  std::sort(milliseconds.begin(), milliseconds.end());
  std::cout << best.scans() << " scans, " << best.keyframes() << " drawn, " << best.refused() << " refused, "
            << best.corrections() << " corrections by loops; " << milliseconds[milliseconds.size() / 2]
            << " ms per scan (median), " << milliseconds[milliseconds.size() * 99 / 100] << " ms (99 %)"
            << (slam.backwards() ? "; the rays are listed backwards" : "") << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  Files files;
  bool understood = true;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--trajectory" && i + 1 < argc) {
      files.trajectory = argv[++i];
    } else if (arg == "--corrected" && i + 1 < argc) {
      files.corrected = argv[++i];
    } else if (arg == "--map" && i + 1 < argc) {
      files.map = argv[++i];
    } else if (arg == "--movie" && i + 1 < argc) {
      files.movie = argv[++i];
    } else if (files.log.empty() && arg.rfind("--", 0) != 0) {
      files.log = arg;
    } else {
      understood = false;
    }
  }
  if (files.log.empty() || !understood) {
    std::cerr << "usage: run_log LOG [--trajectory OUT.tum] [--corrected OUT.tum] [--map OUT.pgm] [--movie FOLDER]\n";
    return 2;
  }
  try {
    run(files);
  } catch (const std::exception& e) {
    std::cerr << "run_log: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
