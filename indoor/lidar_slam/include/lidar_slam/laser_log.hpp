// Reads the laser logs of indoor/scripts/make_lidar_log.py, and writes trajectories.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "lidar_slam/geometry.hpp"

namespace lidar_slam {

/// The numbers a line begins with. Not `stream >> double`: that cannot read "inf".
inline std::vector<double> numbers(const std::string& line) {
  std::vector<double> out;
  const char* at = line.c_str();
  char* end = nullptr;
  while (true) {
    const double value = std::strtod(at, &end);
    if (end == at) return out;  // no number any more
    out.push_back(value);
    at = end;
  }
}

/// First line `angle_min angle_step range_min range_max sensor_x sensor_y time_step`, then one line per scan:
/// `t odom_x odom_y odom_yaw range_0 range_1 ...`, with `inf` for a ray that met nothing. A line that begins with a
/// letter is a note about the scan that follows, for example what a camera has seen.
class LaserLog {
 public:
  struct Record {
    double time = 0.0;
    Pose odometry;
    std::vector<double> ranges;
    std::vector<std::string> notes;
  };

  explicit LaserLog(const std::string& path) : path_(path), file_(path) {
    std::string line;
    if (!file_ || !std::getline(file_, line)) throw std::runtime_error("cannot read " + path);
    const std::vector<double> head = numbers(line);
    if (head.size() != 7) throw std::runtime_error(path + ": the first line must have 7 numbers");
    angle_min = head[0];
    angle_step = head[1];
    range_min = head[2];
    range_max = head[3];
    sensor = {head[4], head[5]};
    time_step = head[6];
  }

  /// The next scan; false at the end of the file.
  bool next(Record& record) {
    std::string line;
    record.notes.clear();
    while (true) {
      if (!std::getline(file_, line)) return false;
      if (line.empty() || std::isalpha(static_cast<unsigned char>(line.front())) == 0) break;
      record.notes.push_back(line);
    }
    const std::vector<double> row = numbers(line);
    if (row.size() < 5) throw std::runtime_error(path_ + ": a scan needs a time, a pose and ranges");
    record.time = row[0];
    record.odometry = {row[1], row[2], row[3]};
    record.ranges.assign(row.begin() + 4, row.end());
    return true;
  }

  /// The hits of a scan, with their times from 0, the first ray, to 1, the last.
  Scan scan_of(const Record& record) const {
    Scan scan;
    scan.sensor = sensor;
    for (std::size_t i = 0; i < record.ranges.size(); ++i) {
      const double range = record.ranges[i], angle = angle_min + static_cast<double>(i) * angle_step;
      if (!(range >= range_min && range <= range_max)) continue;  // also drops inf and NaN
      scan.hits.push_back(sensor + range * Point(std::cos(angle), std::sin(angle)));
      scan.when.push_back(static_cast<double>(i) / std::max(1.0, static_cast<double>(record.ranges.size()) - 1.0));
    }
    return scan;
  }

  /// The odometry at the last ray of a scan: on the way to where the robot was at the next scan.
  Pose odometry_after(const Record& record, const Record& next) const {
    const double turn = time_step * (static_cast<double>(record.ranges.size()) - 1.0);
    const double until_next = next.time - record.time;
    if (!(turn > 0.0 && until_next > 0.0)) return record.odometry;  // a snapshot, or a clock that was set back
    const double share = std::min(1.0, turn / until_next);          // the next scan cannot begin before this one ends
    return record.odometry * part_of(record.odometry.inverse() * next.odometry, share);
  }

  double angle_min = 0.0, angle_step = 0.0, range_min = 0.0, range_max = 0.0;
  Point sensor = Point::Zero();  ///< where the laser sits on the robot
  double time_step = 0.0;        ///< from one ray to the next [s]; 0 if they were all measured in one moment

 private:
  std::string path_;
  std::ifstream file_;
};

/// Poses over time in the TUM format, `t x y z qx qy qz qw`. Without a path it writes nothing.
class TrajectoryFile {
 public:
  explicit TrajectoryFile(const std::string& path = "") {
    if (path.empty()) return;
    file_.open(path);
    if (!file_) throw std::runtime_error("cannot write " + path);
    file_.setf(std::ios::fixed);
    file_.precision(6);
  }

  void add(double time, const Pose& pose) {
    if (!file_.is_open()) return;
    file_ << time << ' ' << pose.x << ' ' << pose.y << " 0 0 0 " << std::sin(0.5 * pose.yaw) << ' '
          << std::cos(0.5 * pose.yaw) << '\n';
  }

 private:
  std::ofstream file_;
};

}  // namespace lidar_slam
