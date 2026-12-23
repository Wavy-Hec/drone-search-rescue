// Reads the laser logs that indoor/scripts/make_lidar_log.py writes.
#pragma once

#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "lidar_slam/geometry.hpp"

namespace lidar_slam {

/// First line `angle_min angle_step range_min range_max sensor_x sensor_y`, then one line per scan:
/// `t odom_x odom_y odom_yaw range_0 range_1 ...`, with `inf` for a ray that met nothing.
class LaserLog {
 public:
  struct Record {
    double time = 0.0;
    Pose odometry;
    std::vector<double> ranges;
  };

  explicit LaserLog(const std::string& path) : path_(path), file_(path) {
    std::string line;
    if (!file_ || !std::getline(file_, line)) throw std::runtime_error("cannot read " + path);
    const std::vector<double> head = numbers(line);
    if (head.size() != 6) throw std::runtime_error(path + ": the first line must have 6 numbers");
    angle_min = head[0];
    angle_step = head[1];
    range_min = head[2];
    range_max = head[3];
    sensor = {head[4], head[5]};
  }

  /// The next scan; false at the end of the file.
  bool next(Record& record) {
    std::string line;
    if (!std::getline(file_, line)) return false;
    const std::vector<double> row = numbers(line);
    if (row.size() < 5) throw std::runtime_error(path_ + ": a scan needs a time, a pose and ranges");
    record.time = row[0];
    record.odometry = {row[1], row[2], row[3]};
    record.ranges.assign(row.begin() + 4, row.end());
    return true;
  }

  double angle_min = 0.0, angle_step = 0.0, range_min = 0.0, range_max = 0.0;
  Point sensor = Point::Zero();  ///< where the laser sits on the robot

 private:
  /// Not `stream >> double`: that cannot read "inf".
  static std::vector<double> numbers(const std::string& line) {
    std::vector<double> out;
    const char* at = line.c_str();
    for (char* end = nullptr;; at = end) {
      const double value = std::strtod(at, &end);
      if (end == at) return out;
      out.push_back(value);
    }
  }

  std::string path_;
  std::ifstream file_;
};

}  // namespace lidar_slam
