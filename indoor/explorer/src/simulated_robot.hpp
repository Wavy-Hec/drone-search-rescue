// A robot with a laser on a floor plan, to test the explorer and the SLAM without a real one.
#pragma once

#include <random>
#include <string>
#include <vector>

#include "explorer/body.hpp"
#include "lidar_slam/geometry.hpp"

namespace explorer {

using lidar_slam::Scan;

/// Which cells of a floor are walls. The corner with the smallest x and y is (0, 0).
struct Floor {
  double resolution = 0.0;  ///< size of a cell [m]
  int width = 0;
  int height = 0;
  std::vector<char> walls;  ///< in rows, the first one has the smallest y

  /// Whether there is a wall at this place. Beside the floor there is.
  bool wall_at(const Point& p) const;
  /// How far it is from here to the next wall in the direction `angle` [m]. Endless if that is more than `most`.
  double distance(const Point& from, double angle, double most) const;
};

/// Read a floor plan from a grey PGM image, the first row at the top. Dark pixels are walls. Throws std::runtime_error.
Floor read_floor(const std::string& path, double resolution);

struct SimulationConfig {
  double step = 0.1;            ///< time of one turn of the laser [s]
  double front = Body().front;  ///< its outline, as the follower knows it
  double side = Body().side;
  double lag = 0.3;  ///< the robot needs about this long until it drives as it is told [s]
  // the laser
  Point laser{0.12, 0.0};
  int rays = 360;
  double range = 8.0;          ///< [m]
  double range_noise = 0.015;  ///< standard deviation [m]
  // the odometry: standard deviations, the first two stay the same during a drive
  double speed_error = 0.03;  ///< share of the speed
  double turn_error = 0.003;  ///< [rad/s]
  double speed_noise = 0.05;  ///< [m/s]
  double turn_noise = 0.02;   ///< [rad/s]
};

class SimulatedRobot {
 public:
  SimulatedRobot(Floor floor, const Pose& start, unsigned seed, const SimulationConfig& config = {});

  /// Drive for one step, and return what the laser has seen meanwhile. It turns while the robot moves on.
  Scan drive(const Command& command);

  const Pose& pose() const { return pose_; }                     ///< where it really is
  const Pose& odometry() const { return odometry_; }             ///< where it thinks it is, seen from its start
  const std::vector<double>& ranges() const { return ranges_; }  ///< of the last step, endless where nothing was seen
  int bumps() const { return bumps_; }       ///< how often it has run into a wall. Then it stands still
  double driven() const { return driven_; }  ///< [m]

 private:
  bool fits(const Pose& pose) const;

  Floor floor_;
  SimulationConfig config_;
  std::mt19937 random_;
  std::normal_distribution<double> normal_{0.0, 1.0};
  double speed_scale_, turn_bias_;
  Pose pose_, odometry_;
  Command speed_;  ///< how fast it is
  std::vector<double> ranges_;
  bool touching_ = false;
  int bumps_ = 0;
  double driven_ = 0.0;
};

}  // namespace explorer
