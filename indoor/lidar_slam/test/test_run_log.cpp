// run_log from the outside: a log goes in, the trajectory and the map come out.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "world.hpp"

using namespace lidar_slam;
using namespace lidar_slam::testing;

namespace {

std::string file(const std::string& name) { return ::testing::TempDir() + "run_log_" + name; }

int run_log(const std::string& arguments) {
  return std::system(("'" + std::string(RUN_LOG) + "' " + arguments + " > " + file("output.txt") + " 2>&1").c_str());
}

/// One line of a log: the time, the odometry and 360 ranges.
std::string line(double time, const Pose& odometry, const Scan& scan) {
  std::vector<double> ranges(360, std::numeric_limits<double>::infinity());
  for (std::size_t i = 0; i < scan.hits.size(); ++i) {
    ranges[static_cast<std::size_t>(std::lround(359.0 * scan.when[i]))] = scan.hits[i].norm();
  }
  std::ostringstream out;
  out << time << ' ' << odometry.x << ' ' << odometry.y << ' ' << odometry.yaw;
  for (const double r : ranges) out << ' ' << r;
  return out.str() + "\n";
}

/// A laser in the middle of the robot, a ray for every degree, `time_step` from one to the next [s].
std::string head(double time_step) {
  std::ostringstream out;
  out << "0.0 " << std::setprecision(12) << M_PI / 180.0 << " 0.1 8.0 0.0 0.0 " << time_step << "\n";
  return out.str();
}

}  // namespace

TEST(RunLog, FollowsARobotWhoseLaserTurns) {
  std::ofstream log(file("drive.log"));
  log << head(0.1 / 359.0);
  std::vector<Pose> truth(1);
  for (int i = 0; i < 80; ++i) {  // it stands for a moment, then it swings to and fro. The odometry is perfect here
    const Pose motion = i < 3 ? Pose{} : Pose{0.03, 0.0, i % 40 < 20 ? 0.1 : -0.1};
    log << line(0.1 * i, truth.back(), look(two_rooms(), truth.back(), 8.0, 0.0, nullptr, motion));
    truth.push_back(truth.back() * motion);
  }
  log.close();
  ASSERT_EQ(run_log(file("drive.log") + " --trajectory " + file("drive.tum") + " --map " + file("drive.pgm")), 0);

  std::ifstream trajectory(file("drive.tum"));
  double t, x, y, z, qx, qy, qz, qw;
  std::size_t poses = 0;
  while (trajectory >> t >> x >> y >> z >> qx >> qy >> qz >> qw) {
    ASSERT_LT(poses, truth.size());
    EXPECT_NEAR(t, 0.1 * static_cast<double>(poses), 1e-6);
    EXPECT_LT(std::hypot(x - truth[poses].x, y - truth[poses].y), 0.02) << "at scan " << poses;
    EXPECT_NEAR(wrap_angle(2.0 * std::atan2(qz, qw) - truth[poses].yaw), 0.0, 0.01) << "at scan " << poses;
    ++poses;
  }
  EXPECT_EQ(poses, 79U);  // all but the last one: how the robot moved during it is not in the log

  // an image of 60 x 60 m around the start, with the wall between the rooms 2 m to the right of its middle
  std::ifstream image(file("drive.pgm"), std::ios::binary);
  std::string format;
  std::size_t width = 0, height = 0, white = 0;
  image >> format >> width >> height >> white;
  image.get();
  ASSERT_EQ(format + " " + std::to_string(width) + " " + std::to_string(height), "P5 1200 1200");
  std::string cells(width * height, ' ');
  ASSERT_TRUE(image.read(cells.data(), static_cast<std::streamsize>(cells.size())));
  const auto grey = [&](double at_x, double at_y) {
    const auto column = static_cast<std::size_t>((at_x + 30.0) / 0.05),
               row = static_cast<std::size_t>((30.0 - at_y) / 0.05);
    return static_cast<int>(static_cast<unsigned char>(cells[row * width + column]));
  };
  EXPECT_EQ(grey(0.02, 0.02), 254);                              // free where it started
  EXPECT_EQ(std::min(grey(1.98, -1.02), grey(2.02, -1.02)), 0);  // a wall
  EXPECT_EQ(grey(20.0, 20.0), 205);                              // unknown
}

TEST(RunLog, SaysWhenItCannotDoItsWork) {
  EXPECT_NE(run_log("no/such/file.log"), 0);
  EXPECT_NE(run_log(""), 0);
  std::ofstream(file("empty.log")) << head(0.0);
  EXPECT_NE(run_log(file("empty.log")), 0);  // no scans
  std::ofstream(file("blind.log")) << head(0.0) << line(0.0, {}, {}) << line(0.1, {}, {});
  EXPECT_EQ(run_log(file("blind.log")), 0);  // a laser that sees nothing
  EXPECT_NE(run_log(file("blind.log") + " --map " + file("blind.pgm")), 0);
}
