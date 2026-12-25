// run_log from the outside: a log goes in, the trajectory and the map come out.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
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

/// A trajectory from a file: the poses, and when.
struct Way {
  std::vector<double> times;
  std::vector<Pose> poses;
};

Way way_in(const std::string& path) {
  std::ifstream in(path);
  Way way;
  double t, x, y, z, qx, qy, qz, qw;
  while (in >> t >> x >> y >> z >> qx >> qy >> qz >> qw) {
    way.times.push_back(t);
    way.poses.push_back({x, y, 2.0 * std::atan2(qz, qw)});
  }
  return way;
}

double distance(const Pose& a, const Pose& b) { return std::hypot(a.x - b.x, a.y - b.y); }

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

  const Way way = way_in(file("drive.tum"));
  ASSERT_EQ(way.poses.size(), 79U);  // all but the last one: how the robot moved during it is not in the log
  for (std::size_t i = 0; i < way.poses.size(); ++i) {
    EXPECT_NEAR(way.times[i], 0.1 * static_cast<double>(i), 1e-6);
    EXPECT_LT(distance(way.poses[i], truth[i]), 0.02) << "at scan " << i;
    EXPECT_NEAR(wrap_angle(way.poses[i].yaw - truth[i].yaw), 0.0, 0.01) << "at scan " << i;
  }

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

TEST(RunLog, WritesTheWayAsItKnowsItInTheEnd) {
  DrivingRobot robot;
  robot.random.seed(5);
  std::vector<Pose> truth;
  std::ofstream log(file("block.log"));
  log << head(0.0);
  robot.once_round([&](const Scan& scan) {
    log << line(0.1 * static_cast<double>(truth.size()), robot.odometry, scan);
    truth.push_back(robot.truth);
  });
  log.close();
  std::filesystem::remove_all(file("movie"));
  std::filesystem::create_directory(file("movie"));
  ASSERT_EQ(run_log(file("block.log") + " --trajectory " + file("block.tum") + " --corrected " + file("better.tum") +
                    " --movie " + file("movie")),
            0);
  const Way then = way_in(file("block.tum")), now = way_in(file("better.tum"));
  ASSERT_EQ(then.poses.size(), truth.size());
  EXPECT_EQ(now.times, then.times);
  double worst_then = 0.0, worst_now = 0.0;
  for (std::size_t i = 0; i < truth.size(); ++i) {
    worst_then = std::max(worst_then, distance(then.poses[i], truth[i]));
    worst_now = std::max(worst_now, distance(now.poses[i], truth[i]));
  }
  EXPECT_GT(worst_then, 0.9);
  EXPECT_LT(worst_now, 0.7);

  // for the movie: maps, and with each the way until then, as the robot knew it at that moment
  std::vector<std::string> pictures;
  for (const auto& entry : std::filesystem::directory_iterator(file("movie"))) {
    if (entry.path().extension() == ".pgm") pictures.push_back(entry.path().stem().string());
  }
  std::sort(pictures.begin(), pictures.end());
  ASSERT_GT(pictures.size(), 10U);
  for (const std::string& scan : pictures) {
    const Way way = way_in(file("movie") + "/" + scan + ".tum");
    const std::size_t i = std::stoul(scan);
    ASSERT_EQ(way.poses.size(), i + 1);
    EXPECT_EQ(way.times.back(), then.times[i]);
    EXPECT_NEAR(distance(way.poses.back(), then.poses[i]), 0.0, 1e-5);
  }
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
