#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#include "simulated_robot.hpp"

using namespace explorer;

namespace {

/// A hall, 10 m x 6 m between the walls, in cells of 10 cm. The walls are one cell thick.
Floor hall() {
  Floor floor{0.1, 102, 62, std::vector<char>(102 * 62, 0)};
  for (int y = 0; y < 62; ++y) {
    for (int x = 0; x < 102; ++x) {
      if (x == 0 || y == 0 || x == 101 || y == 61) floor.walls[static_cast<std::size_t>(y * 102 + x)] = 1;
    }
  }
  return floor;
}

SimulationConfig exact() {
  SimulationConfig config;
  config.range_noise = config.speed_error = config.turn_error = config.speed_noise = config.turn_noise = 0.0;
  config.lag = 0.0;
  return config;
}

}  // namespace

TEST(Floor, IsReadFromAnImage) {
  const std::string path = ::testing::TempDir() + "floor.pgm";
  std::ofstream(path, std::ios::binary) << "P5\n# made by hand\n3 2\n255\n"
                                        << std::string("\xff\x00\xff\xff\xff\x10", 6);
  const Floor floor = read_floor(path, 0.5);
  EXPECT_EQ(floor.width, 3);
  EXPECT_EQ(floor.height, 2);
  EXPECT_TRUE(floor.wall_at({0.75, 0.75}));  // in the middle of the first row, and that is the upper one
  EXPECT_TRUE(floor.wall_at({1.25, 0.25}));
  EXPECT_FALSE(floor.wall_at({0.75, 0.25}));
  EXPECT_FALSE(floor.wall_at({0.25, 0.75}));
  EXPECT_TRUE(floor.wall_at({-0.1, 0.25}));  // beside it
  std::remove(path.c_str());
  EXPECT_THROW(read_floor(path, 0.5), std::runtime_error);
}

TEST(Floor, SaysHowFarTheNextWallIs) {
  const Floor floor = hall();
  EXPECT_NEAR(floor.distance({5.1, 3.1}, 0.0, 20.0), 5.0, 1e-9);
  EXPECT_NEAR(floor.distance({5.1, 3.1}, M_PI, 20.0), 5.0, 1e-9);
  EXPECT_NEAR(floor.distance({5.1, 3.1}, -M_PI / 2, 20.0), 3.0, 1e-9);
  EXPECT_NEAR(floor.distance({2.1, 3.1}, 0.7, 20.0), 3.0 / std::sin(0.7), 1e-9);
  EXPECT_EQ(floor.distance({5.1, 3.1}, 0.0, 4.9), std::numeric_limits<double>::infinity());
}

TEST(SimulatedRobot, DrivesAsItIsTold) {
  SimulatedRobot robot(hall(), {2.0, 3.0, 0.0}, 1, exact());
  for (int i = 0; i < 20; ++i) robot.drive({0.5, 0.0});
  EXPECT_NEAR(robot.pose().x, 3.0, 1e-9);
  EXPECT_NEAR(robot.pose().y, 3.0, 1e-9);
  EXPECT_NEAR(robot.driven(), 1.0, 1e-9);
  for (int i = 0; i < 10; ++i) robot.drive({0.0, 0.5});
  EXPECT_NEAR(robot.pose().yaw, 0.5, 1e-9);
  EXPECT_NEAR(robot.odometry().x, 1.0, 1e-9);  // from the start on, and this odometry is perfect
  EXPECT_NEAR(robot.odometry().yaw, 0.5, 1e-9);
}

TEST(SimulatedRobot, NeedsAMomentToGetGoing) {
  SimulationConfig config = exact();
  config.lag = 0.3;
  SimulatedRobot robot(hall(), {2.0, 3.0, 0.0}, 1, config);
  robot.drive({0.5, 0.0});
  EXPECT_GT(robot.driven(), 0.005);
  EXPECT_LT(robot.driven(), 0.03);
  for (int i = 0; i < 30; ++i) robot.drive({0.5, 0.0});
  const double before = robot.driven();
  robot.drive({0.5, 0.0});
  EXPECT_NEAR(robot.driven() - before, 0.05, 1e-4);
}

TEST(SimulatedRobot, SeesTheWallsFromWhereItsLaserSits) {
  SimulatedRobot robot(hall(), {5.0, 3.0, 0.0}, 1, exact());
  const Scan scan = robot.drive({});
  ASSERT_EQ(scan.hits.size(), 360U);
  EXPECT_EQ(scan.when.size(), 360U);
  EXPECT_EQ(robot.ranges().size(), 360U);
  for (const Point& hit : scan.hits) {  // in the robot's frame, so all of them lie on the walls around it
    const Point p = robot.pose() * hit;
    const double to_wall = std::min({p.x() - 0.1, 10.1 - p.x(), p.y() - 0.1, 6.1 - p.y()});
    EXPECT_NEAR(to_wall, 0.0, 1e-6);
  }
}

TEST(SimulatedRobot, MovesOnWhileItsLaserTurns) {
  SimulatedRobot robot(hall(), {5.0, 3.0, 0.0}, 1, exact());
  const Pose before = robot.pose();
  const Scan scan = robot.drive({0.5, 1.0});
  const Pose motion = before.inverse() * robot.pose();
  const auto beside_the_walls = [&](std::size_t i, const Pose& from) {
    const Point p = from * scan.hits[i];
    return std::abs(std::min({p.x() - 0.1, 10.1 - p.x(), p.y() - 0.1, 6.1 - p.y()}));
  };
  for (const std::size_t i : {0U, 90U, 200U, 359U}) {  // seen from where the robot was at that moment they fit
    const double share = scan.when[i];
    EXPECT_LT(beside_the_walls(i, before * Pose{share * motion.x, share * motion.y, share * motion.yaw}), 0.002) << i;
  }
  EXPECT_GT(beside_the_walls(300, before), 0.05);
}

TEST(SimulatedRobot, DoesNotGetThroughAWall) {
  SimulatedRobot robot(hall(), {9.0, 3.0, 0.0}, 1, exact());
  for (int i = 0; i < 60; ++i) robot.drive({0.5, 0.0});
  EXPECT_GT(robot.pose().x, 9.55);
  EXPECT_LT(robot.pose().x, 9.66);  // its front is at the wall
  EXPECT_EQ(robot.bumps(), 1);      // it still leans on it: that is one bump
  for (int i = 0; i < 20; ++i) robot.drive({-0.2, 0.0});
  EXPECT_LT(robot.pose().x, 9.3);
  for (int i = 0; i < 20; ++i) robot.drive({0.5, 0.0});
  EXPECT_EQ(robot.bumps(), 2);
}

TEST(SimulatedRobot, HasAnOdometryThatDrifts) {
  double worst = 0.0, best = 1e9;
  for (unsigned seed = 0; seed < 10; ++seed) {
    const Pose start{5.0, 1.0, 0.0};
    SimulatedRobot robot(hall(), start, seed);
    for (int i = 0; i < 1200; ++i) robot.drive({0.5, 0.25});  // round and round for two minutes
    const Pose really = start.inverse() * robot.pose();
    const double off = std::hypot(robot.odometry().x - really.x, robot.odometry().y - really.y);
    worst = std::max(worst, off);
    best = std::min(best, off);
    EXPECT_EQ(robot.bumps(), 0);
  }
  EXPECT_GT(worst, 0.5);
  EXPECT_LT(worst, 10.0);
  EXPECT_LT(best, worst);  // every seed is another robot
}
