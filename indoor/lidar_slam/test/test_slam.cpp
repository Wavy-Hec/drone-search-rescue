#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <random>

#include "lidar_slam/slam.hpp"
#include "world.hpp"

using namespace lidar_slam;
using namespace lidar_slam::testing;

namespace {
double distance(const Pose& a, const Pose& b) { return std::hypot(a.x - b.x, a.y - b.y); }

/// The SLAM on a robot that drives.
struct Drive {
  explicit Drive(unsigned seed) { robot.random.seed(seed); }

  DrivingRobot robot;
  Slam slam;
  Pose estimate;
  double worst = 0.0;
  std::vector<Pose> really;  ///< where the robot was at every scan

  void take(const Scan& scan) {
    estimate = slam.process(scan, robot.odometry);
    worst = std::max(worst, distance(estimate, robot.truth));
    really.push_back(robot.truth);
    if (really.size() % 50 == 0) slam.map();  // somebody looks at the map from time to time
  }
};

/// How many of the walls on the map, up to 6 m from `at`, are more than 15 cm beside a real one: 0 to 1.
double wrong_walls(const OccupancyGrid& map, const std::vector<Wall>& walls, const Point& at) {
  int all = 0, wrong = 0;
  for (int y = 0; y < map.height(); ++y) {
    for (int x = 0; x < map.width(); ++x) {
      const Point p = map.centre_of({x, y});
      if ((p - at).norm() > 6.0 || !map.occupied({x, y})) continue;
      ++all;
      wrong += std::none_of(walls.begin(), walls.end(), [&](const Wall& wall) {
        const Point along = wall.b - wall.a;
        const double share = std::clamp((p - wall.a).dot(along) / along.squaredNorm(), 0.0, 1.0);
        return (wall.a + share * along - p).norm() < 0.15;
      });
    }
  }
  return static_cast<double>(wrong) / std::max(all, 1);
}

Drive once_round(double askew = 0.0, double slip = 0.10) {
  Drive drive(5);
  drive.robot.once_round([&](const Scan& scan) { drive.take(scan); }, askew, slip);
  return drive;
}
}  // namespace

TEST(Slam, StartsWhereTheOdometryStarts) {
  Slam slam;
  EXPECT_FALSE(slam.map().has_value());
  const Pose start{3.0, -2.0, 1.0};
  const Pose p = slam.process(look(two_rooms(), {}), start);
  EXPECT_EQ(p.x, start.x);
  EXPECT_EQ(p.yaw, start.yaw);
  ASSERT_TRUE(slam.map().has_value());
  EXPECT_EQ(slam.keyframes(), 1U);
}

TEST(Slam, AStandingRobotDoesNotMoveOrRedrawItsMap) {
  Slam slam;
  std::mt19937 random(2);
  Pose p;
  for (int i = 0; i < 200; ++i) p = slam.process(look(two_rooms(), {}, 8.0, 0.01, &random), {});
  EXPECT_LT(std::hypot(p.x, p.y), 0.02);
  EXPECT_LT(std::abs(p.yaw), 0.005);
  EXPECT_EQ(slam.keyframes(), 1U);
}

TEST(Slam, FollowsTheRobotThroughTwoRoomsAndBackWhileTheOdometryDrifts) {
  const auto walls = two_rooms();
  Drive drive(3);
  std::vector<Point> lap = {{1.2, 0.6}, {3.0, 0.6}, {6.0, 2.0},   {6.0, -1.4}, {3.6, -1.2},
                            {3.0, 0.6}, {1.2, 0.6}, {-2.0, -1.2}, {0.0, 0.0}};
  for (int laps = 0; laps < 3; ++laps) drive.robot.to(walls, lap, [&](const Scan& scan) { drive.take(scan); });
  EXPECT_GT(distance(drive.robot.odometry, drive.robot.truth), 0.5);  // the odometry alone is lost by now
  EXPECT_LT(drive.worst, 0.05);                                       // the SLAM was never more than a cell off
  EXPECT_LT(std::abs(wrap_angle(drive.estimate.yaw - drive.robot.truth.yaw)), 0.01);
  EXPECT_EQ(drive.slam.refused(), 0U);

  // the map: free where the robot drove, a wall where the walls are
  const OccupancyGrid& map = *drive.slam.map();
  for (const Point& p : lap) EXPECT_FALSE(map.occupied(map.cell_at(p)));
  int on_wall = 0;
  const std::vector<Point> hits = look(walls, drive.robot.truth).hits;
  for (const Point& hit : hits) {
    const Cell c = map.cell_at(drive.robot.truth * hit);
    bool near = false;
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) near = near || map.occupied({c.x + dx, c.y + dy});
    }
    if (near) ++on_wall;
  }
  EXPECT_GT(on_wall, static_cast<int>(0.95 * static_cast<double>(hits.size())));
}

TEST(Slam, ClosesALoop) {
  const Drive drive = once_round();
  EXPECT_GT(drive.worst, 0.6);  // before it had recognised the start
  EXPECT_LT(distance(drive.estimate, drive.robot.truth), 0.06);
  EXPECT_LT(std::abs(wrap_angle(drive.estimate.yaw - drive.robot.truth.yaw)), 0.02);
  EXPECT_LT(wrong_walls(*drive.slam.map(), round_a_block(), {0.0, 0.0}), 0.02);  // no wall is there twice
  EXPECT_EQ(drive.slam.refused(), 0U);                                           // and the next scans fit again
}

TEST(Slam, ClosesASmallGapAtOnce) {
  // 20 cm: the scans could still be pulled towards walls that were drawn before the correction
  const Drive drive = once_round(0.0, 0.02);
  EXPECT_GT(drive.worst, 0.15);
  EXPECT_LT(distance(drive.estimate, drive.robot.truth), 0.03);
  EXPECT_EQ(drive.slam.corrections(), 1U);
}

TEST(Slam, CorrectsThePathBehindIt) {
  for (const double askew : {0.0, 1.0}) {
    const Drive drive = once_round(askew);
    const std::vector<Pose> path = drive.slam.path();
    ASSERT_EQ(path.size(), drive.really.size());
    EXPECT_NEAR(distance(path.back(), drive.estimate), 0.0, 1e-9);
    EXPECT_LT(distance(path.front(), drive.really.front()), 0.05);
    // Nobody knows on which of the two long sides it went wrong, so half of the metre remains at the far end. But the
    // corridors stay straight: their walls are known well, only not how far the robot came between them.
    double worst = 0.0, worst_yaw = 0.0;
    for (std::size_t i = 0; i < path.size(); ++i) {
      worst = std::max(worst, distance(path[i], drive.really[i]));
      worst_yaw = std::max(worst_yaw, std::abs(wrap_angle(path[i].yaw - drive.really[i].yaw)));
    }
    EXPECT_LT(worst, 0.7) << "askew " << askew;
    EXPECT_LT(worst_yaw, 0.015) << "askew " << askew;
  }
}

TEST(Slam, MakesTheMapLargerWhenTheRobotGoesFar) {
  // through a hall of 50 m, on a map that begins with 20 m x 20 m
  SlamConfig config;
  config.map_size = 20.0;
  Slam slam(config);
  const std::vector<Wall> hall = box(-3, -2, 47, 2);
  Pose truth;
  for (int i = 0; i <= 880; ++i) {
    truth.x = 0.05 * i;
    slam.process(look(hall, truth), truth);
    if (i == 0) {
      EXPECT_NEAR(slam.map()->width() * slam.map()->resolution(), 20.0, 0.1);
    }
  }
  const OccupancyGrid& map = *slam.map();
  EXPECT_NEAR(map.width() * map.resolution(), 160.0, 0.1);  // twice 20 m, and so on, until 47 m are on it
  EXPECT_NEAR(map.origin().x(), -80.0, 0.1);                // its middle is still the start
  EXPECT_LT(wrong_walls(map, hall, {44.0, 0.0}), 0.02);
  bool far_end = false;
  for (double x = 46.9; x < 47.15; x += 0.05) far_end = far_end || map.occupied(map.cell_at({x, 0.5}));
  EXPECT_TRUE(far_end);
  EXPECT_TRUE(map.occupied(map.cell_at({-3.01, 0.5})) || map.occupied(map.cell_at({-2.99, 0.5})));  // and the near one
}

TEST(Slam, IsNotHeldBackInABareCorridor) {
  // The robot drives on into unknown ground, and every scan looks like the last one. A matcher that prefers what is
  // already on the map leaves the robot standing at the start.
  const std::vector<Wall> corridor = {{{-60, -1}, {60, -1}}, {{-60, 1}, {60, 1}}};
  Slam slam;
  std::mt19937 random(4);
  Pose truth;
  for (int i = 0; i <= 400; ++i) {
    truth.x = 0.05 * i;  // 20 m; the odometry is perfect here
    slam.process(look(corridor, truth, 8.0, 0.015, &random), truth);
  }
  EXPECT_NEAR(slam.pose().x, truth.x, 0.2);  // one percent
  EXPECT_NEAR(slam.pose().y, 0.0, 0.05);
  EXPECT_LT(std::abs(slam.pose().yaw), 0.005);
  EXPECT_GT(std::sqrt(slam.covariance()(0, 0)), 5.0 * std::sqrt(slam.covariance()(1, 1)));
  EXPECT_EQ(slam.refused(), 0U);
}

TEST(Slam, StartsTheMapWithTheFirstScanThatShowsSomething) {
  Slam slam;
  for (int i = 0; i < 3; ++i) slam.process(Scan{}, {0.1 * i, 0.0, 0.0});  // a laser that is still starting up
  EXPECT_FALSE(slam.map().has_value());
  EXPECT_NEAR(slam.pose().x, 0.2, 1e-12);
  for (int i = 0; i < 10; ++i) slam.process(look(two_rooms(), {0.3, 0.0, 0.0}), {0.3, 0.0, 0.0});
  EXPECT_TRUE(slam.map().has_value());
  EXPECT_EQ(slam.refused(), 3U);
  EXPECT_NEAR(slam.pose().x, 0.3, 0.01);
}

TEST(Slam, DrawsASecondBuildingBeyondOpenGround) {
  // out of a building that is open on one side, over ground where the laser sees nothing, into another one
  const std::vector<Wall> walls = {{{-3, -2}, {-3, 2}}, {{-3, -2}, {3, -2}},  {{-3, 2}, {3, 2}},
                                   {{27, -2}, {27, 2}}, {{21, -2}, {27, -2}}, {{21, 2}, {27, 2}}};
  Slam slam;
  Pose truth;
  for (int i = 0; i <= 480; ++i) {
    truth.x = 0.05 * i;
    slam.process(look(walls, truth), truth);
  }
  EXPECT_NEAR(slam.pose().x, truth.x, 0.1);
  bool wall = false;  // the far end of the second building
  for (double x = 26.9; x < 27.15; x += 0.05) {
    wall = wall || slam.map()->occupied(slam.map()->cell_at({x, 0.5}));
  }
  EXPECT_TRUE(wall);
}

TEST(Slam, SurvivesAnOdometryThatGoesMad) {
  // It jumps by 10 km and back, as after a restart of the wheels' computer, and once it is not a number.
  Slam slam;
  const auto walls = two_rooms();
  std::mt19937 random(6);
  Pose truth;
  const auto drive_on = [&](double x_too_much) {
    for (int i = 0; i < 60; ++i) {
      truth = truth * Pose{0.02, 0.0, i < 30 ? 0.1 : -0.1};
      slam.process(look(walls, truth, 8.0, 0.01, &random), {truth.x + x_too_much, truth.y, truth.yaw});
      slam.map();
    }
  };
  drive_on(0.0);
  drive_on(1e4);
  drive_on(0.0);
  const Pose before = slam.pose();
  const Pose now = slam.process(look(walls, truth), {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0});
  EXPECT_EQ(distance(now, before), 0.0);
  drive_on(0.0);
  EXPECT_LT(distance(slam.pose(), truth), 0.05);
  EXPECT_NEAR(slam.map()->width() * slam.map()->resolution(), 60.0, 0.1);  // it does not grow for that
  EXPECT_EQ(slam.path().size(), 241U);
}

TEST(Slam, RefusesSettingsNoMapCanBeMadeWith) {
  SlamConfig config;
  config.resolution = 0.0;
  EXPECT_THROW(Slam{config}, std::invalid_argument);
}

TEST(Slam, KeepsTheOdometryWhenTheLaserSeesNothing) {
  Slam slam;
  slam.process(look(two_rooms(), {}), {});
  const Pose p = slam.process(Scan{}, {0.3, 0.0, 0.1});
  EXPECT_NEAR(p.x, 0.3, 1e-12);
  EXPECT_NEAR(p.yaw, 0.1, 1e-12);
  EXPECT_EQ(slam.refused(), 1U);
  EXPECT_EQ(slam.keyframes(), 1U);  // and nothing is drawn
}
