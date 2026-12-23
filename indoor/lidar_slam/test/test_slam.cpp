#include <gtest/gtest.h>

#include <random>

#include "lidar_slam/slam.hpp"
#include "world.hpp"

using namespace lidar_slam;           // NOLINT
using namespace lidar_slam::testing;  // NOLINT

namespace {
double distance(const Pose& a, const Pose& b) { return std::hypot(a.x - b.x, a.y - b.y); }

/// Drive through waypoints at 0.5 m/s, 10 scans a second. The odometry measures 3 % too much and turns by itself.
struct Drive {
  Pose truth, odometry, estimate;
  double worst = 0.0;
  Slam slam;

  void to(const std::vector<Wall>& walls, const std::vector<Point>& waypoints, std::mt19937& random) {
    std::normal_distribution<double> jitter(0.0, 1.0);
    for (const Point& goal : waypoints) {
      for (int guard = 0; guard < 2000; ++guard) {
        const Point way = truth.inverse() * goal;
        if (way.norm() < 0.05) break;
        const double turn = std::clamp(std::atan2(way.y(), way.x()), -0.1, 0.1);
        const double forward = std::abs(std::atan2(way.y(), way.x())) < 0.5 ? std::min(0.05, way.norm()) : 0.0;
        truth = truth * Pose{forward, 0.0, turn};
        odometry = odometry * Pose{1.03 * forward + 0.001 * jitter(random), 0.001 * jitter(random),
                                   turn + 0.0008 + 0.001 * jitter(random)};
        estimate = slam.process(look(walls, truth, 8.0, 0.01, &random), odometry);
        worst = std::max(worst, distance(estimate, truth));
      }
    }
  }
};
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
  std::mt19937 random(3);
  Drive drive;
  std::vector<Point> lap = {{1.2, 0.6}, {3.0, 0.6}, {6.0, 2.0},   {6.0, -1.4}, {3.6, -1.2},
                            {3.0, 0.6}, {1.2, 0.6}, {-2.0, -1.2}, {0.0, 0.0}};
  for (int laps = 0; laps < 3; ++laps) drive.to(walls, lap, random);
  EXPECT_GT(distance(drive.odometry, drive.truth), 0.5);  // the odometry alone is lost by now
  EXPECT_LT(drive.worst, 0.05);                           // the SLAM was never more than a cell off
  EXPECT_LT(std::abs(wrap_angle(drive.estimate.yaw - drive.truth.yaw)), 0.01);
  EXPECT_EQ(drive.slam.refused(), 0U);

  // the map: free where the robot drove, a wall where the walls are
  const OccupancyGrid& map = *drive.slam.map();
  for (const Point& p : lap) EXPECT_FALSE(map.occupied(map.cell_at(p)));
  int on_wall = 0;
  const std::vector<Point> hits = look(walls, drive.truth).hits;
  for (const Point& hit : hits) {
    const Cell c = map.cell_at(drive.truth * hit);
    bool near = false;
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) near = near || map.occupied({c.x + dx, c.y + dy});
    }
    on_wall += near ? 1 : 0;
  }
  EXPECT_GT(on_wall, static_cast<int>(0.95 * static_cast<double>(hits.size())));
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
