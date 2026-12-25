#include <gtest/gtest.h>

#include <random>

#include "lidar_slam/scan_matcher.hpp"
#include "world.hpp"

using namespace lidar_slam;
using namespace lidar_slam::testing;

using Verdict = MatchResult::Verdict;

namespace {
Eigen::Matrix3d uncertainty(double xy, double yaw) { return Eigen::Vector3d(xy * xy, xy * xy, yaw * yaw).asDiagonal(); }
}  // namespace

TEST(ScanMatcher, FindsThePoseWhenTheOdometryIsOff) {
  const auto walls = two_rooms();
  const OccupancyGrid map = map_of(walls, {{0, 0, 0}, {0.5, 0.3, 0}, {4, 0.5, 0}});
  std::mt19937 random(1);
  std::uniform_real_distribution<double> off(-0.25, 0.25), turn(-0.15, 0.15), place(-0.4, 0.4);
  for (int i = 0; i < 100; ++i) {
    const Pose truth{place(random), place(random), 20.0 * place(random)};
    const Pose guess{truth.x + off(random), truth.y + off(random), truth.yaw + turn(random)};
    const MatchResult r = match(map, look(walls, truth, 8.0, 0.01, &random).hits, guess, uncertainty(0.2, 0.1));
    ASSERT_EQ(r.verdict, Verdict::kFits);
    EXPECT_LT(std::hypot(r.pose.x - truth.x, r.pose.y - truth.y), 0.03);  // a fraction of a 5 cm cell
    EXPECT_LT(std::abs(wrap_angle(r.pose.yaw - truth.yaw)), 0.01);
    EXPECT_GT(r.overlap, 0.9);
    EXPECT_GT(r.on_walls, 0.9);
    EXPECT_LT(r.misfit, 0.03);
  }
}

TEST(ScanMatcher, InABareCorridorTheOdometryDecidesHowFarTheRobotCame) {
  // two parallel walls, longer than the laser sees: every position along x fits the scan equally well
  const std::vector<Wall> corridor = {{{-60, -1}, {60, -1}}, {{-60, 1}, {60, 1}}};
  const OccupancyGrid map = map_of(corridor, {{-2, 0, 0}, {-1, 0, 0}, {0, 0, 0}, {1, 0, 0}, {2, 0, 0}}, 6.0);
  const Pose truth{0.0, 0.0, 0.0}, guess{0.20, 0.15, 0.08};
  const MatchResult r = match(map, look(corridor, truth, 6.0).hits, guess, uncertainty(0.1, 0.1));
  ASSERT_EQ(r.verdict, Verdict::kFits);
  EXPECT_NEAR(r.pose.y, truth.y, 0.02);      // the walls say where it is across the corridor
  EXPECT_NEAR(r.pose.yaw, truth.yaw, 0.01);  // and which way it faces
  EXPECT_NEAR(r.pose.x, guess.x, 0.05);      // but not how far along: that stays what the odometry said
  // and the result knows it
  EXPECT_GT(std::sqrt(r.covariance(0, 0)), 5.0 * std::sqrt(r.covariance(1, 1)));
  EXPECT_LT(r.from_walls(0, 0), 1.0 / (0.2 * 0.2));    // along the corridor the walls say next to nothing
  EXPECT_GT(r.from_walls(1, 1), 1.0 / (0.02 * 0.02));  // but across it they know the place to better than 2 cm
}

TEST(ScanMatcher, IsNotPulledAsideByAThingThatIsNew) {
  auto room = box(-3, -2, 3, 2);
  const OccupancyGrid map = map_of(room, {{}});
  // since then somebody has put a long shelf in front of the north wall: a fifth of the rays end 25 cm short of it
  for (const Wall& w : box(-1.5, 1.75, 1.5, 1.95)) room.push_back(w);
  const MatchResult r = match(map, look(room, {}).hits, {0.05, 0.05, 0.02}, uncertainty(0.1, 0.1));
  ASSERT_EQ(r.verdict, Verdict::kFits);
  EXPECT_LT(std::hypot(r.pose.x, r.pose.y), 0.02);
}

TEST(ScanMatcher, RefusesAScanThatDoesNotFitTheMap) {
  const auto walls = two_rooms();
  const OccupancyGrid map = map_of(walls, {{0, 0, 0}});
  const Pose guess{0.1, 0.1, 0.05};
  // the scan of a narrow cell, taken where the map shows an open room
  const MatchResult r = match(map, look(box(-0.8, -0.7, 0.9, 0.6), {0, 0, 0}).hits, guess, uncertainty(0.05, 0.05));
  EXPECT_EQ(r.verdict, Verdict::kRefused);
  EXPECT_GT(r.misfit, 0.06);     // most points are farther from a wall than the kernel, 0.1 m
  EXPECT_EQ(r.pose.x, guess.x);  // the prediction, untouched
  EXPECT_EQ(r.pose.yaw, guess.yaw);
}

TEST(ScanMatcher, TellsHowMuchOfTheScanIsNew) {
  // The map shows only the part of a hall with x < 1. From there the robot looks into the other part as well.
  auto hall = box(-6, -2, 1, 2);
  hall.erase(hall.begin() + 1);  // without the wall at x = 1
  const OccupancyGrid map = map_of(hall, {{-3, 0, 0}});
  const MatchResult r = match(map, look(box(-6, -2, 6, 2), {}).hits, {}, uncertainty(0.05, 0.05));
  ASSERT_EQ(r.verdict, Verdict::kFits);
  EXPECT_GT(r.overlap, 0.95);  // what can be compared fits
  EXPECT_LT(r.on_walls, 0.8);  // but that is not the whole scan
  EXPECT_GT(r.on_walls, 0.5);
}

TEST(ScanMatcher, HasNothingToCompareWithOnNewGround) {
  const auto room = box(-3, -2, 3, 2);
  const OccupancyGrid map = map_of(room, {{}});
  const Pose far{15.0, 0.0, 0.0};  // the same scan, where the map is still empty
  const MatchResult r = match(map, look(room, {}).hits, far, uncertainty(0.05, 0.05));
  EXPECT_EQ(r.verdict, Verdict::kNewGround);
  EXPECT_TRUE(std::isnan(r.misfit));
  EXPECT_EQ(r.from_walls.norm(), 0.0);
  EXPECT_EQ(r.pose.x, far.x);  // the prediction, untouched
}

TEST(ScanMatcher, RefusesAScanOfAFewPoints) {
  const MatchResult r = match(map_of(two_rooms(), {{}}), {{2.0, -1.0}, {2.0, 2.0}}, {}, uncertainty(0.05, 0.05));
  EXPECT_EQ(r.verdict, Verdict::kRefused);
}
