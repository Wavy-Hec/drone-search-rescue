#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "explorer/way_out.hpp"

using namespace explorer;

namespace {

/// The points of a wall from one place to another.
std::vector<Point> wall(const Point& from, const Point& to) {
  std::vector<Point> points;
  const int steps = static_cast<int>(std::ceil((to - from).norm() / 0.02));
  for (int i = 0; i <= steps; ++i) points.push_back(from + (to - from) * i / steps);
  return points;
}

std::vector<Point> operator+(std::vector<Point> a, const std::vector<Point>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

/// The least room the body has on its way.
double least_room(const std::vector<Pose>& way, const std::vector<Point>& walls, const Body& body) {
  double least = room(walls, body);
  for (const Pose& pose : way) least = std::min(least, room(pose.inverse() * walls, body));
  return least;
}

Body legs() {
  Body body;
  body.sideways = 0.2;
  return body;
}

}  // namespace

TEST(WayOut, GoesStraightWhereNothingIsInTheWay) {
  const std::vector<Pose> way = way_out({}, {0.6, 0.0}, {});
  ASSERT_FALSE(way.empty());
  EXPECT_NEAR(way.back().x, 0.55, 0.05);
  for (const Pose& pose : way) {
    EXPECT_EQ(pose.y, 0.0);
    EXPECT_EQ(pose.yaw, 0.0);
  }
}

TEST(WayOut, EveryPoseIsASmallMovementAfterTheOneBefore) {
  Pose before;
  const std::vector<Pose> way = way_out(wall({0.6, -1.0}, {0.6, 1.0}), {0.0, 0.6}, {});
  ASSERT_GT(way.size(), 5U);
  for (const Pose& pose : way) {
    const Pose step = before.inverse() * pose;
    EXPECT_LT(std::hypot(step.x, step.y), 0.051);
    EXPECT_LT(std::abs(step.yaw), 0.101);
    before = pose;
  }
}

TEST(WayOut, TurnsBesideAWallLikeACarThatParks) {
  // The goal is to the right, and the wall 8 cm to the left. On the spot the robot can hardly turn at all.
  const std::vector<Point> walls = wall({-2.0, 0.30}, {2.0, 0.30});
  for (const double turn : {0.2, 0.4}) EXPECT_LT(room(Pose{0.0, 0.0, turn}.inverse() * walls, {}), 0.0);
  const std::vector<Pose> way = way_out(walls, {0.0, -0.6}, {});
  ASSERT_FALSE(way.empty());
  EXPECT_LT((Point(way.back().x, way.back().y) - Point(0.0, -0.6)).norm(), 0.1);
  EXPECT_GE(least_room(way, walls, {}), 0.02);
}

TEST(WayOut, StepsAsideWithLegs) {
  const std::vector<Point> walls = wall({-2.0, 0.25}, {2.0, 0.25});
  const std::vector<Pose> way = way_out(walls, {0.0, -0.6}, legs());
  ASSERT_FALSE(way.empty());
  EXPECT_LE(way.size(), 12U);
  for (const Pose& pose : way) EXPECT_EQ(pose.yaw, 0.0);
}

TEST(WayOut, FindsAnotherWayThanStraightOn) {
  // Something lies ahead on the right, and the goal behind it.
  const std::vector<Point> walls = wall({0.6, -1.0}, {0.6, 0.05}) + wall({-1.0, 0.8}, {1.5, 0.8});
  const std::vector<Pose> way = way_out(walls, {0.8, 0.3}, legs());
  ASSERT_FALSE(way.empty());
  EXPECT_LT((Point(way.back().x, way.back().y) - Point(0.8, 0.3)).norm(), 0.1);
  EXPECT_GE(least_room(way, walls, legs()), 0.02);
}

TEST(WayOut, LeadsToWhereThereIsMoreRoomIfTheGoalIsBlocked) {
  // The goal is behind a wall, and another wall is 3 cm beside the robot.
  const std::vector<Point> walls = wall({0.7, -2.0}, {0.7, 2.0}) + wall({-2.0, 0.25}, {0.7, 0.25});
  const std::vector<Pose> way = way_out(walls, {0.9, 0.0}, legs());
  ASSERT_FALSE(way.empty());
  EXPECT_GT(room(way.back().inverse() * walls, legs()), 0.3);
}

TEST(WayOut, GetsOutThoughSomethingIsInsideTheOutline) {
  const std::vector<Point> walls = wall({-1.0, 0.21}, {1.0, 0.21});  // 1 cm inside
  const std::vector<Pose> way = way_out(walls, {0.0, -0.6}, legs());
  ASSERT_FALSE(way.empty());
  EXPECT_GT(room(way.back().inverse() * walls, legs()), 0.3);
}

TEST(WayOut, KeepsAwayFromTheWallThoughSomethingElseIsInsideTheOutline) {
  // The way leads round a corner of the wall on the right, 4 cm away. On the left something is 10 cm inside. That is no
  // reason to go into the wall.
  const Body body{0.5, 1.0, 0.2, 0.54, 0.36};
  const std::vector<Point> walls = wall({-3.0, -0.40}, {0.1, -0.40}) + wall({0.1, -0.40}, {0.1, -4.0});
  const std::vector<Pose> way = way_out(walls + wall({-0.4, 0.26}, {0.4, 0.26}), {0.55, -0.90}, body);
  ASSERT_FALSE(way.empty());
  EXPECT_GE(least_room(way, walls, body), 0.02);
}

TEST(WayOut, IsEmptyWhereTheRobotCannotMove) {
  const std::vector<Point> box = wall({-0.47, 0.24}, {0.47, 0.24}) + wall({-0.47, -0.24}, {0.47, -0.24}) +
                                 wall({0.47, -0.24}, {0.47, 0.24}) + wall({-0.47, -0.24}, {-0.47, 0.24});
  EXPECT_TRUE(way_out(box, {0.6, 0.0}, {}).empty());
}
