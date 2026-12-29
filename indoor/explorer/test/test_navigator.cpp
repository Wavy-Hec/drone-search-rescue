#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "explorer/navigator.hpp"
#include "rooms.hpp"

using namespace explorer;
using explorer::testing::room;
using explorer::testing::wall;

namespace {

NavigatorConfig with_a_camera() {
  NavigatorConfig config;
  config.camera = Camera();
  return config;
}

/// Something that lies across the way, 1.6 m long, seen from `robot`.
std::vector<Point> across(const Pose& robot, const Point& place) {
  std::vector<Point> points;
  for (double y = -0.8; y < 0.81; y += 0.05) points.push_back(robot.inverse() * (place + Point(0.0, y)));
  return points;
}

/// Pictures all round from some places in a room of 10 m x 8 m, so that the robot has searched it.
struct Tour {
  std::vector<Pose> path;
  std::vector<Picture> pictures;

  Tour() {
    for (const Point& place :
         {Point(1.5, 4.0), Point(3.5, 2.0), Point(3.5, 6.0), Point(6.5, 2.0), Point(8.5, 4.0), Point(6.5, 6.0),
          Point(5.0, 4.0), Point(1.5, 1.5), Point(1.5, 6.5), Point(8.5, 1.5), Point(8.5, 6.5)}) {
      for (int i = 0; i < 12; ++i) {
        pictures.push_back({path.size(), {}, {}});
        path.push_back({place.x(), place.y(), i * M_PI / 6.0});
      }
    }
  }
};

}  // namespace

TEST(Navigator, GoesToLookAgainAtSomebodyItIsNotSureAbout) {
  Tour tour;
  Navigator without(with_a_camera());
  without.make_plan(room(10, 8), {1.5, 4.0, 0.0}, 0.0, tour.path, tour.pictures);
  ASSERT_TRUE(without.plan().explored);

  Navigator navigator(with_a_camera());
  tour.pictures[0].shot.people = {{0.6, across(tour.path[0], {4.0, 4.0})}};  // in a single picture
  tour.pictures.resize(1);
  tour.path.resize(1);
  Camera sharp;  // that is enough for it to have searched the room
  sharp.wide = 2.0 * M_PI;
  sharp.well = sharp.far = 20.0;
  sharp.often = 1.0;
  NavigatorConfig config;
  config.camera = sharp;
  Navigator once(config);
  once.make_plan(room(10, 8), {1.5, 4.0, 0.0}, 0.0, tour.path, tour.pictures);
  ASSERT_EQ(once.searched().people.size(), 1U);
  ASSERT_FALSE(once.searched().people[0].sure());
  EXPECT_TRUE(once.plan().wanted);
  ASSERT_FALSE(once.plan().way.empty());
  EXPECT_NEAR((once.plan().way.back() - once.searched().people[0].place).norm(), 1.6, 0.4);
}

/// A robot has searched a room up to x = 7 m, and walks on along x. Its camera has just seen something across its way,
/// 1.5 m ahead.
class SomethingAhead : public ::testing::Test {
 protected:
  SomethingAhead() : navigator_(with_a_camera()) {
    for (int cell = 0; cell < map_.width * map_.height; ++cell) {
      if (map_.free(cell) && map_.centre_of(cell).x() > 7.0) map_.cells[static_cast<std::size_t>(cell)] = -1;
    }
    wall(map_, {4.6, 5.2}, {6.4, 5.4});
    navigator_.make_plan(map_, kBefore, 0.0, tour_.path, tour_.pictures);
    EXPECT_GT(forward(kRightBefore, 0.0), 0.3);
    navigator_.notice(across(kBefore, kPlace), kBefore, 0.1);
  }

  double forward(const Pose& robot, double time) { return navigator_.steer(robot, {}, time).forward; }

  const Pose kBefore{4.0, 4.0, 0.0}, kRightBefore{4.9, 4.0, 0.0};
  const Point kPlace{5.5, 4.0};
  GridMap map_ = room(10, 8);
  Tour tour_;
  Navigator navigator_;
};

TEST_F(SomethingAhead, IsInTheWayAtOnce) { EXPECT_LE(forward(kRightBefore, 0.1), 0.0); }

TEST_F(SomethingAhead, IsInTheWayUntilTheRobotTouchesIt) {
  for (const double gap : {0.3, 0.1, 0.02}) {  // before its nose [m]
    EXPECT_LE(forward({kPlace.x() - Body().front - gap, 4.0, 0.0}, 0.2), 0.0) << gap;
  }
}

TEST_F(SomethingAhead, IsNotWalkedOverOnTheWayOut) {
  // The camera never shows it again. After three seconds in one place the robot searches a way out of there.
  Pose robot = kRightBefore;
  for (int i = 2; i < 150; ++i) {
    robot = robot * after(navigator_.steer(robot, {}, 0.1 * i), 0.1);
    ASSERT_GT(away(robot.inverse() * kPlace, Body()), 0.0) << "after " << 0.1 * i << " s";
  }
}

TEST_F(SomethingAhead, IsStillThereWhenTheCameraLooksElsewhere) {
  navigator_.notice({}, {4.0, 4.0, 0.5 * M_PI}, 0.3);
  EXPECT_LE(forward(kRightBefore, 8.0), 0.0);
}

TEST_F(SomethingAhead, IsStillThereWhenAWallHidesIt) {
  navigator_.notice({}, {5.5, 6.3, -0.5 * M_PI}, 0.3);  // it looks there, but the wall is in between
  EXPECT_LE(forward(kRightBefore, 8.0), 0.0);
}

TEST_F(SomethingAhead, IsStillThereWhenThePictureIsFromTooFarAway) {
  navigator_.notice({}, {1.5, 4.0, 0.0}, 0.3);  // 3.6 m: the camera says nothing about obstacles there
  EXPECT_LE(forward(kRightBefore, 8.0), 0.0);
}

TEST_F(SomethingAhead, IsNoReasonToStopWhereTheLaserSeesAWall) {
  // The frame of a door, 0.7 m wide. The camera sees it, too, but the robot has to get through.
  std::vector<Point> frame, hits;
  for (double x = 5.4; x < 5.8; x += 0.05) {
    for (const double side : {-0.35, 0.35}) frame.emplace_back(x, 4.0 + side);
  }
  const Pose later = kRightBefore;
  navigator_.notice(kBefore.inverse() * frame, kBefore, 30.0);  // long after the other thing
  for (const double time : {30.1, 33.0}) {
    EXPECT_LE(navigator_.steer(later, {}, time).forward, 0.0);
    EXPECT_GT(navigator_.steer(later, later.inverse() * frame, time).forward, 0.3);
  }
}

TEST_F(SomethingAhead, IsStillThereAfterASingleScanHasHitIt) {
  // The robot leans for a moment, or somebody sits up: the laser sees them once, and then looks over them again.
  navigator_.steer(kBefore, across(kBefore, kPlace), 2.0);
  EXPECT_LE(forward(kRightBefore, 2.1), 0.0);
}

TEST_F(SomethingAhead, IsGoneWhenANewPictureShowsTheFloorThere) {
  navigator_.notice({}, kBefore, 0.5);  // at once it may be a picture without depth
  EXPECT_LE(forward(kRightBefore, 0.6), 0.0);
  navigator_.notice({}, kBefore, 1.5);
  EXPECT_GT(forward(kRightBefore, 1.6), 0.3);
}

TEST_F(SomethingAhead, IsForgottenAfterAWhile) {
  // Else a single mistake could stop the robot for ever, in a place it never looks at again.
  EXPECT_GT(forward(kRightBefore, 60.0), 0.3);
}

TEST(Navigator, HasRoomForWhatItSeesBeforeTheFirstPlan) {
  for (const bool camera : {true, false}) {
    Navigator navigator(camera ? with_a_camera() : NavigatorConfig());
    navigator.notice(across({}, {1.0, 0.0}), {}, 0.1);
    navigator.notice({}, {}, 2.0);
    EXPECT_TRUE(navigator.steer({}, {}, 2.1).stands());  // it has nowhere to go yet
  }
}

TEST(Navigator, WalksRoundWhatItKnowsAlsoWhenItDoesNotSeeItAnyMore) {
  const std::vector<Pose> path = {{1.0, 4.0, 0.0}, {1.3, 4.0, 0.0}, {1.6, 4.0, 0.0}, {1.9, 4.0, 0.0}};
  std::vector<Picture> pictures;
  for (std::size_t i = 0; i < path.size(); ++i) {
    pictures.push_back({i, {}, {}});
    pictures.back().shot.obstacles = across(path[i], {3.2, 4.0});
  }
  Navigator navigator(with_a_camera());
  navigator.make_plan(room(10, 8), {2.5, 4.0, 0.0}, 0.0, path, pictures);
  EXPECT_LE(navigator.steer({2.5, 4.0, 0.0}, {}, 5.0).forward, 0.0);  // it is 25 cm before its nose
}
