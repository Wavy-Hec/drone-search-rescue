#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "explorer/navigator.hpp"
#include "rooms.hpp"

using namespace explorer;
using explorer::testing::room;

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

TEST(Navigator, StopsAtOnceForWhatTheCameraHasJustSeenAndForgetsItSoon) {
  Navigator navigator;
  GridMap map = room(10, 8);
  for (int cell = 0; cell < map.width * map.height; ++cell) {
    if (map.free(cell) && map.centre_of(cell).x() > 7.0) map.cells[static_cast<std::size_t>(cell)] = -1;
  }
  const Pose robot{4.0, 4.0, 0.0};
  navigator.make_plan(map, robot, 0.0);
  ASSERT_GT(navigator.steer(robot, {}, 0.0).forward, 0.3);
  Shot shot;
  shot.obstacles = across(robot, {4.8, 4.0});
  navigator.notice(shot, robot, 0.1);
  EXPECT_LE(navigator.steer(robot, {}, 0.1).forward, 0.0);
  EXPECT_LE(navigator.steer(robot, {}, 1.0).forward, 0.0);
  EXPECT_GT(navigator.steer(robot, {}, 1.3).forward, 0.3);
}

TEST(Navigator, IsNotStoppedByWhatOnlyLooksLikeAPerson) {
  // The detector takes something on the wall for a person, with a low score, and the depth image shows nothing there.
  Navigator navigator;
  GridMap map = room(10, 8);
  for (int cell = 0; cell < map.width * map.height; ++cell) {
    if (map.free(cell) && map.centre_of(cell).x() > 7.0) map.cells[static_cast<std::size_t>(cell)] = -1;
  }
  const Pose robot{4.0, 4.0, 0.0};
  navigator.make_plan(map, robot, 0.0);
  Shot shot;
  shot.people = {{0.2, across(robot, {4.8, 4.0})}};
  navigator.notice(shot, robot, 0.1);
  EXPECT_GT(navigator.steer(robot, {}, 0.1).forward, 0.3);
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
