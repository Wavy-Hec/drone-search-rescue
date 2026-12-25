#include <gtest/gtest.h>

#include <utility>

#include "lidar_slam/keyframe.hpp"
#include "world.hpp"

using namespace lidar_slam;
using namespace lidar_slam::testing;

namespace {

/// Along the middle of a long hall, a keyframe every metre.
std::vector<Keyframe> through_a_hall() {
  std::vector<Keyframe> keyframes;
  for (int x = 0; x <= 30; ++x) {
    const Pose pose{static_cast<double>(x), 0.0, 0.0};
    keyframes.push_back({pose, look(box(-5, -2, 35, 2), pose), static_cast<double>(x)});
  }
  return keyframes;
}

/// Whether there is a wall in the cell of `p` or in one next to it.
bool wall_at(const OccupancyGrid& map, const Point& p) {
  const Cell c = map.cell_at(p);
  for (int y = c.y - 1; y <= c.y + 1; ++y) {
    for (int x = c.x - 1; x <= c.x + 1; ++x) {
      if (map.contains({x, y}) && map.occupied({x, y})) return true;
    }
  }
  return false;
}

}  // namespace

TEST(Keyframe, AroundOneAreThoseOfTheSameFewMetres) {
  const std::vector<Keyframe> keyframes = through_a_hall();
  EXPECT_EQ(around(keyframes, 10, 6.5, 3.5, 100), std::make_pair(std::size_t{4}, std::size_t{14}));  // from 4 to 13 m
  EXPECT_EQ(around(keyframes, 1, 6.5, 3.5, 100), std::make_pair(std::size_t{0}, std::size_t{5}));
  EXPECT_EQ(around(keyframes, 30, 6.5, 3.5, 100), std::make_pair(std::size_t{24}, std::size_t{31}));
}

TEST(Keyframe, AroundOneAreNotThousandsWhenTheRobotTurnsOnTheSpot) {
  const std::vector<Keyframe> keyframes(1000);  // all from the same place
  EXPECT_EQ(around(keyframes, 500, 6.5, 3.5, 50), std::make_pair(std::size_t{450}, std::size_t{551}));
  EXPECT_EQ(around(keyframes, 999, 6.5, 3.5, 50), std::make_pair(std::size_t{949}, std::size_t{1000}));
}

TEST(Keyframe, IsDrawnWhereItWasTaken) {
  OccupancyGrid map(0.05, 200, 200, {-5, -5});
  Scan scan;
  scan.sensor = {0.1, 0.0};
  scan.hits = {{2.0, 0.0}};
  insert(map, {{1.0, 1.0, M_PI / 2}, scan, 0.0});  // it looks up: two metres ahead of it is y = 3
  EXPECT_TRUE(wall_at(map, {1.0, 3.0}));
  EXPECT_TRUE(map.known(map.cell_at({1.0, 2.0})));  // free on the way there
  EXPECT_FALSE(map.occupied(map.cell_at({1.0, 2.0})));
  EXPECT_FALSE(map.known(map.cell_at({1.0, 1.0})));  // behind the laser it saw nothing
}

TEST(Keyframe, TheOnesAskedForAreOnTheMap) {
  std::vector<Keyframe> keyframes;
  for (int i = 0; i < 5; ++i) {
    Scan scan;
    scan.hits = {{0.0, 1.0 + i}};  // each has seen something else: a point at x = i, y = 1 + i
    keyframes.push_back({{static_cast<double>(i), 0.0, 0.0}, scan, 0.0});
  }
  const OccupancyGrid map = draw_map(keyframes, 1, 4, 0.05, 8.0);
  EXPECT_FALSE(wall_at(map, {0.0, 1.0}));
  for (int i = 1; i < 4; ++i) EXPECT_TRUE(wall_at(map, {static_cast<double>(i), 1.0 + i})) << i;
  EXPECT_FALSE(wall_at(map, {4.0, 5.0}));
}

TEST(Keyframe, SomeOfThemMakeAMapOfTheirPartOfTheBuilding) {
  const std::vector<Keyframe> keyframes = through_a_hall();
  const OccupancyGrid map = draw_map(keyframes, 10, 13, 0.05, 6.0);  // from x = 10, 11 and 12
  EXPECT_NEAR(map.origin().x(), 4.0, 0.05);
  EXPECT_NEAR(map.origin().y(), -6.0, 0.05);
  EXPECT_NEAR(map.width() * map.resolution(), 14.0, 0.1);  // from 4 to 18
  EXPECT_NEAR(map.height() * map.resolution(), 12.0, 0.1);
  EXPECT_TRUE(wall_at(map, {11.0, 2.0}));
  EXPECT_TRUE(wall_at(map, {11.0, -2.0}));
  EXPECT_FALSE(map.contains(map.cell_at({3.0, 0.0})));
}
