#include <gtest/gtest.h>

#include "lidar_slam/occupancy_grid.hpp"

using lidar_slam::Cell;
using lidar_slam::OccupancyGrid;
using lidar_slam::Point;

namespace {
/// 10 x 5 cells of 1 m; the centre of cell (x, y) is (x + 0.5, y + 0.5).
OccupancyGrid small_grid() { return {1.0, 10, 5, Point(0.0, 0.0)}; }
}  // namespace

TEST(OccupancyGrid, ARayFreesTheCellsItCrossesAndFillsTheOneItEndsIn) {
  OccupancyGrid map = small_grid();
  map.insert({1.5, 2.5}, {{6.5, 2.5}});
  for (int x = 1; x < 6; ++x) {
    EXPECT_TRUE(map.known({x, 2}));
    EXPECT_FALSE(map.occupied({x, 2}));
  }
  EXPECT_TRUE(map.occupied({6, 2}));
  EXPECT_FALSE(map.known({7, 2}));  // behind the wall: nobody has looked there
  EXPECT_FALSE(map.occupied({7, 2}));
}

TEST(OccupancyGrid, APointVeryFarAwayIsNotOnIt) {
  const OccupancyGrid map = small_grid();
  for (const double far : {1e6, 1e12, -1e12}) {  // the last two do not fit into an int
    EXPECT_FALSE(map.contains(map.cell_at({far, 2.5})));
    EXPECT_FALSE(map.contains(map.cell_at({2.5, far})));
  }
}

TEST(OccupancyGrid, ManyRaysThroughACellAreOneObservation) {
  OccupancyGrid once = small_grid(), often = small_grid();
  once.insert({1.5, 2.5}, {{6.5, 2.5}});
  often.insert({1.5, 2.5}, std::vector<Point>(100, Point(6.5, 2.5)));
  for (const Cell& c : {Cell{3, 2}, Cell{6, 2}}) EXPECT_EQ(once.log_odds(c), often.log_odds(c));
  EXPECT_EQ(once.log_odds({3, 2}), OccupancyGrid::kMiss);
  EXPECT_EQ(once.log_odds({6, 2}), OccupancyGrid::kHit);
}

TEST(OccupancyGrid, AHitCountsMoreThanTheRaysThatPassThroughTheSameCell) {
  OccupancyGrid map = small_grid();
  // the second ray crosses the cell the first one ends in
  map.insert({0.5, 2.5}, {{4.5, 2.5}, {8.5, 2.5}});
  EXPECT_TRUE(map.occupied({4, 2}));
  EXPECT_TRUE(map.occupied({8, 2}));
  EXPECT_FALSE(map.occupied({6, 2}));
}

TEST(OccupancyGrid, AWallThatIsTakenAwayBecomesFreeAgain) {
  OccupancyGrid map = small_grid();
  for (int i = 0; i < 1000; ++i) map.insert({1.5, 2.5}, {{4.5, 2.5}});
  EXPECT_TRUE(map.occupied({4, 2}));
  int scans = 0;
  while (map.occupied({4, 2}) && scans < 100) {
    map.insert({1.5, 2.5}, {{8.5, 2.5}});
    ++scans;
  }
  EXPECT_LE(scans, 9);  // however long it stood there
}

TEST(OccupancyGrid, ACellRemembersWhereInItTheWallIs) {
  OccupancyGrid map = small_grid();
  map.insert({1.5, 2.5}, {{6.1, 2.5}});
  map.insert({1.5, 2.5}, {{6.3, 2.7}});
  const Point wall = map.surface({6, 2});
  EXPECT_NEAR(wall.x(), 6.2, 1e-6);  // the mean of the two, not the middle of the cell at 6.5
  EXPECT_NEAR(wall.y(), 2.6, 1e-6);
}

TEST(OccupancyGrid, AWallThatComesBackIsWhereItIsNow) {
  OccupancyGrid map = small_grid();
  map.insert({1.5, 2.5}, {{6.1, 2.5}});
  for (int i = 0; i < 5; ++i) map.insert({1.5, 2.5}, {{8.5, 2.5}});  // taken away
  for (int i = 0; i < 5; ++i) map.insert({1.5, 2.5}, {{6.9, 2.5}});  // and put back, 0.8 m farther
  ASSERT_TRUE(map.occupied({6, 2}));
  EXPECT_NEAR(map.surface({6, 2}).x(), 6.9, 1e-6);
}

TEST(OccupancyGrid, TheMessageKnowsOnlyUnknownFreeAndOccupied) {
  OccupancyGrid map = small_grid();
  map.insert({1.5, 2.5}, {{6.5, 2.5}});
  const auto cells = map.to_message();
  ASSERT_EQ(cells.size(), 50U);
  EXPECT_EQ(cells[2 * 10 + 6], 100);  // Nav2 takes nothing less for a wall
  EXPECT_EQ(cells[2 * 10 + 3], 0);
  EXPECT_EQ(cells[4 * 10 + 9], -1);
}

TEST(OccupancyGrid, RaysMayLeaveTheMap) {
  OccupancyGrid map = small_grid();
  map.insert({5.5, 2.5}, {{50.0, 2.5}, {5.5, -40.0}, {-7.0, 30.0}});
  EXPECT_TRUE(map.known({9, 2}));
  EXPECT_FALSE(map.occupied({9, 2}));
  EXPECT_TRUE(map.known({5, 0}));
}

TEST(OccupancyGrid, AMapWithoutCellsIsRefused) {
  EXPECT_THROW(OccupancyGrid(0.0, 10, 10, Point(0, 0)), std::invalid_argument);
  EXPECT_THROW(OccupancyGrid(0.05, 0, 10, Point(0, 0)), std::invalid_argument);
}
