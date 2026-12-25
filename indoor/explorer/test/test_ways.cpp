#include <gtest/gtest.h>

#include <cmath>

#include "ascii_map.hpp"
#include "explorer/ways.hpp"

using namespace explorer;
using namespace explorer::testing;

namespace {
/// Smaller than any robot: it may stand on every free cell.
constexpr double kPoint = 0.1;
}  // namespace

TEST(Ways, KnowHowFarTheWallsAre) {
  const GridMap map = map_of({"......",  //
                              "......",  //
                              "#....."},
                             0.5);
  const std::vector<double> distance = distance_to_walls(map, 2.0);
  EXPECT_EQ(distance[0], 0.0);
  EXPECT_NEAR(distance[1], 0.5, 1e-9);
  EXPECT_NEAR(distance[6 + 1], 0.5 * std::sqrt(2.0), 1e-9);
  EXPECT_NEAR(distance[12 + 1], 0.5 * std::sqrt(5.0), 1e-9);
  EXPECT_NEAR(distance[5], 2.0, 1e-9);  // it is 2.5 m, but that is far enough
}

TEST(Ways, LeadRoundAWall) {
  const GridMap map = coarser(map_of({".....",  //
                                      ".###.",  //
                                      ".#.#.",  //
                                      ".#.#.",  //
                                      "..#.."}),
                              1);
  const auto at = [&](double x, double y) { return map.cell_at({x + 0.5, y + 0.5}); };
  const Ways ways = ways_from(map, at(0, 0), kPoint, kPoint);
  EXPECT_NEAR(ways.length[static_cast<std::size_t>(at(4, 0))], 12.0, 1e-9);  // up, across and down again
  const std::vector<int> way = ways.to(at(4, 0));
  ASSERT_EQ(way.size(), 13U);
  EXPECT_EQ(way.front(), at(0, 0));
  EXPECT_EQ(way[4], at(0, 4));
  EXPECT_EQ(way.back(), at(4, 0));
  EXPECT_FALSE(ways.reach(at(2, 1)));  // closed in
  EXPECT_FALSE(ways.reach(at(1, 1)));  // a wall
  EXPECT_TRUE(ways.to(at(2, 1)).empty());
}

TEST(Ways, GoDiagonallyButNotRoundACornerOfAWall) {
  const GridMap open = coarser(map_of({"...", "...", "..."}), 1);
  const auto at = [&](double x, double y) { return open.cell_at({x + 0.5, y + 0.5}); };
  EXPECT_NEAR(ways_from(open, at(0, 0), kPoint, kPoint).length[static_cast<std::size_t>(at(2, 2))],
              2.0 * std::sqrt(2.0), 1e-9);
  const GridMap corner = coarser(map_of({"...", ".#.", "..."}), 1);
  EXPECT_NEAR(ways_from(corner, at(0, 0), kPoint, kPoint).length[static_cast<std::size_t>(at(2, 2))], 4.0, 1e-9);
}

TEST(Ways, KeepTheRobotAwayFromWalls) {
  // a room with two doors, 0.6 m and 1.2 m wide, for a robot that needs 0.45 m to each side
  std::vector<std::string> rows(41, std::string(41, '.'));
  for (int x = 0; x < 41; ++x) rows[20][static_cast<std::size_t>(x)] = '#';
  for (int x = 5; x < 11; ++x) rows[20][static_cast<std::size_t>(x)] = '.';
  for (int x = 25; x < 37; ++x) rows[20][static_cast<std::size_t>(x)] = '.';
  const GridMap map = coarser(map_of(rows, 0.1), 1);
  const int below = map.cell_at({0.85, 1.0}), above = map.cell_at({0.85, 3.0});
  const std::vector<double> walls = distance_to_walls(map, 2.0);
  const std::vector<int> way = ways_from(map, below, 0.45, 0.45).to(above);
  ASSERT_FALSE(way.empty());
  bool through_the_wide_one = false;
  for (const int cell : way) {
    EXPECT_GT(walls[static_cast<std::size_t>(cell)], 0.45);
    const Point p = map.centre_of(cell);
    through_the_wide_one = through_the_wide_one || (std::abs(p.y() - 2.05) < 0.01 && p.x() > 2.5 && p.x() < 3.7);
  }
  EXPECT_TRUE(through_the_wide_one);
}

TEST(Ways, KeepToTheMiddleWhereThereIsRoom) {
  // along a corridor of 2 m from one wall to the same wall again: the shortest way would stay beside it
  std::vector<std::string> rows(22, std::string(81, '.'));
  rows.front() = rows.back() = std::string(81, '#');
  const GridMap map = coarser(map_of(rows, 0.1), 1);
  const int from = map.cell_at({0.55, 0.65}), to = map.cell_at({7.55, 0.65});
  const auto middle_of = [&](double room) {
    const std::vector<int> way = ways_from(map, from, 0.4, room).to(to);
    return map.centre_of(way[way.size() / 2]).y();
  };
  EXPECT_NEAR(middle_of(0.4), 0.65, 0.01);
  EXPECT_GT(middle_of(1.0), 0.95);
}

TEST(Ways, CrossUnknownCellsNever) {
  const GridMap map = coarser(map_of({"..?.."}), 1);
  EXPECT_FALSE(ways_from(map, map.cell_at({0.5, 0.5}), kPoint, kPoint).reach(map.cell_at({4.5, 0.5})));
}

TEST(Ways, BeginWhereTheRobotMayStand) {
  const GridMap map = coarser(map_of({"#......."}, 0.1), 1);
  const auto at = [&](double x) { return map.cell_at({x, 0.05}); };
  EXPECT_EQ(nearest_place(map, at(0.55), 0.25, 0.5), at(0.55));
  EXPECT_EQ(nearest_place(map, at(0.15), 0.25, 0.5), at(0.35));  // too close to the wall
  EXPECT_EQ(nearest_place(map, at(0.15), 0.25, 0.1), -1);        // and the next place is too far away
  EXPECT_EQ(nearest_place(map, -1, 0.25, 0.5), -1);              // it is not on the map at all
}

TEST(Ways, DoNotBeginBehindAWall) {
  // the robot is in a gap that is too narrow; the hall behind the wall is nearer than the end of the gap
  const GridMap map = coarser(map_of({"....................",  //
                                      "....................",  //
                                      "....................",  //
                                      "....................",  //
                                      "################....",  //
                                      "....................",  //
                                      "....................",  //
                                      "####################"},
                                     0.1),
                              1);
  const int robot = map.cell_at({0.85, 0.15});
  const int place = nearest_place(map, robot, 0.15, 1.5);
  ASSERT_GE(place, 0);
  EXPECT_GT(map.centre_of(place).x(), 1.6);
  EXPECT_EQ(nearest_place(map, robot, 0.15, 0.5), -1);
}
