#include <gtest/gtest.h>

#include "ascii_map.hpp"
#include "explorer/frontiers.hpp"

using namespace explorer;
using namespace explorer::testing;

namespace {

constexpr double kPoint = 0.1;

std::vector<Frontier> frontiers_of(const GridMap& map, const Point& robot, double least = 1.0, double radius = kPoint) {
  return find_frontiers(map, ways_from(map, map.cell_at(robot), radius, radius), least);
}

}  // namespace

TEST(Frontiers, LieWhereTheMapEnds) {
  const GridMap map = coarser(map_of({"#####???",  //
                                      "#....???",  //
                                      "#....???",  //
                                      "#....???",  //
                                      "#####???"}),
                              1);
  const std::vector<Frontier> found = frontiers_of(map, {1.5, 2.5});
  ASSERT_EQ(found.size(), 1U);
  EXPECT_EQ(found[0].cells.size(), 3U);
  EXPECT_EQ(found[0].goal, map.cell_at({4.5, 2.5}));  // its middle
  EXPECT_NEAR(found[0].length, 3.0, 1e-9);
}

TEST(Frontiers, AreThereNoneInAClosedRoom) {
  const GridMap map = coarser(map_of({"#####",  //
                                      "#...#",  //
                                      "#...#",  //
                                      "#####"}),
                              1);
  EXPECT_TRUE(frontiers_of(map, {1.5, 1.5}).empty());
}

TEST(Frontiers, TheNearestOneComesFirst) {
  const GridMap map = coarser(map_of({"?..........?",  //
                                      "?..........?",  //
                                      "############"}),
                              1);
  // the row at the top touches unknown cells all along, too: close it
  GridMap closed = coarser(map_of({"############",  //
                                   "?..........?",  //
                                   "?..........?",  //
                                   "############"}),
                           1);
  EXPECT_EQ(frontiers_of(map, {3.5, 1.5}).size(), 1U);
  std::vector<Frontier> found = frontiers_of(closed, {3.5, 1.5});
  ASSERT_EQ(found.size(), 2U);
  EXPECT_LT(closed.centre_of(found[0].goal).x(), 2.0);
  EXPECT_GT(closed.centre_of(found[1].goal).x(), 10.0);
  EXPECT_LT(found[0].length, found[1].length);
  found = frontiers_of(closed, {8.5, 1.5});
  EXPECT_GT(closed.centre_of(found[0].goal).x(), 10.0);
}

TEST(Frontiers, ShortOnesAreLeftOut) {
  const GridMap map = coarser(map_of({"##########",  //
                                      "#........?",  //
                                      "#........#",  //
                                      "#........?",  //
                                      "#........?",  //
                                      "##########"}),
                              1);
  EXPECT_EQ(frontiers_of(map, {2.5, 2.5}, 1.0).size(), 2U);
  const std::vector<Frontier> found = frontiers_of(map, {2.5, 2.5}, 2.0);
  ASSERT_EQ(found.size(), 1U);
  EXPECT_LT(map.centre_of(found[0].goal).y(), 3.0);
}

TEST(Frontiers, NothingIsLeftOfThemWhereTheRobotGaveUp) {
  std::vector<std::string> rows(10, "#.....?");
  rows.front() = rows.back() = "#######";
  const GridMap map = coarser(map_of(rows), 1);
  const Ways ways = ways_from(map, map.cell_at({2.5, 5.5}), kPoint, kPoint);
  EXPECT_EQ(find_frontiers(map, ways, 1.0).front().cells.size(), 8U);
  const std::vector<Frontier> found = find_frontiers(map, ways, 1.0, {{5.5, 2.5}});
  ASSERT_EQ(found.size(), 1U);
  EXPECT_EQ(found[0].cells.size(), 5U);
  EXPECT_EQ(found[0].goal, map.cell_at({5.5, 6.5}));  // the middle of the rest
}

TEST(Frontiers, OnesTheRobotCannotGetToAreLeftOut) {
  const GridMap map = coarser(map_of({"##########",  //
                                      "#...#....?",  //
                                      "#...#....?",  //
                                      "##########"}),
                              1);
  EXPECT_TRUE(frontiers_of(map, {1.5, 1.5}).empty());
  EXPECT_EQ(frontiers_of(map, {6.5, 1.5}).size(), 1U);
}

TEST(Frontiers, TheGoalIsAPlaceTheRobotCanStandOn) {
  // An opening of 1.6 m with a pillar in its middle. The cells of the frontier right beside the pillar are too close
  // to it.
  std::vector<std::string> rows(24, "#" + std::string(29, '.') + "????");
  rows.front() = rows.back() = std::string(34, '#');
  for (int y = 11; y < 13; ++y) rows[static_cast<std::size_t>(y)].replace(28, 2, "##");
  const GridMap map = coarser(map_of(rows, 0.1), 1);
  const std::vector<double> walls = distance_to_walls(map, 2.0);
  const std::vector<Frontier> found = frontiers_of(map, {0.85, 1.2}, 0.5, 0.35);
  ASSERT_FALSE(found.empty());
  for (const Frontier& frontier : found) EXPECT_GT(walls[static_cast<std::size_t>(frontier.goal)], 0.35);
}
