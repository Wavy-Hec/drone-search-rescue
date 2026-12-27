#include <gtest/gtest.h>

#include "ascii_map.hpp"
#include "explorer/grid_map.hpp"

using namespace explorer;
using namespace explorer::testing;

TEST(GridMap, KnowsWhichCellAPointIsIn) {
  const GridMap map = map_of({"...", "..#"}, 0.5);
  EXPECT_EQ(map.cell_at({0.1, 0.1}), 0);
  EXPECT_EQ(map.cell_at({1.4, 0.1}), 2);
  EXPECT_EQ(map.cell_at({0.6, 0.9}), 4);
  EXPECT_TRUE(map.occupied(map.cell_at({1.4, 0.1})));
  for (const Point& beside : {Point(-0.1, 0.1), Point(0.1, -0.1), Point(1.6, 0.1), Point(0.1, 1.1)}) {
    EXPECT_EQ(map.cell_at(beside), -1);
  }
  for (int cell = 0; cell < 6; ++cell) EXPECT_EQ(map.cell_at(map.centre_of(cell)), cell);
}

TEST(GridMap, SaysWhatIsInACell) {
  GridMap map = map_of({"?.#."});
  map.cells[3] = 50;  // neither free nor a wall, but somebody has seen it
  EXPECT_TRUE(map.unknown(0));
  EXPECT_TRUE(map.free(1));
  EXPECT_TRUE(map.occupied(2));
  EXPECT_FALSE(map.unknown(3) || map.free(3) || map.occupied(3));
}

TEST(GridMap, ALargeCellIsAWallIfAnyOfItsCellsIsElseFreeIfAnyIs) {
  const GridMap map = coarser(map_of({"..??.?",  //
                                      ".#????",  //
                                      "......",  //
                                      "......"}),
                              2);
  const auto at = [&](double x, double y) { return map.cell_at({x, y}); };
  EXPECT_EQ(map.resolution, 2.0);
  EXPECT_TRUE(map.occupied(at(1, 3)));
  EXPECT_TRUE(map.unknown(at(3, 3)));
  EXPECT_TRUE(map.free(at(5, 3)));
  for (const double x : {1.0, 3.0, 5.0}) EXPECT_TRUE(map.free(at(x, 1)));
}

TEST(GridMap, ThePlanningMapEndsWhereTheKnownPartEnds) {
  std::vector<std::string> rows(40, std::string(50, '?'));
  rows[10][20] = rows[14][31] = '.';
  const GridMap map = coarser(map_of(rows), 2);
  EXPECT_EQ(map.width, 6 + 2);  // columns 20 to 31, and one large cell on each side
  EXPECT_EQ(map.height, 3 + 2);
  EXPECT_TRUE(map.free(map.cell_at({20.5, 29.5})));  // both are where they were
  EXPECT_TRUE(map.free(map.cell_at({31.5, 25.5})));
  for (int cell = 0; cell < map.width * map.height; ++cell) {
    const int x = cell % map.width, y = cell / map.width;
    if (x == 0 || y == 0 || x == map.width - 1 || y == map.height - 1) {
      EXPECT_TRUE(map.unknown(cell));
    }
  }
}

TEST(GridMap, CanHaveCellsOfAnySize) {
  const std::vector<std::string> rows(8, std::string(12, '.'));
  EXPECT_NEAR(with_cells_of(0.1, map_of(rows, 0.05)).resolution, 0.1, 1e-12);
  EXPECT_NEAR(with_cells_of(0.1, map_of(rows, 0.025)).resolution, 0.1, 1e-12);
  EXPECT_NEAR(with_cells_of(0.1, map_of(rows, 0.1)).resolution, 0.1, 1e-12);
  EXPECT_NEAR(with_cells_of(0.1, map_of(rows, 0.2)).resolution, 0.2, 1e-12);  // it cannot make them smaller
  EXPECT_TRUE(with_cells_of(0.1, {}).cells.empty());
}

TEST(GridMap, NothingIsLeftOfAnUnknownMap) {
  const GridMap map = coarser(map_of({"???", "???"}), 2);
  EXPECT_TRUE(map.cells.empty());
  EXPECT_EQ(map.cell_at({1.0, 1.0}), -1);
}
