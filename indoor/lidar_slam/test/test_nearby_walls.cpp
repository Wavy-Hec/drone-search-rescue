#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "lidar_slam/nearby_walls.hpp"

using namespace lidar_slam;

namespace {

constexpr double kReach = 0.3;

/// The nearest wall the slow way: try every cell of the map.
const Cell* nearest_of_all(const OccupancyGrid& map, const std::vector<Cell>& walls, const Point& p) {
  const Cell c = map.cell_at(p);
  if (!map.contains(c)) return nullptr;
  const Cell* nearest = nullptr;
  double smallest = kReach * kReach;
  for (const Cell& wall : walls) {
    const double squared_distance = (map.surface(wall) - map.centre_of(c)).squaredNorm();
    if (squared_distance >= smallest) continue;
    smallest = squared_distance;
    nearest = &wall;
  }
  return nearest;
}

std::vector<Cell> occupied_cells(const OccupancyGrid& map) {
  std::vector<Cell> out;
  for (int y = 0; y < map.height(); ++y) {
    for (int x = 0; x < map.width(); ++x) {
      if (map.occupied({x, y})) out.push_back({x, y});
    }
  }
  return out;
}

/// A map of 6 x 4 m from (-3, -2) on, with one scan from the middle on it.
OccupancyGrid map_with(const std::vector<Point>& hits, double resolution = 0.05) {
  OccupancyGrid map(resolution, static_cast<int>(6.0 / resolution), static_cast<int>(4.0 / resolution), {-3.0, -2.0});
  map.insert({0.0, 0.0}, hits);
  return map;
}

}  // namespace

class AtResolution : public ::testing::TestWithParam<double> {};

TEST_P(AtResolution, FindsTheNearestOfAllWalls) {
  std::mt19937 random(7);
  std::uniform_real_distribution<double> x(-3.2, 3.2), y(-2.2, 2.2);  // some points lie outside of the map
  std::vector<Point> hits;
  for (int i = 0; i < 250; ++i) hits.emplace_back(x(random), y(random));
  const OccupancyGrid map = map_with(hits, GetParam());
  const std::vector<Cell> walls = occupied_cells(map);
  ASSERT_GT(walls.size(), 20U);

  NearbyWalls nearby(map, kReach);
  int found = 0, none = 0;
  for (int i = 0; i < 20000; ++i) {
    const Point p(x(random), y(random));
    const WallSpot* spot = nearby.nearest(p);
    const Cell* wall = nearest_of_all(map, walls, p);
    ASSERT_EQ(spot != nullptr, wall != nullptr) << "at " << p.transpose();
    if (wall == nullptr) {
      ++none;
      continue;
    }
    ASSERT_EQ(spot->at, map.surface(*wall)) << "at " << p.transpose();
    ++found;
  }
  EXPECT_GT(found, 1000);
  EXPECT_GT(none, 1000);
}

INSTANTIATE_TEST_SUITE_P(NearbyWalls, AtResolution, ::testing::Values(0.05, 0.08, 0.25));

TEST(NearbyWalls, TellsAWallFromACornerAndFromALonelySpot) {
  std::vector<Point> hits;
  for (double x = -2.0; x < -0.5; x += 0.02) hits.emplace_back(x, 1.52);  // a wall along x
  for (double d = 0.0; d < 0.5; d += 0.02) {                              // a corner
    hits.emplace_back(1.02 + d, 1.02);
    hits.emplace_back(1.02, 1.02 + d);
  }
  hits.emplace_back(0.52, -1.48);  // a single hit
  const OccupancyGrid map = map_with(hits);
  NearbyWalls nearby(map, kReach);

  const WallSpot* wall = nearby.nearest({-1.2, 1.4});
  ASSERT_NE(wall, nullptr);
  EXPECT_EQ(wall->kind, WallSpot::Kind::kLine);
  EXPECT_NEAR(std::abs(wall->normal.y()), 1.0, 1e-3);
  EXPECT_NEAR(wall->at.y(), 1.52, 1e-6);

  ASSERT_NE(nearby.nearest({1.0, 1.0}), nullptr);
  EXPECT_EQ(nearby.nearest({1.0, 1.0})->kind, WallSpot::Kind::kPoint);
  ASSERT_NE(nearby.nearest({0.6, -1.4}), nullptr);
  EXPECT_EQ(nearby.nearest({0.6, -1.4})->kind, WallSpot::Kind::kUnclear);
  EXPECT_EQ(nearby.nearest({0.0, 0.0}), nullptr);  // far from everything
}

TEST(NearbyWalls, TellsWhichWayAWallRuns) {
  for (const double angle : {0.0, 0.4, M_PI / 4, 1.2, M_PI / 2, 2.0, 2.8}) {
    const Point along(std::cos(angle), std::sin(angle));
    std::vector<Point> hits;
    for (double d = -1.0; d < 1.0; d += 0.005) hits.emplace_back(Point(0.31, 0.12) + d * along);
    const OccupancyGrid map = map_with(hits);
    NearbyWalls nearby(map, kReach);
    const WallSpot* wall = nearby.nearest({0.31, 0.12});
    ASSERT_NE(wall, nullptr);
    EXPECT_EQ(wall->kind, WallSpot::Kind::kLine) << "at " << angle << " rad";
    EXPECT_NEAR(wall->normal.dot(along), 0.0, 0.02) << "at " << angle << " rad";
    EXPECT_NEAR(wall->normal.norm(), 1.0, 1e-6);
  }
}

TEST(NearbyWalls, TakesAWallOfTwoCellsForALine) {
  std::vector<Point> hits;  // this is what noise makes of a wall
  for (double x = -1.0; x < 1.0; x += 0.02) {
    hits.emplace_back(x, 1.02);
    hits.emplace_back(x, 1.07);
  }
  const OccupancyGrid map = map_with(hits);
  NearbyWalls nearby(map, kReach);
  const WallSpot* wall = nearby.nearest({0.01, 1.01});
  ASSERT_NE(wall, nullptr);
  EXPECT_EQ(wall->kind, WallSpot::Kind::kLine);
}

TEST(NearbyWalls, DoesNotLookBeyondTheEdgeOfTheMap) {
  // The cells of the map lie in memory row after row, so behind the last cell of a row comes the first one of the next.
  std::vector<Point> hits;
  for (double y = -1.0; y < 1.0; y += 0.02) {
    hits.emplace_back(-2.98, y);  // a wall in the first column
    for (const double x : {2.83, 2.88, 2.93, 2.98}) hits.emplace_back(x, y);
  }
  const OccupancyGrid map = map_with(hits);
  NearbyWalls nearby(map, kReach);
  const WallSpot* wall = nearby.nearest({-2.98, 0.01});
  ASSERT_NE(wall, nullptr);
  EXPECT_EQ(wall->kind, WallSpot::Kind::kLine);
  EXPECT_NEAR(std::abs(wall->normal.x()), 1.0, 1e-3);
}

TEST(NearbyWalls, KeepsAnAnswerWhileItFindsOthers) {
  std::vector<Point> hits;
  for (double x = -2.5; x < 2.5; x += 0.02) hits.emplace_back(x, 1.0);
  const OccupancyGrid map = map_with(hits);
  NearbyWalls nearby(map, kReach);
  const WallSpot* first = nearby.nearest({0.31, 0.98});
  ASSERT_NE(first, nullptr);
  const Point at = first->at;
  for (double x = -2.5; x < 2.5; x += 0.01) nearby.nearest({x, 0.9});
  EXPECT_EQ(first->at, at);
  EXPECT_EQ(nearby.nearest({0.31, 0.98}), first);
}
