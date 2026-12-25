#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>

#include "lidar_slam/wide_search.hpp"
#include "world.hpp"

using namespace lidar_slam;
using namespace lidar_slam::testing;

namespace {

double distance(const Pose& a, const Pose& b) { return std::hypot(a.x - b.x, a.y - b.y); }

}  // namespace

TEST(WideSearch, FindsARobotThatIsFarFromWhereItThinksItIs) {
  const auto walls = two_rooms();
  const OccupancyGrid map = map_of(walls, {{0, 0, 0}, {0.5, 0.3, 0}, {4, 0.5, 0}});
  std::mt19937 random(1);
  std::uniform_real_distribution<double> off(-1.45, 1.45), turn(-0.29, 0.29), place(-0.4, 0.4);
  int found_by_match = 0;
  for (int i = 0; i < 30; ++i) {
    const Pose truth{place(random), place(random), 7.0 * place(random)};
    const Pose guess{truth.x + off(random), truth.y + off(random), truth.yaw + turn(random)};
    const std::vector<Point> hits = look(walls, truth, 8.0, 0.01, &random).hits;
    const std::vector<MatchResult> found = search(map, hits, guess, 1.5, 0.3);
    ASSERT_FALSE(found.empty()) << i;
    EXPECT_LT(distance(found.front().pose, truth), 0.03) << i;
    EXPECT_LT(std::abs(wrap_angle(found.front().pose.yaw - truth.yaw)), 0.01) << i;
    const Eigen::Matrix3d loose = Eigen::Vector3d(0.25, 0.25, 0.04).asDiagonal();
    if (distance(match(map, hits, guess, loose).pose, truth) < 0.1) ++found_by_match;
  }
  EXPECT_LT(found_by_match, 15);  // the ICP alone would not do
}

TEST(WideSearch, AlsoTurnsTheScan) {
  // In a hall the walls are far away. A scan that is turned by 16 degrees lies metres beside them.
  std::vector<Wall> walls = box(-8, -5, 8, 5);
  for (const Wall& w : box(-4, 1, -3, 5)) walls.push_back(w);
  for (const Wall& w : box(2, -5, 2.5, -2)) walls.push_back(w);
  const OccupancyGrid map = map_of(walls, {{0, 0, 0}, {0.5, 0.3, 0}, {-0.5, 0.2, 0}}, 12.0);
  int found_right = 0;
  for (int i = 0; i < 16; ++i) {
    const double angle = i * M_PI / 8;
    const std::vector<Point> hits = look(walls, {}, 12.0).hits;
    const Pose guess{1.2 * std::cos(angle), 1.2 * std::sin(angle), i % 2 == 0 ? 0.29 : -0.29};
    const std::vector<MatchResult> found = search(map, hits, guess, 1.5, 0.3);
    if (!found.empty() && distance(found.front().pose, {}) < 0.03) ++found_right;
  }
  EXPECT_EQ(found_right, 16);
}

TEST(WideSearch, AlsoTriesTheGuessItself) {
  // along a bare corridor the scan fits everywhere, so also where the robot thinks it is
  const std::vector<Wall> corridor = {{{-60, -1}, {60, -1}}, {{-60, 1}, {60, 1}}};
  const OccupancyGrid map = map_of(corridor, {{-2, 0, 0}, {-1, 0, 0}, {0, 0, 0}, {1, 0, 0}, {2, 0, 0}});
  const Pose guess{0.07, 0.0, 0.0};
  const std::vector<MatchResult> found = search(map, look(corridor, guess).hits, guess, 1.5, 0.1);
  EXPECT_TRUE(
      std::any_of(found.begin(), found.end(), [&](const MatchResult& r) { return distance(r.pose, guess) < 0.02; }));
}

TEST(WideSearch, PutsTheBestPlaceFirst) {
  // a corridor with two niches that differ only a little: one is 30 cm deep, the other one 15 cm
  const auto corridor_with = [](double depth_left, double depth_right) {
    std::vector<Wall> walls = {
        {{-20, -1}, {20, -1}}, {{-20, 1}, {-1.1, 1}}, {{-0.1, 1}, {0.1, 1}}, {{1.1, 1}, {20, 1}}};
    for (const auto& [x, depth] : {std::pair(-1.1, depth_left), std::pair(0.1, depth_right)}) {
      walls.push_back({{x, 1}, {x, 1 + depth}});
      walls.push_back({{x, 1 + depth}, {x + 1, 1 + depth}});
      walls.push_back({{x + 1, 1 + depth}, {x + 1, 1}});
    }
    return walls;
  };
  const OccupancyGrid map = map_of(corridor_with(0.30, 0.15), {{-0.6, 0, 0}, {0, 0, 0}, {0.6, 0, 0}}, 4.0);
  for (const double x : {-0.6, 0.6}) {  // in front of the one, or of the other
    const std::vector<Point> hits = look(corridor_with(0.30, 0.15), {x, 0, 0}, 4.0).hits;
    const std::vector<MatchResult> found = search(map, hits, {0, 0, 0}, 1.5, 0.1);
    ASSERT_FALSE(found.empty());
    EXPECT_NEAR(found.front().pose.x, x, 0.03);
    for (std::size_t i = 1; i < found.size(); ++i) EXPECT_GE(found[i].misfit, found[i - 1].misfit);
    // and the other one is among them: whoever asks has to know that there are two
    EXPECT_TRUE(
        std::any_of(found.begin(), found.end(), [&](const MatchResult& r) { return std::abs(r.pose.x + x) < 0.15; }));
  }
}

TEST(WideSearch, LooksNoFartherThanItIsTold) {
  const auto walls = two_rooms();
  const OccupancyGrid map = map_of(walls, {{0, 0, 0}, {4, 0.5, 0}});
  const std::vector<Point> hits = look(walls, {0, 0, 0}).hits;
  for (const MatchResult& r : search(map, hits, {2.5, 0.0, 0.0}, 0.5, 0.1)) {
    EXPECT_GT(distance(r.pose, {}), 1.0);
    EXPECT_LT(r.on_walls, 0.7);
  }
}

TEST(WideSearch, HasNothingToSayAboutAnEmptyScanOrMap) {
  const auto walls = two_rooms();
  EXPECT_TRUE(search(map_of(walls, {{}}), {}, {}, 1.0, 0.2).empty());
  EXPECT_TRUE(search(OccupancyGrid(0.05, 200, 200, {-5, -5}), look(walls, {}).hits, {}, 1.0, 0.2).empty());
}
