#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "lidar_slam/deskew.hpp"
#include "world.hpp"

using namespace lidar_slam;
using namespace lidar_slam::testing;

namespace {

/// A scan of single hits, each with its time.
Scan scan_with(const std::vector<Point>& hits, const std::vector<double>& when) {
  Scan scan;
  scan.sensor = {0.12, 0.0};
  scan.hits = hits;
  scan.when = when;
  return scan;
}

void expect_near(const Point& got, const Point& wanted, double tolerance) {
  EXPECT_NEAR(got.x(), wanted.x(), tolerance);
  EXPECT_NEAR(got.y(), wanted.y(), tolerance);
}

}  // namespace

TEST(Deskew, AStandingRobotSeesNoDifference) {
  const Pose anywhere{3.0, -2.0, 1.0};
  const Scan scan = scan_with({{2.0, 0.0}, {0.0, 1.5}, {-1.0, -1.0}}, {0.0, 0.5, 1.0});
  const Scan straight = deskew(scan, anywhere, anywhere);
  ASSERT_EQ(straight.hits.size(), 3U);
  for (std::size_t i = 0; i < 3; ++i) expect_near(straight.hits[i], scan.hits[i], 1e-12);
  expect_near(straight.sensor, scan.sensor, 0.0);
}

TEST(Deskew, WantsATimeForEveryHit) {
  EXPECT_THROW(deskew(scan_with({{2.0, 0.0}, {0.0, 1.5}}, {0.0}), {}, {}), std::invalid_argument);
  EXPECT_THROW(deskew(scan_with({{2.0, 0.0}}, {}), {}, {}), std::invalid_argument);
  EXPECT_THROW(deskew(scan_with({{2.0, 0.0}}, {0.0, 0.5}), {}, {}), std::invalid_argument);
  EXPECT_TRUE(deskew({}, {}, {1.0, 0.0, 0.1}).hits.empty());  // a laser that sees nothing is no mistake
}

TEST(Deskew, DrivingAheadMovesLateHitsAhead) {
  // 1 m ahead during the turn. What it sees 2 m ahead at the end is 3 m ahead of where it was at the start
  const Scan straight = deskew(scan_with({{2.0, 0.0}, {2.0, 0.0}, {2.0, 0.0}}, {0.0, 0.5, 1.0}), {}, {1.0, 0.0, 0.0});
  ASSERT_EQ(straight.hits.size(), 3U);
  expect_near(straight.hits[0], {2.0, 0.0}, 1e-12);
  expect_near(straight.hits[1], {2.5, 0.0}, 1e-12);
  expect_near(straight.hits[2], {3.0, 0.0}, 1e-12);
  expect_near(straight.sensor, {0.12, 0.0}, 0.0);  // where the laser sat at the start of the turn
}

TEST(Deskew, TurningLeftTurnsLateHitsLeft) {
  const double turn = 0.2;
  const Scan straight = deskew(scan_with({{5.0, 0.0}, {5.0, 0.0}}, {0.5, 1.0}), {}, {0.0, 0.0, turn});
  ASSERT_EQ(straight.hits.size(), 2U);
  expect_near(straight.hits[0], {5.0 * std::cos(0.5 * turn), 5.0 * std::sin(0.5 * turn)}, 1e-12);
  expect_near(straight.hits[1], {5.0 * std::cos(turn), 5.0 * std::sin(turn)}, 1e-12);
}

TEST(Deskew, OnlyTheMotionCountsNotThePlaceOrTheHeading) {
  const Pose motion{0.05, 0.01, 0.1};
  const Scan scan = scan_with({{4.0, 1.0}, {-2.0, 3.0}, {1.0, -5.0}}, {0.1, 0.6, 1.0});
  const Scan wanted = deskew(scan, {}, motion);
  // facing west the heading jumps from pi to -pi in the middle of the turn
  for (const Pose& start : {Pose{10.0, -7.0, 2.0}, Pose{-3.0, 4.0, M_PI - 0.05}, Pose{0.0, 0.0, -M_PI / 2.0}}) {
    const Scan straight = deskew(scan, start, start * motion);
    ASSERT_EQ(straight.hits.size(), 3U);
    for (std::size_t i = 0; i < 3; ++i) expect_near(straight.hits[i], wanted.hits[i], 1e-9);
  }
}

TEST(Deskew, WallsAreStraightAgain) {
  // During the scan the robot drives 5 cm ahead and 2 cm to the left, as a walking robot does, and turns by 0.1 rad.
  // The range is short, so many rays meet nothing, and the times of the hits have gaps.
  const auto walls = two_rooms();
  const Pose start{0.5, 0.6, 2.9}, motion{0.05, 0.02, 0.1};
  const Scan bent = look(walls, start, 2.5, 0.0, nullptr, motion);
  ASSERT_GT(bent.hits.size(), 100U);
  ASSERT_LT(bent.hits.size(), 300U);
  const auto off = [&](const Point& hit) {  // how far from the nearest wall it lies
    double nearest = 1e9;
    const Point p = start * hit;
    for (const Wall& w : walls) {
      const Point along = w.b - w.a;
      const double s = std::clamp((p - w.a).dot(along) / along.squaredNorm(), 0.0, 1.0);
      nearest = std::min(nearest, (p - (w.a + s * along)).norm());
    }
    return nearest;
  };
  double before = 0.0, after = 0.0;
  for (const Point& hit : bent.hits) before = std::max(before, off(hit));
  for (const Point& hit : deskew(bent, start, start * motion).hits) after = std::max(after, off(hit));
  EXPECT_GT(before, 0.1);  // the scan is bent by more than 10 cm
  EXPECT_LT(after, 1e-9);  // and straight again
}
