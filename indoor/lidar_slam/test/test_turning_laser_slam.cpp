#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>

#include "lidar_slam/turning_laser_slam.hpp"
#include "world.hpp"

using namespace lidar_slam;
using namespace lidar_slam::testing;

namespace {
double distance(const Pose& a, const Pose& b) { return std::hypot(a.x - b.x, a.y - b.y); }
}  // namespace

/// With a laser that lists its rays in the order in which it measures them (false), and with one that does not (true).
class TurningLaser : public ::testing::TestWithParam<bool> {
 protected:
  /// The robot goes through `motion` while the laser turns. The odometry is perfect here.
  Pose move(const Pose& motion) {
    const Pose before = truth, after = truth * motion;
    const Scan scan = look(two_rooms(), before, 8.0, 0.01, &random_, motion, GetParam());
    truth = after;
    as_a_snapshot = snapshots_.process(scan, before);
    return slam.process(scan, before, after);
  }

  TurningLaserSlam slam;
  Pose truth;
  Pose as_a_snapshot;  ///< what a SLAM says that takes the scans for snapshots

 private:
  Slam snapshots_;
  std::mt19937 random_{5};
};

TEST_P(TurningLaser, IsUnderstoodWhicheverWayItListsItsRays) {
  double worst = 0.0, worst_as_a_snapshot = 0.0;
  for (int i = 0; i < 80; ++i) {  // it stands for a moment, then it swings to and fro
    const Pose before = truth;
    const Pose pose = move(i < 3 ? Pose{} : Pose{0.03, 0.0, i % 40 < 20 ? 0.1 : -0.1});
    worst = std::max(worst, distance(pose, before));
    worst_as_a_snapshot = std::max(worst_as_a_snapshot, distance(as_a_snapshot, before));
  }
  EXPECT_EQ(slam.backwards(), GetParam());
  EXPECT_LT(worst, 0.02);
  EXPECT_GT(worst_as_a_snapshot, 0.08);
}

TEST_P(TurningLaser, IsUnderstoodWhenTheRobotTurnsFromTheStart) {
  // Then the first piece of one of the two maps is bent, and at first the next scans are bent alike.
  for (int i = 0; i < 40; ++i) {
    const Pose before = truth, pose = move({0.02, 0.0, 0.1});
    if (i < 10) continue;
    EXPECT_EQ(slam.backwards(), GetParam()) << "at scan " << i;
    EXPECT_LT(distance(pose, before), 0.02) << "at scan " << i;
  }
}

TEST_P(TurningLaser, HasDrawnTheMapRightFromTheStartWhenTheOrderBecomesClear) {
  // first it drives a good way without turning: that does not tell the order, but both SLAMs draw their maps
  for (int i = 0; i < 40; ++i) move({0.03, 0.0, 0.0});
  EXPECT_FALSE(slam.backwards());
  for (int i = 0; i < 25; ++i) move({0.0, 0.0, 0.1});
  EXPECT_EQ(slam.backwards(), GetParam());

  // The wall ahead, left and right of the door: one side is measured at the start of the turn, the other one at its
  // end. With the times the wrong way round, one lies too far away and the other one too near.
  const OccupancyGrid& map = *slam.best().map();
  const auto place = [&](double from, double to) {
    double sum = 0.0;
    int cells = 0;
    for (double y = from; y < to; y += map.resolution()) {
      for (double x = 1.85; x < 2.15; x += map.resolution()) {
        const Cell c = map.cell_at({x, y});
        if (!map.occupied(c)) continue;
        sum += map.surface(c).x();
        ++cells;
      }
    }
    EXPECT_GT(cells, 10);
    return sum / cells;
  };
  EXPECT_NEAR(place(1.3, 2.9), 2.0, 0.005);
  EXPECT_NEAR(place(-1.9, -0.1), 2.0, 0.005);
}

INSTANTIATE_TEST_SUITE_P(RayOrder, TurningLaser, ::testing::Values(false, true),
                         [](const auto& order) { return order.param ? "Backwards" : "Forwards"; });

TEST(TurningLaserSlam, DoesTheSameAsSlamForALaserThatMeasuresAllAtOnce) {
  TurningLaserSlam turning;
  Slam plain;
  std::mt19937 random(3);
  Pose robot{0.5, 0.2, 2.0};
  for (int i = 0; i < 60; ++i) {
    robot = robot * Pose{0.03, 0.0, 0.05};
    const Scan scan = look(two_rooms(), robot, 8.0, 0.01, &random);
    const Pose a = turning.process(scan, robot, robot), b = plain.process(scan, robot);
    ASSERT_NEAR(distance(a, b), 0.0, 1e-9);
    ASSERT_NEAR(a.yaw, b.yaw, 1e-9);
  }
  EXPECT_FALSE(turning.backwards());
}
