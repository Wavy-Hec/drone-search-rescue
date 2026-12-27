#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "explorer/pilot.hpp"

using namespace explorer;
using lidar_slam::Scan;

namespace {

/// What a laser sees in the middle of a corridor, 3 m wide and open ahead: the walls beside it and the one behind it.
/// All of it at the first ray.
Scan corridor() {
  Scan scan;
  for (double x = -3.0; x < 5.0; x += 0.05) {
    scan.hits.emplace_back(x, 1.5);
    scan.hits.emplace_back(x, -1.5);
  }
  for (double y = -1.5; y < 1.5; y += 0.05) scan.hits.emplace_back(-3.0, y);
  scan.when.assign(scan.hits.size(), 0.0);
  return scan;
}

}  // namespace

TEST(Pilot, StandsWhileItSeesNothing) {
  Pilot pilot;
  for (int i = 0; i < 20; ++i) {
    const Command command = pilot.steer({}, {}, {}, 0.1 * i);
    EXPECT_EQ(command.forward, 0.0);
    EXPECT_EQ(command.turn, 0.0);
  }
  EXPECT_FALSE(pilot.slam().map());
  EXPECT_FALSE(pilot.finished());
}

TEST(Pilot, DrivesToWhereTheMapEnds) {
  Pilot pilot;
  const Command command = pilot.steer(corridor(), {}, {}, 0.0);
  EXPECT_GT(command.forward, 0.3);
  ASSERT_FALSE(pilot.plan().way.empty());
  EXPECT_GT(pilot.plan().way.back().x(), 2.0);
  EXPECT_FALSE(pilot.finished());
}

TEST(Pilot, PlansOnceASecond) {
  Pilot pilot;
  std::vector<int> planned;
  for (int i = 0; i < 25; ++i) {
    pilot.steer(corridor(), {}, {}, 7.0 + 0.1 * i);
    if (pilot.has_new_plan()) planned.push_back(i);
  }
  EXPECT_EQ(planned, (std::vector<int>{0, 10, 20}));
}

TEST(Pilot, SteersByWhereItIsAfterTheLastRay) {
  Pilot pilot;
  pilot.steer(corridor(), {}, {}, 0.0);
  pilot.steer(corridor(), {}, {0.0, 0.0, 0.1}, 0.1);  // it has turned while the laser did
  EXPECT_NEAR(pilot.robot().yaw, 0.1, 0.02);
}
