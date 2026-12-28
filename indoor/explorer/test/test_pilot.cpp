#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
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

NavigatorConfig with_a_camera() {
  NavigatorConfig config;
  config.camera = Camera();
  return config;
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
  EXPECT_FALSE(pilot.navigator().finished());
}

TEST(Pilot, DrivesToWhereTheMapEnds) {
  Pilot pilot;
  const Command command = pilot.steer(corridor(), {}, {}, 0.0);
  EXPECT_GT(command.forward, 0.3);
  ASSERT_FALSE(pilot.navigator().plan().way.empty());
  EXPECT_GT(pilot.navigator().plan().way.back().x(), 2.0);
  EXPECT_FALSE(pilot.navigator().finished());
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

TEST(Pilot, WithACameraGoesOnlyWhereItHasLooked) {
  Pilot pilot(with_a_camera());
  const Shot nobody;
  pilot.steer(corridor(), {}, {}, 0.0, &nobody);
  ASSERT_FALSE(pilot.navigator().plan().way.empty());
  const Point first = pilot.navigator().plan().way.back();
  EXPECT_LT(first.norm(), 2.0);  // the laser sees 5 m far, but one look is not enough to be sure that nobody lies there

  Pilot without_pictures(with_a_camera());
  without_pictures.steer(corridor(), {}, {}, 0.0);
  EXPECT_LT(without_pictures.navigator().plan().way.back().norm(), 1.5);
}

class PilotSeesSomebodyTheLaserDoesNot : public ::testing::TestWithParam<bool> {};

TEST_P(PilotSeesSomebodyTheLaserDoesNot, AndKeepsAwayFromThem) {
  // Somebody lies in the corridor, 3 m ahead, and the robot walks towards them. There is just enough room beside them.
  const bool detected = GetParam();  // or only something is there, and the detector does not know what
  Pilot pilot(with_a_camera());
  Pose odometry;
  Command command;
  double least = 1e9;  // room between its body and the person [m]
  for (int i = 0; i < 100; ++i) {
    std::vector<Point> person;
    for (double y = -0.8; y < 0.81; y += 0.05) person.push_back(odometry.inverse() * Point(3.0, y));
    least = std::min(least, room(person, Body()));
    Shot shot;
    if (detected) shot.people = {{0.7, person}};
    if (!detected) shot.obstacles = person;
    Scan scan;
    scan.hits = odometry.inverse() * corridor().hits;
    scan.when.assign(scan.hits.size(), 0.0);
    command = pilot.steer(scan, odometry, odometry, 0.1 * i, person.front().x() > 1.3 ? &shot : nullptr);
    odometry = odometry * Pose{0.1 * command.forward, 0.0, 0.1 * command.turn};
  }
  const std::vector<Person>& people = pilot.navigator().searched().people;
  ASSERT_EQ(people.size(), detected ? 1U : 0U);
  if (detected) {
    EXPECT_TRUE(people[0].sure());
    EXPECT_LT((people[0].place - Point(3.0, 0.0)).norm(), 0.15);
  }
  EXPECT_GT(odometry.x, 0.3);
  EXPECT_GT(least, 0.0);
}

INSTANTIATE_TEST_SUITE_P(DetectedOrNot, PilotSeesSomebodyTheLaserDoesNot, ::testing::Bool());

/// How fast it drives through a room when a picture suddenly shows this, 0.25 m in front of it.
double speed_after(const std::function<void(Shot&, const std::vector<Point>&)>& show) {
  Pilot pilot(with_a_camera());
  Shot shot;
  Pose odometry;
  double forward = 0.0;
  for (int i = 0; i < 16; ++i) {
    if (i == 14) {  // between two plans
      EXPECT_GT(forward, 0.2);
      std::vector<Point> points;
      for (double y = -0.8; y < 0.81; y += 0.05) points.emplace_back(0.7, y);
      show(shot, points);
    }
    Scan scan;
    scan.hits = odometry.inverse() * corridor().hits;
    scan.when.assign(scan.hits.size(), 0.0);
    forward = pilot.steer(scan, odometry, odometry, 0.1 * i, &shot).forward;
    odometry = odometry * Pose{0.1 * forward, 0.0, 0.0};
  }
  return forward;
}

TEST(Pilot, StopsForWhatHasJustAppearedOnTheFloor) {
  EXPECT_LE(speed_after([](Shot& shot, const std::vector<Point>& points) { shot.obstacles = points; }), 0.0);
}

TEST(Pilot, IsNotStoppedByWhatOnlyLooksLikeAPerson) {
  // The detector takes something for a person, but the depth image shows nothing there.
  EXPECT_GT(speed_after([](Shot& shot, const std::vector<Point>& points) { shot.people = {{0.2, points}}; }), 0.2);
}

TEST(Pilot, SteersByWhereItIsAfterTheLastRay) {
  Pilot pilot;
  pilot.steer(corridor(), {}, {}, 0.0);
  pilot.steer(corridor(), {}, {0.0, 0.0, 0.1}, 0.1);  // it has turned while the laser did
  EXPECT_NEAR(pilot.robot().yaw, 0.1, 0.02);
}

TEST(Pilot, SeesThingsFromWhereItIsAfterTheLastRay) {
  Pilot pilot;
  pilot.steer(corridor(), {}, {}, 0.0);
  Scan scan = corridor();
  const std::size_t last = scan.hits.size() - 1;  // the wall behind it, straight behind. The robot turns until then
  scan.hits[last] = Point(-3.0, 0.0);
  scan.when[last] = 1.0;
  scan.hits[0] = Point(2.0, 0.0);  // straight ahead at the first ray
  pilot.steer(scan, {}, {0.0, 0.0, 0.2}, 0.1);
  EXPECT_LT((pilot.hits()[last] - Point(-3.0, 0.0)).norm(), 1e-6);
  EXPECT_LT((pilot.hits()[0] - Point(2.0 * std::cos(0.2), -2.0 * std::sin(0.2))).norm(), 1e-6);  // now to its right
}

TEST(Pilot, KnowsWhereItWasWhenItTookThePicture) {
  // The robot turns while the laser does, by 0.3 rad, and takes the picture at the last ray.
  Pilot pilot(with_a_camera());
  pilot.steer(corridor(), {}, {}, 0.0);
  const Pose after{0.0, 0.0, 0.3};
  Shot shot;
  shot.people = {{0.8, {}}};
  for (double y = -0.8; y < 0.81; y += 0.05) shot.people[0].points.push_back(after.inverse() * Point(3.0, y));
  Scan scan = corridor();
  for (std::size_t i = 0; i < scan.hits.size(); ++i) {
    scan.when[i] = static_cast<double>(i) / static_cast<double>(scan.hits.size() - 1);
    scan.hits[i] = part_of(after, scan.when[i]).inverse() * scan.hits[i];
  }
  pilot.steer(scan, {}, after, 1.1, &shot);
  ASSERT_EQ(pilot.navigator().searched().people.size(), 1U);
  EXPECT_LT((pilot.navigator().searched().people[0].place - Point(3.0, 0.0)).norm(), 0.15);
}
