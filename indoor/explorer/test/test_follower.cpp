#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>

#include "explorer/follower.hpp"

using namespace explorer;

namespace {

/// Points from corner to corner, `step` [m] apart.
std::vector<Point> along(const std::vector<Point>& corners, double step = 0.1) {
  std::vector<Point> way = {corners.front()};
  for (std::size_t i = 1; i < corners.size(); ++i) {
    const Point side = corners[i] - corners[i - 1];
    const int steps = static_cast<int>(std::lround(side.norm() / step));
    for (int k = 1; k <= steps; ++k) way.push_back(corners[i - 1] + side * k / steps);
  }
  return way;
}

const std::vector<Point> kStraight = along({{0, 0}, {5, 0}});
constexpr double kGivesUp = 60.0;  // [s]

/// What a robot is told that has not been told anything before.
Command first_command(const std::vector<Point>& way, const Pose& robot, const std::vector<Point>& hits) {
  return Follower().steer(way, robot, hits);
}

/// A robot that drives along a way between some walls.
struct Drive {
  std::vector<Point> way, walls;
  Pose robot;
  double noise = 0.0;    ///< of the laser [m]
  Command now = {};      ///< it takes a moment until it drives as it is told
  bool touched = false;  ///< whether its body was ever on a wall
  double beside = 0.0;   ///< how far beside the way it was at most [m]
  std::mt19937 random = {};
  Follower follower = Follower();

  std::vector<Point> hits() {
    std::normal_distribution<double> error;
    std::vector<Point> seen = robot.inverse() * walls;
    for (Point& p : seen) p += noise * error(random) * p.normalized();
    return seen;
  }

  double seconds_to_the_end() {
    double time = 0.0;
    for (; time < kGivesUp && (way.back() - Point(robot.x, robot.y)).norm() > 0.15; time += 0.1) {
      const Command command = follower.steer(way, robot, hits());
      now.forward += 0.3 * (command.forward - now.forward);
      now.turn += 0.3 * (command.turn - now.turn);
      now.left += 0.3 * (command.left - now.left);
      robot = robot * Pose{0.1 * now.forward, 0.1 * now.left, 0.1 * now.turn};
      double nearest = 1e9;
      for (const Point& p : way) nearest = std::min(nearest, (p - Point(robot.x, robot.y)).norm());
      beside = std::max(beside, nearest);
      for (const Point& wall : robot.inverse() * walls) {
        touched = touched || (std::abs(wall.x()) < 0.45 && std::abs(wall.y()) < 0.22);
      }
    }
    return std::min(time, kGivesUp);
  }
};

}  // namespace

TEST(Follower, DrivesStraightOnAlongAStraightWay) {
  const Command command = first_command(kStraight, {1.0, 0.0, 0.0}, {});
  EXPECT_NEAR(command.forward, 0.5, 1e-9);
  EXPECT_NEAR(command.turn, 0.0, 1e-9);
}

TEST(Follower, SteersBackToTheWay) {
  EXPECT_LT(first_command(kStraight, {1.0, 0.1, 0.0}, {}).turn, -0.1);  // it is to the left of it
  EXPECT_GT(first_command(kStraight, {1.0, -0.1, 0.0}, {}).turn, 0.1);
  EXPECT_LT(first_command(kStraight, {1.0, 0.0, 0.2}, {}).turn, -0.1);  // it looks to the left of it
}

TEST(Follower, TurnsOnTheSpotWhenTheWayLeadsBack) {
  const Command command = first_command(kStraight, {1.0, 0.0, 3.0}, {});
  EXPECT_NEAR(command.forward, 0.0, 1e-9);
  EXPECT_NEAR(command.turn, -1.0, 1e-9);
  EXPECT_NEAR(first_command(kStraight, {1.0, 0.0, -3.0}, {}).turn, 1.0, 1e-9);
}

TEST(Follower, FollowsAWayRoundCornersToItsEnd) {
  const std::vector<Point> way = along({{0, 0}, {2, 0}, {2, 2}, {0.5, 2}, {0.5, 1}});
  Drive drive{way, {}, {}};
  EXPECT_LT(drive.seconds_to_the_end(), 25.0);  // 6.5 m
  EXPECT_LT(drive.beside, 0.3);
}

TEST(Follower, DrivesThroughADoorAsItLeads) {
  // The door is 0.8 m wide, and the way leads through it at an angle: the body is 0.9 m long and 0.44 m wide.
  std::vector<Point> walls = along({{2, 0.4}, {2, 3}});
  for (const Point& p : along({{2, -0.4}, {2, -3}})) walls.push_back(p);
  Drive drive{along({{0, -1.2}, {1.2, 0}, {2.8, 0}, {4, -1.2}}), walls, {0, -1.2, 0.8}};
  EXPECT_LT(drive.seconds_to_the_end(), 25.0);
  EXPECT_FALSE(drive.touched);
}

TEST(Follower, StopsBeforeSomethingThatIsNotOnTheMap) {
  Drive drive{kStraight, along({{2.5, -3}, {2.5, 3}}), {}};
  EXPECT_EQ(drive.seconds_to_the_end(), kGivesUp);
  EXPECT_FALSE(drive.touched);
}

TEST(Follower, BacksOutWhereItCannotTurn) {
  // in a dead end, 0.8 m wide and 2 m deep, with its nose at the end of it
  const std::vector<Point> walls = along({{0, 0.4}, {2, 0.4}, {2, -0.4}, {0, -0.4}});
  Drive drive{along({{1.45, 0}, {-2, 0}}), walls, {1.45, 0, 0}};
  EXPECT_LT(first_command(drive.way, drive.robot, drive.hits()).forward, 0.0);
  EXPECT_LT(drive.seconds_to_the_end(), 35.0);
  EXPECT_FALSE(drive.touched);
}

TEST(Follower, TurnsRoundInADoorway) {
  // It is in a door that is too narrow or just wide enough to turn in, and its way leads back and then aside.
  for (const double half : {0.4, 0.45, 0.5, 0.55}) {  // of the door
    for (const double deep : {0.0, 0.3}) {
      std::vector<Point> walls;
      for (const double side : {-1.0, 1.0}) {
        const std::vector<Point> frame = {
            {0, side * 2.5}, {0, side * half}, {deep + 0.001, side * half}, {deep, side * 2.5}};
        for (const Point& p : along(frame, 0.02)) walls.push_back(p);
      }
      for (const double x : {-0.3, 0.0, 0.3, 0.6}) {
        for (const double yaw : {0.0, 0.3, 3.0}) {
          Drive drive{along({{x, 0}, {-0.6, 0}, {-0.6, 2}}), walls, {x, 0, yaw}, 0.015};
          EXPECT_LT(drive.seconds_to_the_end(), 40.0)
              << "door " << 2 * half << " m, " << deep << " m deep, at " << x << ", yaw " << yaw;
          EXPECT_FALSE(drive.touched);
        }
      }
    }
  }
}

TEST(Follower, GetsOutWhenItIsTooCloseForAnything) {
  // A walking robot sways. It has come through a door, and now a corner of the frame is a centimetre inside its
  // outline. Its way leads back through the door.
  Body config;
  config.front = 0.49;
  config.side = 0.33;
  std::vector<Point> walls;
  for (const double side : {-1.0, 1.0}) {
    const std::vector<Point> frame = {{0, side * 2.5}, {0, side * 0.6}, {0.2, side * 0.6}, {0.2, side * 2.5}};
    for (const Point& p : along(frame, 0.02)) walls.push_back(p);
  }
  for (const double yaw : {0.7, 0.9, 1.1, -0.9}) {
    // so far along its own direction that the lower corner of the frame is where we want it
    const Point corner(0.2, yaw > 0.0 ? -0.6 : 0.6), inside(-0.3, yaw > 0.0 ? -0.32 : 0.32);
    const Point turned = Pose{0.0, 0.0, yaw} * inside;
    Drive drive{along({{corner.x() - turned.x(), corner.y() - turned.y()}, {-0.8, 0}, {-0.8, 2}}),
                walls,
                {corner.x() - turned.x(), corner.y() - turned.y(), yaw},
                0.015};
    drive.follower = Follower(config);
    EXPECT_LT(drive.seconds_to_the_end(), 50.0) << "yaw " << yaw;
  }
}

TEST(Follower, GetsAwayFromAWallBesideIt) {
  // Whatever way it turns, its front or its rear swings towards the wall. The way leads off to the other side.
  const auto seconds = [](const Body& config, double gap) {
    const double wall = config.side + gap;
    Drive drive{along({{0, 0}, {0, -2}}), along({{-3, wall}, {3, wall}}, 0.02), {}, 0.015};
    drive.follower = Follower(config);
    const double time = drive.seconds_to_the_end();
    EXPECT_FALSE(drive.touched) << gap;
    return time;
  };
  Body legs;
  legs.front = 0.54;
  legs.side = 0.36;
  legs.sideways = 0.2;
  for (const double gap : {0.02, 0.05, 0.08, 0.12}) EXPECT_LT(seconds(legs, gap), 25.0) << gap;
  for (const double gap : {0.08, 0.10, 0.12}) EXPECT_LT(seconds({}, gap), 45.0) << gap;  // on wheels
}

TEST(Follower, StepsAsideWhenItCanGoNeitherOnNorBack) {
  // Its nose is at a wall, and behind it lies some rubble, a little to the right. The way leads back past the rubble.
  Body config;
  config.front = 0.54;
  config.side = 0.36;
  config.sideways = 0.2;
  std::vector<Point> walls = along({{0.6, -3}, {0.6, 3}}, 0.02);
  for (const Point& p : along({{-1.4, 0.0}, {-0.6, 0.0}, {-0.6, -0.8}}, 0.02)) walls.push_back(p);
  for (const double side : {1.0, -1.0}) {
    Drive drive{along({{0, 0}, {0, 0.6 * side}, {-2.5, 0.6 * side}}), walls, {}, 0.015};
    for (Point& p : drive.walls) p.y() *= side;
    drive.follower = Follower(config);
    EXPECT_LT(drive.seconds_to_the_end(), 25.0) << side;
    EXPECT_FALSE(drive.touched);
  }
}

TEST(Follower, BacksOffWhenItsNoseIsAtAWallAndTheWayLeadsAside) {
  // It has to turn left by a right angle, but in the turn its corner would hit the wall.
  Drive drive{along({{0.5, 0}, {0.5, 3}}), along({{1, -3}, {1, 4}}), {0.5, 0, 0}};
  EXPECT_LT(drive.seconds_to_the_end(), 20.0);
  EXPECT_FALSE(drive.touched);
}

TEST(Follower, TakesARunUpForACorner) {
  // It has driven into a corner. The way leads off to its right, and it cannot turn on the spot because of the wall to
  // its left. A few centimetres farther back that has not changed.
  const std::vector<Point> corner = along({{-3, 0.42}, {0.6, 0.42}, {0.6, -4}}, 0.02);
  for (const double yaw : {-0.1, 0.0, 0.1}) {
    Drive drive{along({{0, 0}, {0, -3}}), corner, {0, 0, yaw}, 0.015};
    EXPECT_LT(drive.seconds_to_the_end(), 40.0) << yaw;
    EXPECT_FALSE(drive.touched);
  }
}

TEST(Follower, TurnsAwayFromAWallThatIsCloseBesideIt) {
  // 13 cm: if it turned on the spot, its rear corner would swing into the wall
  Drive drive{along({{0, 0.35}, {0, 3}}), along({{-3, 0}, {3, 0}}), {0, 0.35, 0}};
  EXPECT_LT(drive.seconds_to_the_end(), 30.0);
  EXPECT_FALSE(drive.touched);
}

TEST(Follower, StandsStillWithoutAWay) {
  const Command command = first_command({}, {}, {});
  EXPECT_EQ(command.forward, 0.0);
  EXPECT_EQ(command.turn, 0.0);
}

TEST(Follower, LooksAroundAtTheEndOfItsWay) {
  // The map does not show what is behind the frontier yet. Some lasers see only ahead, and some SLAMs take the next
  // scan only when the robot has moved.
  const Command command = first_command(kStraight, {5.0, 0.02, 1.0}, {});
  EXPECT_EQ(command.forward, 0.0);
  EXPECT_GT(std::abs(command.turn), 0.2);
  // but not where a corner of its body would hit a wall
  Drive drive{along({{0, 0}, {0.5, 0}}), along({{-1, 0.3}, {1.5, 0.3}}), {0.5, 0, 0}};
  EXPECT_EQ(first_command(drive.way, drive.robot, drive.hits()).turn, 0.0);
}
