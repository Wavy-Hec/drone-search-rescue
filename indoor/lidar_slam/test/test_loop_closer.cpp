#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>

#include "lidar_slam/loop_closer.hpp"
#include "world.hpp"

using namespace lidar_slam;
using namespace lidar_slam::testing;

namespace {

constexpr double kRecent = 12.0;

/// Drives through `walls` from point to point, a keyframe every 20 cm. The robot thinks that it turns a little too far
/// all the time, so it is wrong about where it is, the more the longer it drives.
struct Drive {
  Drive(std::vector<Wall> building, double turns_too_far) : walls(std::move(building)), too_far(turns_too_far) {}

  std::vector<Wall> walls;
  double too_far;            ///< [rad] per metre
  double noise = 0.01;       ///< of the laser [m]
  double sways = 0.0;        ///< and it is wrong by so much more, to the left and to the right in turn [m]
  bool looks_ahead = false;  ///< the laser sees only the half in front of the robot
  std::vector<Pose> truth;
  std::vector<Keyframe> keyframes;
  LoopCloser loops{kRecent, 0.05, 15.0};
  std::vector<Link> links;  ///< all that were found
  double swayed = 0.0;      ///< at the last keyframe
  std::mt19937 random{1};

  Scan see() {
    Scan scan = look(walls, truth.back(), 8.0, noise, &random);
    const auto behind = [&](const Point& hit) { return looks_ahead && hit.x() < 0.0; };
    scan.hits.erase(std::remove_if(scan.hits.begin(), scan.hits.end(), behind), scan.hits.end());
    return scan;
  }

  void to(const std::vector<Point>& points) {
    for (const Point& goal : points) {
      while (truth.empty() || (Point(truth.back().x, truth.back().y) - goal).norm() > 0.15) {
        if (truth.empty()) {
          truth.push_back({goal.x(), goal.y(), 0.0});
          keyframes.push_back({truth.back(), see(), 0.0});
          continue;
        }
        const Point way = truth.back().inverse() * goal;
        const double turn = std::clamp(std::atan2(way.y(), way.x()), -0.3, 0.3);
        const double ahead = std::abs(turn) < 0.25 ? 0.2 : 0.0;
        const Keyframe& last = keyframes.back();
        Pose thought = last.pose * Pose{ahead, 0.0, turn + too_far * ahead};
        const double sway = swayed > 0.0 ? -sways : sways;
        thought.y += sway - swayed;
        swayed = sway;
        truth.push_back(truth.back() * Pose{ahead, 0.0, turn});
        keyframes.push_back({thought, see(), last.driven + ahead});
        const std::vector<Link> found = loops.look(keyframes);
        links.insert(links.end(), found.begin(), found.end());
      }
    }
  }

  /// How far the worst of the links is from the truth.
  double worst() const {
    double most = 0.0;
    for (const Link& link : links) {
      const Pose really = truth[link.from].inverse() * truth[link.to];
      most = std::max(most, std::hypot(link.motion.x - really.x, link.motion.y - really.y));
      EXPECT_LT(std::abs(wrap_angle(link.motion.yaw - really.yaw)), 0.02);
    }
    return most;
  }
};

/// From one room of two_rooms() into the other one and back.
const std::vector<Point> kThere = {{0.0, 0.6}, {3.0, 0.6}, {6.0, 2.0}, {6.2, -1.4}, {3.6, -1.2}, {3.0, 0.6}};

}  // namespace

TEST(LoopCloser, RecognisesAPlaceAndSaysHowTheRobotLiesToIt) {
  Drive drive(two_rooms(), 0.012);
  drive.to(kThere);
  EXPECT_TRUE(drive.links.empty());  // all of this is new, or was drawn a moment ago
  drive.to({{0.0, 0.6}});
  const Pose thought = drive.keyframes.back().pose, really = drive.truth.back();
  EXPECT_GT(std::hypot(thought.x - really.x, thought.y - really.y), 0.4);
  ASSERT_GE(drive.links.size(), 3U);
  EXPECT_LT(drive.worst(), 0.05);
  for (const Link& link : drive.links) {
    EXPECT_LT(link.from, link.to);
    EXPECT_GT(drive.keyframes[link.to].driven - drive.keyframes[link.from].driven, kRecent);
  }
}

TEST(LoopCloser, RecognisesAPlaceAlsoOnTheWayBack) {
  // Through a row of rooms and back. A laser that looks only ahead sees the other wall of each room on the way back,
  // and that one was drawn from the room before.
  std::vector<Wall> walls = box(-1.0, -2.5, 23.0, 2.5);
  const std::vector<Point> doors = {{5.0, -0.5}, {11.0, 0.6}, {17.0, 0.0}};
  for (const Point& door : doors) {
    walls.push_back({{door.x(), -2.5}, {door.x(), door.y() - 0.6}});
    walls.push_back({{door.x(), door.y() + 0.6}, {door.x(), 2.5}});
  }
  Drive drive(walls, 0.002);
  drive.looks_ahead = true;
  drive.to({{0, 0}, doors[0], doors[1], doors[2], {22, 0}, doors[2], doors[1], doors[0], {0, 0}});
  int in_the_middle_rooms = 0;
  for (const Link& link : drive.links) in_the_middle_rooms += drive.truth[link.to].x > 6 && drive.truth[link.to].x < 14;
  EXPECT_GE(in_the_middle_rooms, 15);
  EXPECT_LT(drive.worst(), 0.05);
}

TEST(LoopCloser, LooksAtOnePlaceAlsoWhenTheWayJumpsThere) {
  // In the middle of the first room the odometry jumped by 100 km, and back again after two keyframes. The small map of
  // that place must not reach all the way there.
  Drive drive(two_rooms(), 0.012);
  drive.to({{0.0, 0.6}, {1.0, 0.6}});
  for (std::size_t i = 3; i < drive.keyframes.size(); ++i) {
    if (i < 5) drive.keyframes[i].pose.x += 1e5;
    drive.keyframes[i].driven += i < 5 ? 1e5 : 2e5;
  }
  drive.to({kThere.begin() + 1, kThere.end()});
  drive.to({{0.0, 0.6}});
  ASSERT_GE(drive.links.size(), 3U);
  EXPECT_LT(drive.worst(), 0.05);
}

TEST(LoopCloser, WaitsUntilThreeScansSayTheSame) {
  Drive drive(two_rooms(), 0.012);
  drive.to(kThere);
  drive.to({{0.0, 0.6}});
  ASSERT_GE(drive.links.size(), 3U);
  EXPECT_EQ(drive.links.size() % 3, 0U);
  EXPECT_EQ(drive.links[1].to, drive.links[0].to + 1);
  EXPECT_EQ(drive.links[2].to, drive.links[0].to + 2);
}

TEST(LoopCloser, WantsThemToSayTheSame) {
  // The robot recognises its first room again and again, but each time it would have to move another way.
  Drive drive(two_rooms(), 0.0);
  drive.to(kThere);
  drive.sways = 0.2;
  drive.to({{0.0, 0.6}});
  EXPECT_TRUE(drive.links.empty());
}

TEST(LoopCloser, DoesNotBelieveABareCorridor) {
  // forth and back between two long walls: they do not tell how far along the robot is
  for (const double noise : {0.0, 0.01}) {
    Drive drive({{{-60, -1}, {60, -1}}, {{-60, 1}, {60, 1}}}, 0.0);
    drive.noise = noise;
    drive.to({{0, 0}, {12, 0}, {0, 0}});
    EXPECT_TRUE(drive.links.empty()) << "noise " << noise;
  }
}

TEST(LoopCloser, DoesNotBelieveAnyOfTwoPlacesThatLookAlike) {
  // The same corridor with a pillar every 1.2 m: the scans fit at one pillar as well as at the next.
  std::vector<Wall> walls = {{{-60, -1}, {60, -1}}, {{-60, 1}, {60, 1}}};
  for (int i = -20; i <= 30; ++i) {
    for (const Wall& wall : box(1.2 * i - 0.1, 0.8, 1.2 * i + 0.1, 1.0)) walls.push_back(wall);
  }
  Drive drive(walls, 0.0);
  drive.to({{0, 0}, {12, 0}, {0, 0}});
  EXPECT_TRUE(drive.links.empty());
}

TEST(LoopCloser, DoesNotTakeOneAisleForTheNext) {
  // Between shelves that are all alike it goes up one aisle and down the next, which it has not seen yet. On the old
  // map the scan fits perfectly, but only in the aisle beside it. After so short a way it cannot be that far off.
  std::vector<Wall> walls = box(-2.0, -1.5, 5.0, 8.5);
  for (int i = 0; i < 4; ++i) {
    for (const Wall& wall : box(1.4 * i - 0.9, 0.0, 1.4 * i - 0.5, 7.0)) walls.push_back(wall);
  }
  Drive drive(walls, 0.0);
  drive.to({{0.0, -0.7}, {0.0, 7.7}, {1.4, 7.7}, {1.4, -0.7}, {2.8, -0.7}, {2.8, 7.7}, {0.0, 7.7}, {0.0, 0.0}});
  EXPECT_GE(drive.links.size(), 3U);  // when it is back in the first one
  EXPECT_LT(drive.worst(), 0.05);
}

TEST(LoopCloser, DoesNotTakeAnotherRoomForThisOne) {
  // It thinks that it is back in the first room, but the building has changed: that room is much narrower now.
  Drive drive(two_rooms(), 0.0);
  drive.to(kThere);
  drive.walls = two_rooms();
  for (const Wall& wall : box(-0.9, -0.5, 1.9, 1.5)) drive.walls.push_back(wall);
  drive.to({{0.0, 0.6}});
  EXPECT_TRUE(drive.links.empty());
}
