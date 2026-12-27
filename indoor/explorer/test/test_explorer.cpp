#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "ascii_map.hpp"
#include "explorer/explorer.hpp"

using namespace explorer;
using namespace explorer::testing;

namespace {

/// A corridor along x, 3 m wide. It is known from `begin` to `end`, and open there. With `closed` it ends there.
GridMap corridor(double begin, double end, bool closed = false) {
  std::vector<std::string> rows(32, std::string(400, '?'));
  const auto first = static_cast<std::size_t>(10.0 * begin), last = static_cast<std::size_t>(10.0 * end);
  for (auto& row : rows) row.replace(first, last - first, last - first, &row == &rows.front() ? '#' : '.');
  rows.back().replace(first, last - first, last - first, '#');
  if (closed) {
    for (auto& row : rows) row[first] = row[last - 1] = '#';
  }
  return map_of(rows, 0.1);
}

/// Two rooms side by side, 4 m x 8 m each, with a door at y = 1.5 m and with `two` another one at y = 6.5 m. The right
/// room is `open` to the right. The doors are so many cells wide.
GridMap rooms_with_doors(bool two, bool open, std::size_t width = 10) {
  std::vector<std::string> rows(82, std::string(82, '.') + '?');
  for (std::size_t y = 0; y < rows.size(); ++y) {  // from the top down
    const bool door = (y > 65 - width / 2 && y <= 65 + width / 2) || (two && y > 15 - width / 2 && y <= 15 + width / 2);
    rows[y].front() = '#';
    if (!door) rows[y][40] = '#';
    if (!open) rows[y][81] = '#';
  }
  rows.front() = rows.back() = std::string(83, '#');
  return map_of(rows, 0.1);
}

const Point kLowerDoor(4.05, 1.5), kUpperDoor(4.05, 6.5);

/// Two rooms of 3 m x 17 m and 3 m x 3 m, one behind the other, with a gap of so many cells between them. Both are open
/// at their outer ends.
GridMap rooms_with_a_gap(std::size_t gap) {
  std::vector<std::string> rows(32, '?' + std::string(200, '.') + '?');
  for (std::size_t y = 0; y < rows.size(); ++y) {
    if (y < 16 - gap / 2 || y >= 16 + gap / 2) rows[y][170] = '#';
  }
  rows.front() = rows.back() = std::string(202, '#');
  return map_of(rows, 0.1);
}

bool leads_through(const std::vector<Point>& way, const Point& place) {
  return std::any_of(way.begin(), way.end(), [&](const Point& p) { return (p - place).norm() < 0.4; });
}

}  // namespace

TEST(Explorer, DrivesToTheNearestFrontier) {
  Explorer explorer;
  const Explorer::Plan plan = explorer.plan(corridor(5, 20), {8.0, 1.5, 0.0}, 0.0);
  ASSERT_FALSE(plan.way.empty());
  EXPECT_FALSE(plan.explored);
  EXPECT_LT((plan.way.front() - Point(8.0, 1.5)).norm(), 0.1);
  EXPECT_NEAR(plan.way.back().x(), 5.05, 1e-9);
  ASSERT_EQ(plan.frontiers.size(), 2U);
  for (const Point& p : plan.frontiers.front()) EXPECT_NEAR(p.x(), 5.05, 1e-9);  // the one it drives to
}

TEST(Explorer, KeepsItsTargetWhenAnotherOneIsOnlyALittleNearer) {
  Explorer explorer;
  EXPECT_LT(explorer.plan(corridor(5, 20), {12.0, 1.5, 0.0}, 0.0).way.back().x(), 6.0);
  // it sees farther now: the frontier has receded, and the other one is nearer by 0.6 m
  EXPECT_LT(explorer.plan(corridor(4.2, 20), {12.4, 1.5, 0.0}, 1.0).way.back().x(), 5.0);
  Explorer another;
  EXPECT_GT(another.plan(corridor(4.2, 20), {12.4, 1.5, 0.0}, 1.0).way.back().x(), 19.0);
}

TEST(Explorer, KeepsItsTargetWhenTheGapToItLooksNarrowerFromCloseUp) {
  Explorer explorer;
  const Pose near{16.4, 1.6, 0.0};
  EXPECT_GT(explorer.plan(rooms_with_a_gap(8), {15.6, 1.6, 0.0}, 0.0).way.back().x(), 19.0);
  EXPECT_GT(explorer.plan(rooms_with_a_gap(6), near, 1.0).way.back().x(), 19.0);  // it may still get through
  EXPECT_LT(explorer.plan(rooms_with_a_gap(4), near, 2.0).way.back().x(), 1.0);   // so narrow a gap is none
  EXPECT_LT(explorer.plan(rooms_with_a_gap(6), near, 3.0).way.back().x(), 1.0);   // it has a new target now
}

TEST(Explorer, LeavesItForOneThatIsMuchNearer) {
  Explorer explorer;
  EXPECT_LT(explorer.plan(corridor(5, 20), {12.0, 1.5, 0.0}, 0.0).way.back().x(), 6.0);
  EXPECT_GT(explorer.plan(corridor(5, 20), {15.0, 1.5, 0.0}, 1.0).way.back().x(), 19.0);
}

TEST(Explorer, GivesUpOnATargetItDoesNotGetNearerTo) {
  Explorer explorer;
  const GridMap map = corridor(5, 20);
  for (double time = 0.0; time < 14.0; time += 1.0) {
    EXPECT_LT(explorer.plan(map, {8.0, 1.5, 0.0}, time).way.back().x(), 6.0) << time;
  }
  Explorer::Plan plan;
  for (double time = 14.0; time < 18.0; time += 1.0) plan = explorer.plan(map, {8.0, 1.5, 0.0}, time);
  EXPECT_GT(plan.way.back().x(), 19.0);  // now it tries the other end
  ASSERT_EQ(plan.given_up.size(), 1U);   // and says where it could not get to
  EXPECT_LT(plan.given_up.front().x(), 6.0);
  for (double time = 18.0; time < 40.0; time += 1.0) plan = explorer.plan(map, {8.0, 1.5, 0.0}, time);
  EXPECT_TRUE(plan.explored);  // there is nothing else
  EXPECT_EQ(plan.given_up.size(), 2U);
}

TEST(Explorer, TakesNoOpenFloorForATightPlace) {
  ExplorerConfig config;
  config.room = 0.5;  // a robot that likes to be close to walls
  Explorer explorer(config);
  Explorer::Plan plan;
  for (double time = 0.0; time < 18.0; time += 1.0) plan = explorer.plan(corridor(5, 20), {8.0, 1.5, 0.0}, time);
  ASSERT_EQ(plan.given_up.size(), 1U);
  EXPECT_LT(plan.given_up.front().x(), 6.0);  // it gives up its target, and not the floor it stands on
}

TEST(Explorer, GivesUpOnlyOnAPartOfAWideFrontier) {
  // a hall that is open to the right over 8 m
  std::vector<std::string> rows(82, '#' + std::string(100, '.') + std::string(20, '?'));
  rows.front() = rows.back() = std::string(121, '#');
  const GridMap map = map_of(rows, 0.1);
  Explorer explorer;
  const Point first = explorer.plan(map, {5.0, 4.0, 0.0}, 0.0).way.back();
  const Explorer::Plan plan = explorer.plan(map, {5.0, 4.0, 0.0}, 20.0);
  EXPECT_EQ(plan.given_up.size(), 1U);
  EXPECT_FALSE(plan.explored);
  ASSERT_FALSE(plan.way.empty());
  EXPECT_NEAR(plan.way.back().x(), first.x(), 0.2);
  EXPECT_GT(std::abs(plan.way.back().y() - first.y()), 1.5);
}

TEST(Explorer, TakesAnotherWayWhenItDoesNotGetThroughADoor) {
  Explorer explorer;
  const GridMap map = rooms_with_doors(true, true);
  const Pose robot{3.4, 1.5, 0.0};
  EXPECT_TRUE(leads_through(explorer.plan(map, robot, 0.0).way, kLowerDoor));
  EXPECT_TRUE(leads_through(explorer.plan(map, robot, 14.0).way, kLowerDoor));
  const Explorer::Plan plan = explorer.plan(map, robot, 16.0);
  EXPECT_FALSE(leads_through(plan.way, kLowerDoor));
  EXPECT_TRUE(leads_through(plan.way, kUpperDoor));
  EXPECT_FALSE(plan.explored);
  ASSERT_EQ(plan.given_up.size(), 1U);
  EXPECT_LT((plan.given_up.front() - kLowerDoor).norm(), 0.3);
}

TEST(Explorer, TakesAnotherWayForAWideRobotAlso) {
  // Through this door a robot that is 0.7 m wide should fit. But for some reason it does not get on.
  ExplorerConfig wide;
  wide.narrow = 0.5;
  Explorer explorer(wide);
  const GridMap map = rooms_with_doors(true, true, 14);
  const Pose robot{3.4, 1.5, 0.0};
  EXPECT_TRUE(leads_through(explorer.plan(map, robot, 0.0).way, kLowerDoor));
  const Explorer::Plan plan = explorer.plan(map, robot, 16.0);
  EXPECT_FALSE(leads_through(plan.way, kLowerDoor));
  EXPECT_TRUE(leads_through(plan.way, kUpperDoor));
}

TEST(Explorer, TakesAnotherWayHomeToo) {
  Explorer explorer;
  const GridMap map = rooms_with_doors(true, false);
  explorer.plan(map, {1.0, 1.5, 0.0}, 0.0);
  const Pose robot{4.3, 1.5, 1.6};  // it stands in the door, and cannot turn
  EXPECT_TRUE(leads_through(explorer.plan(map, robot, 10.0).way, {3.5, 1.5}));
  const Explorer::Plan plan = explorer.plan(map, robot, 30.0);
  EXPECT_TRUE(plan.explored);
  EXPECT_TRUE(leads_through(plan.way, kUpperDoor));
  EXPECT_LT((plan.way.back() - Point(1.0, 1.5)).norm(), 0.1);
}

TEST(Explorer, TriesAgainWhenThereIsNoOtherWayHome) {
  Explorer explorer;
  const GridMap map = rooms_with_doors(false, false);
  explorer.plan(map, {1.0, 1.5, 0.0}, 0.0);
  for (double time = 10.0; time < 60.0; time += 1.0) {
    const Explorer::Plan plan = explorer.plan(map, {5.0, 1.5, 0.0}, time);
    ASSERT_FALSE(plan.way.empty()) << time;
    EXPECT_LT((plan.way.back() - Point(1.0, 1.5)).norm(), 0.1);
  }
}

TEST(Explorer, GivesSomethingUpWhenItGoesToAndFroBetweenTwoTargets) {
  Explorer explorer;
  const GridMap map = corridor(5, 20);
  std::vector<double> targets;
  std::size_t given_up = 0;
  int seconds = 0;
  for (; seconds < 60 && given_up == 0; ++seconds) {  // now the one is much nearer, now the other
    const Explorer::Plan plan = explorer.plan(map, {seconds / 5 % 2 == 0 ? 10.5 : 14.5, 1.5, 0.0}, seconds);
    targets.push_back(plan.way.back().x());
    given_up = plan.given_up.size();
  }
  EXPECT_LT(targets[0], 6.0);
  EXPECT_GT(targets[5], 19.0);
  EXPECT_LT(targets[10], 6.0);
  EXPECT_EQ(given_up, 1U);
  EXPECT_LT(seconds, 30);
}

TEST(Explorer, IsPatientWhileItGetsNearerOrSeesSomethingNew) {
  Explorer drives, sees;
  for (int i = 0; i < 50; ++i) {
    EXPECT_LT(drives.plan(corridor(5, 39), {18.0 - 0.2 * i, 1.5, 0.0}, i).way.back().x(), 6.0) << i;
    // the frontier recedes as fast as the robot drives
    const double receded = 0.2 * i;
    EXPECT_LT(sees.plan(corridor(12 - receded, 39), {15.0 - receded, 1.5, 0.0}, i).way.back().x(), 13.0) << i;
  }
}

TEST(Explorer, IsPatientAlsoWhenTheMapHasShrunk) {
  // When the SLAM closes a loop it draws the map again, and some of it may be gone: here the far end.
  Explorer explorer;
  explorer.plan(corridor(12, 39), {15.0, 1.5, 0.0}, 0.0);
  for (int i = 1; i < 40; ++i) {
    const double receded = 0.2 * i;
    const Explorer::Plan plan = explorer.plan(corridor(12 - receded, 30), {15.0 - receded, 1.5, 0.0}, i);
    EXPECT_LT(plan.way.back().x(), 13.0) << i;
  }
}

TEST(Explorer, DrivesBackToTheStartWhenNothingIsLeft) {
  Explorer explorer;
  explorer.plan(corridor(5, 20), {8.0, 1.5, 0.0}, 0.0);
  Explorer::Plan plan = explorer.plan(corridor(5, 20, true), {17.0, 1.5, 0.0}, 1.0);
  EXPECT_TRUE(plan.explored);
  EXPECT_TRUE(plan.frontiers.empty());
  ASSERT_FALSE(plan.way.empty());
  EXPECT_LT((plan.way.back() - Point(8.0, 1.5)).norm(), 0.1);
  plan = explorer.plan(corridor(5, 20, true), {8.1, 1.5, 0.0}, 30.0);
  EXPECT_TRUE(plan.explored);
  EXPECT_TRUE(plan.way.empty());  // it is there
}

TEST(Explorer, FindsItsWayBackThroughAGapThatLooksNarrowerNow) {
  // two closed rooms with a gap between them, 0.8 m wide on the first map and less on the second
  const auto rooms = [](int gap) {
    std::vector<std::string> rows(32, std::string(80, '.'));
    rows.front() = rows.back() = std::string(80, '#');
    for (std::size_t y = 0; y < rows.size(); ++y) {
      rows[y].front() = rows[y].back() = '#';
      if (y < 16 - static_cast<std::size_t>(gap) / 2 || y >= 16 + static_cast<std::size_t>(gap) / 2) rows[y][40] = '#';
    }
    return map_of(rows, 0.1);
  };
  for (const int gap : {6, 4, 2}) {
    Explorer explorer;
    EXPECT_TRUE(explorer.plan(rooms(8), {1.5, 1.5, 0.0}, 0.0).way.empty());  // at the start, and nothing is left
    const Explorer::Plan plan = explorer.plan(rooms(gap), {6.5, 1.5, 0.0}, 60.0);
    EXPECT_TRUE(plan.explored) << gap;
    ASSERT_FALSE(plan.way.empty()) << gap;
    EXPECT_LT((plan.way.back() - Point(1.5, 1.5)).norm(), 0.1);
  }
}

TEST(Explorer, ComesBackAsNearToItsStartAsItFits) {
  // somebody has put the robot into a niche of 0.6 m
  std::vector<std::string> rows(32, std::string(15, '#') + std::string(64, '.') + '#');
  for (std::size_t y = 13; y < 19; ++y) rows[y].replace(1, 14, 14, '.');
  rows.front() = rows.back() = std::string(80, '#');
  Explorer explorer;
  explorer.plan(map_of(rows, 0.1), {0.9, 1.6, 0.0}, 0.0);
  const Explorer::Plan back = explorer.plan(map_of(rows, 0.1), {6.0, 1.6, 0.0}, 10.0);
  ASSERT_FALSE(back.way.empty());
  const Point end = back.way.back();
  EXPECT_LT((end - Point(0.9, 1.6)).norm(), 1.0);
  EXPECT_TRUE(explorer.plan(map_of(rows, 0.1), {end.x(), end.y(), 0.0}, 20.0).way.empty());
}

TEST(Explorer, HasNoWayWhileItKnowsNothing) {
  Explorer explorer;
  const Explorer::Plan nothing = explorer.plan(map_of({"???", "???"}), {1.0, 1.0, 0.0}, 0.0);
  EXPECT_TRUE(nothing.way.empty());
  EXPECT_FALSE(nothing.explored);
  // and none from a place it cannot stand on, half a metre and more from any other
  const Explorer::Plan stuck = explorer.plan(corridor(5, 20), {8.0, 3.9, 0.0}, 1.0);
  EXPECT_TRUE(stuck.way.empty());
  EXPECT_FALSE(stuck.explored);
}

TEST(Explorer, AlsoGoesWhereItIsWanted) {
  Explorer explorer;
  const GridMap room = corridor(5, 20, true);  // nothing is left to see
  EXPECT_TRUE(explorer.plan(room, {8.0, 1.5, 0.0}, 0.0).explored);
  const Point wanted(17.05, 1.55);
  const Explorer::Plan plan = explorer.plan(room, {8.0, 1.5, 0.0}, 1.0, {wanted});
  EXPECT_FALSE(plan.explored);
  ASSERT_FALSE(plan.way.empty());
  EXPECT_LT((plan.way.back() - wanted).norm(), 0.1);
  EXPECT_TRUE(explorer.plan(room, {8.0, 1.5, 0.0}, 2.0, {Point(17.0, 7.0)}).explored);  // it cannot get there
}

TEST(Explorer, GivesUpOnAPlaceItIsWantedAtWithoutGettingThere) {
  Explorer explorer;
  const GridMap room = corridor(5, 20, true);
  const std::vector<Point> wanted = {{12.05, 1.55}, {17.05, 1.55}};
  double time = 0.0;
  for (; time < 14.0; time += 1.0)
    EXPECT_LT((explorer.plan(room, {8.0, 1.5, 0.0}, time, wanted).way.back() - wanted[0]).norm(), 0.1);
  EXPECT_LT((explorer.plan(room, {8.0, 1.5, 0.0}, time + 2.0, wanted).way.back() - wanted[1]).norm(), 0.1);
}

TEST(Explorer, StillSeesAFrontierBesideAPlaceItHasGivenUpOn) {
  Explorer explorer;
  const GridMap open = corridor(5, 20);  // both ends are open, and at one of them the robot is wanted, too
  const std::vector<Point> wanted = {{6.05, 1.55}};
  double time = 0.0;
  for (; time < 14.0; time += 1.0)
    EXPECT_NEAR(explorer.plan(open, {9.0, 1.5, 0.0}, time, wanted).way.back().x(), 6.05, 0.1);
  EXPECT_NEAR(explorer.plan(open, {9.0, 1.5, 0.0}, time + 2.0, wanted).way.back().x(), 5.05, 0.1);
}
