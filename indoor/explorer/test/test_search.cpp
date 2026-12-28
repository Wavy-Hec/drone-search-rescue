#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "explorer/explorer.hpp"
#include "explorer/search.hpp"
#include "rooms.hpp"

using namespace explorer;
using explorer::testing::room;
using explorer::testing::wall;

namespace {

/// A way along x with a scan every 25 cm, and a picture after each of them.
std::vector<Pose> along_x(double from, double to, double y) {
  std::vector<Pose> path;
  for (double x = from; x < to + 1e-9; x += 0.25) path.push_back({x, y, 0.0});
  return path;
}
std::vector<Picture> pictures_of(const std::vector<Pose>& path, const std::vector<Point>& people = {}) {
  std::vector<Picture> pictures;
  for (std::size_t i = 0; i < path.size(); ++i) {
    pictures.push_back({i, {}, {}});
    for (const Point& p : people) {
      Sighting seen{0.7, {}};
      for (double y = -0.8; y < 0.81; y += 0.05) seen.points.push_back(path[i].inverse() * Point(p.x(), p.y() + y));
      pictures.back().shot.people.push_back(seen);
    }
  }
  return pictures;
}

bool free_at(const GridMap& map, double x, double y) { return map.free(map.cell_at({x, y})); }
bool unknown_at(const GridMap& map, double x, double y) { return map.unknown(map.cell_at({x, y})); }

}  // namespace

TEST(Search, NobodyKnowsWhereTheCameraHasNotLooked) {
  const std::vector<Pose> path = along_x(3.0, 5.0, 4.0);
  const GridMap map = search(room(10, 8), path, pictures_of(path), Camera()).map;
  EXPECT_TRUE(free_at(map, 6.5, 4.0));                  // ahead of the robot
  EXPECT_TRUE(unknown_at(map, 1.0, 4.0));               // behind it
  EXPECT_TRUE(unknown_at(map, 4.0, 7.5));               // beside its way
  EXPECT_TRUE(map.occupied(map.cell_at({5.0, -0.1})));  // walls stay walls
  const GridMap without = search(room(10, 8), path, {}, Camera()).map;
  EXPECT_TRUE(unknown_at(without, 6.5, 4.0));
}

TEST(Search, OneLookFromFarAwayIsNotEnough) {
  const std::vector<Pose> path = along_x(1.0, 5.0, 4.0);
  const std::vector<Picture> pictures = pictures_of(path);
  EXPECT_TRUE(unknown_at(search(room(10, 8), path, {pictures[0]}, Camera()).map, 6.5, 4.0));
  EXPECT_TRUE(free_at(search(room(10, 8), path, pictures, Camera()).map, 6.5, 4.0));
}

TEST(Search, ManyPicturesFromOnePlaceAreOneLook) {
  const std::vector<Pose> path(200, Pose{2.0, 4.0, 0.0});
  const GridMap once = search(room(10, 8), path, {pictures_of(path)[0]}, Camera()).map;
  EXPECT_EQ(search(room(10, 8), path, pictures_of(path), Camera()).map.cells, once.cells);
}

TEST(Search, NobodyLiesWhereTheRobotStartedOrHasBeen) {
  GridMap room_with_wall = room(10, 8);
  wall(room_with_wall, {2.8, 0.0}, {3.0, 8.0});
  std::vector<Pose> path;
  for (double x = 2.0; x > 1.0; x -= 0.25) path.push_back({x, 4.0, M_PI});  // it looks away from the wall
  const GridMap map = search(room_with_wall, path, pictures_of(path), Camera()).map;
  EXPECT_TRUE(free_at(map, 2.6, 4.0));     // near the start: whoever set it down there has looked
  EXPECT_TRUE(unknown_at(map, 3.1, 4.0));  // but not behind the wall
  const std::vector<Pose> aside = {{2.0, 4.0, M_PI}, {2.0, 3.0, M_PI}, {2.0, 2.0, M_PI}};
  const GridMap after = search(room_with_wall, aside, pictures_of(aside), Camera()).map;
  EXPECT_TRUE(free_at(after, 2.4, 2.0));  // it has walked there
  EXPECT_TRUE(unknown_at(after, 2.6, 0.5));
}

TEST(Search, ANarrowStripIsNoPlaceForAPerson) {
  // the camera sees along a wall, at which its rays miss some cells
  const std::vector<Pose> path = along_x(1.0, 4.0, 1.0);
  const GridMap map = search(room(10, 8), path, pictures_of(path), Camera()).map;
  for (double x = 3.0; x < 6.0; x += 0.1) EXPECT_TRUE(free_at(map, x, 0.05)) << x;
}

TEST(Search, APersonIsAWallForTheRobot) {
  const std::vector<Pose> path = along_x(1.0, 4.0, 4.0);
  const Searched result = search(room(10, 8), path, pictures_of(path, {{6.05, 4.0}}), Camera());
  ASSERT_EQ(result.people.size(), 1U);
  EXPECT_TRUE(result.people[0].sure());
  EXPECT_LT((result.people[0].place - Point(6.05, 4.0)).norm(), 0.1);
  for (double y = 3.25; y < 4.8; y += 0.1) EXPECT_TRUE(result.map.occupied(result.map.cell_at({6.05, y}))) << y;
}

TEST(Search, TheRobotKeepsAwayFromThoseItIsSureAbout) {
  const std::vector<Pose> path = along_x(1.0, 4.0, 4.0);
  std::vector<Picture> pictures = pictures_of(path, {{6.05, 4.0}});
  const auto nearest_obstacle = [&] {
    double nearest = 1e9;
    for (const Point& p : search(room(10, 8), path, pictures, Camera()).obstacles) nearest = std::min(nearest, p.x());
    return nearest;
  };
  EXPECT_NEAR(nearest_obstacle(), 6.05 - 0.2, 0.01);
  for (Picture& picture : pictures) picture.shot.people[0].score = 0.46;
  EXPECT_NEAR(nearest_obstacle(), 6.05, 0.01);  // or it could not get round them, to look from the other side
}

TEST(Search, WhatLiesOnTheFloorIsAWallAlsoWhenTheDetectorDoesNotKnowIt) {
  const Point there(6.05, 4.05);
  const std::vector<Pose> path = along_x(1.0, 4.0, 4.0);
  std::vector<Picture> pictures = pictures_of(path);
  for (std::size_t i = 0; i < path.size(); ++i) pictures[i].shot.obstacles = {path[i].inverse() * there};
  const Searched result = search(room(10, 8), path, pictures, Camera());
  EXPECT_TRUE(result.people.empty());
  EXPECT_TRUE(result.map.occupied(result.map.cell_at(there)));
  ASSERT_EQ(result.obstacles.size(), 1U);
  EXPECT_LT((result.obstacles[0] - there).norm(), 0.01);
  // from far away, or in only two pictures, it may be an error of the camera
  EXPECT_TRUE(search(room(10, 8), path, {pictures.begin(), pictures.begin() + 6}, Camera()).obstacles.empty());
  EXPECT_TRUE(search(room(10, 8), path, {pictures.end() - 2, pictures.end()}, Camera()).obstacles.empty());
}

TEST(Search, WhereSomebodyMayBeTheRobotHasToLookFromAnotherSide) {
  // Everything has been searched, and one picture has shown somebody, from the left.
  const std::vector<Pose> path = along_x(1.0, 4.0, 4.0);
  std::vector<Picture> pictures = pictures_of(path);
  pictures.back().shot = pictures_of(path, {{6.05, 3.5}}).back().shot;
  std::vector<Pose> all = path;
  for (const Pose& robot : {Pose{9.0, 1.0, 2.4}, Pose{9.0, 7.0, -2.4}, Pose{3.0, 1.0, 0.8}, Pose{3.0, 7.0, -0.8}}) {
    all.push_back(robot);
    pictures.push_back({all.size() - 1, {}, {}});
  }
  pictures.erase(pictures.begin(), pictures.begin() + static_cast<std::ptrdiff_t>(path.size()) - 1);
  const Searched result = search(room(10, 8), all, pictures, Camera());
  ASSERT_EQ(result.people.size(), 1U);
  EXPECT_FALSE(result.people[0].sure());
  const auto look_from = [&](const Point& place) {
    return std::any_of(result.look_from.begin(), result.look_from.end(),
                       [&](const Point& p) { return (p - place).norm() < 0.4; });
  };
  EXPECT_TRUE(look_from({7.3, 3.2}));
  for (const Point& p : result.look_from) {
    const Point way = p - result.people[0].place;
    EXPECT_NEAR(way.norm(), 1.6, 0.35);
    const View next{std::atan2(way.y(), way.x()), way.norm() - Camera().mount.x};
    EXPECT_FALSE(next.like(result.people[0].views[0])) << p;  // it has looked from there
  }
}

TEST(Search, WhereNothingSpeaksForAPersonYetTheRobotOnlyLooksAgain) {
  // Somebody's feet are at the edge of the only picture, and the detector is not sure.
  const std::vector<Pose> path = {{4.9, 2.2, 0.0}};
  Picture picture{0, {}, {}};
  picture.shot.people = {{0.2, {}}};
  for (double y = 3.2; y < 3.45; y += 0.05) {
    for (const double x : {5.75, 6.0, 6.25}) picture.shot.people[0].points.push_back(path[0].inverse() * Point(x, y));
  }
  const Searched result = search(room(10, 8), path, {picture}, Camera());
  EXPECT_FALSE(result.look_from.empty());
  EXPECT_TRUE(result.people.empty());  // nobody has to go there because of that
}

TEST(Search, AMistakeOfTheDetectorIsNotInTheWay) {
  // It takes something in a doorway for a person, in one picture of ten. If that were a wall for the robot, it could
  // not get into the next room.
  const std::vector<Pose> path = along_x(1.0, 3.75, 4.0);
  std::vector<Picture> pictures = pictures_of(path);
  const std::vector<Picture> with = pictures_of(path, {{6.05, 4.0}});
  pictures[9] = with[9];
  Searched result = search(room(10, 8), path, pictures, Camera());
  ASSERT_EQ(result.people.size(), 1U);
  EXPECT_FALSE(result.people[0].sure());
  EXPECT_TRUE(result.obstacles.empty());
  // But when many pictures show somebody, they are, also if the detector is never sure and nobody measures the depth.
  pictures = with;
  for (Picture& picture : pictures) picture.shot.people[0].score = 0.46;
  result = search(room(10, 8), path, pictures, Camera());
  ASSERT_EQ(result.people.size(), 1U);
  EXPECT_FALSE(result.people[0].sure());
  EXPECT_TRUE(result.map.occupied(result.map.cell_at({6.05, 4.0})));
}

TEST(Search, TheRobotIsOnlySentWhereItCanSeeThem) {
  // One picture has shown somebody whose feet are at the wall. There is another wall beside their head.
  GridMap map = room(10, 8);
  wall(map, {4.6, 5.0}, {4.8, 8.0});
  const std::vector<Pose> path = {{3.4, 2.2, 1.3}};
  Picture picture{0, {}, {}};
  Sighting seen{0.5, {}};
  for (double y = 6.2; y < 7.85; y += 0.05) {
    for (double x = 5.3; x < 5.85; x += 0.05) seen.points.push_back(path[0].inverse() * Point(x, y));
  }
  picture.shot.people = {seen};
  const Searched result = search(map, path, {picture}, Camera());
  ASSERT_EQ(result.people.size(), 1U);
  ASSERT_FALSE(result.people[0].sure());
  EXPECT_FALSE(result.look_from.empty());
  for (const Point& place : result.look_from) {
    const Point way = result.people[0].place - place;
    const Pose eye = Pose{place.x(), place.y(), std::atan2(way.y(), way.x())} * Camera().mount;
    // Not behind the wall, unless so near to it that no robot fits there. The explorer leaves such places out.
    EXPECT_TRUE(place.x() > 4.8 - ExplorerConfig().narrow || place.y() < 5.0) << place;
    int in_picture = 0;
    for (const Point& p : result.people[0].covers) in_picture += Camera().sees(eye, p);
    EXPECT_GE(in_picture, 0.65 * static_cast<double>(result.people[0].covers.size())) << place;  // nor too near
  }
}

TEST(Search, WhatTheDepthImageSeldomShowsIsNoise) {
  const std::vector<Pose> path = along_x(1.0, 4.0, 4.0);
  std::vector<Picture> pictures = pictures_of(path);
  const Point there(6.05, 4.05), speck(5.55, 4.45);
  for (std::size_t i = 0; i < path.size(); ++i) {
    pictures[i].shot.obstacles = {path[i].inverse() * there};
    if (i % 5 == 0) pictures[i].shot.obstacles.push_back(path[i].inverse() * speck);
  }
  std::vector<Picture> many;  // and so again and again
  for (int k = 0; k < 20; ++k) many.insert(many.end(), pictures.begin(), pictures.end());
  const Searched result = search(room(10, 8), path, many, Camera());
  ASSERT_EQ(result.obstacles.size(), 1U);
  EXPECT_LT((result.obstacles[0] - there).norm(), 0.01);
}

TEST(Search, ADoorIsFreeAgainWhenSomebodyHasLeftIt) {
  const std::vector<Pose> path = along_x(1.0, 4.0, 4.0);
  std::vector<Picture> pictures = pictures_of(path);
  const Point there(6.05, 4.05);
  for (std::size_t i = 7; i < path.size(); ++i) pictures[i].shot.obstacles = {path[i].inverse() * there};
  ASSERT_EQ(search(room(10, 8), path, pictures, Camera()).obstacles.size(), 1U);
  const std::vector<Picture> without = pictures_of(path);
  for (int k = 0; k < 5; ++k) pictures.insert(pictures.end(), without.begin(), without.end());
  EXPECT_TRUE(search(room(10, 8), path, pictures, Camera()).obstacles.empty());
}

TEST(Search, AnObstacleAtAWallIsTheWall) {
  // The depth image shows everything that stands on the floor, walls too, and not as exactly as the laser.
  const std::vector<Pose> path = along_x(6.0, 8.0, 4.0);
  std::vector<Picture> pictures = pictures_of(path);
  for (std::size_t i = 0; i < path.size(); ++i) {
    for (const Point& p : {Point(9.85, 4.0), Point(9.55, 4.4)}) {
      pictures[i].shot.obstacles.push_back(path[i].inverse() * p);
    }
  }
  const Searched result = search(room(10, 8), path, pictures, Camera());
  ASSERT_EQ(result.obstacles.size(), 1U);
  EXPECT_LT((result.obstacles[0] - Point(9.55, 4.4)).norm(), 0.1);
}

TEST(Search, PeopleMoveWithTheMapWhenTheSlamClosesALoop) {
  const std::vector<Pose> path = along_x(1.0, 4.0, 4.0);
  const std::vector<Picture> pictures = pictures_of(path, {{6.0, 4.0}});
  std::vector<Pose> corrected;
  for (const Pose& p : path) corrected.push_back({p.x + 0.5, p.y - 0.4, p.yaw});
  const Searched result = search(room(10, 8), corrected, pictures, Camera());
  ASSERT_EQ(result.people.size(), 1U);
  EXPECT_LT((result.people[0].place - Point(6.5, 3.6)).norm(), 0.1);
}

TEST(Search, KnowsHowTheRobotHasMovedSinceTheScan) {
  const std::vector<Pose> path = {{2.0, 4.0, 0.0}};
  const std::vector<Picture> pictures = {{0, {0.0, 0.0, M_PI / 2.0}, {}}, {0, {0.0, 1.0, M_PI / 2.0}, {}}};
  const GridMap map = search(room(10, 8), path, pictures, Camera()).map;
  EXPECT_TRUE(free_at(map, 2.0, 6.5));     // it has turned to the left since
  EXPECT_TRUE(unknown_at(map, 4.5, 4.0));  // and never looked where the scan was taken
}
