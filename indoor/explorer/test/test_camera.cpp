#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "explorer/camera.hpp"
#include "rooms.hpp"

using namespace explorer;
using explorer::testing::room;
using explorer::testing::wall;

namespace {

double at(const std::vector<double>& missed, const GridMap& map, double x, double y) {
  return missed[static_cast<std::size_t>(map.cell_at({x, y}))];
}

}  // namespace

TEST(Camera, FindsPeopleLessOftenFromFarAway) {
  const Camera camera;
  EXPECT_DOUBLE_EQ(camera.finds(1.5), camera.often);
  EXPECT_LT(camera.finds(0.5 * (camera.well + camera.far)), camera.often);
  EXPECT_GT(camera.finds(0.5 * (camera.well + camera.far)), 0.0);
  EXPECT_EQ(camera.finds(camera.far + 0.1), 0.0);
  EXPECT_EQ(camera.finds(camera.near - 0.1), 0.0);  // that is below the picture
}

TEST(Camera, SeesOnlyWhatIsAheadOfIt) {
  Camera camera;
  camera.wide = M_PI / 2.0;
  const Pose eye{1.0, 1.0, M_PI / 2.0};  // it looks to the top
  EXPECT_TRUE(camera.sees(eye, {1.0, 3.0}));
  EXPECT_TRUE(camera.sees(eye, {2.8, 3.0}));    // 42 degrees to the right
  EXPECT_FALSE(camera.sees(eye, {3.2, 3.0}));   // 48 degrees
  EXPECT_FALSE(camera.sees(eye, {1.0, -1.0}));  // behind it
  EXPECT_FALSE(camera.sees(eye, {1.0, 1.0 + camera.far + 0.1}));
}

TEST(Camera, MissesFewerPeopleWithEveryView) {
  const GridMap map = room(10.0, 8.0);
  const Camera camera;
  const Pose first{1.0, 4.0, 0.0}, nearer{3.0, 4.0, 0.0}, aside{5.0, 1.5, M_PI / 2.0};
  const double once = at(missed(map, {first}, camera), map, 5.0, 4.0);
  EXPECT_NEAR(once, 1.0 - camera.finds(4.0), 0.05);
  const double twice = once * (1.0 - camera.finds(2.0));
  EXPECT_NEAR(at(missed(map, {first, nearer}, camera), map, 5.0, 4.0), twice, 0.05);
  EXPECT_NEAR(at(missed(map, {first, nearer, aside}, camera), map, 5.0, 4.0), twice * (1.0 - camera.finds(2.5)), 0.05);
  EXPECT_EQ(at(missed(map, {first, nearer}, camera), map, 0.5, 4.0), 1.0);  // behind the camera
}

TEST(Missed, LearnsNothingFromTheSameViewAgain) {
  const GridMap map = room(10.0, 8.0);
  const Pose first{2.0, 4.0, 0.0}, beside{2.1, 4.0, 0.0};
  const double once = at(missed(map, {first}, Camera()), map, 4.8, 4.0);
  EXPECT_EQ(at(missed(map, {first, first, first}, Camera()), map, 4.8, 4.0), once);
  EXPECT_NEAR(at(missed(map, {first, beside}, Camera()), map, 4.8, 4.0), once, 0.03);
}

TEST(Missed, DoesNotDependOnTheOrderOfTheLooks) {
  std::vector<Pose> eyes;
  for (double x = 0.5; x < 5.0; x += 0.25) eyes.push_back({x, 4.0, 0.0});
  const std::vector<double> chance = missed(room(10, 8), eyes, Camera());
  std::reverse(eyes.begin(), eyes.end());
  const std::vector<double> reversed = missed(room(10, 8), eyes, Camera());
  for (std::size_t i = 0; i < chance.size(); ++i) ASSERT_NEAR(chance[i], reversed[i], 1e-9) << i;
}

TEST(Camera, DoesNotLookThroughWallsNorWhereNobodyKnowsWhatIsThere) {
  GridMap map = room(10.0, 8.0);
  wall(map, {4.0, 2.0}, {4.2, 6.0});
  const Camera camera;
  std::vector<double> chance = missed(map, {{2.0, 4.0, 0.0}}, camera);
  EXPECT_LT(at(chance, map, 3.5, 4.0), 1.0);
  EXPECT_EQ(at(chance, map, 5.0, 4.0), 1.0);

  map = room(10.0, 8.0);
  map.cells[static_cast<std::size_t>(map.cell_at({4.0, 4.0}))] = -1;
  chance = missed(map, {{2.0, 4.0, 0.0}}, camera);
  EXPECT_EQ(at(chance, map, 5.0, 4.0), 1.0);
  EXPECT_LT(at(chance, map, 5.0, 4.6), 1.0);
}

TEST(Camera, LeavesNoGapsBetweenItsRays) {
  const GridMap map = room(10.0, 10.0);
  Camera camera;
  const Pose eye{1.0, 1.0, 0.7};
  const std::vector<double> chance = missed(map, {eye}, camera);
  camera.wide -= 0.05;
  camera.near += 0.1;
  camera.far -= 0.1;
  int seen = 0;
  for (int cell = 0; cell < map.width * map.height; ++cell) {
    if (!map.free(cell) || !camera.sees(eye, map.centre_of(cell))) continue;
    ++seen;
    EXPECT_LT(chance[static_cast<std::size_t>(cell)], 1.0) << map.centre_of(cell).transpose();
  }
  EXPECT_GT(seen, 1500);
}

TEST(TimesSeen, CountsTheLooksThatShowACell) {
  GridMap map = room(10, 8);
  wall(map, {5.0, 0.0}, {5.2, 8.0});
  const std::vector<Pose> eyes = {{2.05, 4.05, 0.0}, {3.05, 4.05, 0.0}, {3.05, 4.05, M_PI}};
  const std::vector<int> times = times_seen(map, eyes, Camera(), 2.0);
  const auto at = [&](double x, double y) { return times[static_cast<std::size_t>(map.cell_at({x, y}))]; };
  EXPECT_EQ(at(3.55, 4.05), 2);
  EXPECT_EQ(at(4.55, 4.05), 1);  // for the first look it is too far
  EXPECT_EQ(at(2.55, 4.05), 2);  // the third one looks back
  EXPECT_EQ(at(2.05, 7.05), 0);  // beside all of them
  EXPECT_EQ(at(5.55, 4.05), 0);  // behind the wall
}

TEST(ShowsMost, OfABodyIsTrueWhenItIsInThePictureAndNothingIsInBetween) {
  GridMap map = room(10, 8);
  std::vector<Point> body;  // 1.6 m long, along y
  for (double y = 3.2; y < 4.81; y += 0.1) body.emplace_back(6.0, y);
  const Camera camera;
  EXPECT_TRUE(shows_most(body, {4.0, 4.0, 0.0}, map, camera));
  EXPECT_FALSE(shows_most(body, {4.0, 4.0, M_PI}, map, camera));       // it looks away
  EXPECT_FALSE(shows_most(body, {6.0, 5.1, -M_PI / 2}, map, camera));  // from so near it sees only a part
  EXPECT_FALSE(shows_most({}, {4.0, 4.0, 0.0}, map, camera));
  for (const Point& p : body) map.cells[static_cast<std::size_t>(map.cell_at(p))] = 100;
  EXPECT_TRUE(shows_most(body, {4.0, 4.0, 0.0}, map, camera));  // a wall there may be the body itself
  wall(map, {5.0, 3.8}, {5.2, 8.0});
  EXPECT_FALSE(shows_most(body, {4.0, 4.0, 0.0}, map, camera));  // this one hides more than half
}
