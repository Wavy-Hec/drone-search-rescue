#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "simulated_camera.hpp"

using namespace explorer;

namespace {

/// A hall, 12 m x 8 m, with a wall across it at x = 6 m from y = 0 to 4 m.
Floor hall() {
  Floor floor{0.1, 120, 80, std::vector<char>(120 * 80, 0)};
  for (int y = 0; y < 80; ++y) {
    for (int x = 0; x < 120; ++x) {
      if (x == 0 || y == 0 || x == 119 || y == 79 || (x == 60 && y < 40)) {
        floor.walls[static_cast<std::size_t>(y * 120 + x)] = 1;
      }
    }
  }
  return floor;
}

/// The same score in every picture.
std::vector<Scores> always(double score) {
  Scores scores{1.0, {}};
  scores.tenths.fill(score);
  return {scores};
}

/// A detector that finds everybody, and measures exactly.
DetectorConfig perfect() {
  DetectorConfig config;
  config.lying = config.sitting = always(0.9);
  config.noise = config.noise_share = config.wall_noise = config.wall_noise_share = 0.0;
  config.things_often = 0.0;
  config.twice = 0.0;
  return config;
}

std::vector<Sighting> look(const std::vector<Somebody>& people, const Pose& robot) {
  return SimulatedCamera(hall(), people, 1, perfect()).look(robot).people;
}

double highest_y(const Pose& robot, const Sighting& seen) {
  double most = -1e9;
  for (const Point& p : robot* seen.points) most = std::max(most, p.y());
  return most;
}

}  // namespace

TEST(SimulatedCamera, SeesWhoIsAheadAndNotTooFarAway) {
  const Somebody person{{4.0, 6.0, 0.0}};
  const Pose robot{1.0, 6.0, 0.0};
  const std::vector<Sighting> seen = look({person}, robot);
  ASSERT_EQ(seen.size(), 1U);
  for (const Point& p : robot* seen[0].points) EXPECT_LT(person.away(p), 1e-6);
  EXPECT_TRUE(look({person}, {1.0, 6.0, M_PI / 2.0}).empty());   // it looks away
  EXPECT_TRUE(look({{{11.0, 6.0, 0.0}}}, robot).empty());        // too far
  EXPECT_TRUE(look({{{1.2, 6.0, M_PI / 2.0}}}, robot).empty());  // below the picture
  EXPECT_EQ(look({person, {{4.0, 7.0, 0.0}}}, robot).size(), 2U);
}

TEST(SimulatedCamera, SeesOnlyThePartThatIsNotHidden) {
  const Somebody person{{7.5, 4.0, M_PI / 2.0}};  // from y = 3.15 to 4.85, behind the end of the wall
  const Pose robot{3.0, 4.05, 0.0};
  const std::vector<Sighting> seen = look({person}, robot);
  ASSERT_EQ(seen.size(), 1U);
  EXPECT_GT(highest_y(robot, seen[0]), 4.7);
  for (const Point& p : robot* seen[0].points) EXPECT_GT(p.y(), 3.95);
  EXPECT_TRUE(look({{{7.5, 2.0, 0.0}}}, {3.0, 2.0, 0.0}).empty());  // all of them is behind it
}

TEST(SimulatedCamera, FindsPeopleAsOftenAsItIsTold) {
  DetectorConfig config = perfect();
  config.lying = {{2.0, {0.0, 0.0, 0.0, 0.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8}},   // finds seven of ten,
                  {4.0, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.8, 0.8}}};  // and three of ten
  int near = 0, far = 0, sitting = 0;
  for (unsigned seed = 0; seed < 2000; ++seed) {
    SimulatedCamera camera(hall(), {{{4.4, 6.0, 0.0}}}, seed, config);  // the camera is 0.4 m ahead of the middle
    near += static_cast<int>(camera.look({2.0, 6.0, 0.0}).people.size());
    far += static_cast<int>(camera.look({0.0, 6.0, 0.0}).people.size());
    sitting += static_cast<int>(
        SimulatedCamera(hall(), {{{4.4, 6.0, 0.0}, 1.1, 0.4, 0.9}}, seed, config).look({0.0, 6.0, 0.0}).people.size());
  }
  EXPECT_NEAR(near / 2000.0, 0.7, 0.04);
  EXPECT_NEAR(far / 2000.0, 0.3, 0.04);
  EXPECT_EQ(sitting, 2000);
}

TEST(SimulatedCamera, IsSurerOfPeopleItSeesWell) {
  const DetectorConfig config;
  for (const double luck : {0.3, 0.6, 0.9}) {
    EXPECT_GT(score(config.lying, 2.0, luck), score(config.lying, 4.0, luck));
    EXPECT_GT(score(config.sitting, 4.0, luck), score(config.lying, 4.0, luck));
    EXPECT_NEAR(score(config.lying, 2.5, luck), 0.5 * (score(config.lying, 2.0, luck) + score(config.lying, 3.0, luck)),
                1e-9);
  }
  EXPECT_DOUBLE_EQ(score(config.lying, 0.1, 1.0), config.lying.front().tenths.back());
  EXPECT_DOUBLE_EQ(score(config.lying, 20.0, 1.0), config.lying.back().tenths.back());
}

TEST(SimulatedCamera, MakesTheSameMistakesAgain) {
  DetectorConfig config = perfect();
  config.lying = {{1.0, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.9, 0.9, 0.9, 0.9}}};  // half of the time
  const auto same = [&](const Pose& a, const Pose& b) {
    int count = 0;
    for (unsigned seed = 0; seed < 1000; ++seed) {
      SimulatedCamera camera(hall(), {{{4.4, 6.0, 0.0}}}, seed, config);
      count += camera.look(a).people.empty() == camera.look(b).people.empty();
    }
    return count / 1000.0;
  };
  const Pose left{1.5, 6.0, 0.0}, near{1.6, 6.0, 0.0}, right{7.3, 6.0, M_PI};
  EXPECT_NEAR(same(left, near), 0.82, 0.04);
  EXPECT_NEAR(same(left, right), 0.67, 0.04);  // from the other side less often, but some lie so that it helps little
}

TEST(SimulatedCamera, FindsWhoIsHalfHiddenAsIfTheyWereTwiceAsFarAway) {
  DetectorConfig config = perfect();
  config.lying = {{2.0, always(0.9)[0].tenths}, {4.0, always(0.3)[0].tenths}};
  const Somebody person{{6.05, 5.2, M_PI / 2.0}};  // from y = 4.35 to 6.05
  SimulatedCamera camera(hall(), {person}, 1, config);
  EXPECT_NEAR(camera.look({3.65, 5.2, 0.0}).people[0].score, 0.9, 0.05);
  const std::vector<Sighting> half =
      SimulatedCamera(hall(), {{{6.4, 4.0, M_PI / 2.0}}}, 1, config).look({4.0, 4.05, 0.0}).people;
  ASSERT_EQ(half.size(), 1U);  // its lower half is behind the end of the wall
  EXPECT_NEAR(half[0].score, 0.3, 0.15);
}

TEST(SimulatedCamera, SeesThatSomethingLiesThereAlsoWhenTheDetectorDoesNotKnowIt) {
  DetectorConfig config = perfect();
  config.lying = always(0.0);
  const Somebody person{{4.0, 6.0, 0.0}};
  SimulatedCamera camera(hall(), {person}, 1, config);
  const auto on_them = [&](const Pose& robot) {  // points, and how near the nearest is to the camera
    int count = 0;
    double nearest = 1e9;
    const Shot shot = camera.look(robot);
    EXPECT_TRUE(shot.people.empty());
    for (const Point& p : shot.obstacles) {
      if (person.away(robot * p) > 1e-6) continue;
      ++count;
      nearest = std::min(nearest, p.x() - 0.4);
    }
    return std::pair(count, nearest);
  };
  EXPECT_GT(on_them({1.0, 6.0, 0.0}).first, 50);
  EXPECT_EQ(on_them({1.0, 6.0, M_PI}).first, 0);
  EXPECT_NEAR(on_them({2.4, 6.0, 0.0}).second, 0.4, 0.1);  // right before them. Only the detector needs more distance
}

TEST(SimulatedCamera, SometimesDrawsTwoBoxesOnOnePerson) {
  DetectorConfig config = perfect();
  config.twice = 0.2;
  SimulatedCamera camera(hall(), {{{4.4, 6.0, 0.0}}}, 5, config);
  int twice = 0;
  for (int i = 0; i < 500; ++i) {
    const Shot shot = camera.look({2.0, 6.0, 0.0});
    ASSERT_GE(shot.people.size(), 1U);
    if (shot.people.size() < 2) continue;
    ++twice;
    EXPECT_LT(shot.people[1].score, shot.people[0].score);
    EXPECT_LT(shot.people[1].points.size(), shot.people[0].points.size());
  }
  EXPECT_NEAR(twice / 500.0, 0.2, 0.05);
}

TEST(SimulatedCamera, MentionsNobodyWithAScoreBelowTheLeast) {
  DetectorConfig config = perfect();
  config.lying = always(0.2);
  config.twice = 1.0;
  SimulatedCamera camera(hall(), {{{4.4, 6.0, 0.0}}}, 5, config);
  for (int i = 0; i < 20; ++i) EXPECT_EQ(camera.look({2.0, 6.0, 0.0}).people.size(), 1U);  // no second box with 0.1
}

TEST(SimulatedCamera, SeesTheWallsInItsDepthImage) {
  const Shot shot = SimulatedCamera(hall(), {}, 1, perfect()).look({4.0, 2.0, 0.0});  // 1.6 m before the wall across
  EXPECT_GT(shot.obstacles.size(), 20U);
  for (const Point& p : shot.obstacles) EXPECT_NEAR(p.x(), 2.0, 0.01);
}

TEST(SimulatedCamera, TakesSomeThingsAtTheWallsForPeople) {
  DetectorConfig config = perfect();
  config.floor_per_thing = 4.0;
  config.things_often = 1.0;
  SimulatedCamera camera(hall(), {}, 3, config);
  int seen = 0, at_a_wall = 0;
  for (int i = 0; i < 24; ++i) {
    const Pose robot{3.0, 6.0, i * M_PI / 12.0};
    for (const Sighting& thing : camera.look(robot).people) {
      const std::vector<Point> points = robot * thing.points;
      ++seen;
      at_a_wall += std::any_of(points.begin(), points.end(), [](const Point& p) {
        return hall().wall_at(p - Point(0.3, 0.0)) || hall().wall_at(p + Point(0.3, 0.0)) ||
               hall().wall_at(p - Point(0.0, 0.3)) || hall().wall_at(p + Point(0.0, 0.3));
      });
    }
  }
  EXPECT_GT(seen, 10);
  EXPECT_GT(at_a_wall, 0.8 * seen);  // of some, the end at the wall is hidden
}

TEST(Somebody, IsReadFromAFile) {
  const std::string path = ::testing::TempDir() + "people.txt";
  std::ofstream(path) << "1.5 2 90 1.7 0.6 0.3\n4 5 0 1 0.5 0.9\n";
  const std::vector<Somebody> people = read_people(path);
  ASSERT_EQ(people.size(), 2U);
  EXPECT_NEAR(people[0].pose.yaw, M_PI / 2.0, 1e-9);
  EXPECT_LT(people[0].away({1.5, 2.8}), 0.0);  // the head
  EXPECT_NEAR(people[0].away({1.9, 2.0}), 0.1, 1e-9);
  EXPECT_NEAR(people[1].away({4.0, 5.0}), -0.25, 1e-9);
  EXPECT_TRUE(people[0].lies());
  EXPECT_FALSE(people[1].lies());
  std::ofstream(path) << "1.5 2 90\n";
  EXPECT_THROW(read_people(path), std::runtime_error);
  std::remove(path.c_str());
  EXPECT_THROW(read_people(path), std::runtime_error);
}
