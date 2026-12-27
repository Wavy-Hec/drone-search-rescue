#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "building.hpp"
#include "exploration.hpp"

using namespace explorer;
using explorer::testing::building;

TEST(Exploration, TheRobotSeesTheWholeBuildingAndComesBack) {
  const Pose start{1.5, 1.5, 0.7};  // it does not know how it stands to the walls: its map is turned
  std::size_t plans = 0, frontiers = 0;
  std::vector<std::pair<double, Pose>> steered_by;
  const Exploration result = explore({building(), start, 3, 900.0}, [&](const Moment& moment) {
    ++plans;
    frontiers += moment.plan.frontiers.size();
    steered_by.push_back({moment.time, moment.robot});
    EXPECT_LT((moment.plan.way.empty() ? Point(moment.robot.x, moment.robot.y) : moment.plan.way.front()).norm(), 20.0);
    for (const Point& hit : moment.hits) EXPECT_LT((hit - Point(moment.robot.x, moment.robot.y)).norm(), 8.2);
    ASSERT_FALSE(moment.way.empty());
    EXPECT_LT(std::hypot(moment.way.back().x - moment.robot.x, moment.way.back().y - moment.robot.y), 0.1);
  });
  EXPECT_TRUE(result.finished);
  EXPECT_GT(result.explored, 0.99);
  EXPECT_EQ(result.bumps, 0);
  EXPECT_GT(plans, 20U);
  EXPECT_GT(frontiers, plans / 2);

  const Pose& end = result.really.back();
  EXPECT_LT(std::hypot(end.x - start.x, end.y - start.y), 0.5);
  double worst = 0.0;
  for (std::size_t i = 0; i < result.really.size(); ++i) {
    worst = std::max(worst, std::hypot(result.thought[i].x - result.really[i].x,  //
                                       result.thought[i].y - result.really[i].y));
  }
  EXPECT_LT(worst, 0.15);  // the SLAM was never lost
  // The SLAM says where it was at the first ray of a scan. It has to steer by where it is after the last one.
  for (const auto& [time, robot] : steered_by) {
    const auto after = static_cast<std::size_t>(std::lround(time / 0.1)) + 1;
    if (after == result.really.size()) continue;
    EXPECT_NEAR(lidar_slam::wrap_angle(start.yaw + robot.yaw - result.really[after].yaw), 0.0, 0.03) << time << " s";
  }
}

TEST(Exploration, TheRobotFindsEverybodyInTheBuilding) {
  const std::vector<Somebody> people = {
      {{2.0, 7.5, 0.3}}, {{5.8, 7.8, 1.6}}, {{10.6, 6.3, 1.2}, 1.0, 0.5}, {{8.0, 1.2, 0.0}}, {{8.2, 2.1, 0.1}}};
  DetectorConfig detector;  // it knows everybody
  detector.lying = detector.sitting = {{1.0, {0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8}}};
  const Exploration result = explore({building(), {1.5, 1.5, 0.7}, 3, 1200.0, people, detector});
  EXPECT_TRUE(result.finished);
  EXPECT_EQ(result.bumps, 0);
  EXPECT_EQ(result.steps_on_people, 0);
  EXPECT_EQ(result.found.size(), people.size());
  for (const Somebody& somebody : people) {
    double nearest = 1e9;
    for (const Person& person : result.found) {
      nearest = std::min(nearest, (person.place - Point(somebody.pose.x, somebody.pose.y)).norm());
    }
    EXPECT_LT(nearest, 0.3) << somebody.pose.x << ' ' << somebody.pose.y;
  }
}

TEST(Exploration, KnowsWhomTheRobotCouldHaveFound) {
  Floor floor = building();
  for (int y = 5; y < 35; ++y) floor.walls[static_cast<std::size_t>(y * floor.width + 57)] = 1;  // no way to the right
  Task task{floor, {1.5, 1.5, 0.0}, 3, 1.0};
  task.people = {{{2.0, 7.5, 0.3}}, {{8.0, 1.2, 0.0}}};
  EXPECT_EQ(explore(task).in_reach, (std::vector<char>{1, 0}));
}

TEST(Exploration, TheRobotStepsOnNobodyAlsoWhenItsDetectorIsBlind) {
  Task task{building(), {1.5, 1.5, 0.7}, 3, 1200.0};
  task.people = {{{2.6, 3.0, 0.3}}, {{5.8, 7.8, 1.6}}, {{8.0, 1.2, 0.0}}};
  for (std::vector<Scores>* table : {&task.detector.lying, &task.detector.sitting}) *table = {{1.0, {}}};
  const Exploration result = explore(task);
  EXPECT_TRUE(result.finished);
  EXPECT_TRUE(result.found.empty());
  EXPECT_EQ(result.steps_on_people, 0);
}

TEST(Exploration, StopsWhenTheTimeIsUp) {
  const Exploration result = explore({building(), {1.5, 1.5, 0.0}, 3, 10.0});
  EXPECT_FALSE(result.finished);
  EXPECT_NEAR(result.time, 10.0, 0.2);
  EXPECT_LT(result.explored, 0.9);
  EXPECT_GT(result.explored, 0.02);
}

TEST(Exploration, SaysSoWhenTheLaserNeverSawAWall) {
  Floor hall{0.1, 300, 200, std::vector<char>(300 * 200, 0)};
  for (std::size_t x = 0; x < 300; ++x) hall.walls[x] = hall.walls[199 * 300 + x] = 1;
  EXPECT_THROW(explore({hall, {15.0, 10.0, 0.0}, 3, 5.0}), std::runtime_error);  // the walls are 10 m away
}
