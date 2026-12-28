#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <optional>
#include <vector>

#include "album.hpp"
#include "rooms.hpp"

using namespace explorer;

namespace {

rclcpp::Time at(double seconds) { return rclcpp::Time(std::llround(1e9 * seconds), RCL_ROS_TIME); }

/// The path of a SLAM with a scan every second, the first one at 100 s.
nav_msgs::msg::Path path_of(const std::vector<Pose>& poses) {
  nav_msgs::msg::Path path;
  for (const Pose& pose : poses) {
    geometry_msgs::msg::PoseStamped next;
    next.header.stamp = at(100.0 + static_cast<double>(path.poses.size()));
    next.pose.position.x = pose.x;
    next.pose.position.y = pose.y;
    next.pose.orientation.z = std::sin(0.5 * pose.yaw);
    next.pose.orientation.w = std::cos(0.5 * pose.yaw);
    path.poses.push_back(next);
  }
  return path;
}

const std::vector<Sighting> kSomebody = {{0.7, {{2.0, 0.0}}}};
const std::vector<Point> kSomething = {{1.0, 0.5}, {1.0, 0.6}};

std::optional<Pose> nobody_knows(const rclcpp::Time&) { return std::nullopt; }

}  // namespace

TEST(Album, APictureBetweenTwoScansIsOnTheWayFromOneToTheOther) {
  Album album;
  album.add_people(at(100.0), {});
  album.add_people(at(101.25), kSomebody);
  const std::vector<Picture> pictures =
      album.on(path_of({{0.0, 0.0, 0.0}, {1.0, 0.0, M_PI / 2.0}, {1.0, 2.0, M_PI / 2.0 + 0.4}}), nobody_knows);
  ASSERT_EQ(pictures.size(), 2U);
  EXPECT_EQ(pictures[0].scan, 0U);
  EXPECT_EQ(pictures[0].since.x, 0.0);
  EXPECT_TRUE(pictures[0].shot.people.empty());
  EXPECT_EQ(pictures[1].scan, 1U);
  EXPECT_NEAR(pictures[1].since.x, 0.5, 1e-6);  // from there the robot drives 2 m ahead: a quarter of that
  EXPECT_NEAR(pictures[1].since.y, 0.0, 1e-6);
  EXPECT_NEAR(pictures[1].since.yaw, 0.1, 1e-6);
  ASSERT_EQ(pictures[1].shot.people.size(), 1U);
  EXPECT_EQ(pictures[1].shot.people[0].score, 0.7);
}

TEST(Album, APictureThatIsNewerThanThePathIsWhereTheRobotWas) {
  Album album;
  album.add_people(at(102.0), {});
  album.add_people(at(102.5), {});
  std::vector<Pose> poses = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {2.0, 0.0, M_PI / 2.0}};
  EXPECT_TRUE(album.on(path_of({}), nobody_knows).empty());
  ASSERT_EQ(album.on(path_of(poses), nobody_knows).size(), 1U);  // the one that was taken with the last scan
  EXPECT_EQ(album.on(path_of(poses), nobody_knows)[0].scan, 2U);

  const auto robot_at = [](const rclcpp::Time& time) {
    EXPECT_EQ(time, at(102.5));
    return std::optional<Pose>({2.0, 0.6, M_PI / 2.0});
  };
  const std::vector<Picture> pictures = album.on(path_of(poses), robot_at);
  ASSERT_EQ(pictures.size(), 2U);
  EXPECT_EQ(pictures[1].scan, 2U);
  EXPECT_NEAR(pictures[1].since.x, 0.6, 1e-6);

  poses.push_back({2.0, 1.0, M_PI / 2.0});  // from now on the path knows it better
  ASSERT_EQ(album.on(path_of(poses), nobody_knows).size(), 2U);
  EXPECT_EQ(album.on(path_of(poses), nobody_knows)[1].scan, 2U);
  EXPECT_NEAR(album.on(path_of(poses), nobody_knows)[1].since.x, 0.5, 1e-6);
}

TEST(Album, APictureFromBeforeThePathHasNoPlaceOnIt) {
  Album album;
  album.add_people(at(99.9), {});
  EXPECT_TRUE(album.on(path_of({{}, {}, {}}), nobody_knows).empty());
}

TEST(Album, TheObstaclesFindTheirPictureWhicheverComesFirst) {
  Album album;
  album.add_people(at(100.0), {});
  album.add_people(at(101.0), kSomebody);
  album.add_obstacles(at(101.0), kSomething);
  album.add_obstacles(at(102.0), kSomething);
  album.add_people(at(102.0), kSomebody);
  const std::vector<Picture> pictures = album.on(path_of({{}, {}, {}}), nobody_knows);
  ASSERT_EQ(pictures.size(), 3U);
  EXPECT_TRUE(pictures[0].shot.obstacles.empty());  // it works without them, too
  for (const std::size_t i : {1U, 2U}) {
    EXPECT_EQ(pictures[i].scan, i);
    EXPECT_EQ(pictures[i].shot.people.size(), 1U);
    EXPECT_EQ(pictures[i].shot.obstacles, kSomething);
  }
}

TEST(Album, NobodyHasLookedAtAPictureWithObstaclesAlone) {
  // The detector cannot keep up with the camera. That it says nothing does not mean that nobody is there.
  Album album;
  for (int i = 0; i < 1000; ++i) album.add_obstacles(at(100.0 + 0.01 * i), kSomething);
  EXPECT_TRUE(album.on(path_of(std::vector<Pose>(20)), nobody_knows).empty());
  album.add_people(at(109.5), {});
  ASSERT_EQ(album.on(path_of(std::vector<Pose>(20)), nobody_knows).size(), 1U);
  EXPECT_EQ(album.on(path_of(std::vector<Pose>(20)), nobody_knows)[0].shot.obstacles, kSomething);
}

TEST(Album, PeopleMoveAlongWhenTheSlamCorrectsThePath) {
  // the robot walks towards somebody, and takes a picture between any two scans
  const Point person(6.0, 4.0);
  std::vector<Pose> poses;
  Album album;
  for (int i = 0; i < 13; ++i) {
    poses.push_back({1.0 + 0.25 * i, 4.0, 0.0});
    Sighting seen{0.7, {}};
    for (double y = -0.8; y < 0.81; y += 0.05) {
      seen.points.push_back(Pose{1.125 + 0.25 * i, 4.0, 0.0}.inverse() * (person + Point(0.0, y)));
    }
    album.add_people(at(100.5 + i), {seen});
  }
  const auto place_on = [&](const std::vector<Pose>& path) {
    const std::vector<Person> people =
        search(explorer::testing::room(10, 8), path, album.on(path_of(path), nobody_knows), Camera()).people;
    return people.size() == 1 ? people[0].place : Point(0.0, 0.0);
  };
  EXPECT_LT((place_on(poses) - person).norm(), 0.1);

  // now the SLAM knows better: it was somewhere else, and looked in another direction
  const Pose correction{0.5, -0.4, -0.1};
  std::vector<Pose> corrected;
  for (const Pose& pose : poses) corrected.push_back(correction * pose);
  EXPECT_LT((place_on(corrected) - correction * person).norm(), 0.1);
  EXPECT_GT((correction * person - person).norm(), 0.5);
}

TEST(Album, ReadsThePosesOfAPath) {
  const std::vector<Pose> poses = poses_of(path_of({{1.0, 2.0, 3.0}, {-1.0, -2.0, -3.0}}));
  ASSERT_EQ(poses.size(), 2U);
  EXPECT_NEAR(poses[0].yaw, 3.0, 1e-9);
  EXPECT_EQ(poses[1].x, -1.0);
  EXPECT_EQ(poses[1].y, -2.0);
  EXPECT_NEAR(poses[1].yaw, -3.0, 1e-9);
}
