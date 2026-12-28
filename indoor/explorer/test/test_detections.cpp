#include <gtest/gtest.h>
#include <tf2/LinearMath/Quaternion.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <utility>
#include <vector>

#include "detections.hpp"

using namespace explorer;

namespace {

constexpr double kNothing = std::numeric_limits<double>::quiet_NaN();
constexpr double kEndless = std::numeric_limits<double>::infinity();
const std_msgs::msg::Header kHeader;  // what is in it does not matter here
const tf2::Transform kSame = tf2::Transform::getIdentity();

tf2::Transform transform(double x, double y, double z, double roll, double pitch, double yaw) {
  tf2::Quaternion turned;
  turned.setRPY(roll, pitch, yaw);
  return tf2::Transform(turned, {x, y, z});
}

/// A camera on the nose of the robot that looks down a little. In its frame z is ahead, x to the right and y down.
const tf2::Transform kCamera = transform(0.4, 0.0, 0.5, -0.5 * M_PI - 0.3, 0.0, -0.5 * M_PI);

vision_msgs::msg::BoundingBox3D box(const tf2::Transform& centre, const tf2::Vector3& size = {1.7, 0.6, 0.3}) {
  vision_msgs::msg::BoundingBox3D around;
  tf2::toMsg(centre, around.center);
  around.size = tf2::toMsg(size);
  return around;
}

vision_msgs::msg::Detection3DArray picture_of(const std::vector<vision_msgs::msg::BoundingBox3D>& people) {
  vision_msgs::msg::Detection3DArray picture;
  for (const auto& around : people) picture.detections.push_back(detection(kHeader, "person", 0.7, around));
  return picture;
}

/// Every one of them is in another cell of 5 cm.
bool all_apart(const std::vector<Point>& points) {
  std::set<std::pair<double, double>> cells;
  for (const Point& p : points) cells.emplace(std::floor(p.x() / 0.05), std::floor(p.y() / 0.05));
  return cells.size() == points.size();
}

}  // namespace

TEST(Detections, ABoxBecomesPointsAllOverIt) {
  // somebody lies 3 m ahead of the robot, turned by half a radian
  const tf2::Transform person = transform(3.0, 0.5, 0.15, 0.0, 0.0, 0.5);
  const std::vector<Sighting> people = people_in(picture_of({box(kCamera.inverse() * person)}), "person", kCamera);
  ASSERT_EQ(people.size(), 1U);
  EXPECT_EQ(people[0].score, 0.7);
  EXPECT_TRUE(all_apart(people[0].points));
  const std::vector<Point> points = Pose{3.0, 0.5, 0.5}.inverse() * people[0].points;  // seen from their middle
  for (const Point& p : points) {
    EXPECT_LT(std::abs(p.x()), 0.85 + 1e-6);
    EXPECT_LT(std::abs(p.y()), 0.3 + 1e-6);
  }
  for (double x = -0.85; x < 0.86; x += 0.05) {
    for (double y = -0.3; y < 0.31; y += 0.05) {
      double nearest = kEndless;
      for (const Point& p : points) nearest = std::min(nearest, (p - Point(x, y)).norm());
      EXPECT_LT(nearest, 0.1) << x << ' ' << y;
    }
  }
}

TEST(Detections, OnlyPeopleCount) {
  vision_msgs::msg::Detection3DArray picture;
  picture.detections = {detection(kHeader, "chair", 0.9, box(kSame)), detection(kHeader, "person", 0.6, box(kSame)),
                        detection(kHeader, "dog", 0.7, box(kSame))};
  picture.detections[2].results.push_back(
      detection(kHeader, "person", 0.2, box(kSame)).results[0]);  // or it is a person
  const std::vector<Sighting> people = people_in(picture, "person", kSame);
  ASSERT_EQ(people.size(), 2U);
  EXPECT_EQ(people[0].score, 0.6);
  EXPECT_EQ(people[1].score, 0.2);
  EXPECT_EQ(people_in(picture, "chair", kSame).size(), 1U);
  EXPECT_TRUE(people_in(vision_msgs::msg::Detection3DArray(), "person", kSame).empty());
}

TEST(Detections, InABoxThatCannotBeThereIsNobody) {
  for (const double size : {kNothing, kEndless, 1e6}) {
    EXPECT_TRUE(people_in(picture_of({box(kSame, {1.7, size, 0.3})}), "person", kSame).empty()) << size;
  }
  for (const double x : {kNothing, kEndless}) {
    EXPECT_TRUE(people_in(picture_of({box(transform(x, 0.0, 0.0, 0.0, 0.0, 0.0))}), "person", kSame).empty()) << x;
  }
}

TEST(Detections, ABoxLiesAlongItsPoints) {
  const Pose person{2.0, 1.0, 2.0};
  std::vector<Point> points;
  for (double x = -0.8; x < 0.81; x += 0.08) {
    for (double y = -0.2; y < 0.21; y += 0.08) points.push_back(person * Point(x, y));
  }
  const vision_msgs::msg::BoundingBox3D around = box_around(points);
  EXPECT_NEAR(around.center.position.x, 2.0, 1e-6);
  EXPECT_NEAR(around.center.position.y, 1.0, 1e-6);
  EXPECT_NEAR(around.size.x, 1.6, 1e-6);
  EXPECT_NEAR(around.size.y, 0.4, 1e-6);
  const std::vector<Sighting> people = people_in(picture_of({around}), "person", kSame);  // and back again
  ASSERT_EQ(people.size(), 1U);
  for (const Point& p : person.inverse() * people[0].points) {
    EXPECT_LT(std::abs(p.x()), 0.8 + 1e-6);
    EXPECT_LT(std::abs(p.y()), 0.2 + 1e-6);
  }

  // hardly anything of them is visible
  const std::vector<Sighting> one = people_in(picture_of({box_around({{2.0, 1.0}})}), "person", kSame);
  ASSERT_EQ(one.size(), 1U);
  ASSERT_EQ(one[0].points.size(), 1U);
  EXPECT_LT((one[0].points[0] - Point(2.0, 1.0)).norm(), 1e-6);
}

TEST(Detections, ACloudBecomesPointsOnTheFloor) {
  const std::vector<tf2::Vector3> seen = {{2.01, 1.01, 0.1}, {2.02, 1.02, 0.7}, {3.01, 1.01, 0.1}};
  sensor_msgs::msg::PointCloud2 cloud = cloud_of(kHeader, std::vector<Point>(4, Point(kNothing, kNothing)));
  sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
  for (const tf2::Vector3& p : seen) {  // the last one stays as it is: there the camera has seen nothing
    const tf2::Vector3 there = kCamera.inverse() * p;
    *x = static_cast<float>(there.x());
    *y = static_cast<float>(there.y());
    *z = static_cast<float>(there.z());
    ++x, ++y, ++z;
  }
  const std::vector<Point> points = obstacles_in(cloud, kCamera);
  ASSERT_EQ(points.size(), 2U);  // one for the two that are above each other
  EXPECT_LT((points[0] - Point(2.01, 1.01)).norm(), 1e-5);
  EXPECT_LT((points[1] - Point(3.01, 1.01)).norm(), 1e-5);
}

TEST(Detections, ACloudMayBeEmptyButNotWithoutXYZ) {
  EXPECT_TRUE(obstacles_in(sensor_msgs::msg::PointCloud2(), kSame).empty());
  EXPECT_TRUE(obstacles_in(cloud_of(kHeader, {}), kSame).empty());
  sensor_msgs::msg::PointCloud2 cloud = cloud_of(kHeader, {{1.0, 2.0}});
  EXPECT_EQ(obstacles_in(cloud, kSame).size(), 1U);
  cloud.fields.pop_back();
  EXPECT_THROW(obstacles_in(cloud, kSame), std::runtime_error);
}
