#include <gtest/gtest.h>

#include "lidar_slam/geometry.hpp"

using lidar_slam::Point;
using lidar_slam::Pose;
using lidar_slam::wrap_angle;

TEST(Geometry, AnglesStayWithinHalfATurn) {
  EXPECT_NEAR(wrap_angle(3.0 * M_PI / 2.0), -M_PI / 2.0, 1e-12);
  EXPECT_NEAR(wrap_angle(-5.0 * M_PI + 0.1), -M_PI + 0.1, 1e-12);
  EXPECT_NEAR(wrap_angle(0.3), 0.3, 1e-12);
}

TEST(Geometry, APoseMovesAPointFromTheRobotToTheMap) {
  const Pose robot{2.0, 1.0, M_PI / 2.0};   // facing +y
  const Point p = robot * Point(3.0, 0.5);  // 3 m ahead, half a metre to the left
  EXPECT_NEAR(p.x(), 1.5, 1e-12);
  EXPECT_NEAR(p.y(), 4.0, 1e-12);
}

TEST(Geometry, MovingManyPointsIsTheSameAsMovingEach) {
  const Pose robot{2.0, 1.0, 0.7};
  const std::vector<Point> points{{3.0, 0.5}, {-1.0, 2.0}, {0.0, 0.0}};
  const std::vector<Point> moved = robot * points;
  ASSERT_EQ(moved.size(), points.size());
  for (std::size_t i = 0; i < points.size(); ++i) EXPECT_EQ(moved[i], robot * points[i]);
}

TEST(Geometry, ChainingPosesIsTheSameAsMovingPointsTwice) {
  const Pose a{1.0, -2.0, 0.7}, b{0.4, 3.0, -2.9};
  const Point p(0.3, -1.1);
  EXPECT_TRUE(((a * b) * p).isApprox(a * (b * p), 1e-12));
}

TEST(Geometry, APoseTimesItsInverseIsNoMotion) {
  const Pose a{1.0, -2.0, 2.5};
  for (const Pose& none : {a * a.inverse(), a.inverse() * a}) {
    EXPECT_NEAR(none.x, 0.0, 1e-12);
    EXPECT_NEAR(none.y, 0.0, 1e-12);
    EXPECT_NEAR(none.yaw, 0.0, 1e-12);
  }
}
