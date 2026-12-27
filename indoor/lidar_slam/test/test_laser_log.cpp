#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "lidar_slam/laser_log.hpp"

using lidar_slam::LaserLog;
using lidar_slam::Point;
using lidar_slam::Pose;
using lidar_slam::Scan;

namespace {

/// Writes `text` to a file of the running test and gives its path.
std::string log_with(const std::string& text) {
  const std::string path =
      ::testing::TempDir() + ::testing::UnitTest::GetInstance()->current_test_info()->name() + ".log";
  std::ofstream(path) << text;
  return path;
}

}  // namespace

TEST(LaserLog, ReadsTheLaserAndEveryScan) {
  LaserLog log(log_with("-3.14 0.5 0.1 8.0 0.12 0.03 0.00025\n0.0 1.0 2.0 3.0 4.5 inf 0.7\n0.1 1.5 2.5 -3.0 1 2 3\n"));
  EXPECT_DOUBLE_EQ(log.angle_min, -3.14);
  EXPECT_DOUBLE_EQ(log.angle_step, 0.5);
  EXPECT_DOUBLE_EQ(log.range_min, 0.1);
  EXPECT_DOUBLE_EQ(log.range_max, 8.0);
  EXPECT_DOUBLE_EQ(log.sensor.x(), 0.12);
  EXPECT_DOUBLE_EQ(log.sensor.y(), 0.03);
  EXPECT_DOUBLE_EQ(log.time_step, 0.00025);

  LaserLog::Record record;
  ASSERT_TRUE(log.next(record));
  EXPECT_DOUBLE_EQ(record.odometry.yaw, 3.0);
  ASSERT_EQ(record.ranges.size(), 3U);
  EXPECT_DOUBLE_EQ(record.ranges[0], 4.5);
  EXPECT_TRUE(std::isinf(record.ranges[1]));  // a ray that met nothing
  ASSERT_TRUE(log.next(record));
  EXPECT_DOUBLE_EQ(record.time, 0.1);
  EXPECT_DOUBLE_EQ(record.odometry.x, 1.5);
  EXPECT_DOUBLE_EQ(record.odometry.y, 2.5);
  EXPECT_EQ(record.ranges.size(), 3U);  // not added to those of the first scan
  EXPECT_FALSE(log.next(record));
}

TEST(LaserLog, KeepsNotesAboutAScan) {
  LaserLog log(log_with("0 1 0.1 8 0 0 0\npicture\nperson 1.5 2\n0.0 1 2 3 4 5\n0.1 1 2 3 4 5\npicture\n"));
  LaserLog::Record record;
  ASSERT_TRUE(log.next(record));
  EXPECT_EQ(record.notes, (std::vector<std::string>{"picture", "person 1.5 2"}));
  EXPECT_EQ(record.ranges.size(), 2U);
  ASSERT_TRUE(log.next(record));
  EXPECT_TRUE(record.notes.empty());
  EXPECT_FALSE(log.next(record));  // a note without a scan
}

TEST(LaserLog, GivesEveryHitItsPlaceAndItsTime) {
  // four rays, a quarter of a turn apart: one hits, one meets nothing, one is out of range, one hits
  LaserLog log(log_with("0.0 1.5707963267948966 0.1 8.0 0.12 0.03 0.02\n0.0 1.0 2.0 3.0 2.0 inf 9.0 1.0\n"));
  LaserLog::Record record;
  ASSERT_TRUE(log.next(record));
  const Scan scan = log.scan_of(record);
  EXPECT_TRUE(scan.sensor.isApprox(log.sensor));
  ASSERT_EQ(scan.hits.size(), 2U);
  EXPECT_TRUE(scan.hits[0].isApprox(Point(2.12, 0.03), 1e-9));
  EXPECT_TRUE(scan.hits[1].isApprox(Point(0.12, -0.97), 1e-9));
  EXPECT_EQ(scan.when, std::vector<double>({0.0, 1.0}));
}

TEST(LaserLog, KnowsTheOdometryAtTheLastRay) {
  LaserLog log(log_with("0.0 1.0 0.1 8.0 0.0 0.0 0.02\n"));  // four rays take 0.06 s
  LaserLog::Record scan, next;
  scan.ranges.assign(4, 1.0);
  scan.odometry = {2.0, 3.0, M_PI / 2.0};
  next.time = 0.1;
  next.odometry = scan.odometry * Pose{1.0, 0.0, 0.5};
  const Pose after = log.odometry_after(scan, next);  // 0.06 of 0.1 s later
  EXPECT_NEAR(after.x, 2.0, 1e-9);
  EXPECT_NEAR(after.y, 3.6, 1e-9);
  EXPECT_NEAR(after.yaw, M_PI / 2.0 + 0.3, 1e-9);

  next.time = 0.01;  // earlier than the scan can be complete: so this time or the time step is wrong
  EXPECT_NEAR(log.odometry_after(scan, next).y, next.odometry.y, 1e-9);
  for (const double odd : {0.0, -5.0}) {  // two scans at the same time, or a clock that was set back
    next.time = odd;
    EXPECT_EQ(log.odometry_after(scan, next).y, scan.odometry.y);
  }
  next.time = 0.1;
  log.time_step = 0.0;  // a laser that measures all rays at once
  EXPECT_EQ(log.odometry_after(scan, next).y, scan.odometry.y);
}

TEST(LaserLog, RefusesWhatIsNotALog) {
  EXPECT_THROW(LaserLog("no/such/file.log"), std::runtime_error);
  EXPECT_THROW(LaserLog(log_with("-3.14 0.5 0.1 8.0 0.12 0.0\n")), std::runtime_error);  // without the time step
}
