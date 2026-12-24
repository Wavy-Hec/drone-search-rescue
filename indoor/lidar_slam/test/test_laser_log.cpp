#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

#include "laser_log.hpp"

using lidar_slam::LaserLog;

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

TEST(LaserLog, RefusesWhatIsNotALog) {
  EXPECT_THROW(LaserLog("no/such/file.log"), std::runtime_error);
  EXPECT_THROW(LaserLog(log_with("-3.14 0.5 0.1 8.0 0.12 0.0\n")), std::runtime_error);  // without the time step
}
