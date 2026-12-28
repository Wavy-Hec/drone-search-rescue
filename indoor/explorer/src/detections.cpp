#include "detections.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <set>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <utility>

namespace explorer {
namespace {

/// Points as they lie on the floor plan. One of them is enough for every small piece of it.
struct PointsOnFloor {
  std::vector<Point> points;
  std::set<std::pair<double, double>> cells;

  void add(const tf2::Vector3& p) {
    constexpr double kCell = 0.05;  // [m]
    if (!std::isfinite(p.x() + p.y())) return;
    if (cells.insert({std::floor(p.x() / kCell), std::floor(p.y() / kCell)}).second) points.emplace_back(p.x(), p.y());
  }
};

/// Points all over a box. None if there cannot be such a box.
std::vector<Point> points_in(const vision_msgs::msg::BoundingBox3D& box, const tf2::Transform& to_robot) {
  constexpr double kStep = 0.07;    // no farther apart, then one falls into every cell of 10 cm of the map [m]
  constexpr double kLargest = 5.0;  // nobody is as large as this [m]
  tf2::Transform centre;
  tf2::Vector3 size;
  tf2::fromMsg(box.center, centre);
  tf2::fromMsg(box.size, size);
  if (!(size.length() < kLargest)) return {};  // also drops NaN
  const auto steps = [](double length) { return std::max(1, static_cast<int>(std::ceil(length / kStep))); };
  const int along = steps(size.x()), across = steps(size.y()), up = steps(size.z());
  PointsOnFloor floor;
  for (int i = 0; i <= along; ++i) {
    for (int j = 0; j <= across; ++j) {
      for (int k = 0; k <= up; ++k) {
        const tf2::Vector3 share(1.0 * i / along - 0.5, 1.0 * j / across - 0.5, 1.0 * k / up - 0.5);
        floor.add(to_robot * (centre * (share * size)));
      }
    }
  }
  return floor.points;
}

}  // namespace

std::vector<Sighting> people_in(const vision_msgs::msg::Detection3DArray& picture, const std::string& person,
                                const tf2::Transform& to_robot) {
  std::vector<Sighting> people;
  for (const vision_msgs::msg::Detection3D& found : picture.detections) {
    double score = 0.0;
    for (const vision_msgs::msg::ObjectHypothesisWithPose& result : found.results) {
      if (result.hypothesis.class_id == person) score = std::max(score, result.hypothesis.score);
    }
    if (score == 0.0) continue;
    const std::vector<Point> points = points_in(found.bbox, to_robot);
    if (!points.empty()) people.push_back({score, points});
  }
  return people;
}

std::vector<Point> obstacles_in(const sensor_msgs::msg::PointCloud2& cloud, const tf2::Transform& to_robot) {
  if (cloud.data.empty()) return {};
  PointsOnFloor floor;
  sensor_msgs::PointCloud2ConstIterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
  for (; x != x.end(); ++x, ++y, ++z) floor.add(to_robot * tf2::Vector3(*x, *y, *z));
  return floor.points;
}

vision_msgs::msg::Detection3D detection(const std_msgs::msg::Header& header, const std::string& what, double score,
                                        const vision_msgs::msg::BoundingBox3D& box) {
  vision_msgs::msg::Detection3D found;
  found.header = header;
  found.results.resize(1);
  found.results[0].hypothesis.class_id = what;
  found.results[0].hypothesis.score = score;
  found.results[0].pose.pose = box.center;
  found.bbox = box;
  return found;
}

vision_msgs::msg::BoundingBox3D box_around(const std::vector<Point>& points) {
  constexpr double kHeight = 0.3;  // about that of somebody who lies there. The points do not say [m]
  Point middle = Point::Zero();
  for (const Point& p : points) middle += p / static_cast<double>(points.size());
  Eigen::Matrix2d spread = Eigen::Matrix2d::Zero();
  for (const Point& p : points) spread += (p - middle) * (p - middle).transpose();
  const Pose axes{middle.x(), middle.y(), 0.5 * std::atan2(2.0 * spread(0, 1), spread(0, 0) - spread(1, 1))};
  Point low = Point::Zero(), high = Point::Zero();
  for (const Point& p : axes.inverse() * points) {
    low = low.cwiseMin(p);
    high = high.cwiseMax(p);
  }

  const Point centre = axes * Point(0.5 * (low + high));
  vision_msgs::msg::BoundingBox3D box;
  box.center.position.x = centre.x();
  box.center.position.y = centre.y();
  box.center.position.z = 0.5 * kHeight;
  box.center.orientation.z = std::sin(0.5 * axes.yaw);
  box.center.orientation.w = std::cos(0.5 * axes.yaw);
  box.size.x = high.x() - low.x();
  box.size.y = high.y() - low.y();
  box.size.z = kHeight;
  return box;
}

sensor_msgs::msg::PointCloud2 cloud_of(const std_msgs::msg::Header& header, const std::vector<Point>& points) {
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header = header;
  sensor_msgs::PointCloud2Modifier modifier(cloud);
  modifier.setPointCloud2FieldsByString(1, "xyz");
  modifier.resize(points.size());
  if (points.empty()) return cloud;
  sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
  for (const Point& p : points) {
    *x = static_cast<float>(p.x());
    *y = static_cast<float>(p.y());
    *z = 0.0F;
    ++x, ++y, ++z;
  }
  return cloud;
}

}  // namespace explorer
