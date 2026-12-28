// From the messages of a detector and of a depth camera to what the navigator needs, and back.
#pragma once

#include <tf2/LinearMath/Transform.h>

#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/header.hpp>
#include <string>
#include <vector>
#include <vision_msgs/msg/detection3_d_array.hpp>

#include "explorer/people.hpp"

namespace explorer {

/// Everybody in a picture who may belong to the class `person`: points all over their boxes, as they lie on the floor
/// plan. `to_robot` leads from the frame of the picture to that of the robot.
std::vector<Sighting> people_in(const vision_msgs::msg::Detection3DArray& picture, const std::string& person,
                                const tf2::Transform& to_robot);
/// The points of a cloud, as they lie on the floor plan. Throws std::runtime_error if it has no x, y and z.
std::vector<Point> obstacles_in(const sensor_msgs::msg::PointCloud2& cloud, const tf2::Transform& to_robot);

vision_msgs::msg::Detection3D detection(const std_msgs::msg::Header& header, const std::string& what, double score,
                                        const vision_msgs::msg::BoundingBox3D& box);
/// A box around points on the floor, along their principal axes.
vision_msgs::msg::BoundingBox3D box_around(const std::vector<Point>& points);
sensor_msgs::msg::PointCloud2 cloud_of(const std_msgs::msg::Header& header, const std::vector<Point>& points);

}  // namespace explorer
