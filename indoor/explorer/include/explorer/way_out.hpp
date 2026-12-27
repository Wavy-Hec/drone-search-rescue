// How does the body of the robot get out of a tight place?
#pragma once

#include <vector>

#include "explorer/body.hpp"

namespace explorer {

constexpr double kSlowly = 0.4;  ///< on a way out the robot moves at this share of its top speeds

/// The poses that lead to `goal`, where every one is a small movement after the one before. All of it is seen from the
/// robot, as `hits` are, what the laser sees. The robot may arrive in any direction. If it cannot get there, they lead
/// to where the body has more room. Empty if there is no such place either.
///
/// It is a search over places and directions, as one parks a car: A* with the outline of the body, and with small
/// movements ahead, back, round and, if the robot has legs, to the side.
std::vector<Pose> way_out(const std::vector<Point>& hits, const Point& goal, const Body& body);

}  // namespace explorer
