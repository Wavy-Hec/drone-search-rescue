// The camera the robot looks for people with, and where it has looked.
#pragma once

#include <cmath>
#include <vector>

#include "explorer/grid_map.hpp"

namespace explorer {

struct Camera {
  Pose mount{0.4, 0.0, 0.0};  ///< where it sits on the robot, and which way it looks. It is tilted down a little
  double wide = 1.52;         ///< the angle it sees [rad]
  double near = 0.8;          ///< of what lies nearer on the floor it sees only a part [m]
  double far = 6.0;           ///< people farther away are too small [m]
  double well = 2.0;          ///< up to here its detector finds somebody who lies on the floor
  double often = 0.85;        ///< so often, and from there on less and less

  /// The chance that the detector finds a person at this distance [m], in one picture.
  double finds(double distance) const;
  /// Whether a place would be in the picture, if nothing was in between. `eye` is where the camera is.
  bool sees(const Pose& eye, const Point& place) const;
};

/// Pictures of something from about the same side and distance look the same, and the detector makes the same mistakes
/// in them. So they count as one view. Another one is so much farther round [rad], or so many times as far away.
constexpr double kOtherSide = M_PI / 6.0, kOtherDistance = 1.6;

/// For every cell the chance that a person who lies there has been missed so far: 1 where the camera has never looked,
/// and less with every view. `eyes` is where the camera has been. It does not see through walls, nor through cells
/// that nobody knows.
std::vector<double> missed(const GridMap& map, const std::vector<Pose>& eyes, const Camera& camera);

/// For every cell, how many of these looks show it, from at most `far` metres.
std::vector<int> times_seen(const GridMap& map, const std::vector<Pose>& eyes, const Camera& camera, double far);

/// From here on what a camera says about depth is not exact enough for obstacles [m].
constexpr double kDepth = 3.0;

/// Whether a picture shows most of a body, which is given by points all over it. `eye` is where the camera is.
bool shows_most(const std::vector<Point>& body, const Pose& eye, const GridMap& map, const Camera& camera);

}  // namespace explorer
