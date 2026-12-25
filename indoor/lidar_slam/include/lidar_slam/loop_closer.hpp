// Has the robot been here before?
#pragma once

#include <optional>
#include <vector>

#include "lidar_slam/keyframe.hpp"
#include "lidar_slam/pose_graph.hpp"

namespace lidar_slam {

/// Recognises places the robot comes back to after a long way.
///
/// On a long way the small errors of all the steps add up. When the robot is back, it thinks that it is, say, half a
/// metre beside the place it knows, and would draw the same walls a second time. So once a metre this
///
/// 1. takes the old keyframe that is nearest to the last one. Old means: more than `recent` metres of driving ago.
/// 2. draws a small map from the scans around that old one, and searches where the last scan fits on it.
/// 3. believes the result only if three quarters of the scan lie on the old walls, if they do so at no other place near
///    by, if the robot can be that far off after the way it has driven since then, and if the next two scans say the
///    same. A mistake here bends the whole map, and there will be other chances.
///
/// A robot that is off by more than 1.5 m does not find its place again. Where all rooms look alike, it can even take
/// one for another then.
class LoopCloser {
 public:
  /// `resolution` of the small maps, and their `reach`, see draw_map().
  LoopCloser(double recent, double resolution, double reach)
      : recent_(recent), resolution_(resolution), reach_(reach) {}

  /// Take in the last keyframe. When the robot has recognised a place, returns how it lies to it: three links from old
  /// keyframes to the last three. Most of the time none.
  std::vector<Link> look(const std::vector<Keyframe>& keyframes);

 private:
  /// Where does the last keyframe lie, seen from an old one near it? Empty if there is none, or if it does not fit.
  std::optional<Link> recognise(const std::vector<Keyframe>& keyframes) const;

  double recent_, resolution_, reach_;
  double next_look_ = 0.0;      ///< not before the robot has driven this far [m]
  std::vector<Link> agreeing_;  ///< the last matches that say the same, fewer than it takes
  Pose correction_;             ///< what they say: this times where the robot thinks it is, is where it really is
};

}  // namespace lidar_slam
