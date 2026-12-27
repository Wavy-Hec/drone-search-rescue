// How does the robot drive along a way?
#pragma once

#include <vector>

#include "explorer/body.hpp"

namespace explorer {

/// Drives the robot along a way: a small version of the dynamic window approach (Fox, Burgard and Thrun, 1997).
///
/// The robot tries out about 40 commands in its head, and looks where each would bring it in a second. Those on which
/// its body would hit something are out. Of the others it takes the one that brings it nearest to a point a little
/// ahead on the way, and turned towards it. So it turns on the spot where there is room, and backs out where there is
/// not. At the end of the way it looks around.
///
/// In a tight place a second is not enough: every single movement leads to a wall, or the robot goes to and fro. Then
/// it searches for a whole way out, see way_out(), and follows that to its end.
class Follower {
 public:
  explicit Follower(const Body& body = {}) : body_(body) {}

  /// The next command. `hits` is what the laser sees now, in the robot's frame. The map is up to a second old, and
  /// somebody may have stepped in front of the robot since.
  Command steer(const std::vector<Point>& way, const Pose& robot, const std::vector<Point>& hits);

 private:
  /// The next command on the way out. To stand, if it is at its end or if something is in the way.
  Command get_out(const Pose& robot, const std::vector<Point>& hits);

  Body body_;
  std::vector<Pose> way_out_;  ///< on the map, the next pose at the back
  Pose spot_;                  ///< the robot has not left this place
  int stays_ = 0;              ///< for so many scans
};

}  // namespace explorer
