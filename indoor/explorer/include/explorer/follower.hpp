// How does the robot drive along a way?
#pragma once

#include <vector>

#include "explorer/body.hpp"

namespace explorer {

/// Drives the robot along a way, by trajectory rollout.
///
/// The robot tries out about 40 commands in its head, and looks where each would bring it in a second. Those on which
/// its body would hit something are out. Of the others it takes the one that brings it nearest to a point a little
/// ahead on the way, and turned towards it. So it turns on the spot where there is room, and backs out where there is
/// not. At the end of the way it looks around. The dynamic window approach (Fox, Burgard and Thrun, 1997) is the same,
/// but tries only the speeds that the robot can reach in time. This one does not know how fast the robot is.
///
/// In a tight place a second is not enough: every single movement leads to a wall, or the robot goes to and fro. Then
/// it searches for a whole way out, see way_out(), and follows that, unless something gets in the way or it does not
/// get on.
class Follower {
 public:
  explicit Follower(const Body& body = {}) : body_(body) {}

  /// The next command. `way` and `robot` are on the map, and `hits` is what the laser sees now, seen from `robot`. The
  /// map is up to a second old, and somebody may have stepped in front of the robot since.
  ///
  /// A laser that turns sees a wall bent while the robot moves: by up to 5 cm at 0.5 m/s and ten turns a second, as
  /// much as the gap the robot keeps. TurningLaserSlam::scan() has it straightened.
  ///
  /// `remembered` is what the camera has seen, but does not see any more. The robot does not walk there, but it may
  /// turn round beside it, although it can touch it then. Turning shows what else is there, and backing out does not.
  Command steer(const std::vector<Point>& way, const Pose& robot, const std::vector<Point>& hits,
                const std::vector<Point>& remembered = {});

 private:
  /// The next command on the way out. To stand, if it is at its end or if something is in the way.
  Command get_out(const Pose& robot, const std::vector<Point>& hits);

  Body body_;
  std::vector<Pose> way_out_;  ///< on the map, the next pose at the back
  Pose spot_;                  ///< the robot has not left this place
  int stays_ = 0;              ///< for this many scans
};

}  // namespace explorer
