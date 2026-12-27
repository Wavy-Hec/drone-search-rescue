// The simulated robot, the SLAM and the explorer together: a robot that explores a building on its own.
#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

#include "explorer/people.hpp"
#include "film.hpp"
#include "simulated_camera.hpp"
#include "simulated_robot.hpp"

namespace explorer {

struct Task {
  Floor floor;
  Pose start;
  unsigned seed = 0;     ///< of the errors of its sensors
  double most = 1800.0;  ///< the robot stops after this time at the latest [s]
  /// Who is on the floor. With this the robot has a camera and looks for people, also if there is nobody.
  std::optional<std::vector<Somebody>> people = std::nullopt;
  DetectorConfig detector = {};
};

struct Exploration {
  bool finished = false;       ///< nothing was left that the robot could get to, and it is back at the start
  double explored = 0.0;       ///< share of the floor the robot could get to that is on its map
  double time = 0.0;           ///< [s]
  double driven = 0.0;         ///< [m]
  int bumps = 0;               ///< into walls
  std::size_t given_up = 0;    ///< places the robot did not get to
  std::vector<Person> found;   ///< the people it is sure about, on the floor plan
  int steps_on_people = 0;     ///< how often it has run into somebody
  std::vector<char> in_reach;  ///< for each of the people, whether it can see them from near by, from where it can go
  std::vector<Pose> really;    ///< where the robot was, at the beginning of every step
  std::vector<Pose> thought;   ///< where the SLAM saw it then
};

/// Let the robot explore a floor. It knows only what its sensors say: it drives on the map of the SLAM, by the pose of
/// the SLAM. `watch` is called at every new plan.
Exploration explore(const Task& task, const std::function<void(const Moment&)>& watch = {});

}  // namespace explorer
