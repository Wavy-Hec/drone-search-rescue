// Everything that comes after the SLAM: where to go next, and how to get there.
#pragma once

#include <optional>
#include <vector>

#include "explorer/camera.hpp"
#include "explorer/explorer.hpp"
#include "explorer/follower.hpp"
#include "explorer/grid_map.hpp"
#include "explorer/people.hpp"
#include "explorer/search.hpp"

namespace explorer {

struct NavigatorConfig {
  ExplorerConfig explorer;
  Body body;
  std::optional<Camera> camera;  ///< with one it looks for people, too, and goes only where the camera has looked
};

/// Explores a building with the map and the pose of any SLAM: the explorer plans, and the follower steers along the
/// way. For robots without ROS there is Pilot, for the others ExplorerNode.
class Navigator {
 public:
  explicit Navigator(const NavigatorConfig& config = {});

  /// Call this about once a second, with the newest map, and `time` [s]. `path` and `pictures` are for the camera: see
  /// search().
  void make_plan(const GridMap& map, const Pose& robot, double time, const std::vector<Pose>& path = {},
                 const std::vector<Picture>& pictures = {});

  /// The camera has just seen this, with the robot here. What lies on the floor is in the way at once, not only after
  /// the next plan. Not what the detector takes for a person: that may be a part of the wall beside a door.
  void notice(const Shot& shot, const Pose& robot, double time);

  /// The next command. `hits` is what the laser sees now, seen from `robot`, which is on the map.
  Command steer(const Pose& robot, std::vector<Point> hits, double time);

  const Explorer::Plan& plan() const { return plan_; }
  /// What the pictures have shown until the last plan. Empty without a camera.
  const Searched& searched() const { return searched_; }
  /// Nothing is left that the robot can get to, and it is back at the start.
  bool finished() const { return plan_.finished(); }

 private:
  struct Noticed {
    double time;                ///< [s]
    std::vector<Point> points;  ///< on the map
  };

  double cell_;  ///< see ExplorerConfig
  Explorer explorer_;
  Follower follower_;
  std::optional<Camera> camera_;
  Explorer::Plan plan_;
  Searched searched_;
  std::vector<Noticed> noticed_;
};

}  // namespace explorer
