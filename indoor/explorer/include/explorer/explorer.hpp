// Where should the robot drive next, to see more of the building?
#pragma once

#include <optional>
#include <vector>

#include "explorer/frontiers.hpp"
#include "explorer/grid_map.hpp"
#include "explorer/ways.hpp"

namespace explorer {

struct ExplorerConfig {
  double cell = 0.1;  ///< it plans on cells of this size, see coarser() [m]
  /// The robot fits where the walls are farther than this from its middle [m]. That should be at least 0.06 m more than
  /// to its sides, because it keeps 0.05 m away from everything.
  double narrow = 0.35;
  double room = 1.2;            ///< but it keeps this far from them where it can
  double least_frontier = 0.5;  ///< shorter ones are not worth a trip [m]
  double nearer_by = 1.0;       ///< the robot leaves its frontier only for one to which the way costs this much less
  double patience = 15.0;       ///< it tries something else after this time without getting on [s]
};

/// Sends the robot to the nearest place where the map ends, again and again, until there is none left. Then back to
/// where it started.
///
/// It plans anew every time, because the map changes while the robot drives: it grows, and it moves when the SLAM
/// closes a loop. But it keeps its target. A frontier recedes while the robot looks at it, so its way gets longer, and
/// without `nearer_by` the robot would turn round again and again for another one that is nearer by a hair.
///
/// When the robot does not get on, neither nearer to a target nor to see anything new, it gives something up. If there
/// is a tight place just ahead of it, that is closed from now on, and it looks for another way. Else it leaves the
/// target.
class Explorer {
 public:
  struct Plan {
    std::vector<Point> way;  ///< from the robot to its target. Empty if there is nowhere to go
    double cost = 0.0;       ///< of the way, see Ways
    bool explored = false;   ///< no frontier is left that it can get to: the way leads home
    bool wanted = false;     ///< it leads to a place in `wanted`

    bool finished() const { return explored && way.empty(); }  ///< nothing is left, and the robot is back at the start
    std::vector<std::vector<Point>> frontiers;  ///< all it can get to, and the one it drives to first. Also `wanted`
    std::vector<Point> given_up;                ///< targets it has left, and tight places it has closed
  };

  explicit Explorer(const ExplorerConfig& config = {}) : config_(config) {}

  /// Call this about once a second, with the newest map, where the robot is on it, and the time [s]. To the places in
  /// `wanted` it goes as to the frontiers.
  Plan plan(const GridMap& map, const Pose& robot, double time, const std::vector<Point>& wanted = {});

 private:
  /// The way to the nearest frontier, or home. The map has a wall where a place is closed.
  Plan next_plan(const GridMap& map, const Point& here, const std::vector<Point>& wanted) const;
  /// Put the places in `wanted` that the robot can get to among the frontiers.
  void add_wanted(std::vector<Frontier>& frontiers, const GridMap& map, const Ways& ways,
                  const std::vector<Point>& wanted) const;
  /// The frontier the robot was driving to. After all there are if it is gone.
  std::size_t find_target(const GridMap& map, const std::vector<Frontier>& frontiers) const;
  /// Whether the robot has got nearer to a target than before, or has seen something new, in the last seconds.
  bool gets_on(const Plan& plan, std::size_t known, double time);
  /// Close a tight place just ahead on the way, or leave the target.
  void give_up(const Plan& plan, const GridMap& map, double time);

  ExplorerConfig config_;
  std::optional<Point> start_;
  std::optional<Point> target_;
  std::vector<Point> given_up_, closed_;  ///< frontiers, and tight places
  std::vector<Point> refused_;            ///< wanted places it did not get to
  /// A place the robot was driving to since it last saw something new.
  struct Target {
    Point place;
    double nearest;  ///< the least that the way there has cost
  };
  std::vector<Target> targets_;
  double got_on_at_ = 0.0;  ///< the last time the robot came nearer to a target than before, or saw something new [s]
  std::size_t known_ = 0;   ///< the number of cells that were known then
};

}  // namespace explorer
