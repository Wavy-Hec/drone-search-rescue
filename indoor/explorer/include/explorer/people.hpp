// Whom has the camera seen, and where are they?
#pragma once

#include <vector>

#include "explorer/camera.hpp"
#include "explorer/grid_map.hpp"

namespace explorer {

constexpr double kKeepAway = 0.2;  ///< the robot has to keep this far away from people [m]

/// A point of somebody, as the robot sees it, moved so much towards the robot. If the robot keeps away from this one,
/// it keeps that far away from them.
inline Point nearer(const Point& p) { return p - kKeepAway * p.normalized(); }

/// What the detector took for a person in one picture.
struct Sighting {
  double score = 0.0;  ///< how sure it is, from 0 to 1
  /// Some points of all that is visible of the person, as they lie on the floor plan, in the robot's frame. They come
  /// from a camera that measures depth. Without any nobody knows where the person is, and the sighting does not count.
  std::vector<Point> points;
};

/// All that one picture shows.
struct Shot {
  std::vector<Sighting> people;  ///< whom the detector has found
  /// Points of everything that stands or lies on the floor, in the robot's frame. A camera that measures depth sees
  /// that something is there also when the detector does not know what it is, and when the laser looks over it.
  std::vector<Point> obstacles;
};

/// Where the detector has found people in one picture.
struct Look {
  Pose robot;  ///< where the robot was, on the map
  std::vector<Sighting> seen;
};

/// From where the camera sees somebody.
struct View {
  double side = 0.0;      ///< the direction from them to the camera [rad]
  double distance = 1.0;  ///< [m]

  /// Whether both show the same, see kOtherSide. With a `margin` above 1 others have to be that many times as far off.
  bool like(const View& other, double margin = 1.0) const;
};

struct Person {
  Point place = Point::Zero();  ///< their middle, on the map
  std::vector<Point> covers;    ///< the middles of the cells they lie on
  /// How much speaks for a person, and against it if it is below 0. All views add to it, as in the cells of a map. But
  /// it is no exact chance: one view alone never makes the robot sure, two good ones do.
  double evidence = 0.0;
  std::vector<View> views;  ///< all that showed most of them

  bool sure() const { return evidence > 6.0; }
};

/// Put the sightings of all looks together: which ones show the same person? Those who are more likely a person than
/// not, in the order in which they were seen. And those of whom no picture shows enough to tell: their evidence is 0.
///
/// The detector misses people, and sometimes takes a heap of boards for one. So every look at a place is evidence: for
/// a person if the detector finds one there and is sure of it, against it if it does not, although it could. But many
/// looks from the same side show the same picture and make the same mistake. So together they count as one, and the
/// robot has to see a person from another side or another distance to be sure.
std::vector<Person> find_people(const GridMap& map, const std::vector<Look>& looks, const Camera& camera);

}  // namespace explorer
