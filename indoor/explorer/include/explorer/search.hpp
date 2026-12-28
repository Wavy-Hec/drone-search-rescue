// What does the robot know about the building after all its pictures, and about the people in it?
#pragma once

#include <cstddef>
#include <vector>

#include "explorer/camera.hpp"
#include "explorer/grid_map.hpp"
#include "explorer/people.hpp"

namespace explorer {

/// A picture the detector has looked at, also if it shows nobody.
struct Picture {
  std::size_t scan = 0;  ///< it was taken after this scan of the SLAM,
  Pose since;            ///< and this far had the robot moved since then
  Shot shot;
};

struct Searched {
  GridMap map;                 ///< for the explorer, see search()
  std::vector<Person> people;  ///< those it is sure about, and those who may be there, see Person::sure()
  /// What the robot must not run into although its laser may not see it: people, and whatever else lies on the floor.
  std::vector<Point> obstacles;
  /// Where the robot can stand to look again: at people it is not sure about, and at places where no picture shows
  /// enough to tell. Those places are not in `people`, not even when there is nowhere to look from.
  std::vector<Point> look_from;
};

/// Makes a map for the explorer from that of the SLAM: free is only where the camera has looked so well that it has
/// hardly missed anybody. Everything else counts as unknown. So the explorer, which goes where its map ends, goes on
/// until every corner is searched, and its ways never lead where nobody has looked.
///
/// A person is a wall on it, and so is everything else that several pictures show on the floor. The laser looks over
/// somebody who lies there, and nobody should depend on a detector that finds most people, but not all. But what it
/// takes for a person in a single picture is no wall. That may be a mistake, and it may be in the only door.
///
/// All this is worked out anew every time, from every picture and from `path`: where the robot was at every scan, as
/// the SLAM knows it now. When that closes a loop, the people move along with the map.
Searched search(const GridMap& map, const std::vector<Pose>& path, const std::vector<Picture>& pictures,
                const Camera& camera);

}  // namespace explorer
