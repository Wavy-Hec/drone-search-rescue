#include "film.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "explorer/pilot.hpp"

namespace explorer {

void write_moment(const std::string& folder, const Moment& moment) {
  std::ostringstream name;
  name << folder << '/' << std::setw(6) << std::setfill('0') << std::lround(moment.time);
  const GridMap map = coarser(grid_map(moment.map), 1);
  std::ofstream image(name.str() + ".pgm", std::ios::binary);
  image << "P5\n" << map.width << ' ' << map.height << "\n255\n";
  for (int y = map.height - 1; y >= 0; --y) {  // an image begins at the top
    for (int x = 0; x < map.width; ++x) {
      const int cell = y * map.width + x, there = moment.searched.map.cell_at(map.centre_of(cell));
      const bool searched = there < 0 || !moment.searched.map.unknown(there);
      image.put(static_cast<char>(map.unknown(cell) ? 205 : !map.free(cell) ? 0 : searched ? 254 : 230));
    }
  }

  std::ofstream text(name.str() + ".txt");
  const auto line = [&](const char* what, const std::vector<Point>& points) {
    text << what;
    for (const Point& p : points) text << ' ' << p.x() << ' ' << p.y();
    text << '\n';
  };
  line("corner", {map.origin});
  line("robot", {{moment.robot.x, moment.robot.y}, moment.robot * Point(1.0, 0.0)});
  line("hits", moment.hits);
  std::vector<Point> way;
  for (const Pose& pose : moment.way) way.emplace_back(pose.x, pose.y);
  line("way", way);
  line("plan", moment.plan.way);
  for (const std::vector<Point>& frontier : moment.plan.frontiers) line("frontier", frontier);
  for (const Person& person : moment.searched.people) line(person.sure() ? "person" : "maybe", {person.place});
  if (!image || !text) throw std::runtime_error("cannot write to " + folder);
}

}  // namespace explorer
