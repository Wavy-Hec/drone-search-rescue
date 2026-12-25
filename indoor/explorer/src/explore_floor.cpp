// Let the simulated robot explore a floor plan on its own, and say how well it did.
//
//   explore_floor FLOOR.pgm [--start X Y] [--seed N] [--minutes M] [--film FOLDER]
//
// FLOOR.pgm: a grey image with a pixel for every 10 cm, dark is a wall. indoor/scripts/make_floor.py makes some. The
// robot starts at X Y [m] from the lower left corner. --seed: the errors of its laser and its odometry.
//
// --film writes what the robot knows, once a second. indoor/scripts/draw_exploration.py makes a film or a picture of
// it.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "exploration.hpp"

namespace {

using namespace explorer;

/// FOLDER/000123.pgm is the part of the map the robot knows at second 123. The lines of FOLDER/000123.txt begin with
/// what they are, then come x and y of points [m]: the `corner` of that map, the `robot` with where it looks, the
/// `hits` of its laser, its `way` so far, its `plan`, and every `frontier`, the one it drives to first.
void write_moment(const std::string& folder, const Moment& moment) {
  std::ostringstream name;
  name << folder << '/' << std::setw(6) << std::setfill('0') << std::lround(moment.time);
  const GridMap map = coarser(grid_map(moment.map), 1);
  std::ofstream image(name.str() + ".pgm", std::ios::binary);
  image << "P5\n" << map.width << ' ' << map.height << "\n255\n";
  for (int y = map.height - 1; y >= 0; --y) {  // an image begins at the top
    for (int x = 0; x < map.width; ++x) {
      const int cell = y * map.width + x;
      image.put(static_cast<char>(map.unknown(cell) ? 205 : map.free(cell) ? 254 : 0));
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
  if (!image || !text) throw std::runtime_error("cannot write to " + folder);
}

}  // namespace

int main(int argc, char** argv) {
  std::string path, film;
  Pose start{1.25, 1.25, 0.0};
  unsigned seed = 0;
  double minutes = 30.0;
  bool understood = true;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--start" && i + 2 < argc) {
      start.x = std::atof(argv[++i]);
      start.y = std::atof(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = static_cast<unsigned>(std::atoi(argv[++i]));
    } else if (arg == "--minutes" && i + 1 < argc) {
      minutes = std::atof(argv[++i]);
    } else if (arg == "--film" && i + 1 < argc) {
      film = argv[++i];
    } else if (path.empty() && arg.rfind("--", 0) != 0) {
      path = arg;
    } else {
      understood = false;
    }
  }
  if (path.empty() || !understood) {
    std::cerr << "usage: explore_floor FLOOR.pgm [--start X Y] [--seed N] [--minutes M] [--film FOLDER]\n";
    return EXIT_FAILURE;
  }
  try {
    std::function<void(const Moment&)> watch;
    if (!film.empty()) watch = [&](const Moment& moment) { write_moment(film, moment); };
    const Exploration result = explore(read_floor(path, 0.1), start, seed, 60.0 * minutes, {}, watch);
    double worst = 0.0, sum = 0.0;
    for (std::size_t i = 0; i < result.really.size(); ++i) {
      const double off = std::hypot(result.thought[i].x - result.really[i].x, result.thought[i].y - result.really[i].y);
      worst = std::max(worst, off);
      sum += off * off;
    }
    std::cout << std::fixed << std::setprecision(1) << (result.finished ? "finished" : "NOT finished") << ": explored "
              << 100.0 * result.explored << " % in " << result.time << " s, " << result.driven << " m driven, "
              << result.bumps << " bumps, " << result.given_up << " places given up on; the SLAM was "
              << 100.0 * std::sqrt(sum / static_cast<double>(result.really.size())) << " cm off on average, "
              << 100.0 * worst << " cm at most\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
