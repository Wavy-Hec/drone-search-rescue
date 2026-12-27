// Let the simulated robot explore a floor plan on its own, and say how well it did.
//
//   explore_floor FLOOR.pgm [--start X Y DEGREES] [--seed N] [--minutes M] [--film FOLDER]
//
// FLOOR.pgm: a grey image with a pixel for every 10 cm, dark is a wall. indoor/scripts/make_floor.py makes some. The
// robot starts at X Y [m] from the lower left corner, turned to the left by DEGREES. It does not know that, so its map
// is turned against the walls. --seed: the errors of its laser and its odometry, and in which direction it starts.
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
#include <random>
#include <string>
#include <vector>

#include "exploration.hpp"
#include "film.hpp"

using namespace explorer;

int main(int argc, char** argv) {
  std::string path, film;
  Pose start{1.25, 1.25, 0.0};
  bool drawn = true;  // the direction it starts in
  unsigned seed = 0;
  double minutes = 30.0;
  bool understood = true;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--start" && i + 3 < argc) {
      start.x = std::atof(argv[++i]);
      start.y = std::atof(argv[++i]);
      start.yaw = std::atof(argv[++i]) * M_PI / 180.0;
      drawn = false;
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
    std::cerr << "usage: explore_floor FLOOR.pgm [--start X Y DEGREES] [--seed N] [--minutes M] [--film FOLDER]\n";
    return EXIT_FAILURE;
  }
  if (drawn) {
    std::mt19937 random(seed);
    start.yaw = std::uniform_real_distribution<double>(-M_PI, M_PI)(random);
  }
  try {
    std::function<void(const Moment&)> watch;
    if (!film.empty()) {
      std::ofstream(film + "/start.pose") << start.x << ' ' << start.y << ' ' << start.yaw << '\n';
      watch = [&](const Moment& moment) { write_moment(film, moment); };
    }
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
