// The simulated camera of this package for a robot in another simulator: where the robot is goes in, whom its detector
// finds comes out.
//
//   simulated_camera FLOOR.pgm PEOPLE.txt [--seed N]
//
// FLOOR.pgm and PEOPLE.txt are from indoor/scripts/make_floor.py. Every line of the input is a picture: where the robot
// is on the floor plan, `x y yaw` [m, rad]. The answer is a line with the number of people found, then one for each of
// them: `score x y x y ...`, how sure it is, from 0 to 1, and points of them on the floor, as the robot sees them [m].
// The last line is `x y x y ...`: points of everything that lies on the floor there, whether it was found or not.

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "options.hpp"
#include "simulated_camera.hpp"

using namespace explorer;

namespace {

void print(const std::vector<Point>& points) {
  for (const Point& p : points) std::printf("%.3f %.3f ", p.x(), p.y());
  std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
  const std::optional<double> seed = argc == 5 && std::string(argv[3]) == "--seed" ? number(argv[4]) : std::nullopt;
  if (argc != 3 && !seed) {
    std::cerr << "usage: simulated_camera FLOOR.pgm PEOPLE.txt [--seed N]\n";
    return kWrongUsage;
  }
  try {
    SimulatedCamera camera(read_floor(argv[1], 0.1), read_people(argv[2]), static_cast<unsigned>(seed.value_or(0.0)));
    for (Pose robot; std::cin >> robot.x >> robot.y >> robot.yaw;) {
      const Shot shot = camera.look(robot);
      std::printf("%zu\n", shot.people.size());
      for (const Sighting& person : shot.people) {
        std::printf("%.3f ", person.score);
        print(person.points);
      }
      print(shot.obstacles);
      std::fflush(stdout);
    }
    return EXIT_SUCCESS;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
