// Let the simulated robot explore a floor plan on its own, and say how well it did.
//
//   explore_floor FLOOR.pgm [--people PEOPLE.txt] [--start X Y DEGREES] [--seed N] [--minutes M] [--film FOLDER]
//
// FLOOR.pgm: a grey image with a pixel for every 10 cm, dark is a wall. indoor/scripts/make_floor.py makes some, and
// PEOPLE.txt with them. With people the robot has a camera, and looks for them. It starts at X Y [m] from the lower
// left corner, turned to the left by DEGREES. It does not know that, so its map is turned against the walls. --seed:
// the errors of its sensors, and in which direction it starts.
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
#include <map>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "exploration.hpp"
#include "film.hpp"
#include "options.hpp"

using namespace explorer;

namespace {

/// Where the robot was, and where the SLAM saw it: how far apart that is on average and at most [m].
std::pair<double, double> error_of(const Exploration& result) {
  double sum = 0.0, most = 0.0;
  for (std::size_t i = 0; i < result.really.size(); ++i) {
    const double off = distance(result.thought[i], result.really[i]);
    sum += off * off;
    most = std::max(most, off);
  }
  return {std::sqrt(sum / static_cast<double>(result.really.size())), most};
}

void print(const Exploration& result) {
  const auto [average, most] = error_of(result);
  std::cout << std::fixed << std::setprecision(1) << (result.finished ? "finished" : "NOT finished") << ": explored "
            << 100.0 * result.explored << " % in " << result.time << " s, " << result.driven << " m driven, "
            << result.bumps << " bumps, " << result.given_up << " places given up on; the SLAM was " << 100.0 * average
            << " cm off on average, " << 100.0 * most << " cm at most\n";
}

void print_people(const std::vector<Somebody>& people, const Exploration& result) {
  constexpr double kSame = 0.8;  // the robot has found somebody if it says so not farther than this from them [m]
  std::vector<Person> left = result.found;
  std::size_t in_reach = 0, found = 0;
  for (std::size_t i = 0; i < people.size(); ++i) {
    in_reach += result.in_reach[i] != 0;
    const Point place(people[i].pose.x, people[i].pose.y);
    const auto nearest = std::min_element(left.begin(), left.end(), [&](const Person& a, const Person& b) {
      return (a.place - place).norm() < (b.place - place).norm();
    });
    if (nearest == left.end() || (nearest->place - place).norm() > kSame) continue;
    found += result.in_reach[i] != 0;
    left.erase(nearest);
  }
  std::cout << "found " << found << " of the " << in_reach << " people it could get near, and "
            << result.found.size() - left.size() - found << " of " << people.size() - in_reach << " others; took "
            << left.size() << " other things for people; ran into people " << result.steps_on_people << " times\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> words = {{"floor", ""}, {"--people", ""}, {"--film", ""}};
  std::map<std::string, double> numbers = {{"--seed", 0.0}, {"--minutes", 30.0}};
  std::optional<Pose> start;
  bool understood = true;
  int i = 1;
  const auto next = [&] { return ++i < argc ? std::string(argv[i]) : std::string(); };
  for (; understood && i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--start") {
      const auto x = number(next()), y = number(next()), degrees = number(next());
      understood = x && y && degrees;
      if (understood) start = Pose{*x, *y, *degrees * M_PI / 180.0};
    } else if (numbers.count(arg) != 0) {
      const std::optional<double> value = number(next());
      understood = value && *value >= 0.0;
      if (understood) numbers[arg] = *value;
    } else if (words.count(arg) != 0) {
      understood = !(words[arg] = next()).empty();
    } else {
      understood = words["floor"].empty() && arg.rfind("--", 0) != 0;
      words["floor"] = arg;
    }
  }
  if (!understood || words["floor"].empty()) {
    std::cerr << "usage: explore_floor FLOOR.pgm [--people PEOPLE.txt] [--start X Y DEGREES] [--seed N] [--minutes M] "
                 "[--film FOLDER]\n";
    return kWrongUsage;
  }
  const auto seed = static_cast<unsigned>(numbers["--seed"]);
  if (!start) {
    std::mt19937 random(seed);
    start = Pose{1.25, 1.25, std::uniform_real_distribution<double>(-M_PI, M_PI)(random)};
  }
  try {
    const std::string film = words["--film"];
    std::function<void(const Moment&)> watch;
    if (!film.empty()) {
      std::ofstream(film + "/start.pose") << start->x << ' ' << start->y << ' ' << start->yaw << '\n';
      watch = [&](const Moment& moment) { write_moment(film, moment); };
    }
    Task task{read_floor(words["floor"], 0.1), *start, seed, 60.0 * numbers["--minutes"]};
    if (!words["--people"].empty()) task.people = read_people(words["--people"]);
    const Exploration result = explore(task, watch);
    print(result);
    if (task.people) print_people(*task.people, result);
    return EXIT_SUCCESS;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
