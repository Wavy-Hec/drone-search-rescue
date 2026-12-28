// People on a floor plan, and a camera with a detector that finds most of them.
#pragma once

#include <array>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "explorer/people.hpp"
#include "simulated_robot.hpp"

namespace explorer {

/// Somebody who lies or sits on the floor.
struct Somebody {
  Pose pose;            ///< their middle on the floor plan, the head ahead
  double length = 1.7;  ///< [m]
  double width = 0.6;
  double height = 0.35;

  bool lies() const { return height < 0.6; }
  /// How far a place is from them [m], along or across, whichever is more. Below 0 it is under them.
  double away(const Point& p) const;
};

/// One line for everybody: `x y degrees length width height`. Throws std::runtime_error.
std::vector<Somebody> read_people(const std::string& path);

/// How sure a detector is of somebody at some distance [m]: the lowest score of many pictures, the one that a tenth of
/// them stays below, and so on to the highest. 0 means that it does not find them.
struct Scores {
  double distance;
  std::array<double, 11> tenths;
};

/// The score at any distance, by luck: 0 is the worst picture of all, 1 the best one.
double score(const std::vector<Scores>& table, double distance, double luck);

/// How well the detector sees. The scores are measured, see indoor/README.md.
struct DetectorConfig {
  DetectorConfig();

  Camera camera;              ///< of this only where it sits, its angle, and how far it sees
  double nearest = 0.3;       ///< the lower edge of the picture: of a body that is nearer it shows nothing [m]
  std::vector<Scores> lying;  ///< of somebody who lies on the floor,
  std::vector<Scores> sitting;
  // And of what is no person, but rubble or a part of a wall:
  double floor_per_thing = 6.0;  ///< there is one thing for so much floor [m^2] that the detector mentions sometimes,
  double things_often = 0.035;   ///< in this share of the pictures
  double things_score = 0.13;    ///< so much above the least score on average. High scores are rare: exponential
  double things_most = 0.85;     ///< and never more than this
  double twice = 0.07;           ///< this often it draws a second box on somebody, around a part of them
  double least_score = 0.15;     ///< the detector does not mention anything below
  // Its luck has three parts, which make 1 together. Most of it depends on where the camera is.
  double always = 0.5;      ///< the same from everywhere, but only with people: some it hardly ever knows
  double fresh = 0.12;      ///< new in every picture
  double nearby_for = 1.0;  ///< the rest is alike in pictures from near by, less and less with this distance [m]
  // Errors of a measured distance [m], and how much more for every metre: of the whole patch that is a person, and of a
  // single point of a wall
  double noise = 0.05, noise_share = 0.03;
  double wall_noise = 0.02, wall_noise_share = 0.02;
};

class SimulatedCamera {
 public:
  SimulatedCamera(Floor floor, std::vector<Somebody> people, unsigned seed, const DetectorConfig& config = {});

  /// A picture taken with the robot here.
  Shot look(const Pose& robot);

 private:
  /// How lucky the detector is with somebody, normally distributed. What depends on the place it looks from is a random
  /// landscape: a sum of waves, so places near each other are alike (random Fourier features, Rahimi and Recht, 2007).
  struct Luck {
    double always;
    std::vector<Point> waves;
    std::vector<double> phases;
    double at(const Point& place) const;
  };
  Luck new_luck();
  /// How sure the detector is of somebody, or of a thing, from a place, if they look as if they were `away` metres
  /// away.
  double sure_of(std::size_t who, const Point& from, double away);
  /// The walls in the depth image, on the floor plan.
  std::vector<Point> walls(const Pose& eye);
  /// Points of the part of somebody that is in the picture and not hidden, and how large a share of them that is.
  std::pair<std::vector<Point>, double> visible(const Somebody& body, const Pose& eye) const;

  Floor floor_;
  std::vector<Somebody> everybody_;  ///< first the people, then the things that look like some
  std::size_t people_;
  std::vector<Luck> luck_;  ///< with each of them
  DetectorConfig config_;
  std::mt19937 random_;
};

}  // namespace explorer
