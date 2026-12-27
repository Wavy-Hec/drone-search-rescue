#include "simulated_camera.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace explorer {

double Somebody::away(const Point& p) const {
  const Point there = pose.inverse() * p;
  return std::max(std::abs(there.x()) - 0.5 * length, std::abs(there.y()) - 0.5 * width);
}

std::vector<Somebody> read_people(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot read " + path);
  std::vector<Somebody> people;
  for (std::string line; std::getline(file, line);) {
    Somebody next;
    std::istringstream numbers(line);
    numbers >> next.pose.x >> next.pose.y >> next.pose.yaw >> next.length >> next.width >> next.height;
    if (!numbers) throw std::runtime_error(path + ": a line needs x y degrees length width height");
    next.pose.yaw *= M_PI / 180.0;
    people.push_back(next);
  }
  return people;
}

double score(const std::vector<Scores>& table, double distance, double luck) {
  const auto at = [&](const Scores& scores) {
    const double place = std::clamp(luck, 0.0, 1.0) * static_cast<double>(scores.tenths.size() - 1);
    const auto below = std::min(static_cast<std::size_t>(place), scores.tenths.size() - 2);
    return scores.tenths[below] +
           (place - static_cast<double>(below)) * (scores.tenths[below + 1] - scores.tenths[below]);
  };
  const auto farther =
      std::find_if(table.begin(), table.end(), [&](const Scores& s) { return s.distance >= distance; });
  if (farther == table.begin()) return at(table.front());
  if (farther == table.end()) return at(table.back());
  const Scores& nearer = *(farther - 1);
  const double share = (distance - nearer.distance) / (farther->distance - nearer.distance);
  return at(nearer) + share * (at(*farther) - at(nearer));
}

DetectorConfig::DetectorConfig() {
  // YOLO26n, as it comes, on 2,731 rendered pictures of people on the floor of damaged rooms, seen from 0.55 m above it
  lying = {{0.6, {0.00, 0.00, 0.00, 0.00, 0.00, 0.18, 0.31, 0.35, 0.59, 0.73, 0.78}},
           {0.8, {0.00, 0.00, 0.00, 0.27, 0.34, 0.38, 0.50, 0.56, 0.66, 0.80, 0.82}},
           {1.0, {0.00, 0.00, 0.29, 0.34, 0.51, 0.64, 0.75, 0.80, 0.82, 0.85, 0.87}},
           {1.5, {0.00, 0.00, 0.23, 0.49, 0.60, 0.70, 0.75, 0.80, 0.83, 0.87, 0.90}},
           {2.0, {0.00, 0.00, 0.33, 0.64, 0.72, 0.77, 0.79, 0.81, 0.85, 0.87, 0.91}},
           {3.0, {0.00, 0.00, 0.00, 0.16, 0.22, 0.44, 0.56, 0.70, 0.78, 0.84, 0.90}},
           {4.0, {0.00, 0.00, 0.00, 0.00, 0.00, 0.23, 0.36, 0.57, 0.63, 0.69, 0.86}},
           {5.0, {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.31, 0.47, 0.74}},
           {6.0, {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.23, 0.41, 0.82}},
           {7.0, {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.24, 0.82}}};
  sitting = {{0.6, {0.51, 0.51, 0.52, 0.54, 0.58, 0.62, 0.65, 0.69, 0.81, 0.89, 0.90}},
             {2.0, {0.67, 0.80, 0.83, 0.84, 0.89, 0.90, 0.90, 0.91, 0.91, 0.92, 0.93}},
             {4.0, {0.00, 0.55, 0.73, 0.81, 0.85, 0.86, 0.88, 0.89, 0.90, 0.90, 0.91}},
             {5.0, {0.00, 0.40, 0.49, 0.65, 0.69, 0.75, 0.79, 0.82, 0.85, 0.87, 0.91}},
             {6.0, {0.00, 0.22, 0.39, 0.50, 0.61, 0.70, 0.74, 0.76, 0.80, 0.82, 0.87}},
             {7.0, {0.00, 0.00, 0.30, 0.39, 0.48, 0.56, 0.67, 0.73, 0.76, 0.80, 0.85}}};
  // 476 boxes around rubble and walls, in 6,187 pictures from the way of a robot that explored seven floors
  things = {{1.0, {0.15, 0.16, 0.17, 0.18, 0.20, 0.22, 0.25, 0.29, 0.35, 0.42, 0.81}}};
}

SimulatedCamera::SimulatedCamera(Floor floor, std::vector<Somebody> people, unsigned seed, const DetectorConfig& config)
    : floor_(std::move(floor)),
      everybody_(std::move(people)),
      people_(everybody_.size()),
      config_(config),
      random_(seed) {
  std::uniform_real_distribution<double> x(0.0, floor_.width * floor_.resolution);
  std::uniform_real_distribution<double> y(0.0, floor_.height * floor_.resolution);
  std::uniform_real_distribution<double> yaw(-M_PI, M_PI);
  const double area = floor_.width * floor_.height * floor_.resolution * floor_.resolution;
  const std::size_t all = people_ + static_cast<std::size_t>(area / config_.floor_per_thing);
  for (int tries = 0; tries < 100000 && everybody_.size() < all; ++tries) {
    const Somebody thing{{x(random_), y(random_), yaw(random_)}, 0.8, 0.4};
    const Point place(thing.pose.x, thing.pose.y);
    const bool on_somebody = std::any_of(everybody_.begin(), everybody_.begin() + static_cast<std::ptrdiff_t>(people_),
                                         [&](const Somebody& somebody) { return somebody.away(place) < 1.0; });
    const bool at_a_wall = std::isfinite(floor_.distance(place, thing.pose.yaw, 0.5 * thing.length));
    if (!on_somebody && at_a_wall && !floor_.wall_at(place)) everybody_.push_back(thing);
  }
  while (luck_.size() < everybody_.size()) luck_.push_back(new_luck());
}

SimulatedCamera::Luck SimulatedCamera::new_luck() {
  constexpr int kWaves = 64;
  std::normal_distribution<double> normal;
  std::uniform_real_distribution<double> phase(0.0, 2.0 * M_PI);
  Luck luck{normal(random_), {}, {}};
  for (int i = 0; i < kWaves; ++i) {
    const Point wave(normal(random_), normal(random_));
    luck.waves.push_back(wave /
                         (std::abs(normal(random_)) * config_.nearby_for));  // so they are alike by exp(-distance)
    luck.phases.push_back(phase(random_));
  }
  return luck;
}

double SimulatedCamera::Luck::at(const Point& place) const {
  double sum = 0.0;
  for (std::size_t i = 0; i < waves.size(); ++i) sum += std::cos(waves[i].dot(place) + phases[i]);
  return std::sqrt(2.0 / static_cast<double>(waves.size())) * sum;
}

std::vector<Point> SimulatedCamera::walls(const Pose& eye) {
  constexpr int kRays = 50;
  std::normal_distribution<double> normal;
  std::vector<Point> points;
  for (int i = 0; i <= kRays; ++i) {
    const double angle = eye.yaw + config_.camera.wide * (static_cast<double>(i) / kRays - 0.5);
    double range = floor_.distance({eye.x, eye.y}, angle, config_.camera.far);
    if (std::isinf(range)) continue;
    range += (config_.wall_noise + config_.wall_noise_share * range) * normal(random_);
    points.emplace_back(eye.x + range * std::cos(angle), eye.y + range * std::sin(angle));
  }
  return points;
}

std::pair<std::vector<Point>, double> SimulatedCamera::visible(const Somebody& body, const Pose& eye) const {
  constexpr double kApart = 0.08;  // of the points [m]
  std::vector<Point> points;
  int all = 0;
  for (double x = 0.5 * (kApart - body.length); x < 0.5 * body.length; x += kApart) {
    for (double y = 0.5 * (kApart - body.width); y < 0.5 * body.width; y += kApart, ++all) {
      const Point p = body.pose * Point(x, y);
      const Point way = p - Point(eye.x, eye.y);
      const double away = way.norm(), angle = std::atan2(way.y(), way.x());
      if (std::abs(lidar_slam::wrap_angle(angle - eye.yaw)) > 0.5 * config_.camera.wide) continue;
      if (away < config_.nearest || away > config_.camera.far) continue;
      if (std::isinf(floor_.distance({eye.x, eye.y}, angle, away))) points.push_back(p);
    }
  }
  return {points, static_cast<double>(points.size()) / all};
}

Shot SimulatedCamera::look(const Pose& robot) {
  std::normal_distribution<double> normal;
  const Pose eye = robot * config_.camera.mount;
  const Point from(eye.x, eye.y);
  Shot shot;
  shot.obstacles = robot.inverse() * walls(eye);
  for (std::size_t who = 0; who < everybody_.size(); ++who) {
    const Somebody& body = everybody_[who];
    auto [points, share] = visible(body, eye);
    if (points.empty()) continue;

    const Point middle(body.pose.x, body.pose.y);
    const double away = (middle - from).norm();
    // the whole body is measured too near or too far
    const Point error = (config_.noise + config_.noise_share * away) * normal(random_) * (middle - from).normalized();
    for (Point& p : points) p = robot.inverse() * (p + error);
    // what only looks like a person is a part of a wall
    if (who < people_) shot.obstacles.insert(shot.obstacles.end(), points.begin(), points.end());

    // who is half hidden is as hard to find as somebody twice as far away
    const double always = who < people_ ? config_.always : 0.0;  // things look like somebody only from some places
    const double luck = std::sqrt(always) * luck_[who].always + std::sqrt(config_.nearby) * luck_[who].at(from) +
                        std::sqrt(1.0 - always - config_.nearby) * normal(random_);
    double lucky = 0.5 * std::erfc(-luck / M_SQRT2);  // from 0 to 1, and all of it equally likely
    if (who >= people_) lucky = 1.0 - (1.0 - lucky) / config_.things_often;
    const std::vector<Scores>& table = who >= people_ ? config_.things : body.lies() ? config_.lying : config_.sitting;
    const double sure = lucky < 0.0 ? 0.0 : score(table, away / share, lucky);
    if (sure < config_.least_score) continue;
    shot.people.push_back({sure, points});
    if (std::uniform_real_distribution<double>()(random_) < config_.twice) {
      points.resize((points.size() + 1) / 2);
      shot.people.push_back({0.5 * sure, points});
    }
  }
  return shot;
}

}  // namespace explorer
