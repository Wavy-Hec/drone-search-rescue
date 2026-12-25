#include "simulated_robot.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace explorer {

bool Floor::wall_at(const Point& p) const {
  const double x = std::floor(p.x() / resolution), y = std::floor(p.y() / resolution);
  if (!(x >= 0.0 && x < width && y >= 0.0 && y < height)) return true;
  return walls[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)] != 0;
}

double Floor::distance(const Point& from, double angle, double most) const {
  constexpr double kEndless = std::numeric_limits<double>::infinity();
  // The ray goes from one border between two cells to the next one (Amanatides and Woo, 1987).
  const double dx = std::cos(angle), dy = std::sin(angle);
  int x = static_cast<int>(std::floor(from.x() / resolution)), y = static_cast<int>(std::floor(from.y() / resolution));
  double next_x = dx == 0.0 ? kEndless : ((dx > 0.0 ? x + 1 : x) * resolution - from.x()) / dx;
  double next_y = dy == 0.0 ? kEndless : ((dy > 0.0 ? y + 1 : y) * resolution - from.y()) / dy;
  while (true) {
    const double distance = std::min(next_x, next_y);
    if (next_x < next_y) {
      x += dx > 0.0 ? 1 : -1;
      next_x += resolution / std::abs(dx);
    } else {
      y += dy > 0.0 ? 1 : -1;
      next_y += resolution / std::abs(dy);
    }
    if (distance > most || x < 0 || x >= width || y < 0 || y >= height) return kEndless;
    if (walls[static_cast<std::size_t>(y * width + x)] != 0) return distance;
  }
}

Floor read_floor(const std::string& path, double resolution) {
  std::ifstream file(path, std::ios::binary);
  const auto number = [&] {
    while ((file >> std::ws) && file.peek() == '#') file.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    int value = 0;
    file >> value;
    return value;
  };
  std::string kind;
  file >> kind;
  Floor floor{resolution, number(), number(), {}};
  const int white = number();
  file.get();  // one white space, then the pixels
  if (!file || kind != "P5" || floor.width <= 0 || floor.height <= 0 || white <= 0 || white > 255) {
    throw std::runtime_error("cannot read " + path + ": it has to be a grey PGM image (P5)");
  }
  std::vector<char> pixels(static_cast<std::size_t>(floor.width) * static_cast<std::size_t>(floor.height));
  if (!file.read(pixels.data(), static_cast<std::streamsize>(pixels.size()))) {
    throw std::runtime_error(path + ": the image is not complete");
  }
  for (int y = floor.height - 1; y >= 0; --y) {
    for (int x = 0; x < floor.width; ++x) {
      floor.walls.push_back(static_cast<unsigned char>(pixels[static_cast<std::size_t>(y * floor.width + x)]) <
                            white / 2);
    }
  }
  return floor;
}

SimulatedRobot::SimulatedRobot(Floor floor, const Pose& start, unsigned seed, const SimulationConfig& config)
    : floor_(std::move(floor)), config_(config), random_(seed), pose_(start), odometry_(start) {
  speed_scale_ = 1.0 + config_.speed_error * normal_(random_);
  turn_bias_ = config_.turn_error * normal_(random_);
}

Scan SimulatedRobot::drive(const Command& command) {
  const double share = config_.lag > 0.0 ? 1.0 - std::exp(-config_.step / config_.lag) : 1.0;
  now_.forward += share * (command.forward - now_.forward);
  now_.turn += share * (command.turn - now_.turn);
  Pose motion{config_.step * now_.forward, 0.0, config_.step * now_.turn};
  if (fits(pose_ * motion)) {
    touching_ = false;
  } else {
    if (!touching_) ++bumps_;
    touching_ = true;
    now_ = {};
    motion = {};
  }

  Scan scan;
  scan.sensor = config_.laser;
  ranges_.clear();
  for (int i = 0; i < config_.rays; ++i) {
    const double when = i / (config_.rays - 1.0), angle = -M_PI + i * 2.0 * M_PI / config_.rays;
    const Pose robot = pose_ * Pose{when * motion.x, 0.0, when * motion.yaw};
    double range = floor_.distance(robot * config_.laser, robot.yaw + angle, config_.range);
    if (std::isfinite(range)) {
      range += config_.range_noise * normal_(random_);
      scan.hits.push_back(config_.laser + range * Point(std::cos(angle), std::sin(angle)));
      scan.when.push_back(when);
    }
    ranges_.push_back(range);
  }
  pose_ = pose_ * motion;
  driven_ += std::abs(motion.x);

  odometry_ = odometry_ * Pose{speed_scale_ * motion.x + config_.step * config_.speed_noise * normal_(random_),
                               config_.step * config_.speed_noise * normal_(random_),
                               motion.yaw + config_.step * (turn_bias_ + config_.turn_noise * normal_(random_))};
  return scan;
}

bool SimulatedRobot::fits(const Pose& pose) const {
  // points along its outline, closer to each other than the cells of the floor are large
  const int ahead = static_cast<int>(std::ceil(2.0 * config_.front / floor_.resolution)) + 1;
  const int aside = static_cast<int>(std::ceil(2.0 * config_.side / floor_.resolution)) + 1;
  for (int i = 0; i <= ahead; ++i) {
    const double x = config_.front * (2.0 * i / ahead - 1.0);
    if (floor_.wall_at(pose * Point(x, config_.side)) || floor_.wall_at(pose * Point(x, -config_.side))) return false;
  }
  for (int i = 0; i <= aside; ++i) {
    const double y = config_.side * (2.0 * i / aside - 1.0);
    if (floor_.wall_at(pose * Point(config_.front, y)) || floor_.wall_at(pose * Point(-config_.front, y))) return false;
  }
  return true;
}

}  // namespace explorer
