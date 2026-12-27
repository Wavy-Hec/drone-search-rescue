#include "explorer/camera.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace explorer {
namespace {

/// Walk along a ray from one free cell to the next (Amanatides and Woo, 1987), and call visit(cell, distance [m]) for
/// each. Returns whether nothing was in the way for `far` metres.
template <typename Visit>
bool walk(const GridMap& map, const Point& from, double angle, double far, const Visit& visit) {
  constexpr double kEndless = std::numeric_limits<double>::infinity();
  const Point start = (from - map.origin) / map.resolution;  // from here on in cells
  const double dx = std::cos(angle), dy = std::sin(angle), most = far / map.resolution;
  int x = static_cast<int>(std::floor(start.x())), y = static_cast<int>(std::floor(start.y()));
  double next_x = dx == 0.0 ? kEndless : ((dx > 0.0 ? x + 1 : x) - start.x()) / dx;
  double next_y = dy == 0.0 ? kEndless : ((dy > 0.0 ? y + 1 : y) - start.y()) / dy;
  for (double gone = 0.0; gone <= most;) {
    if (x < 0 || x >= map.width || y < 0 || y >= map.height || !map.free(y * map.width + x)) return false;
    visit(y * map.width + x, gone * map.resolution);
    if (next_x < next_y) {
      gone = next_x;
      x += dx > 0.0 ? 1 : -1;
      next_x += 1.0 / std::abs(dx);
    } else {
      gone = next_y;
      y += dy > 0.0 ? 1 : -1;
      next_y += 1.0 / std::abs(dy);
    }
  }
  return true;
}

/// For every look the cells it shows between two distances, each of them once: visit(cell, angle of the ray, distance).
template <typename Visit>
void look(const GridMap& map, const std::vector<Pose>& eyes, const Camera& camera, double near, double far,
          const Visit& visit) {
  std::vector<std::size_t> last(map.cells.size(), eyes.size());  // many rays of one look can meet in a cell
  const int rays = static_cast<int>(std::ceil(camera.wide * far / map.resolution)) + 1;
  for (std::size_t i = 0; i < eyes.size(); ++i) {
    for (int ray = 0; ray < rays; ++ray) {
      const double angle = eyes[i].yaw + camera.wide * (static_cast<double>(ray) / (rays - 1) - 0.5);
      walk(map, {eyes[i].x, eyes[i].y}, angle, far, [&](int at, double distance) {
        const auto cell = static_cast<std::size_t>(at);
        if (last[cell] == i || distance < near) return;
        last[cell] = i;
        visit(cell, angle, distance);
      });
    }
  }
}

constexpr int kSides = 12, kDistances = 5;

/// The number of a view of a place, from 0 on. `side` is the direction from there to the camera [rad].
std::size_t view(double side, double distance) {
  int far = 0;
  for (double end = 1.5; distance > end && far < kDistances - 1; end *= kOtherDistance) ++far;  // the first is near [m]
  const int around = static_cast<int>(std::floor(side / kOtherSide)) % kSides;
  return static_cast<std::size_t>(far * kSides + (around < 0 ? around + kSides : around));
}

}  // namespace

double Camera::finds(double distance) const {
  if (distance < near || distance > far) return 0.0;
  return distance <= well ? often : often * (far - distance) / (far - well);
}

bool Camera::sees(const Pose& eye, const Point& place) const {
  const Point p = eye.inverse() * place;
  return finds(p.norm()) > 0.0 && std::abs(std::atan2(p.y(), p.x())) < 0.5 * wide;
}

std::vector<double> missed(const GridMap& map, const std::vector<Pose>& eyes, const Camera& camera) {
  // How often somebody is found, in the best picture of every view: a row for each cell that the camera has seen.
  std::vector<std::array<float, kSides * kDistances>> best;
  std::vector<int> row(map.cells.size(), -1);
  look(map, eyes, camera, camera.near, camera.far, [&](std::size_t cell, double angle, double distance) {
    if (row[cell] < 0) {
      row[cell] = static_cast<int>(best.size());
      best.emplace_back();
    }
    float& finds = best[static_cast<std::size_t>(row[cell])][view(angle + M_PI, distance)];
    finds = std::max(finds, static_cast<float>(camera.finds(distance)));
  });
  std::vector<double> chance(map.cells.size(), 1.0);
  for (std::size_t cell = 0; cell < chance.size(); ++cell) {
    if (row[cell] < 0) continue;
    for (const float finds : best[static_cast<std::size_t>(row[cell])]) chance[cell] *= 1.0 - finds;
  }
  return chance;
}

std::vector<int> times_seen(const GridMap& map, const std::vector<Pose>& eyes, const Camera& camera, double far) {
  std::vector<int> times(map.cells.size(), 0);
  look(map, eyes, camera, 0.0, far, [&](std::size_t cell, double, double) { ++times[cell]; });
  return times;
}

bool shows_most(const std::vector<Point>& body, const Pose& eye, const GridMap& map, const Camera& camera) {
  constexpr std::size_t kTried = 12;  // points are enough
  constexpr double kItself = 0.4;     // this near to a body, what the laser sees may be the body [m]
  const Point from(eye.x, eye.y);
  const std::size_t every = 1 + body.size() / kTried;
  std::size_t tried = 0, shown = 0;
  for (std::size_t i = 0; i < body.size(); i += every, ++tried) {
    const Point way = body[i] - from;
    shown += camera.sees(eye, body[i]) &&
             walk(map, from, std::atan2(way.y(), way.x()), std::max(0.0, way.norm() - kItself), [](int, double) {});
  }
  return tried > 0 && 4 * shown >= 3 * tried;
}

}  // namespace explorer
