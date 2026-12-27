#include "explorer/people.hpp"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <map>
#include <set>
#include <tuple>
#include <utility>

namespace explorer {
namespace {

constexpr double kSame = 2.0;      // up to here two sightings can show the same person, see apart()
constexpr double kInside = 1.0;    // and up to here two in the same picture are one: one patch lies in the other
constexpr double kNoise = 0.2;     // errors of the places in one look [m]
constexpr double kMany = 0.4;      // a cell belongs to a person if it is seen this often, compared with the best one
constexpr double kNearest = 0.45;  // the middles of two people cannot be nearer to each other [m]

// What the best score of a view says, see evidence_for(). The numbers are from what YOLO26n said about rendered people
// and rubble. There is more about that in indoor/README.md.
constexpr double kHalfSure = 0.45;  // people get higher scores from most sides, other things in 1 of 160 pictures
constexpr double kTrust = 3.0;      // the log-odds of a score count this much
constexpr double kMostOfOne = 4.0;  // but not more than this: a jacket on the floor looks the same in all its pictures
constexpr double kGood = 0.75;      // of all people it finds, the detector gives so many a higher score
constexpr double kFalseAlarm = 0.05;  // the chance of a higher score in a view where nobody is

Point middle_of(const std::vector<Point>& points) {
  Point sum = Point::Zero();
  for (const Point& p : points) sum += p;
  return sum / static_cast<double>(points.size());
}

/// How points are spread around their middle: their covariance [m^2]. As an ellipse that is about the shape of a body.
Eigen::Matrix2d spread_of(const std::vector<Point>& points, const Point& middle) {
  Eigen::Matrix2d sum = Eigen::Matrix2d::Zero();
  for (const Point& p : points) sum += (p - middle) * (p - middle).transpose();
  return sum / static_cast<double>(points.size());
}

/// A sighting on the map.
struct Seen {
  std::size_t look;
  double score;
  std::vector<Point> points;
  Point place;             // their middle
  Eigen::Matrix2d spread;  // see spread_of()
  double weight;           // near looks are better

  void measure() {
    place = middle_of(points);
    spread = spread_of(points, place);
  }
};

/// All sightings of what may be one person.
struct Candidate {
  std::vector<Seen> seen;
  Point place = Point::Zero();
  Eigen::Matrix2d spread = Eigen::Matrix2d::Zero();  // of all points of all sightings
  double weight = 0.0;

  void add(const Seen& next) {
    const double share = next.weight / (weight + next.weight);
    const Point off = next.place - place;
    spread = (1.0 - share) * spread + share * next.spread + (1.0 - share) * share * off * off.transpose();
    place += share * off;
    weight += next.weight;
    seen.push_back(next);
  }
};

/// How far apart two bodies are, or parts of them, measured by their own size (Mahalanobis). Two halves of the same
/// person are less than 2 apart, although their middles are half a metre from each other. Two people side by side are
/// farther.
template <typename A, typename B>
double apart(const A& a, const B& b) {
  const Eigen::Matrix2d size = a.spread + b.spread + kNoise * kNoise * Eigen::Matrix2d::Identity();
  const Point off = a.place - b.place;
  return std::sqrt(off.dot(size.inverse() * off));
}

/// The sightings of one look on the map. Sometimes a detector draws two boxes on one person: around all of them, and
/// around a part. Two people cannot lie in the same place, so that is one sighting, with the higher score.
std::vector<Seen> on_map(const Look& look, std::size_t index) {
  std::vector<Seen> all;
  for (const Sighting& sighting : look.seen) {
    if (sighting.points.empty()) continue;
    const double distance = middle_of(sighting.points).norm();
    Seen next{index, sighting.score, look.robot * sighting.points, {}, {}, 1.0 / (0.05 + distance * distance)};
    next.measure();
    const auto same = std::find_if(all.begin(), all.end(), [&](const Seen& s) { return apart(s, next) < kInside; });
    if (same == all.end()) {
      all.push_back(next);
      continue;
    }
    same->score = std::max(same->score, next.score);
    same->points.insert(same->points.end(), next.points.begin(), next.points.end());
    same->measure();
  }
  return all;
}

/// The sightings of one look go to the nearest candidates, each to another one, or make new ones.
void take_in(std::vector<Candidate>& candidates, const std::vector<Seen>& seen) {
  std::vector<std::tuple<double, std::size_t, std::size_t>> pairs;  // how far apart, which sighting, which candidate
  for (std::size_t i = 0; i < seen.size(); ++i) {
    for (std::size_t j = 0; j < candidates.size(); ++j) {
      const double distance = apart(seen[i], candidates[j]);
      if (distance < kSame) pairs.emplace_back(distance, i, j);
    }
  }
  std::sort(pairs.begin(), pairs.end());
  std::vector<char> placed(seen.size(), 0), taken(candidates.size(), 0);
  for (const auto& [distance, i, j] : pairs) {
    if (placed[i] || taken[j]) continue;
    placed[i] = taken[j] = 1;
    candidates[j].add(seen[i]);
  }
  for (std::size_t i = 0; i < seen.size(); ++i) {
    if (placed[i]) continue;
    candidates.emplace_back();
    candidates.back().add(seen[i]);
  }
}

/// How many looks show both.
std::size_t together(const Candidate& a, const Candidate& b) {
  std::set<std::size_t> looks;
  for (const Seen& s : a.seen) looks.insert(s.look);
  return static_cast<std::size_t>(
      std::count_if(b.seen.begin(), b.seen.end(), [&](const Seen& s) { return looks.count(s.look) != 0; }));
}

/// Candidates that are close to each other are one, unless the pictures often show both.
void unite(std::vector<Candidate>& candidates) {
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    for (std::size_t j = i + 1; j < candidates.size();) {
      Candidate &a = candidates[i], &b = candidates[j];
      if (apart(a, b) > kSame || 4 * together(a, b) > std::min(a.seen.size(), b.seen.size())) {
        ++j;
        continue;
      }
      for (const Seen& s : b.seen) a.add(s);
      candidates.erase(candidates.begin() + static_cast<std::ptrdiff_t>(j));
      j = i + 1;  // it has moved: look at the others again
    }
  }
}

/// Of two that are nearer to each other than two bodies can be, one is a mistake: the one that is seen less often.
/// Sometimes a box holds parts of two people who lie side by side.
void drop_mistakes(std::vector<Candidate>& candidates) {
  for (std::size_t i = candidates.size(); i-- > 0;) {
    const Candidate& it = candidates[i];
    if (std::any_of(candidates.begin(), candidates.end(), [&](const Candidate& other) {
          return other.seen.size() > it.seen.size() && (other.place - it.place).norm() < kNearest;
        })) {
      candidates.erase(candidates.begin() + static_cast<std::ptrdiff_t>(i));
    }
  }
}

/// The cells the person lies on: those that are often among what the detector shows, of all the times they could be.
/// A single look has its errors, and may show only a part of somebody.
std::vector<int> covered(const Candidate& candidate, const GridMap& map, const std::vector<Look>& looks,
                         const Camera& camera) {
  std::map<int, double> votes;
  for (const Seen& s : candidate.seen) {
    std::set<int> cells;
    for (const Point& p : s.points) cells.insert(map.cell_at(p));
    cells.erase(-1);  // beside the map
    for (const int cell : cells) votes[cell] += s.weight;
  }
  double most = 0.0;
  for (auto& [cell, vote] : votes) {
    double possible = 0.0;
    for (const Seen& s : candidate.seen) {
      if (camera.sees(looks[s.look].robot * camera.mount, map.centre_of(cell))) possible += s.weight;
    }
    vote /= std::max(vote, possible);  // from here on a share
    most = std::max(most, vote);
  }
  std::vector<int> covers;
  for (const auto& [cell, vote] : votes) {
    if (vote >= kMany * most) covers.push_back(cell);
  }
  return covers;
}

/// These cells, and all that are not farther than kKeepAway from one of them.
std::vector<Point> with_those_around(const std::vector<int>& cells, const GridMap& map) {
  const double reached = kKeepAway / map.resolution + 1e-6;  // from here on in cells
  const int reach = static_cast<int>(reached);
  std::set<int> all;
  for (const int cell : cells) {
    for (int dy = -reach; dy <= reach; ++dy) {
      for (int dx = -reach; dx <= reach; ++dx) {
        const Point p = map.centre_of(cell) + map.resolution * Point(dx, dy);
        if (std::hypot(dx, dy) <= reached && map.cell_at(p) >= 0) all.insert(map.cell_at(p));
      }
    }
  }
  std::vector<Point> points;
  for (const int cell : all) points.push_back(map.centre_of(cell));
  return points;
}

double log_odds(double chance) { return std::log(chance / (1.0 - chance)); }

/// What all looks together say about a candidate: the evidence, and the views it comes from.
///
/// Of every view only the best score counts. The detector may miss somebody in many pictures, and from some sides in
/// all of them. But if they are a person, it is sure of them in some, and that hardly ever happens with anything else.
std::pair<double, std::vector<View>> evidence_for(const Candidate& candidate, const std::vector<Point>& covers,
                                                  const GridMap& map, const std::vector<Look>& looks,
                                                  const Camera& camera) {
  std::vector<double> scores(looks.size(), 0.0);  // 0 where the detector has found nobody
  for (const Seen& seen : candidate.seen) scores[seen.look] = std::max(scores[seen.look], seen.score);

  std::vector<View> views;
  std::vector<double> best, finds;  // the best score of each view, and how often it should be a good one
  for (std::size_t i = 0; i < looks.size(); ++i) {
    const Pose eye = looks[i].robot * camera.mount;
    if (scores[i] <= kHalfSure && !shows_most(covers, eye, map, camera)) continue;  // it could not show most of them
    const Point way = Point(eye.x, eye.y) - candidate.place;
    const View from_here{std::atan2(way.y(), way.x()), way.norm()};
    const auto same = std::find_if(views.begin(), views.end(), [&](const View& view) { return view.like(from_here); });
    const auto number = static_cast<std::size_t>(same - views.begin());
    if (same == views.end()) {
      views.push_back(from_here);
      best.push_back(0.0);
      finds.push_back(0.0);
    }
    best[number] = std::max(best[number], scores[i]);
    finds[number] = std::max(finds[number], kGood * camera.finds(from_here.distance));
  }

  double evidence = 0.0;
  for (std::size_t i = 0; i < views.size(); ++i) {
    evidence += best[i] > kHalfSure
                    ? std::min(kMostOfOne, kTrust * (log_odds(std::min(best[i], 0.99)) - log_odds(kHalfSure)))
                    : std::log((1.0 - std::max(finds[i], kFalseAlarm)) / (1.0 - kFalseAlarm));
  }
  return {evidence, views};
}

}  // namespace

bool View::like(const View& other, double margin) const {
  return std::abs(lidar_slam::wrap_angle(side - other.side)) < margin * kOtherSide &&
         std::abs(std::log(distance / other.distance)) < margin * std::log(kOtherDistance);
}

std::vector<Person> find_people(const GridMap& map, const std::vector<Look>& looks, const Camera& camera) {
  std::vector<Candidate> candidates;
  for (std::size_t i = 0; i < looks.size(); ++i) take_in(candidates, on_map(looks[i], i));
  unite(candidates);
  drop_mistakes(candidates);

  std::vector<Person> people;
  for (const Candidate& candidate : candidates) {
    const std::vector<int> cells = covered(candidate, map, looks, camera);
    std::vector<Point> covers;
    for (const int cell : cells) covers.push_back(map.centre_of(cell));
    const auto [evidence, views] = evidence_for(candidate, covers, map, looks, camera);
    if (evidence < 0.0) continue;  // rather nobody
    Person person{covers.empty() ? candidate.place : middle_of(covers), covers, evidence, views};
    // As long as the robot is not sure it may pass closer, or it could not get round them to look from the other side.
    if (person.sure()) person.keep_out = with_those_around(cells, map);
    people.push_back(std::move(person));
  }
  return people;
}

}  // namespace explorer
