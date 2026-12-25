#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "lidar_slam/pose_graph.hpp"

namespace lidar_slam {
namespace {

/// The information of something that is known to `error` [m] and `error_yaw` [rad].
Eigen::Matrix3d known_to(double error, double error_yaw) {
  return Eigen::Vector3d(error, error, error_yaw).cwiseAbs2().cwiseInverse().asDiagonal();
}

double distance(const Pose& a, const Pose& b) { return std::hypot(a.x - b.x, a.y - b.y); }

/// A place the robot has recognised, measured without any error.
Link loop(const std::vector<Pose>& poses, std::size_t from, std::size_t to) {
  return {from, to, poses[from].inverse() * poses[to], known_to(0.02, 0.007)};
}

/// Round a square of 10 m x 10 m, a pose every half metre.
std::vector<Pose> square(int laps = 1) {
  std::vector<Pose> poses{{0.0, 0.0, 0.0}};
  for (int side = 0; side < 4 * laps; ++side) {
    for (int i = 0; i < 20; ++i) {
      const Pose step = i == 19 ? Pose{0.5, 0.0, M_PI / 2} : Pose{0.5, 0.0, 0.0};
      poses.push_back(poses.back() * step);
    }
  }
  return poses;
}

/// What a robot believes that drives this way and turns a little too far at every step, and the links it has measured.
struct Drive {
  std::vector<Pose> poses;
  std::vector<Link> links;
};

Drive drifting(const std::vector<Pose>& truth, double too_far) {
  Drive drive{{truth.front()}, {}};
  for (std::size_t i = 1; i < truth.size(); ++i) {
    Pose step = truth[i - 1].inverse() * truth[i];
    step.yaw += too_far;
    drive.poses.push_back(drive.poses.back() * step);
    drive.links.push_back({i - 1, i, step, known_to(0.004, 0.0015)});
  }
  return drive;
}

/// Wherever the way is bent a little more, the links fit worse. The cost is that of the description of optimise().
void expect_the_best_fit(const std::vector<Pose>& best, const std::vector<Link>& links) {
  const auto cost = [&](const std::vector<Pose>& poses) {
    double sum = 0.0;
    for (const Link& l : links) {
      const Pose seen = poses[l.from].inverse() * poses[l.to];
      const Eigen::Vector3d gap(seen.x - l.motion.x, seen.y - l.motion.y, wrap_angle(seen.yaw - l.motion.yaw));
      sum += 100.0 * std::log(1.0 + gap.dot(l.information * gap) / 100.0);
    }
    return sum;
  };
  const double least = cost(best);
  for (std::size_t i = 1; i < best.size(); i += 7) {
    for (const Pose& nudge : {Pose{1e-3, 0, 0}, Pose{-1e-3, 0, 0}, Pose{0, 1e-3, 0}, Pose{0, -1e-3, 0},
                              Pose{0, 0, 1e-3}, Pose{0, 0, -1e-3}}) {
      const Pose move = best[i] * nudge * best[i].inverse();
      std::vector<Pose> moved = best;  // all from here on, as one piece: only one of the steps changes
      for (std::size_t k = i; k < best.size(); ++k) moved[k] = move * best[k];
      EXPECT_GT(cost(moved), least) << "pose " << i;
    }
  }
}

TEST(PoseGraph, LeavesPosesAloneThatFitTheirLinks) {
  const std::vector<Pose> truth = square();
  std::vector<Link> links = drifting(truth, 0.0).links;
  links.push_back(loop(truth, 0, truth.size() - 1));
  const std::vector<Pose> poses = optimise(truth, links);
  ASSERT_EQ(poses.size(), truth.size());
  for (std::size_t i = 0; i < truth.size(); ++i) {
    EXPECT_NEAR(distance(poses[i], truth[i]), 0.0, 1e-9);
    EXPECT_NEAR(wrap_angle(poses[i].yaw - truth[i].yaw), 0.0, 1e-9);
  }
}

TEST(PoseGraph, SpreadsTheErrorOfALoopOverTheWholeWay) {
  const std::vector<Pose> truth = square();
  Drive drive = drifting(truth, 0.002);
  const std::size_t last = truth.size() - 1;
  EXPECT_GT(distance(drive.poses[last], truth[last]), 1.0);  // that is where its steps have led it to

  drive.links.push_back(loop(truth, 0, last));  // back at the start: the robot has recognised it
  const std::vector<Pose> poses = optimise(drive.poses, drive.links);
  for (std::size_t i = 0; i < truth.size(); ++i) {
    EXPECT_LT(distance(poses[i], truth[i]), 0.25) << "at pose " << i;
  }
}

TEST(PoseGraph, BelievesALoopAlsoAfterAVeryWrongWay) {
  // Three rounds: the way ends 3 m off. To ignore the loop would fit "better" than to bend all of the way so much.
  const std::vector<Pose> truth = square(3);
  Drive drive = drifting(truth, 0.002);
  EXPECT_GT(distance(drive.poses.back(), truth.back()), 3.0);
  drive.links.push_back(loop(truth, 0, truth.size() - 1));
  const std::vector<Pose> poses = optimise(drive.poses, drive.links);
  EXPECT_LT(distance(poses.back(), truth.back()), 0.2);
  for (std::size_t i = 0; i < truth.size(); ++i) {
    EXPECT_LT(distance(poses[i], truth[i]), 0.7) << "at pose " << i;
  }
}

TEST(PoseGraph, PutsTheErrorWhereTheLinksAreLeastSure) {
  // Three steps of a metre straight on, but in the end it was only 2.6 m. Nobody knows how far the second step really
  // went. How far it went to the side is known as well as for the others.
  const Eigen::Matrix3d firm = known_to(0.004, 0.0015);
  Eigen::Matrix3d not_ahead = firm;
  not_ahead(0, 0) = 1.0;  // to a metre only
  const std::vector<Link> links = {{0, 1, {1, 0, 0}, firm},
                                   {1, 2, {1, 0, 0}, not_ahead},
                                   {2, 3, {1, 0, 0}, firm},
                                   {0, 3, {2.6, 0, 0}, known_to(0.02, 0.007)}};
  for (const double yaw : {0.0, 2.0}) {  // ahead is where the robot looks, whichever way that is on the map
    const Pose turned{0, 0, yaw};
    const std::vector<Pose> poses = optimise(
        {turned * Pose{0, 0, 0}, turned * Pose{1, 0, 0}, turned * Pose{2, 0, 0}, turned * Pose{3, 0, 0}}, links);
    EXPECT_LT(distance(poses[1], turned * Pose{1.0, 0, 0}), 0.001);
    EXPECT_LT(distance(poses[2], turned * Pose{1.6, 0, 0}), 0.001);
    EXPECT_LT(distance(poses[3], turned * Pose{2.6, 0, 0}), 0.001);
  }
}

TEST(PoseGraph, KeepsTheFirstPose) {
  std::vector<Pose> truth = square();
  for (Pose& p : truth) p = Pose{3.0, -2.0, 1.0} * p;
  Drive drive = drifting(truth, 0.002);
  drive.links.push_back(loop(truth, 0, truth.size() - 1));
  const Pose first = optimise(drive.poses, drive.links).front();
  EXPECT_NEAR(distance(first, truth.front()), 0.0, 1e-6);
  EXPECT_NEAR(first.yaw, 1.0, 1e-6);
}

TEST(PoseGraph, DoesNotCareWhichWayRoundALinkIs) {
  const std::vector<Pose> truth = square();
  Drive drive = drifting(truth, 0.002);
  std::vector<Link> other = drive.links;
  drive.links.push_back(loop(truth, 0, truth.size() - 1));
  other.push_back(loop(truth, truth.size() - 1, 0));
  const std::vector<Pose> a = optimise(drive.poses, drive.links), b = optimise(drive.poses, other);
  for (std::size_t i = 0; i < a.size(); ++i) EXPECT_LT(distance(a[i], b[i]), 0.01) << "at pose " << i;
}

TEST(PoseGraph, FindsTheBestFit) {
  // with links that contradict each other
  const std::vector<Pose> truth = square();
  Drive drive = drifting(truth, 0.001);
  std::mt19937 random(1);
  std::normal_distribution<double> error(0.0, 0.01);
  for (std::size_t i = 0; i < 20; ++i) {
    Link link = loop(truth, i, truth.size() - 1 - i);
    link.motion = link.motion * Pose{error(random), error(random), error(random)};
    drive.links.push_back(link);
  }
  expect_the_best_fit(optimise(drive.poses, drive.links), drive.links);
}

TEST(PoseGraph, KeepsWhatItHasWhenALinkIsNonsense) {
  const std::vector<Pose> truth = square();
  Drive drive = drifting(truth, 0.0);
  drive.links[3].information(0, 0) = std::numeric_limits<double>::infinity();
  for (const Pose& pose : optimise(drive.poses, drive.links)) EXPECT_TRUE(std::isfinite(pose.x + pose.y + pose.yaw));
}

TEST(PoseGraph, IsNotWreckedByOneWrongLoop) {
  const std::vector<Pose> truth = square();
  Drive drive = drifting(truth, 0.002);
  for (std::size_t i = 0; i < 5; ++i) drive.links.push_back(loop(truth, i, truth.size() - 5 + i));  // five right ones
  Link wrong = loop(truth, 10, 50);
  wrong.motion = wrong.motion * Pose{2.0, 1.0, 0.5};
  drive.links.push_back(wrong);
  const std::vector<Pose> poses = optimise(drive.poses, drive.links);
  for (std::size_t i = 0; i < truth.size(); ++i) {
    EXPECT_LT(distance(poses[i], truth[i]), 0.15) << "at pose " << i;
  }
}

TEST(PoseGraph, LeavesAPoseWithoutLinksWhereItIs) {
  const std::vector<Pose> poses =
      optimise({{0, 0, 0}, {1, 0, 0}, {5, 5, 1}}, {{0, 1, {1.2, 0.0, 0.0}, known_to(0.02, 0.01)}});
  EXPECT_NEAR(poses[1].x, 1.2, 1e-6);
  EXPECT_NEAR(distance(poses[2], {5, 5, 1}), 0.0, 1e-6);
}

TEST(PoseGraph, TurnsTheShortWay) {
  // Two links say that the second pose looks back: the one 177 degrees to the left, the other one 177 to the right.
  // Half way between them is straight back, not straight ahead.
  const Eigen::Matrix3d firm = known_to(0.02, 0.01);
  const std::vector<Pose> poses =
      optimise({{0, 0, 0}, {1, 0, 3.0}}, {{0, 1, {1, 0, 3.09}, firm}, {0, 1, {1, 0, -3.09}, firm}});
  EXPECT_NEAR(std::abs(poses[1].yaw), M_PI, 1e-3);
  EXPECT_NEAR(poses[1].x, 1.0, 1e-3);
}

}  // namespace
}  // namespace lidar_slam
