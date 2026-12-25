#include "lidar_slam/pose_graph.hpp"

#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>
#include <array>
#include <cmath>

namespace lidar_slam {
namespace {

/// One step of Gauss-Newton: how to move x, y and yaw of every pose. `doubt`: a link that does not fit pulls less.
Eigen::VectorXd best_moves(const std::vector<Pose>& poses, const std::vector<Link>& links, bool doubt) {
  // the system h * moves = -b, as in the scan matcher. h is large, but nearly all of it is zero
  const auto size = static_cast<Eigen::Index>(3 * poses.size());
  std::vector<Eigen::Triplet<double>> entries;
  Eigen::VectorXd b = Eigen::VectorXd::Zero(size);
  // the first pose is held firmly, the others by next to nothing: just enough for one that has no links
  for (Eigen::Index i = 0; i < size; ++i) entries.emplace_back(i, i, i < 3 ? 1e12 : 1e-6);

  for (const Link& link : links) {
    const Pose& from = poses[link.from];
    const Pose seen = from.inverse() * poses[link.to];
    const Eigen::Vector3d gap(seen.x - link.motion.x, seen.y - link.motion.y, wrap_angle(seen.yaw - link.motion.yaw));

    // how the gap changes when `from` moves (the first three columns), and when `to` does
    const double c = std::cos(from.yaw), s = std::sin(from.yaw);
    Eigen::Matrix<double, 3, 6> j;
    j.row(0) << -c, -s, seen.y, c, s, 0.0;
    j.row(1) << s, -c, -seen.x, -s, c, 0.0;
    j.row(2) << 0.0, 0.0, -1.0, 0.0, 0.0, 1.0;

    double weight = 1.0;
    if (doubt) weight = 1.0 / (1.0 + gap.dot(link.information * gap) / 100.0);
    const Eigen::Matrix<double, 6, 3> pull = weight * j.transpose() * link.information;
    const Eigen::Matrix<double, 6, 6> h = pull * j;
    const Eigen::Matrix<double, 6, 1> force = pull * gap;
    const auto first = static_cast<Eigen::Index>(3 * link.from), second = static_cast<Eigen::Index>(3 * link.to);
    const std::array<Eigen::Index, 6> at = {first, first + 1, first + 2, second, second + 1, second + 2};
    for (int row = 0; row < 6; ++row) {
      for (int column = 0; column < 6; ++column) entries.emplace_back(at[row], at[column], h(row, column));
      b(at[row]) += force(row);
    }
  }

  Eigen::SparseMatrix<double> h(size, size);
  h.setFromTriplets(entries.begin(), entries.end());
  return Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>(h).solve(-b);
}

}  // namespace

std::vector<Pose> optimise(std::vector<Pose> poses, const std::vector<Link>& links) {
  for (const bool doubt : {false, true}) {
    for (int round = 0; round < 10; ++round) {  // enough, unless many loops contradict each other
      const Eigen::VectorXd moves = best_moves(poses, links, doubt);
      if (!moves.allFinite()) return poses;
      for (std::size_t i = 0; i < poses.size(); ++i) {
        const Eigen::Vector3d move = moves.segment<3>(static_cast<Eigen::Index>(3 * i));
        poses[i] = {poses[i].x + move.x(), poses[i].y + move.y(), wrap_angle(poses[i].yaw + move.z())};
      }
      if (moves.cwiseAbs().maxCoeff() < 1e-5) break;
    }
  }
  return poses;
}

}  // namespace lidar_slam
