// RANSAC ground plane: base InLiER's `inlier::RansacPlane`
// (cpp/inlier_core/src/plane.cpp @ 515759c), copied verbatim so GeLiFiSH does
// not depend on base at runtime.  Same seed, same sampling, same PCA fallback,
// so the first scan's ground seed is base's.
#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace gelifish {

struct Plane {
  Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
  double d = 0.0;
  Eigen::Vector3d point = Eigen::Vector3d::Zero();
  std::vector<uint8_t> inliers;  // per-input-point inlier mask
};

/// Sample 3 distinct indices in [0, n) (statistical equivalent of
/// numpy rng.choice(n, size=3, replace=False)).
inline void Sample3Distinct(std::mt19937_64 &rng, int64_t n, int64_t idx[3]) {
  std::uniform_int_distribution<int64_t> dist(0, n - 1);
  idx[0] = dist(rng);
  do {
    idx[1] = dist(rng);
  } while (idx[1] == idx[0]);
  do {
    idx[2] = dist(rng);
  } while (idx[2] == idx[0] || idx[2] == idx[1]);
}

/// RANSAC ground-plane estimation. Seeded mt19937_64(0) per call, PCA
/// fallback when RANSAC fails, normal flipped "up-ish".
inline Plane RansacPlane(
    const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>> &points,
    int iters, double dist_thresh, int min_inliers) {
  const int64_t N = points.rows();
  if (N < 3) {
    throw std::invalid_argument("Need at least 3 points for plane estimation");
  }

  // Re-seeded per call: the same scan gives the same plane.
  std::mt19937_64 rng(0);

  int64_t best_cnt = -1;
  bool have_best = false;
  Eigen::Vector3d best_n = Eigen::Vector3d::Zero();
  double best_d = 0.0;
  std::vector<uint8_t> best_inl;

  std::vector<uint8_t> inl(static_cast<size_t>(N));
  for (int it = 0; it < iters; ++it) {
    int64_t idx[3];
    Sample3Distinct(rng, N, idx);
    const Eigen::Vector3d p1 = points.row(idx[0]);
    const Eigen::Vector3d p2 = points.row(idx[1]);
    const Eigen::Vector3d p3 = points.row(idx[2]);
    Eigen::Vector3d n = (p2 - p1).cross(p3 - p1);
    const double nn = n.norm();
    if (nn < 1e-9) {
      continue;
    }
    n /= nn;
    const double d = -n.dot(p1);

    int64_t cnt = 0;
    for (int64_t i = 0; i < N; ++i) {
      const bool is_inl =
          std::abs(points.row(i).dot(n) + d) < dist_thresh;
      inl[static_cast<size_t>(i)] = is_inl ? 1 : 0;
      cnt += is_inl;
    }
    if (cnt > best_cnt && cnt >= min_inliers) {
      best_cnt = cnt;
      best_n = n;
      best_d = d;
      best_inl = inl;
      have_best = true;
    }
  }

  if (!have_best) {
    // Fallback: PCA plane (smallest-eigenvalue direction of the covariance).
    const Eigen::Vector3d mu = points.colwise().mean();
    const Eigen::Matrix<double, Eigen::Dynamic, 3> centered =
        points.rowwise() - mu.transpose();
    const Eigen::Matrix3d cov =
        centered.transpose() * centered /
        static_cast<double>(std::max<int64_t>(N - 1, 1));
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov);
    best_n = es.eigenvectors().col(0);  // ascending eigenvalues
    best_d = -best_n.dot(mu);
    best_inl.assign(static_cast<size_t>(N), 1);
    best_cnt = N;
  }

  // Ensure the normal is "up-ish".
  if (best_n.z() < 0.0) {
    best_n = -best_n;
    best_d = -best_d;
  }

  Plane plane;
  plane.normal = best_n;
  plane.d = best_d;
  plane.point = -best_d * best_n;
  plane.inliers = std::move(best_inl);
  return plane;
}

}  // namespace gelifish
