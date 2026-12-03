// Pose-free ground segmentation (GS): each scan on its own, in its sensor
// frame, with no map and no pose.  The only state carried from scan to scan is
// the local plane, as the prior of the next fit.
//
// Per scan:
//   1. keep the scan's points in the region of interest around the plane and
//      voxelize them at `voxel` (the coarse voxels the plane and the patch
//      candidates are read from; the refits read the points themselves);
//   2. the local plane: a least-squares fit on the coarse voxels within
//      `radius`, on a low band of the residual to the prior plane, refitted on
//      bands of low_band / 2 and low_band / 4 around itself, its height
//      averaged with the prior's;
//   3. ground patches on `cell_size` columns: candidates, a PCA plane per
//      column refitted on the scan's points, the usable test and the growth
//      from the seeds near the sensor (grow_patches below);
//   4. heights: over a point's column patch where it was accepted, else over
//      the plane; labels: ground below `delta`, unless the point is the foot of
//      a wall (the wall veto in `labels`).
// The first scan has no prior: RANSAC on a low band within `radius` seeds the
// plane's height.
#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "gelifish/common/lattice.hpp"
#include "gelifish/config.hpp"
#include "gelifish/ground/plane.hpp"
#include "gelifish/common/voxel.hpp"

namespace gelifish {

struct GroundParams {
  double voxel = 0.5;                // m, coarse voxels (plane, candidates, stack test)
  double cell_size = 1.0;            // m, patch columns
  double z_min = 0.0, z_max = 20.0;  // m, region of interest, over the plane (2 m margin)
  double radius = 20.0;              // m, plane fit and seed radius
  double percentile = 5.0;           // low band reference
  double low_band = 1.0;             // m, low band above it; also the RANSAC threshold
  std::int64_t min_points = 50;      // fewer: keep the prior
  int ransac_iters = 250;            // first scan's seed
  int ransac_min_inliers = 200;
  bool patches = true;               // off: heights over the plane only
  double step = 0.25;                // m, max height jump between linked patches
  double upright = 0.707;            // min patch normal z
  double flat = 0.1;                 // m, max rms off a patch's plane
  double max_range = 80.0;           // m, region of interest radius: crop, patch columns and grid
  double seed_band = 0.3;            // m, a seed's distance to the plane
  bool shear = true;                 // downstream heights follow the plane's gradient (local_plane)
  // wall veto in `labels` (always on), within `radius`:
  double wall_cell = 0.1;            // m, its BEV cells
  int wall_layers = 6;               // 5 cm layers right above a point it looks at
  int wall_need = 2;                 // occupied ones that make it a wall foot (the input is one centroid per 10 cm)
};

// The kernel's parameters from the user config (validated): the patch switch, the seed band, the crop.
inline GroundParams ground_params(const GroundConfig& g, const PreprocessConfig& p) {
  g.validate();
  p.validate();
  GroundParams k;
  k.voxel = g.voxel;
  k.cell_size = g.cell_size;
  k.z_min = g.z_min;
  k.z_max = g.z_max;
  k.radius = g.radius;
  k.percentile = g.percentile;
  k.low_band = g.low_band;
  k.min_points = g.min_points;
  k.ransac_iters = g.ransac_iters;
  k.ransac_min_inliers = g.ransac_min_inliers;
  k.patches = g.cells;
  k.step = g.step;
  k.upright = g.upright;
  k.flat = g.flat;
  k.max_range = p.max_range;
  k.seed_band = g.band;
  k.shear = g.shear;
  k.wall_cell = g.wall_cell;
  k.wall_layers = g.wall_layers;
  k.wall_need = g.wall_need;
  return k;
}

class GroundSegmenter {
 public:
  explicit GroundSegmenter(const GroundParams& cfg) : cfg_(cfg) {}
  explicit GroundSegmenter(const GroundConfig& g, const PreprocessConfig& p = {}) : cfg_(ground_params(g, p)) {}

  // One scan, (n, 3) row-major in its sensor frame.
  void update(const double* P, std::size_t n) {
    if (!seeded_) seed(P, n);
    // 1. the region of interest; its coarse voxels
    std::vector<std::int64_t> cnt, keys;
    std::vector<double> roi;
    roi.reserve(3 * n);
    const double r2 = cfg_.max_range * cfg_.max_range;
    for (std::size_t i = 0; i < n; ++i) {
      const double* q = P + 3 * i;
      const double h = q[2] - (gz_ + gx_ * q[0] + gy_ * q[1]);
      if (q[0] * q[0] + q[1] * q[1] <= r2 && h >= cfg_.z_min - 2.0 && h < cfg_.z_max + 2.0)
        roi.insert(roi.end(), q, q + 3);
    }
    voxel_centroids(roi.data(), roi.size() / 3, cfg_.voxel, nullptr, vox_, cnt, keys);
    // 2-3
    fit_plane();
    W_ = H_ = 0;
    if (cfg_.patches) grow_patches(P, n);
  }

  // Height over the ground: the column's accepted patch, else the plane.
  void heights(const double* P, std::size_t n, double* out) const {
    const double a = cfg_.cell_size;
    for (std::size_t i = 0; i < n; ++i) {
      const double x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2];
      double h = z - (gz_ + gx_ * x + gy_ * y);
      if (W_ > 0) {
        const auto ax = static_cast<std::int64_t>(std::floor(x / a));
        const auto ay = static_cast<std::int64_t>(std::floor(y / a));
        const std::int64_t ci = ax - ix0_, cj = ay - ix0_;
        if (ci >= 0 && ci < W_ && cj >= 0 && cj < H_) {
          const auto c = static_cast<std::size_t>(cj * W_ + ci);
          if (acc_[c])
            h = z - (pz_[c] + pgx_[c] * (x - (static_cast<double>(ax) + 0.5) * a)
                     + pgy_[c] * (y - (static_cast<double>(ay) + 0.5) * a));
        }
      }
      out[i] = h;
    }
  }

  // Ground labels: height below `delta`, except wall feet.  A wall or fence
  // rises from the ground without a gap, so a point whose `wall_cell` column of
  // the scan is occupied in at least `wall_need` of the `wall_layers` 5 cm
  // layers right above it is not ground; a car body or a bush starts higher and
  // leaves the road and terrain under it alone. 
  void labels(const double* P, std::size_t n, double delta, bool* out) const {
    std::vector<double> h(n);
    heights(P, n, h.data());
    for (std::size_t i = 0; i < n; ++i) out[i] = h[i] < delta;
    constexpr double kLayer = 0.05, kBase = -0.5;
    constexpr int kLayers = 40;
    const double c = cfg_.wall_cell, r2 = cfg_.radius * cfg_.radius;
    const auto G = static_cast<std::int64_t>(std::ceil(cfg_.radius / c));   // cells per half-width
    const std::int64_t D = 2 * G;
    std::vector<std::uint64_t> occ(static_cast<std::size_t>(D * D), 0);
    std::vector<std::int64_t> at(n, -1);    // a point's cell, -1 outside the grid or the layers
    std::vector<int> lay(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
      const double x = P[3 * i], y = P[3 * i + 1];
      if (x * x + y * y > r2) continue;
      const int l = static_cast<int>(std::floor((h[i] - kBase) / kLayer));
      if (l < 0 || l >= kLayers) continue;
      const std::int64_t ci = static_cast<std::int64_t>(std::floor(x / c)) + G;
      const std::int64_t cj = static_cast<std::int64_t>(std::floor(y / c)) + G;
      if (ci < 0 || ci >= D || cj < 0 || cj >= D) continue;
      at[i] = cj * D + ci;
      lay[i] = l;
      occ[static_cast<std::size_t>(at[i])] |= std::uint64_t(1) << l;
    }
    const std::uint64_t win = (std::uint64_t(1) << cfg_.wall_layers) - 1;
    for (std::size_t i = 0; i < n; ++i) {
      if (!out[i] || at[i] < 0) continue;
      const std::uint64_t above = (occ[static_cast<std::size_t>(at[i])] >> (lay[i] + 1)) & win;
      if (__builtin_popcountll(above) >= cfg_.wall_need) out[i] = false;
    }
  }

  void reset() { seeded_ = false; W_ = H_ = 0; }
  // Take a plane as this scan's (and the next scan's prior), e.g. the last one a sanity gate kept;
  // the scan's patches are dropped, so its heights and labels are against the plane alone.
  void set_plane(double gz, double gx, double gy) {
    gz_ = gz; gx_ = gx; gy_ = gy; seeded_ = true; W_ = H_ = 0;
  }
  double gz() const { return gz_; }
  double gx() const { return gx_; }
  double gy() const { return gy_; }

  // The last scan's plane in the aligned-local frame, the sensor at `t` rotated by `R` (row-major 3x3,
  // sensor -> aligned-local): z = gz + gx x + gy y in the sensor frame has the normal R (-gx, -gy, 1) there.
  // With shear off the gradient is zero.
  Ground local_plane(const double* R, const double* t) const {
    const double v[3] = {-gx_, -gy_, 1.0};
    double n[3];
    for (int i = 0; i < 3; ++i) n[i] = R[3 * i] * v[0] + R[3 * i + 1] * v[1] + R[3 * i + 2] * v[2];
    double lgx = -n[0] / n[2], lgy = -n[1] / n[2];
    if (!cfg_.shear) lgx = lgy = 0.0;
    return Ground{t[2] + gz_ / n[2], lgx, lgy, t[0], t[1]};
  }
  const std::vector<double>& voxels() const { return vox_; }   // its coarse voxels in the region

 private:
  // The first scan: RANSAC on the low band within `radius` (the whole scan
  // when that band is thin), three PCA refits on halving bands, and the
  // plane's height under the sensor.  The gradient starts at zero.
  void seed(const double* P, std::size_t n) {
    const double r2 = cfg_.radius * cfg_.radius;
    std::vector<char> near(n);
    std::vector<double> zn;
    for (std::size_t i = 0; i < n; ++i) {
      near[i] = P[3 * i] * P[3 * i] + P[3 * i + 1] * P[3 * i + 1] <= r2;
      if (near[i]) zn.push_back(P[3 * i + 2]);
    }
    std::vector<char> sel = near;
    if (static_cast<std::int64_t>(zn.size()) >= cfg_.min_points) {
      const double z0 = percentile(zn, cfg_.percentile);
      for (std::size_t i = 0; i < n; ++i) sel[i] = near[i] && P[3 * i + 2] < z0 + cfg_.low_band;
    }
    std::int64_t ns = 0;
    for (const char s : sel) ns += s;
    const bool all = ns < cfg_.ransac_min_inliers;
    Eigen::Matrix<double, Eigen::Dynamic, 3> F(all ? static_cast<Eigen::Index>(n) : ns, 3);
    for (std::size_t i = 0, r = 0; i < n; ++i)
      if (all || sel[i]) F.row(static_cast<Eigen::Index>(r++)) << P[3 * i], P[3 * i + 1], P[3 * i + 2];
    gz_ = 0.0; gx_ = gy_ = 0.0;
    if (F.rows() >= 3) {
      const Plane pl = RansacPlane(F, cfg_.ransac_iters, cfg_.low_band, cfg_.ransac_min_inliers);
      Eigen::Vector3d nrm = pl.normal;
      double d = pl.d, th = cfg_.low_band;
      for (int it = 0; it < 3; ++it) {
        std::vector<Eigen::Index> in;
        for (Eigen::Index r = 0; r < F.rows(); ++r)
          if (std::abs(F.row(r).dot(nrm) + d) < th) in.push_back(r);
        if (in.size() < 3) break;
        Eigen::Vector3d mu = Eigen::Vector3d::Zero();
        for (const auto r : in) mu += F.row(r).transpose();
        mu /= static_cast<double>(in.size());
        Eigen::Matrix3d C = Eigen::Matrix3d::Zero();
        for (const auto r : in) { const Eigen::Vector3d e = F.row(r).transpose() - mu; C += e * e.transpose(); }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(C);
        nrm = es.eigenvectors().col(0);
        d = -nrm.dot(mu);
        th *= 0.5;
      }
      if (nrm(2) < 0) { nrm = -nrm; d = -d; }
      const Eigen::Vector3d op = -d * nrm;   // a point on the plane
      gz_ = std::abs(nrm(2)) > 1e-6 ? op(2) + (nrm(0) * op(0) + nrm(1) * op(1)) / nrm(2) : op(2);
    }
    seeded_ = true;
  }

  // The local plane from the coarse voxels within `radius`: the low band on
  // the residual to the prior plane, least squares, two refits within
  // low_band / 2 and low_band / 4 of the last fit, the height the mean of the
  // fit's and the prior's (the slope is the fit's).  With too few voxels the
  // prior stays.
  void fit_plane() {
    const std::size_t n = vox_.size() / 3;
    const double r2 = cfg_.radius * cfg_.radius;
    std::vector<std::size_t> near;
    for (std::size_t i = 0; i < n; ++i) {
      const double* q = vox_.data() + 3 * i;
      if (q[0] * q[0] + q[1] * q[1] <= r2) near.push_back(i);
    }
    if (static_cast<std::int64_t>(near.size()) < cfg_.min_points) return;
    const double gz0 = gz_;
    auto res0 = [&](std::size_t i) {
      const double* q = vox_.data() + 3 * i;
      return q[2] - (gz0 + gx_ * q[0] + gy_ * q[1]);
    };
    std::vector<double> z;
    z.reserve(near.size());
    for (const std::size_t i : near) z.push_back(res0(i));
    const double q0 = percentile(z, cfg_.percentile);
    std::vector<std::size_t> band;
    for (const std::size_t i : near) if (res0(i) < q0 + cfg_.low_band) band.push_back(i);

    auto fit = [&](const std::vector<std::size_t>& idx, Eigen::Vector3d& c) {
      Eigen::MatrixXd A(static_cast<Eigen::Index>(idx.size()), 3);
      Eigen::VectorXd b(static_cast<Eigen::Index>(idx.size()));
      for (std::size_t r = 0; r < idx.size(); ++r) {
        const double* q = vox_.data() + 3 * idx[r];
        A.row(static_cast<Eigen::Index>(r)) << q[0], q[1], 1.0;
        b(static_cast<Eigen::Index>(r)) = q[2];
      }
      c = A.bdcSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(b);
      return c.allFinite();
    };
    double z_obs = gz0 + q0;
    Eigen::Vector3d c;
    if (static_cast<std::int64_t>(band.size()) >= cfg_.min_points && fit(band, c)) {
      for (const double th : {0.5 * cfg_.low_band, 0.25 * cfg_.low_band}) {
        std::vector<std::size_t> sel;
        for (const std::size_t i : near) {
          const double* q = vox_.data() + 3 * i;
          if (std::abs(q[2] - (c(0) * q[0] + c(1) * q[1] + c(2))) < th) sel.push_back(i);
        }
        Eigen::Vector3d c2;
        if (static_cast<std::int64_t>(sel.size()) < cfg_.min_points || !fit(sel, c2)) break;
        c = c2;
      }
      z_obs = c(2);
      gx_ = c(0);
      gy_ = c(1);
    }
    gz_ = 0.5 * (gz0 + z_obs);
  }

  // GS patches on the `cell_size` columns around the sensor.
  //  1. A column's candidate is its lowest coarse voxel, unless the two voxel
  //     layers above it (`voxel` spacing) are occupied: the foot of a wall,
  //     fence or trunk.
  //  2. Each column within `max_range` fits a plane (PCA) on the candidates
  //     around it -- half-width round(m / cell_size) >= 1, m = 0.5 / 1 / 2 m at
  //     < max_range / 4 / < max_range / 2 / beyond -- then refits it twice on the scan's points
  //     within voxel / 2, then voxel / 4 of it.  Usable: upright (normal_z >= upright)
  //     and flat (rms <= flat).
  //  3. Usable patches join through 8-neighbours whose planes meet within
  //     `step` at their shared border; the components holding a seed column
  //     (within `radius`, within `seed_band` of the plane) are the ground.
  void grow_patches(const double* P, std::size_t np) {
    const double a = cfg_.cell_size, bv = cfg_.voxel;
    ix0_ = static_cast<std::int64_t>(std::floor(-cfg_.max_range / a));
    W_ = H_ = static_cast<std::int64_t>(std::ceil(2.0 * cfg_.max_range / a)) + 2;
    const std::int64_t W = W_, H = H_, N = W * H;
    acc_.assign(static_cast<std::size_t>(N), 0);
    pz_.assign(static_cast<std::size_t>(N), 0.0);
    pgx_.assign(static_cast<std::size_t>(N), 0.0);
    pgy_.assign(static_cast<std::size_t>(N), 0.0);
    auto cell_of = [&](double x, double y) -> std::int64_t {
      const auto ci = static_cast<std::int64_t>(std::floor(x / a)) - ix0_;
      const auto cj = static_cast<std::int64_t>(std::floor(y / a)) - ix0_;
      return (ci < 0 || ci >= W || cj < 0 || cj >= H) ? -1 : cj * W + ci;
    };

    // -- 1. candidates
    const std::size_t nv = vox_.size() / 3;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> low_z(static_cast<std::size_t>(N), inf);
    std::vector<std::int64_t> low_i(static_cast<std::size_t>(N), -1), vcell(nv);
    for (std::size_t i = 0; i < nv; ++i) {
      const double* q = vox_.data() + 3 * i;
      const std::int64_t c = vcell[i] = cell_of(q[0], q[1]);
      if (c >= 0 && q[2] < low_z[c]) { low_z[c] = q[2]; low_i[c] = static_cast<std::int64_t>(i); }
    }
    std::vector<char> act(static_cast<std::size_t>(N), 0);
    std::vector<double> rng2(static_cast<std::size_t>(N), 0.0);   // squared range
    const double rmax2 = cfg_.max_range * cfg_.max_range;
    for (std::int64_t c = 0; c < N; ++c) {
      if (low_i[c] < 0) continue;
      const double cx = (static_cast<double>(c % W + ix0_) + 0.5) * a;
      const double cy = (static_cast<double>(c / W + ix0_) + 0.5) * a;
      rng2[c] = cx * cx + cy * cy;
      act[c] = rng2[c] <= rmax2;
    }
    std::vector<char> up1(static_cast<std::size_t>(N), 0), up2(static_cast<std::size_t>(N), 0);
    for (std::size_t i = 0; i < nv; ++i) {
      const std::int64_t c = vcell[i];
      if (c < 0 || !act[c]) continue;
      const auto iz = static_cast<std::int64_t>(std::floor(vox_[3 * i + 2] / bv));
      const auto iz0 = static_cast<std::int64_t>(std::floor(low_z[c] / bv));
      if (iz == iz0 + 1) up1[c] = 1;
      else if (iz == iz0 + 2) up2[c] = 1;
    }

    // -- 2. planes from neighbourhood moments (integral images), over the
    //    active columns' bounding box only: candidates exist nowhere else
    std::int64_t bi0 = W, bi1 = -1, bj0 = H, bj1 = -1;
    for (std::int64_t c = 0; c < N; ++c) {
      if (!act[c]) continue;
      const std::int64_t ci = c % W, cj = c / W;
      bi0 = std::min(bi0, ci); bi1 = std::max(bi1, ci);
      bj0 = std::min(bj0, cj); bj1 = std::max(bj1, cj);
    }
    if (bi1 < 0) return;
    const std::int64_t Wb = bi1 - bi0 + 1, Hb = bj1 - bj0 + 1, Nb = Wb * Hb;
    const auto sNb = static_cast<std::size_t>(Nb);
    auto full = [&](std::int64_t b) { return (b / Wb + bj0) * W + (b % Wb + bi0); };
    std::vector<double> bcx(sNb), bcy(sNb);
    std::vector<std::int64_t> rad(sNb, 1);
    std::vector<char> bact(sNb), bcand(sNb);
    {
      const double ms[3] = {0.5, 1.0, 2.0};
      const double near2 = 0.0625 * cfg_.max_range * cfg_.max_range;   // (max_range / 4)^2
      const double far2 = 0.25 * cfg_.max_range * cfg_.max_range;      // (max_range / 2)^2
      std::int64_t rr[3];
      // llround is half away from zero; half-to-even differs only at x.5,
      // and max(1, .) absorbs the one case that occurs (0.5 / 1.0).
      for (int t = 0; t < 3; ++t) rr[t] = std::max<std::int64_t>(1, std::llround(ms[t] / a));
      for (std::int64_t b = 0; b < Nb; ++b) {
        const std::int64_t c = full(b);
        bcx[b] = (static_cast<double>(c % W + ix0_) + 0.5) * a;
        bcy[b] = (static_cast<double>(c / W + ix0_) + 0.5) * a;
        rad[b] = rng2[c] < near2 ? rr[0] : (rng2[c] < far2 ? rr[1] : rr[2]);
        bact[b] = act[c];
        bcand[b] = act[c] && !(up1[c] && up2[c]);
      }
    }
    const std::size_t W1 = static_cast<std::size_t>(Wb + 1), H1 = static_cast<std::size_t>(Hb + 1);
    std::vector<double> I(10 * W1 * H1, 0.0), G(10 * sNb);
    std::vector<char> ok(sNb, 0);
    std::vector<double> pz(sNb, 0.0), pgx(sNb, 0.0), pgy(sNb, 0.0), pnz(sNb, 0.0), pflat(sNb, 0.0);
    auto add = [&](std::int64_t b, double x, double y, double z) {
      double* m = G.data() + 10 * static_cast<std::size_t>(b);
      m[0] += 1.0; m[1] += x; m[2] += y; m[3] += z;
      m[4] += x * x; m[5] += x * y; m[6] += x * z; m[7] += y * y; m[8] += y * z; m[9] += z * z;
    };
    // fit: from the moments in G, a plane per column in `want` whose
    // neighbourhood holds >= min_n points; `valid` marks those.
    auto fit = [&](const std::vector<char>& want, std::size_t min_n,
                   std::vector<char>& valid, std::vector<double>& oz,
                   std::vector<double>& ogx, std::vector<double>& ogy,
                   std::vector<double>& onz, std::vector<double>& oflat) {
      for (std::size_t y = 1; y < H1; ++y) {
        const double* g_row = G.data() + 10 * (y - 1) * static_cast<std::size_t>(Wb);
        double* i_row = I.data() + 10 * y * W1;
        const double* i_up = I.data() + 10 * (y - 1) * W1;
        for (std::size_t x = 1; x < W1; ++x)
          for (int t = 0; t < 10; ++t)
            i_row[10 * x + t] = g_row[10 * (x - 1) + t] + i_up[10 * x + t]
                                + i_row[10 * (x - 1) + t] - i_up[10 * (x - 1) + t];
      }
      valid.assign(sNb, 0);
      for (std::int64_t b = 0; b < Nb; ++b) {
        if (!want[b]) continue;
        const std::int64_t ci = b % Wb, cj = b / Wb, r = rad[b];
        const auto x0 = static_cast<std::size_t>(std::max<std::int64_t>(ci - r, 0));
        const auto x1 = static_cast<std::size_t>(std::min<std::int64_t>(ci + r + 1, Wb));
        const auto y0 = static_cast<std::size_t>(std::max<std::int64_t>(cj - r, 0));
        const auto y1 = static_cast<std::size_t>(std::min<std::int64_t>(cj + r + 1, Hb));
        double S[10];
        for (int t = 0; t < 10; ++t)
          S[t] = I[10 * (y1 * W1 + x1) + t] - I[10 * (y0 * W1 + x1) + t]
                 - I[10 * (y1 * W1 + x0) + t] + I[10 * (y0 * W1 + x0) + t];
        if (S[0] < static_cast<double>(min_n)) continue;
        const double cnt = S[0];
        const Eigen::Vector3d mu(S[1] / cnt, S[2] / cnt, S[3] / cnt);
        Eigen::Matrix3d C;
        C << S[4] / cnt, S[5] / cnt, S[6] / cnt,
             S[5] / cnt, S[7] / cnt, S[8] / cnt,
             S[6] / cnt, S[8] / cnt, S[9] / cnt;
        C -= mu * mu.transpose();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es;
        es.computeDirect(C);
        Eigen::Vector3d nrm = es.eigenvectors().col(0);
        if (nrm(2) < 0) nrm = -nrm;
        const double nz = std::max(nrm(2), 1e-6);
        ogx[b] = -nrm(0) / nz;
        ogy[b] = -nrm(1) / nz;
        oz[b] = mu(2) + ogx[b] * (bcx[b] - mu(0)) + ogy[b] * (bcy[b] - mu(1));
        onz[b] = nrm(2);
        oflat[b] = std::sqrt(std::max(es.eigenvalues()(0), 0.0));
        valid[b] = 1;
      }
    };
    std::fill(G.begin(), G.end(), 0.0);
    for (std::int64_t b = 0; b < Nb; ++b) {
      if (!bcand[b]) continue;
      const double* q = vox_.data() + 3 * static_cast<std::size_t>(low_i[full(b)]);
      add(b, q[0], q[1], q[2]);
    }
    fit(bact, 4, ok, pz, pgx, pgy, pnz, pflat);
    std::vector<char> refit(sNb);   // only these can change
    for (std::int64_t b = 0; b < Nb; ++b) refit[b] = ok[b] && bcand[b];
    {
      std::vector<std::int64_t> pb(np, -1);
      for (std::size_t i = 0; i < np; ++i) {
        const std::int64_t c = cell_of(P[3 * i], P[3 * i + 1]);
        if (c >= 0 && act[c]) pb[i] = (c / W - bj0) * Wb + (c % W - bi0);
      }
      std::vector<char> v2;
      std::vector<double> z2(sNb), gx2(sNb), gy2(sNb), nz2(sNb), fl2(sNb);
      for (const double th : {0.5 * bv, 0.25 * bv}) {
        std::fill(G.begin(), G.end(), 0.0);
        for (std::size_t i = 0; i < np; ++i) {
          const std::int64_t b = pb[i];
          if (b < 0 || !ok[b] || !bcand[b]) continue;
          const double x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2];
          if (std::abs(z - (pz[b] + pgx[b] * (x - bcx[b]) + pgy[b] * (y - bcy[b]))) < th) add(b, x, y, z);
        }
        fit(refit, 6, v2, z2, gx2, gy2, nz2, fl2);
        for (std::int64_t b = 0; b < Nb; ++b) {
          if (!(v2[b] && ok[b])) continue;
          pz[b] = z2[b]; pgx[b] = gx2[b]; pgy[b] = gy2[b]; pnz[b] = nz2[b]; pflat[b] = fl2[b];
        }
      }
    }
    std::vector<char> usable(sNb, 0);
    for (std::int64_t b = 0; b < Nb; ++b)
      usable[b] = ok[b] && bcand[b] && pnz[b] >= cfg_.upright && pflat[b] <= cfg_.flat;

    // -- 3. growth: union-find over 8-neighbours meeting within `step`
    std::vector<std::int64_t> parent(sNb);
    for (std::int64_t b = 0; b < Nb; ++b) parent[b] = b;
    auto find = [&](std::int64_t b) {
      while (parent[b] != b) { parent[b] = parent[parent[b]]; b = parent[b]; }
      return b;
    };
    const std::int64_t dirs[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};   // (di: x, dj: y)
    for (std::int64_t b = 0; b < Nb; ++b) {
      if (!usable[b]) continue;
      const std::int64_t ci = b % Wb, cj = b / Wb;
      for (const auto& d : dirs) {
        const std::int64_t ni = ci + d[0], nj = cj + d[1];
        if (ni < 0 || ni >= Wb || nj < 0 || nj >= Hb) continue;
        const std::int64_t v = nj * Wb + ni;
        if (!usable[v]) continue;
        const double mx = d[0] * a / 2, my = d[1] * a / 2;   // border midpoint, from b's centre
        const double zu = pz[b] + pgx[b] * mx + pgy[b] * my;
        const double zv = pz[v] - pgx[v] * mx - pgy[v] * my;
        if (std::abs(zu - zv) <= cfg_.step) {
          const std::int64_t ru = find(b), rv = find(v);
          if (ru != rv) parent[ru] = rv;
        }
      }
    }
    std::vector<char> seeded(sNb, 0);
    for (std::int64_t b = 0; b < Nb; ++b) {
      if (!usable[b] || rng2[full(b)] > cfg_.radius * cfg_.radius) continue;
      if (std::abs(pz[b] - (gz_ + gx_ * bcx[b] + gy_ * bcy[b])) < cfg_.seed_band) seeded[find(b)] = 1;
    }
    for (std::int64_t b = 0; b < Nb; ++b) {
      if (!usable[b] || !seeded[find(b)]) continue;
      const auto c = static_cast<std::size_t>(full(b));
      acc_[c] = 1; pz_[c] = pz[b]; pgx_[c] = pgx[b]; pgy_[c] = pgy[b];
    }
  }

  GroundParams cfg_;
  bool seeded_ = false;
  double gz_ = 0.0, gx_ = 0.0, gy_ = 0.0;   // the plane: height under the sensor, gradient
  std::vector<double> vox_;                 // the last scan's coarse voxels
  // Accepted patches of the last scan on a W_ x H_ window from column ix0_ in
  // both axes (the sensor sits at the centre).
  std::int64_t ix0_ = 0, W_ = 0, H_ = 0;
  std::vector<char> acc_;
  std::vector<double> pz_, pgx_, pgy_;
};

}  // namespace gelifish
