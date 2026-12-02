// Voxel memory (MOS, second cue): free-space evidence kept per voxel over the region of
// interest, instead of per scan.  The ring (ring.hpp) asks of each point "did the last
// 30 scans see past it?"; this asks the same of the voxel the point sits in, with the
// answer accumulated over every observation of that voxel, however long ago -- the
// memory is bounded by the region of interest (a disk of columns around the sensor,
// evicted spatially like the buffer), not by a scan count, so a sparse sensor, whose
// scans reach a given voxel rarely, keeps what it saw.
//
// Per voxel (0.25 m, in the band [band_lo, band_hi) over the local plane, as the ring's
// seeds): nf, nr -- decayed counts of "seen free" and "reached" (free or hit), each
// observation of the voxel multiplying both by `decay` first, none in between -- and
// Nf, Nh, cumulative counts of free observations and hits, which a delayed label reads
// as the evidence *after* a scan.  A voxel is observed only when a ray reached it:
//   free  the nearest return within its angular footprint, widened by `tol` metres
//         sideways / in height (the 3D room HMM-MOS gets from its distance field), lies
//         more than `margin` beyond its centre -- nothing near, nothing in front;
//   hit   a point of the scan lies in it;
// anything else (occluded, partly occluded, near a surface, no return) leaves the voxel
// as it was: an occluder adds evidence neither way.  The widening matters: with a plain
// range margin along the ray, a wall at grazing incidence turns a few cm of offset into
// metres of range and every wall voxel looks free between its hits.
//
// A point reads its voxel *before* its own scan updates it: seed = nf >= votes and
// nf >= frac * nr, the ring's rule per voxel.  A voxel not observed for `t_reset` seconds
// starts over, and so does a column when the disk moves on and its slot goes to a new
// cell.  Voxels live on a torus (slot = cell mod N), a column's `gen` counting how often
// its slot changed hands, so a record of an old scan can tell whether its voxel is still
// the same one.
//
// The footprint test needs the nearest return over square windows of up to 65 bins; the
// image's min-filtered copies come from doubling (a window of radius 2r is the minimum of
// four shifted windows of radius r), so each costs four loads a bin.  They are built on the
// rows near the ones the image holds (ring.hpp) and are empty elsewhere.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <vector>

#include "gelifish/mos/ring.hpp"

namespace gelifish {

class VoxMem {
 public:
  struct Config {
    double voxel = 0.25;      // m
    double range = 50.0;      // m, radius of the disk of columns kept around the sensor
    double band_lo = 0.3;     // m over the local plane
    double band_hi = 2.5;
    double margin = 0.5;      // m a return must lie beyond a voxel's centre for it to be free
    double tol = 0.15;        // m of room sideways / in height around the voxel
    double min_range = 3.0;   // m horizontally, the input crop: columns nearer the sensor saw no returns
    double decay = 0.97;      // per observation of a voxel
    double t_reset = 60.0;    // s unobserved: the voxel starts over
    std::size_t keep = 0;     // scans `after` can still be asked about (0 = none)
  };

  explicit VoxMem(const Config& c) : c_(c) {
    rc_ = static_cast<std::int64_t>(std::floor(c.range / c.voxel));
    N_ = 2 * rc_ + 1 + 8;
    LL_ = static_cast<std::int64_t>(std::ceil((c.band_hi - c.band_lo) / c.voxel)) + 1;
    // Slots a column keeps, a voxel's being its z index mod LZ_: 8 m, the band and room for the plane under
    // a far column to move between two visits.  A voxel aliases another only past that, and at 4 m the labels
    // of a hilly drive change.  A power of two, so the mod is a mask.
    LZ_ = 1;
    while (LZ_ < static_cast<std::int64_t>(std::llround(8.0 / c.voxel))) LZ_ <<= 1;
    lzm_ = LZ_ - 1;
    const std::size_t n = static_cast<std::size_t>(N_ * N_ * LZ_);
    nf_.assign(n, 0.0f);
    nr_.assign(n, 0.0f);
    tup_.assign(n, -std::numeric_limits<float>::infinity());
    Nf_.assign(n, 0);
    Nh_.assign(n, 0);
    hit_.assign(n, 0);
    kx_.assign(static_cast<std::size_t>(N_ * N_), std::int64_t(1) << 30);
    ky_.assign(static_cast<std::size_t>(N_ * N_), std::int64_t(1) << 30);
    gen_.assign(static_cast<std::size_t>(N_ * N_), 0);
    for (std::int64_t i = -rc_; i <= rc_; ++i)
      for (std::int64_t j = -rc_; j <= rc_; ++j)
        if (i * i + j * j <= rc_ * rc_) {
          ox_.push_back(i);
          oy_.push_back(j);
        }
    slot_.resize(ox_.size());
  }

  // One scan: `P` (n x 3, aligned-local frame, already cropped) seen from `s`, `plane` =
  // (gz, gx, gy, sx, sy) the local plane, `t` the time.  The ring must already hold this
  // scan.  Afterwards tracked() / vf() / vr() are the points' evidence from *before* the scan.
  void step(const double* P, std::size_t n, const double s[3],
            const double plane[5], double t, const MosRing& ring) {
    build_windows(ring);
    const double d = c_.voxel, b0 = c_.band_lo, b1 = c_.band_hi;
    const double gz = plane[0], gx = plane[1], gy = plane[2], sx = plane[3], sy = plane[4];
    const auto ix0 = static_cast<std::int64_t>(std::floor(s[0] / d));
    const auto iy0 = static_cast<std::int64_t>(std::floor(s[1] / d));
    const std::int64_t K = static_cast<std::int64_t>(ox_.size());
    const std::int64_t depth = LZ_;
    // The clock is kept in single precision, which holds epoch seconds (1.7e9) to 128 s: count from the first scan.
    if (!clock_set_) {
      t0_ = t;
      clock_set_ = true;
    }
    const float tf = static_cast<float>(t - t0_), treset = static_cast<float>(c_.t_reset);
    const float lam = static_cast<float>(c_.decay);
    const float inf = std::numeric_limits<float>::infinity();

    // 1. the disk of columns: fresh where the torus slot held another cell
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0; k < K; ++k) {
      const std::int64_t cx = ix0 + ox_[k], cy = iy0 + oy_[k];
      const std::int64_t sl = mod(cx, N_) * N_ + mod(cy, N_);
      slot_[k] = sl;
      if (kx_[sl] != cx || ky_[sl] != cy) {
        for (std::int64_t z = 0; z < depth; ++z) {
          const std::size_t i = static_cast<std::size_t>(sl * LZ_ + z);
          nf_[i] = 0.0f;
          nr_[i] = 0.0f;
          tup_[i] = -inf;
          Nf_[i] = 0;
          Nh_[i] = 0;
        }
        kx_[sl] = cx;
        ky_[sl] = cy;
        ++gen_[sl];
      }
    }

    // 2. the points: which voxel, and what that voxel knew before this scan
    tr_.assign(n, 0);
    vf_.assign(n, 0.0f);
    vr_.assign(n, 0.0f);
    std::vector<std::size_t> fl;
    std::vector<std::int32_t> pi;
    fl.reserve(n / 2);
    pi.reserve(n / 2);
    for (std::size_t i = 0; i < n; ++i) {
      const auto ix = static_cast<std::int64_t>(std::floor(P[3 * i] / d));
      const auto iy = static_cast<std::int64_t>(std::floor(P[3 * i + 1] / d));
      const auto iz = static_cast<std::int64_t>(std::floor(P[3 * i + 2] / d));
      const std::int64_t ex = ix - ix0, ey = iy - iy0;
      if (ex * ex + ey * ey > rc_ * rc_) continue;
      const double hv = (iz + 0.5) * d - (gz + gx * ((ix + 0.5) * d - sx) + gy * ((iy + 0.5) * d - sy));
      if (!(hv >= b0 && hv < b1)) continue;
      const std::size_t f = static_cast<std::size_t>((mod(ix, N_) * N_ + mod(iy, N_)) * LZ_ + (iz & lzm_));
      const bool live = (tf - tup_[f]) <= treset;
      tr_[i] = 1;
      vf_[i] = live ? nf_[f] : 0.0f;
      vr_[i] = live ? nr_[f] : 0.0f;
      fl.push_back(f);
      pi.push_back(static_cast<std::int32_t>(i));
    }

    // 3. the voxels with a point in them (once each): a hit
    std::vector<std::size_t> uniq;
    uniq.reserve(fl.size() / 2);
    for (std::size_t f : fl) {
      if (hit_[f]) continue;
      hit_[f] = 1;
      uniq.push_back(f);
      if (tf - tup_[f] > treset) {
        nf_[f] = 0.0f;
        nr_[f] = 0.0f;
      }
      nf_[f] = nf_[f] * lam;
      nr_[f] = nr_[f] * lam + 1.0f;
      tup_[f] = tf;
      ++Nh_[f];
    }

    // 4. every other voxel of the band: seen free, or no evidence
    const float res_f = static_cast<float>(ring.res());
    const float pi_f = static_cast<float>(M_PI);
    const std::int64_t naz = ring.naz(), nel = ring.nel();
    const float min_range_f = static_cast<float>(c_.min_range);
    const float margin_f = static_cast<float>(c_.margin);
    const double halfd = 0.5 * d + c_.tol;
#pragma omp parallel for schedule(dynamic, 128)
    for (std::int64_t k = 0; k < K; ++k) {
      const double x = (ix0 + ox_[k] + 0.5) * d, y = (iy0 + oy_[k] + 0.5) * d;
      const double zg = gz + gx * (x - sx) + gy * (y - sy);
      const auto lo = static_cast<std::int64_t>(std::ceil((zg + b0) / d - 0.5));
      const float dx = static_cast<float>(x - s[0]), dy = static_cast<float>(y - s[1]);
      const float dxy = std::hypot(dx, dy);
      if (!(dxy >= min_range_f)) continue;      // inside the crop: no return was kept there
      std::int64_t ia = static_cast<std::int64_t>(std::floor((std::atan2(dy, dx) + pi_f) / res_f));
      ia = mod(ia, naz);
      const std::int64_t sl = slot_[k];
      std::int64_t ie_w = -1;                   // the elevation bin of the column's last voxel, once there is one
      for (std::int64_t j = 0; j < LL_; ++j) {
        const std::int64_t iz = lo + j;
        const double hv = (iz + 0.5) * d - zg;
        if (!(hv >= b0 && hv < b1)) continue;
        const std::size_t f = static_cast<std::size_t>(sl * LZ_ + (iz & lzm_));
        if (hit_[f]) continue;
        const float dz = static_cast<float>((iz + 0.5) * d - s[2]);
        const float rho = std::sqrt(dx * dx + dy * dy + dz * dz);
        // The elevation bin.  The first voxel of a column takes it from the angle; the next ones walk up the
        // table of bin edges (dz only grows along a column).  Within 1e-5 rad of an edge, where rounding
        // decides, it is the angle again, so the bin is always the one the angle gives.
        std::int64_t ie = ie_w;
        bool by_angle = ie < 0;
        if (!by_angle) {
          while (ie + 1 < nel && dz >= dxy * tan_tab_[static_cast<std::size_t>(ie + 1)]) ++ie;
          const float tol = 1e-5f * rho * rho / dxy;
          by_angle = !(dxy > 1e-3f) ||
                     (ie >= 1 && dz - dxy * tan_tab_[static_cast<std::size_t>(ie)] < tol) ||
                     (ie + 1 < nel && dxy * tan_tab_[static_cast<std::size_t>(ie + 1)] - dz < tol);
        }
        if (by_angle) {
          ie = static_cast<std::int64_t>(std::floor((std::atan2(dz, dxy) + pi_f / 2) / res_f));
          ie = std::min<std::int64_t>(std::max<std::int64_t>(ie, 0), nel - 1);
        }
        ie_w = ie;
        const double wf = std::ceil(halfd / (static_cast<double>(std::max(rho, 1e-3f)) * ring.res()));
        std::size_t lvl = 0;
        while (lvl + 1 < kLevels && static_cast<double>(kWin[lvl]) < wf) ++lvl;
        const float b = win(lvl, ie, ia, naz);
        if (!(std::isfinite(b) && b > rho + margin_f)) continue;
        if (tf - tup_[f] > treset) {
          nf_[f] = 0.0f;
          nr_[f] = 0.0f;
        }
        nf_[f] = nf_[f] * lam + 1.0f;
        nr_[f] = nr_[f] * lam + 1.0f;
        tup_[f] = tf;
        ++Nf_[f];
      }
    }
    for (std::size_t f : uniq) hit_[f] = 0;

    if (c_.keep > 0) {
      Rec r;
      r.n = n;
      r.pi = std::move(pi);
      r.f.resize(fl.size());
      r.gen.resize(fl.size());
      r.Nf.resize(fl.size());
      r.Nh.resize(fl.size());
      r.vf.resize(fl.size());
      r.vr.resize(fl.size());
      for (std::size_t i = 0; i < fl.size(); ++i) {
        r.f[i] = fl[i];
        r.gen[i] = gen_[fl[i] / static_cast<std::size_t>(LZ_)];
        r.Nf[i] = Nf_[fl[i]];
        r.Nh[i] = Nh_[fl[i]];
        r.vf[i] = vf_[static_cast<std::size_t>(r.pi[i])];
        r.vr[i] = vr_[static_cast<std::size_t>(r.pi[i])];
      }
      recs_.push_back(std::move(r));
      if (recs_.size() > c_.keep) recs_.pop_front();
    }
  }

  // Per point of the last scan: tracked (in the disk and the band) and the counts
  // its voxel held before that scan.
  const std::vector<std::uint8_t>& tracked() const { return tr_; }
  const std::vector<float>& vf() const { return vf_; }
  const std::vector<float>& vr() const { return vr_; }

  // For the scan `lag` steps back (0 = the last one): per point the free observations and
  // hits its voxel has had since (zero where the voxel went to another cell meanwhile),
  // and the tracked flag and counts as they were at that scan.  False if it is not kept.
  bool after(std::size_t lag, std::vector<float>& ff, std::vector<float>& fh,
             std::vector<std::uint8_t>& tr, std::vector<float>& vf, std::vector<float>& vr) const {
    if (lag >= recs_.size()) return false;
    const Rec& r = recs_[recs_.size() - 1 - lag];
    ff.assign(r.n, 0.0f);
    fh.assign(r.n, 0.0f);
    tr.assign(r.n, 0);
    vf.assign(r.n, 0.0f);
    vr.assign(r.n, 0.0f);
    for (std::size_t i = 0; i < r.f.size(); ++i) {
      const auto p = static_cast<std::size_t>(r.pi[i]);
      tr[p] = 1;
      vf[p] = r.vf[i];
      vr[p] = r.vr[i];
      if (gen_[r.f[i] / static_cast<std::size_t>(LZ_)] == r.gen[i]) {
        ff[p] = static_cast<float>(std::max(0, static_cast<int>(Nf_[r.f[i]]) - r.Nf[i]));
        fh[p] = static_cast<float>(std::max(0, static_cast<int>(Nh_[r.f[i]]) - r.Nh[i]));
      }
    }
    return true;
  }

 private:
  static constexpr std::size_t kLevels = 7;
  static constexpr std::int64_t kWin[kLevels] = {0, 1, 2, 4, 8, 16, 32};   // window radii [bins]

  struct Rec {
    std::size_t n = 0;
    std::vector<std::int32_t> pi, gen, Nf, Nh;
    std::vector<std::size_t> f;
    std::vector<float> vf, vr;
  };

  static std::int64_t mod(std::int64_t a, std::int64_t m) {
    a %= m;
    return a < 0 ? a + m : a;
  }

  // a mod n for a within one n of [0, n): the window loops run it per bin, and a hardware divide by a
  // runtime n there cost more than the whole min filter.
  static std::int64_t wrap(std::int64_t a, std::int64_t n) { return a < 0 ? a + n : (a >= n ? a - n : a); }

  // The newest image min-filtered over +-kWin[l] bins at row e, column a: empty outside the rows kept.
  float win(std::size_t l, std::int64_t e, std::int64_t a, std::int64_t naz) const {
    if (e < wr0_[l] || e > wr1_[l]) return std::numeric_limits<float>::infinity();
    return wp_[l][static_cast<std::size_t>((e - wr0_[l]) * naz + a)];
  }

  // wp_[l] = the newest image min-filtered over +-kWin[l] bins (azimuth wraps, elevation clamps), built by
  // doubling, on the rows wr0_[l] .. wr1_[l] only -- those within kWin[l] of a row the image holds; the
  // others are empty.  wp_[0] is the image itself.  Also the table of bin edges the elevation walk reads.
  void build_windows(const MosRing& ring) {
    const std::int64_t naz = ring.naz(), nel = ring.nel();
    const std::int64_t r0 = ring.newest_row0(), rows = ring.newest_rows();
    const float inf = std::numeric_limits<float>::infinity();
    if (tan_tab_.size() != static_cast<std::size_t>(nel + 1)) {      // edge e of the elevation bins, as a tangent
      tan_tab_.assign(static_cast<std::size_t>(nel + 1), 0.0f);
      for (std::int64_t e = 1; e < nel; ++e)
        tan_tab_[static_cast<std::size_t>(e)] =
            static_cast<float>(std::tan(static_cast<double>(e) * ring.res() - M_PI / 2));
    }
    if (inf_row_.size() != static_cast<std::size_t>(naz)) inf_row_.assign(static_cast<std::size_t>(naz), inf);
    wp_[0] = ring.newest().data();
    wr0_[0] = r0;
    wr1_[0] = r0 + rows - 1;
    const bool narrow = naz <= 2 * kWin[kLevels - 1];              // too narrow for wrap(): the modulo
    auto az = [naz, narrow](std::int64_t a) { return narrow ? mod(a, naz) : wrap(a, naz); };
    auto row = [&](std::size_t l, std::int64_t e) -> const float* {
      return e >= wr0_[l] && e <= wr1_[l] ? wp_[l] + (e - wr0_[l]) * naz : inf_row_.data();
    };
    for (std::size_t l = 1; l < kLevels; ++l) {
      wr0_[l] = rows > 0 ? std::max<std::int64_t>(r0 - kWin[l], 0) : 0;
      wr1_[l] = rows > 0 ? std::min<std::int64_t>(r0 + rows - 1 + kWin[l], nel - 1) : -1;
      win_[l].resize(static_cast<std::size_t>((wr1_[l] - wr0_[l] + 1) * naz));
      wp_[l] = win_[l].data();
      float* const dst = win_[l].data();
      const std::int64_t e0 = wr0_[l], e1 = wr1_[l];
      if (l == 1) {                                   // radius 1 from radius 0: a plain 3x3
#pragma omp parallel for schedule(static)
        for (std::int64_t e = e0; e <= e1; ++e) {
          const float* up = row(0, std::max<std::int64_t>(e - 1, 0));
          const float* mid = row(0, e);
          const float* dn = row(0, std::min<std::int64_t>(e + 1, nel - 1));
          float* out = dst + (e - e0) * naz;
          for (std::int64_t a = 0; a < naz; ++a) {
            const std::int64_t al = az(a - 1), ar = az(a + 1);
            out[a] = std::min({up[al], up[a], up[ar], mid[al], mid[a], mid[ar], dn[al], dn[a], dn[ar]});
          }
        }
      } else {                                         // radius 2r = min of four windows of radius r
        const std::int64_t r = kWin[l - 1];
#pragma omp parallel for schedule(static)
        for (std::int64_t e = e0; e <= e1; ++e) {
          const float* p0 = row(l - 1, std::max<std::int64_t>(e - r, 0));
          const float* p1 = row(l - 1, std::min<std::int64_t>(e + r, nel - 1));
          float* out = dst + (e - e0) * naz;
          for (std::int64_t a = 0; a < naz; ++a) {
            const std::int64_t a0 = az(a - r), a1 = az(a + r);
            out[a] = std::min(std::min(p0[a0], p0[a1]), std::min(p1[a0], p1[a1]));
          }
        }
      }
    }
  }

  Config c_;
  double t0_ = 0.0;                  // the first scan's time: the origin of the single-precision clock
  bool clock_set_ = false;
  std::int64_t rc_ = 0, N_ = 0, LZ_ = 0, LL_ = 0, lzm_ = 0;
  std::vector<float> nf_, nr_, tup_;
  std::vector<std::uint16_t> Nf_, Nh_;
  std::vector<std::uint8_t> hit_;
  std::vector<std::int64_t> kx_, ky_, ox_, oy_, slot_;
  std::vector<std::int32_t> gen_;
  std::vector<float> win_[kLevels];          // levels 1..: the rows built; level 0 is the ring's image
  const float* wp_[kLevels] = {};
  std::int64_t wr0_[kLevels] = {}, wr1_[kLevels] = {};
  std::vector<float> tan_tab_, inf_row_;
  std::vector<std::uint8_t> tr_;
  std::vector<float> vf_, vr_;
  std::deque<Rec> recs_;
};

}  // namespace gelifish
