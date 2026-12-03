// The keypoint lane's stateful core: the accumulation buffer, the detector
// over it, and the persistent tracks.
//
// Per scan, the caller hands in the scan's plane (the one ground reference
// GS's, already in the aligned-local frame), the sensor, the lattice window and
// the stamp, then runs accumulate -> detect -> associate_and_update -> prune ->
// refresh_shapes.  The state -- buffer and tracks -- lives here across scans.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gelifish/common/lattice.hpp"
#include "gelifish/config.hpp"
#include "gelifish/mos/ring.hpp"
#include "gelifish/common/rangebin.hpp"
#include "gelifish/common/voxel.hpp"
#include "gelifish/keypoints/window.hpp"

namespace gelifish {

// Distinct values of a small-cardinality integer array, ascending: the buffer
// holds a few hundred thousand scan ids drawn from ~11 distinct values, so a
// counting pass beats an O(n log n) sort, and this is only a diagnostic count.
inline std::vector<std::int64_t> distinct_sorted(const std::int64_t* v,
                                                 std::size_t n) {
  if (n == 0) return {};
  std::int64_t lo = v[0], hi = v[0];
  for (std::size_t i = 1; i < n; ++i) {
    lo = std::min(lo, v[i]);
    hi = std::max(hi, v[i]);
  }
  const auto span = static_cast<std::uint64_t>(hi - lo) + 1;
  if (span <= (std::uint64_t(1) << 20)) {
    std::vector<char> seen(span, 0);
    for (std::size_t i = 0; i < n; ++i) seen[v[i] - lo] = 1;
    std::vector<std::int64_t> out;
    for (std::uint64_t i = 0; i < span; ++i) {
      if (seen[i]) out.push_back(lo + static_cast<std::int64_t>(i));
    }
    return out;
  }
  std::vector<std::int64_t> out(v, v + n);
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

// The first key >= k at or after `from`, for a search whose keys only grow (the columns of a sweep over the
// sorted buffer): a short stretch is tried before the whole rest, the next column being a few keys on.
inline const std::int64_t* seek(const std::int64_t* from, const std::int64_t* end, std::int64_t k) {
  const std::int64_t* w = from + std::min<std::ptrdiff_t>(end - from, 64);
  const std::int64_t* f = std::lower_bound(from, w, k);
  return (f == w && w != end) ? std::lower_bound(w, end, k) : f;
}

// Greedy nearest-first association within each slice, returning the accepted
// (track, detection) index pairs in the order the greedy loop took them.
inline std::vector<std::pair<std::size_t, std::size_t>> gate_match_core(
    const double* dp, const std::int64_t* dsl, std::size_t nd, const double* mp,
    const std::int64_t* tsl, std::size_t nt, double gate_radius) {
  std::vector<std::pair<std::size_t, std::size_t>> out;
  if (nd == 0 || nt == 0) return out;
  const double r2 = gate_radius * gate_radius;

  std::vector<std::int64_t> slices(dsl, dsl + nd);
  std::sort(slices.begin(), slices.end());
  slices.erase(std::unique(slices.begin(), slices.end()), slices.end());

  std::vector<char> claimed(nt, 0);
  std::vector<std::size_t> dsel, tsel;
  struct Pair { double d2; std::uint32_t di, ti; };
  std::vector<Pair> gated;

  for (const std::int64_t s : slices) {
    dsel.clear(); tsel.clear();
    for (std::size_t i = 0; i < nd; ++i) if (dsl[i] == s) dsel.push_back(i);
    for (std::size_t i = 0; i < nt; ++i) if (tsl[i] == s) tsel.push_back(i);
    if (dsel.empty() || tsel.empty()) continue;

    gated.clear();
    for (std::size_t a = 0; a < dsel.size(); ++a) {
      const double* q = dp + 3 * dsel[a];
      for (std::size_t b = 0; b < tsel.size(); ++b) {
        const double* r = mp + 3 * tsel[b];
        const double ex = q[0] - r[0], ey = q[1] - r[1], ez = q[2] - r[2];
        const double d2 = ex * ex + ey * ey + ez * ez;
        if (d2 <= r2) {
          gated.push_back({d2, static_cast<std::uint32_t>(a),
                           static_cast<std::uint32_t>(b)});
        }
      }
    }
    if (gated.empty()) continue;
    std::stable_sort(gated.begin(), gated.end(),
                     [](const Pair& x, const Pair& y) { return x.d2 < y.d2; });

    std::vector<char> used_d(dsel.size(), 0);
    for (const Pair& g : gated) {
      if (used_d[g.di] || claimed[tsel[g.ti]]) continue;
      used_d[g.di] = 1;
      claimed[tsel[g.ti]] = 1;
      out.emplace_back(tsel[g.ti], dsel[g.di]);
    }
  }
  return out;
}

// The accumulation buffer: one centroid per occupied buffer_voxel, held in
// ascending key order.  `xyz` is flat row-major (n, 3).  `sid` is the scan
// that first inserted the voxel (provenance for the buffer-depth diagnostic,
// nothing in the keypoint estimate reads it).  `cnt` counts the input voxels
// merged in; `wsum` is the total merge weight, which equals `cnt` under count
// weighting and sums count / range^2 under range weighting.
struct BufferState {
  std::vector<double> xyz, wsum;
  std::vector<std::int64_t> sid, key, cnt;
  std::int64_t origin[3] = {0, 0, 0};
  std::vector<std::int64_t> sid_uniq;
  // The next buffer is built here and swapped in, so a scan allocates nothing.
  std::vector<double> xyz2, wsum2;
  std::vector<std::int64_t> sid2, key2, cnt2;

  std::size_t size() const { return sid.size(); }
};

// Evict what left the ROI, then merge the newest scan in, in place.  Returns
// {n_marginalized, n_rejected}.
//
// `range_weight` (centroid mode only) weights each scan's contribution to a
// voxel by count / max(r, 1 m)^2, r the range from the sensor that saw it: an
// inverse-variance weight for a lateral error that grows with range.  A close
// pass then overrides a voxel first seen from far away, and later far scans
// barely move it.  Off, the weight is the count alone.
inline std::pair<std::int64_t, std::int64_t> accumulate_buffer(
    BufferState& b, const double* Pv, std::size_t nn, const std::int64_t* pvc,
    std::int64_t k, const double sensor[3], double buffer_voxel, bool centroid,
    bool range_weight, const Ground& g, double xy_max, double z_min,
    double z_max, std::int64_t key_rebase) {
  const std::size_t bn = b.size();
  std::vector<std::int64_t> before;
  before.swap(b.sid_uniq);                 // the scans the buffer holds now, as the last call left them

  // --- evict: the ROI test, preserving ascending key order, compacting in place.
  const double r2 = xy_max * xy_max;
  std::size_t kn = 0;
  for (std::size_t i = 0; i < bn; ++i) {
    const double x = b.xyz[3 * i], y = b.xyz[3 * i + 1], z = b.xyz[3 * i + 2];
    const double dx = x - sensor[0], dy = y - sensor[1];
    const double zr = z - g.at(x, y);
    if (!((dx * dx + dy * dy <= r2) && zr >= z_min - 2.0 && zr < z_max + 2.0)) continue;
    if (kn != i) {
      b.xyz[3 * kn] = x; b.xyz[3 * kn + 1] = y; b.xyz[3 * kn + 2] = z;
      b.sid[kn] = b.sid[i]; b.key[kn] = b.key[i]; b.cnt[kn] = b.cnt[i]; b.wsum[kn] = b.wsum[i];
    }
    ++kn;
  }
  b.xyz.resize(3 * kn); b.wsum.resize(kn);
  b.sid.resize(kn); b.key.resize(kn); b.cnt.resize(kn);
  std::vector<double>& xyz = b.xyz;
  std::vector<double>& wsum = b.wsum;
  std::vector<std::int64_t>& sid = b.sid;
  std::vector<std::int64_t>& key = b.key;
  std::vector<std::int64_t>& cnt = b.cnt;

  // --- re-base the key origin if the platform has driven far from it.
  std::int64_t org[3];
  bool rebase = false;
  for (int a = 0; a < 3; ++a) {
    org[a] = b.origin[a];
    const auto sv = static_cast<std::int64_t>(std::floor(sensor[a] / buffer_voxel));
    if (std::llabs(sv - b.origin[a]) > key_rebase) rebase = true;
  }
  if (rebase) {
    for (int a = 0; a < 3; ++a) {
      org[a] = static_cast<std::int64_t>(std::floor(sensor[a] / buffer_voxel));
    }
    if (kn) voxel_keys(xyz.data(), kn, buffer_voxel, org, key.data());
  }

  // Merge weight of one scan voxel: its count, divided by the squared range
  // under range weighting (floored at 1 m so a near return cannot dominate
  // without bound).
  auto weight = [&](const double* q, std::int64_t c) {
    if (!range_weight) return static_cast<double>(c);
    const double dx = q[0] - sensor[0], dy = q[1] - sensor[1], dz = q[2] - sensor[2];
    return static_cast<double>(c) / std::max(dx * dx + dy * dy + dz * dz, 1.0);
  };

  // --- merge the new scan.
  std::int64_t n_merged = 0;
  std::vector<std::size_t> at;
  std::vector<char> seen;
  std::vector<std::uint32_t> ord;
  std::vector<std::int64_t> nk;
  if (nn > 0) {
    nk.resize(nn);
    voxel_keys(Pv, nn, buffer_voxel, org, nk.data());
    ord = stable_key_order(nk);
    at.resize(nn);
    seen.assign(nn, 0);
    auto lo = key.begin();
    for (std::size_t i = 0; i < nn; ++i) {
      const std::int64_t kk = nk[ord[i]];
      lo = std::lower_bound(lo, key.end(), kk);
      at[i] = static_cast<std::size_t>(lo - key.begin());
      if (at[i] < kn && key[at[i]] == kk) { seen[i] = 1; ++n_merged; }
    }
    if (n_merged && centroid) {
      for (std::size_t i = 0; i < nn; ++i) {
        if (!seen[i]) continue;
        const std::size_t j = at[i];
        const double* q = Pv + 3 * static_cast<std::size_t>(ord[i]);
        const std::int64_t c = pvc ? pvc[ord[i]] : 1;
        // Count weighting reads the integer count.
        const double w_old = range_weight ? wsum[j] : static_cast<double>(cnt[j]);
        const double w_new = weight(q, c);
        for (int a = 0; a < 3; ++a) {
          xyz[3 * j + a] = (xyz[3 * j + a] * w_old + q[a] * w_new) / (w_old + w_new);
        }
        wsum[j] += w_new;
        cnt[j] += c;
      }
    }
  }

  // --- emit: merge the sorted fresh block into the surviving buffer, runs of
  //     survivors going as one memcpy.
  const std::size_t fresh_n = nn - static_cast<std::size_t>(n_merged);
  const std::size_t m = kn + fresh_n;
  std::vector<double>& oxyz = b.xyz2;
  std::vector<double>& owsum = b.wsum2;
  std::vector<std::int64_t>& osid = b.sid2;
  std::vector<std::int64_t>& okey = b.key2;
  std::vector<std::int64_t>& ocnt = b.cnt2;
  oxyz.resize(m * 3); owsum.resize(m);          // every entry is written below
  osid.resize(m); okey.resize(m); ocnt.resize(m);
  std::size_t bi = 0, oi = 0;
  auto flush_to = [&](std::size_t upto) {
    if (upto <= bi) return;
    const std::size_t run = upto - bi;
    std::memcpy(oxyz.data() + 3 * oi, xyz.data() + 3 * bi, run * 3 * sizeof(double));
    std::memcpy(osid.data() + oi, sid.data() + bi, run * sizeof(std::int64_t));
    std::memcpy(okey.data() + oi, key.data() + bi, run * sizeof(std::int64_t));
    std::memcpy(ocnt.data() + oi, cnt.data() + bi, run * sizeof(std::int64_t));
    std::memcpy(owsum.data() + oi, wsum.data() + bi, run * sizeof(double));
    bi = upto; oi += run;
  };
  for (std::size_t i = 0; i < nn; ++i) {
    if (seen[i]) continue;
    flush_to(at[i]);
    const double* q = Pv + 3 * static_cast<std::size_t>(ord[i]);
    oxyz[3 * oi] = q[0]; oxyz[3 * oi + 1] = q[1]; oxyz[3 * oi + 2] = q[2];
    osid[oi] = k; okey[oi] = nk[ord[i]];
    ocnt[oi] = pvc ? pvc[ord[i]] : 1;
    owsum[oi] = weight(q, ocnt[oi]);
    ++oi;
  }
  flush_to(kn);

  b.xyz.swap(oxyz);
  b.sid.swap(osid);
  b.key.swap(okey);
  b.cnt.swap(ocnt);
  b.wsum.swap(owsum);
  for (int a = 0; a < 3; ++a) b.origin[a] = org[a];
  b.sid_uniq = distinct_sorted(b.sid.data(), b.size());

  std::vector<std::int64_t> gone;
  std::set_difference(before.begin(), before.end(), b.sid_uniq.begin(),
                      b.sid_uniq.end(), std::back_inserter(gone));
  return {static_cast<std::int64_t>(gone.size()), n_merged};
}

// The kernel's scalar parameters, in metres (estimator_params() derives them
// from the user config).
struct EstimatorParams {
  double buffer_voxel = 0.5;
  bool centroid = false;             // buffer_update == "centroid"
  bool range_weight = false;         // buffer_weight == "range"
  double xy_max = 100.0;
  double z_min = 0.0;
  double z_max = 20.0;
  std::int64_t key_rebase = std::int64_t(1) << (kKeyBits - 2);
  // Detector lattice / geometry.
  std::int64_t N_h = 10;
  double cell_size = 1.0;
  std::int64_t window = 3;            // NMS window (odd)
  std::int64_t max_kp_per_slice = 0;   // 0 = no cap
  // Track update and persistence test.
  double gate_radius = 0.75;
  double novel_frac = 0.35;
  double l_hit = 0.85;
  double l_miss = -0.40;              // per seen-through miss
  double l_clamp = 8.0;
  double tau_logodds = 2.0;
  std::int64_t m_min_novel = 4;
  // Seen-through miss: an unmatched track whose cell the scan saw *past*
  // (every non-ground return in the cell's angular footprint lies beyond the
  // track by more than the margin) is missed, even though the cell got no
  // returns.  Read from the ring attached with `attach_ring`.
  bool see_through = false;
  double see_through_margin = 1.0;    // metres
  std::int64_t assoc_recency = 20;
  // Surface shape: a ball of this radius (metres) over the buffer's points.
  double shape_radius = 1.5;
  std::int64_t shape_min_points = 8;
};

// The kernel's parameters from the user config (validated): lattice units to metres, the buffer's options.
inline EstimatorParams estimator_params(const KeypointConfig& c) {
  c.validate();
  EstimatorParams k;
  k.xy_max = c.xy_max;
  k.z_min = c.z_min;
  k.z_max = c.z_max;
  k.N_h = c.N_h;
  k.cell_size = c.cell_size;
  k.window = c.window;
  k.max_kp_per_slice = c.max_kp_per_slice;
  k.novel_frac = c.novel_frac;
  k.l_hit = c.l_hit;
  k.l_miss = c.l_miss;
  k.l_clamp = c.l_clamp;
  k.tau_logodds = c.tau_logodds;
  k.m_min_novel = c.m_min_novel;
  k.see_through = c.see_through;
  k.see_through_margin = c.see_through_margin;
  k.assoc_recency = c.assoc_recency;
  k.shape_min_points = c.shape_min_points;
  k.gate_radius = c.gate_cells * c.cell_size;          // the kernel takes metres
  k.buffer_voxel = c.voxel();
  k.shape_radius = c.shape_radius * c.voxel();
  k.centroid = c.buffer_update == "centroid";
  k.range_weight = c.buffer_weight == "range";
  return k;
}

// A persistent keypoint track.  The derived quantities (t_ref, shape class)
// are computed where they are needed rather than stored.
// `mu`/`Sigma_support`/`Sigma_shape` are in the gravity-aligned local frame.
// Evidence and position quality are kept apart: `logodds` reads hits and
// seen-through misses (n_miss), the existence evidence; a scan that resampled
// the track's cell without a match (n_flicker) says the detection moved, not
// that the structure went, and only counts.
enum class KpState : int { kCandidate = 0, kPersistent = 1 };

struct Keypoint {
  std::int64_t id;
  double mu[3];
  std::int64_t slice_id;
  std::int64_t cell[2];
  KpState state = KpState::kCandidate;

  std::int64_t n_novel = 0;
  std::int64_t n_seen = 0;
  std::int64_t n_miss = 0;            // seen-through misses
  std::int64_t n_flicker = 0;         // resampled, unmatched
  double logodds = 0.0;
  double score = 0.0;

  std::int64_t first_scan = -1;
  std::int64_t last_scan = -1;
  std::int64_t last_novel_scan = -1;

  double first_stamp = 0.0;
  double last_novel_stamp = 0.0;
  double St = 0.0;                   // sum of novel observation stamps

  double S1[3] = {0, 0, 0};          // running position sum, novel only
  double M2[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};  // scatter of the novel detections about their running mean (Welford)

  // Covariance of the buffer points in the cell and slice of the latest novel
  // detection (the points whose centroid it is), and their number.
  double Sigma_support[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  std::int64_t n_support = 0;

  double Sigma_shape[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  std::int64_t n_shape = 0;
  bool shape_ok = false;
};

// One detector pass, as flat arrays (p is (D,3), cell is (D,2)).
struct Detections {
  std::vector<double> p;
  std::vector<std::int64_t> slice_id;
  std::vector<std::int64_t> cell;
  std::vector<double> score;
  std::vector<std::int64_t> key;
  std::vector<char> novel;
  std::vector<double> support;         // (D, 6) xx yy zz xy xz yz of the cell's points
  std::vector<double> support_n;       // their number
  std::size_t size() const { return slice_id.size(); }
};

// Per-scan diagnostics of `Estimator::update`.
struct KeypointReport {
  std::int64_t n_buffer_points = 0, n_buffer_scans = 0, n_scans_marginalized = 0;
  std::int64_t n_detections = 0, n_novel_detections = 0;
  std::int64_t n_matched = 0, n_spawned = 0, n_missed = 0, n_active = 0, n_dropped = 0;
  std::int64_t n_tracks = 0, n_persistent = 0;
  std::int64_t n_buffer_rejected = 0;   // new points landing in occupied voxels
};

// Keypoints as flat arrays, in the estimator's chain order (live tracks, then retired ones), in the frame of the
// points the estimator was given: p (K, 3); the covariances (K, 9) row-major 3x3.
struct Keypoints {
  std::vector<double> p, Sigma_pos, Sigma_shape, Sigma_support;
  std::vector<std::int64_t> ids, last_scan, n_novel, n_miss, n_flicker;
  std::vector<double> t_ref, logodds;
  std::vector<std::uint8_t> shape_ok;   // Sigma_shape from an accepted neighbourhood that held points
  std::size_t size() const { return ids.size(); }
};

// The estimator.  Owns the accumulation buffer and the tracks; update() takes a
// scan through the whole keypoint lane (the primitives it sequences stay public).
class Estimator {
 public:
  explicit Estimator(const EstimatorParams& cfg) : cfg_(cfg) {}
  explicit Estimator(const KeypointConfig& c) : cfg_(estimator_params(c)) {}

  void set_ground(double gz, double gx, double gy) {
    gz_ = gz; gx_ = gx; gy_ = gy;
  }
  void set_sensor(double x, double y, double z) {
    sensor_[0] = x; sensor_[1] = y; sensor_[2] = z;
  }
  void set_lattice(std::int64_t ix0, std::int64_t iy0, std::int64_t W,
                   std::int64_t H) {
    ix0_ = ix0; iy0_ = iy0; W_ = W; H_ = H;
  }
  void set_stamp(double s) { stamp_ = s; }

  // The ring the seen-through test reads: its newest scan's nearest non-ground and
  // farthest returns per bin (`MosRing::push` with ground flags).  It must already
  // hold the newest scan when `associate_and_update` runs.  Not owned.
  void attach_ring(const MosRing* r) { ring_ = r; }

  // Fold one buffer-voxel-deduped scan into the buffer.
  std::pair<std::int64_t, std::int64_t> accumulate(
      const double* Pv, std::size_t nn, const std::int64_t* pvc,
      std::int64_t k) {
    const Ground g = ground();
    return accumulate_buffer(buf_, Pv, nn, pvc, k, sensor_, cfg_.buffer_voxel,
                             cfg_.centroid, cfg_.range_weight, g, cfg_.xy_max,
                             cfg_.z_min,
                             cfg_.z_max, cfg_.key_rebase);
  }

  const BufferState& buffer() const { return buf_; }

  // For every buffer cell (keys[j], count[j]), the fraction of
  // its voxels the newest scan `Pv` resampled.  Returns that coverage aligned
  // with `keys` (its own key set is `keys`, so only the coverage is returned).
  std::vector<double> novel_counts(const double* Pv, std::size_t n_pv,
                                   const std::int64_t* keys,
                                   const double* count, std::size_t C) const {
    std::vector<double> cov(C, 0.0);
    if (n_pv && C) {
      const Ground g = ground();
      const Lattice L{cfg_.z_min, cfg_.z_max, cfg_.cell_size, cfg_.N_h,
                      ix0_, iy0_, W_, H_};
      const double dz = slice_thickness(L);
      std::vector<std::int64_t> pk;
      pk.reserve(n_pv);
      for (std::size_t i = 0; i < n_pv; ++i) {
        std::int64_t key = 0;
        if (lattice_key(Pv + 3 * i, g, L, dz, key)) pk.push_back(key);
      }
      std::sort(pk.begin(), pk.end());
      std::size_t i = 0;
      while (i < pk.size()) {
        const std::int64_t key = pk[i];
        std::size_t j = i;
        while (j < pk.size() && pk[j] == key) ++j;
        const auto* f = std::lower_bound(keys, keys + C, key);
        if (f != keys + C && *f == key) {
          cov[static_cast<std::size_t>(f - keys)] = static_cast<double>(j - i);
        }
        i = j;
      }
    }
    for (std::size_t j = 0; j < C; ++j) {
      cov[j] /= std::max(count[j], 1.0);
    }
    return cov;
  }

  // Per slice, a BEV image of zmax-zmin, non-max suppression, then the
  // surviving cells as detections.  `cov` is the novelty coverage from
  // `novel_counts`, used to mark each detection novel (>= novel_frac);
  // `spread` (C, 6) the covariance of each cell's points, the support.
  Detections detect(const std::int64_t* keys, const double* count,
                    const double* zmin, const double* zmax, const double* sx,
                    const double* sy, const double* sz, const double* cov,
                    const double* spread, std::size_t C) const {
    Detections out;
    if (C == 0) return out;
    const std::int64_t area = W_ * H_;
    const std::int64_t pad = cfg_.window / 2;
    const double thr = 0.5 * (cfg_.z_max - cfg_.z_min) / static_cast<double>(cfg_.N_h);
    std::vector<double> img(static_cast<std::size_t>(area), 0.0);

    std::size_t p = 0;
    for (std::int64_t s = 0; s < cfg_.N_h; ++s) {
      const std::size_t lo = p;
      while (p < C && keys[p] / area == s) ++p;
      const std::size_t hi = p;
      if (lo == hi) continue;

      for (std::size_t j = lo; j < hi; ++j) img[keys[j] % area] = zmax[j] - zmin[j];

      // Non-max suppression: a written cell survives if no in-window neighbour
      // is strictly higher (ties keep both, as the separable filter does) and
      // it clears the threshold.  Only written cells can win -- an empty cell
      // holds 0 and thr > 0 -- so the sparse rows are all that need testing,
      // and they are already in ascending flat-cell order.
      std::vector<std::size_t> rows;
      for (std::size_t j = lo; j < hi; ++j) {
        const std::int64_t flat = keys[j] % area;
        const std::int64_t cx = flat % W_, cy = flat / W_;
        const double v = zmax[j] - zmin[j];
        bool ismax = true;
        for (std::int64_t dy = -pad; dy <= pad && ismax; ++dy) {
          const std::int64_t ny = cy + dy;
          if (ny < 0 || ny >= H_) continue;
          for (std::int64_t dx = -pad; dx <= pad; ++dx) {
            const std::int64_t nx = cx + dx;
            if (nx < 0 || nx >= W_) continue;
            if (img[ny * W_ + nx] > v) { ismax = false; break; }
          }
        }
        if (ismax && v >= thr) rows.push_back(j);
      }
      for (std::size_t j = lo; j < hi; ++j) img[keys[j] % area] = 0.0;
      if (rows.empty()) continue;

      // Cap per slice: keep the highest-scoring, ordered ascending by score
      // (stable among exact ties).  At base InLiER's 256 it bites (KAIST05
      // Ouster: ~27% of detections), which is why the default is no cap (0).
      if (cfg_.max_kp_per_slice > 0 &&
          static_cast<std::int64_t>(rows.size()) > cfg_.max_kp_per_slice) {
        std::stable_sort(rows.begin(), rows.end(),
                         [&](std::size_t a, std::size_t b) {
                           return (zmax[a] - zmin[a]) < (zmax[b] - zmin[b]);
                         });
        rows.erase(rows.begin(),
                   rows.end() - cfg_.max_kp_per_slice);
      }

      for (const std::size_t j : rows) {
        const double n = count[j];
        out.p.push_back(sx[j] / n);
        out.p.push_back(sy[j] / n);
        out.p.push_back(sz[j] / n);
        out.slice_id.push_back(s);
        const std::int64_t flat = keys[j] % area;
        out.cell.push_back(flat % W_ + ix0_);
        out.cell.push_back(flat / W_ + iy0_);
        out.score.push_back(zmax[j] - zmin[j]);
        out.key.push_back(keys[j]);
        out.novel.push_back(cov[j] >= cfg_.novel_frac ? 1 : 0);
        out.support.insert(out.support.end(), spread + 6 * j, spread + 6 * j + 6);
        out.support_n.push_back(n);
      }
    }
    return out;
  }

  // --- track stage ---------------------------------------------------------
  // Match detections to tracks, fold in the novel ones, miss the tracks the
  // scan saw past, count the resampled-but-unmatched ones, spawn the rest.
  // Returns (n_matched, n_spawned, n_missed, n_active), n_missed the
  // seen-through misses.  `det_*` are the detector's parallel arrays
  // (`det_support` (nd, 6), `det_support_n` (nd)); `nc_key`/`nc_cov` are the
  // novelty coverage table (sorted cell keys and their resampled fraction).
  std::array<std::int64_t, 4> associate_and_update(
      const double* det_p, const std::int64_t* det_slice,
      const std::int64_t* det_cell, const double* det_score,
      const bool* det_novel, const double* det_support,
      const double* det_support_n, std::size_t nd, const std::int64_t* nc_key,
      const double* nc_cov, std::size_t ncn, std::int64_t k) {
    // Spatial ROI membership over the pre-existing tracks, kept for pruning;
    // eligibility layers recency on top of it.
    active_ = active_mask();
    std::vector<std::size_t> active_idx;
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
      if (active_[i] && (k - tracks_[i].last_scan) <= cfg_.assoc_recency) {
        active_idx.push_back(i);
      }
    }
    const std::int64_t n_active = static_cast<std::int64_t>(active_idx.size());

    // matched: (global track index, detection index), in gate order.
    std::vector<std::pair<std::size_t, std::size_t>> matched;
    std::vector<char> det_matched(nd, 0);
    if (nd && !active_idx.empty()) {
      std::vector<double> mu(3 * active_idx.size());
      std::vector<std::int64_t> tsl(active_idx.size());
      for (std::size_t a = 0; a < active_idx.size(); ++a) {
        const Keypoint& t = tracks_[active_idx[a]];
        mu[3 * a] = t.mu[0]; mu[3 * a + 1] = t.mu[1]; mu[3 * a + 2] = t.mu[2];
        tsl[a] = t.slice_id;
      }
      // Greedy nearest-first within a slice; `gate_match_core` returns pairs
      // (track-local, det) in the order the greedy loop took them.
      for (const auto& pr : gate_match_core(det_p, det_slice, nd, mu.data(),
                                            tsl.data(), active_idx.size(),
                                            cfg_.gate_radius)) {
        det_matched[pr.second] = 1;
        // A non-novel detection is read off points the buffer still holds;
        // if the scan saw straight past them, whatever was there has gone.
        // Not a match: the track falls through to the miss rule below.
        if (!det_novel[pr.second] && cfg_.see_through &&
            seen_through(tracks_[active_idx[pr.first]])) continue;
        matched.emplace_back(active_idx[pr.first], pr.second);
      }
    }
    const std::int64_t n_matched = static_cast<std::int64_t>(matched.size());

    // Matched tracks: bookkeeping now, novel ones observed after the misses.
    // (order does not matter -- each track is touched at most once.)
    for (const auto& m : matched) {
      Keypoint& t = tracks_[m.first];
      t.last_scan = k;
      t.n_seen += 1;
      t.score = det_score[m.second];
      if (det_novel[m.second]) {
        t.cell[0] = det_cell[2 * m.second];
        t.cell[1] = det_cell[2 * m.second + 1];
        observe_one(t, det_p + 3 * m.second, det_support + 6 * m.second,
                    det_support_n[m.second], k);
      }
    }

    // Unmatched tracks: a miss (evidence against) only when the scan saw past
    // the track; a resampled cell without a match is a flicker, counted only.
    std::int64_t n_missed = 0;
    std::vector<char> matched_track(tracks_.size(), 0);
    for (const auto& m : matched) matched_track[m.first] = 1;
    for (const std::size_t i : active_idx) {
      if (matched_track[i]) continue;
      std::int64_t key = 0;
      if (!track_cell_key(tracks_[i], key)) continue;   // off-lattice: no info
      Keypoint& t = tracks_[i];
      if (cfg_.see_through && seen_through(t)) {
        t.n_miss += 1;
        t.logodds = std::min(std::max(t.logodds + cfg_.l_miss, -cfg_.l_clamp),
                             cfg_.l_clamp);
        decide(t);
        ++n_missed;
      } else if (is_fresh(nc_key, nc_cov, ncn, key)) {
        t.n_flicker += 1;
      }
    }

    // Spawns: novel detections nothing claimed, in detection order (ids follow).
    std::int64_t n_spawned = 0;
    for (std::size_t di = 0; di < nd; ++di) {
      if (det_matched[di] || !det_novel[di]) continue;
      Keypoint& t = spawn(det_p + 3 * di, det_slice[di], det_cell + 2 * di,
                          det_score[di], k);
      active_.push_back(1);                    // a spawn is inside the ROI
      observe_one(t, det_p + 3 * di, det_support + 6 * di, det_support_n[di], k);
      ++n_spawned;
    }
    return {n_matched, n_spawned, n_missed, n_active};
  }

  // Drop ruled-out candidates and retire settled persistent tracks, using the
  // spatial-active mask left by `associate_and_update` (extended True for this
  // scan's spawns).  Returns n_dropped.
  std::int64_t prune(std::int64_t k) {
    if (tracks_.empty()) return 0;
    std::vector<Keypoint> keep;
    keep.reserve(tracks_.size());
    std::int64_t dropped = 0;
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
      Keypoint& t = tracks_[i];
      const bool inside = i < active_.size() ? active_[i] != 0 : true;
      if (t.state == KpState::kPersistent) {
        if (!inside && (k - t.last_scan) > cfg_.assoc_recency) {
          retired_.push_back(t);
          retired_at_.push_back(k);
        } else {
          keep.push_back(t);
        }
      } else if (inside && t.logodds > -cfg_.tau_logodds) {
        keep.push_back(t);
      } else {
        ++dropped;
      }
    }
    tracks_.swap(keep);
    return dropped;
  }

  // Recompute Sigma_shape for every persistent track whose whole neighbourhood
  // is still inside the buffer: the covariance of the buffer points within
  // shape_radius of the track (one point per buffer voxel).  The buffer is in
  // ascending key order and z is the key's lowest field, so each (x, y) voxel
  // column of the ball's bounding cube is one lower_bound and a short run.
  void refresh_shapes() {
    const std::size_t N = buf_.size();
    if (N == 0) return;
    const double v = cfg_.buffer_voxel, r = cfg_.shape_radius, rr = r * r;
    const auto nv = static_cast<std::int64_t>(std::ceil(r / v));
    const double margin = std::max(cfg_.xy_max - r, 0.0);
    const double m2 = margin * margin;
    const std::int64_t* key = buf_.key.data();
    const std::int64_t* const kend = key + N;
    const double* xyz = buf_.xyz.data();
    const auto n_tracks = static_cast<std::int64_t>(tracks_.size());

    // Tracks are independent: each reads the buffer and writes its own shape.
#pragma omp parallel for schedule(dynamic, 32)
    for (std::int64_t ti = 0; ti < n_tracks; ++ti) {
      Keypoint& t = tracks_[static_cast<std::size_t>(ti)];
      if (t.state != KpState::kPersistent) continue;
      const double ex = t.mu[0] - sensor_[0], ey = t.mu[1] - sensor_[1];
      if (ex * ex + ey * ey > m2) continue;

      std::int64_t c[3];
      for (int a = 0; a < 3; ++a) {
        c[a] = static_cast<std::int64_t>(std::floor(t.mu[a] / v)) - buf_.origin[a];
      }
      // Sums of the offsets from mu, not of the coordinates: no cancellation.
      double n = 0.0, S1[3] = {0, 0, 0}, S2[6] = {0, 0, 0, 0, 0, 0};
      const std::int64_t* f = key;
      for (std::int64_t dx = -nv; dx <= nv; ++dx) {
        for (std::int64_t dy = -nv; dy <= nv; ++dy) {
          const std::int64_t lo = pack_voxel(c[0] + dx, c[1] + dy, c[2] - nv);
          const std::int64_t hi = pack_voxel(c[0] + dx, c[1] + dy, c[2] + nv);
          // The sweep's columns come in ascending key order: each search starts where the last run ended.
          for (f = seek(f, kend, lo); f != kend && *f <= hi; ++f) {
            const double* q = xyz + 3 * static_cast<std::size_t>(f - key);
            const double X = q[0] - t.mu[0], Y = q[1] - t.mu[1], Z = q[2] - t.mu[2];
            if (X * X + Y * Y + Z * Z > rr) continue;
            n += 1.0;
            S1[0] += X; S1[1] += Y; S1[2] += Z;
            S2[0] += X * X; S2[1] += Y * Y; S2[2] += Z * Z;
            S2[3] += X * Y; S2[4] += X * Z; S2[5] += Y * Z;
          }
        }
      }
      if (n <= 0.0) continue;                  // no support: leave shape as is
      const double mx = S1[0] / n, my = S1[1] / n, mz = S1[2] / n;
      t.Sigma_shape[0] = S2[0] / n - mx * mx;
      t.Sigma_shape[4] = S2[1] / n - my * my;
      t.Sigma_shape[8] = S2[2] / n - mz * mz;
      t.Sigma_shape[1] = t.Sigma_shape[3] = S2[3] / n - mx * my;
      t.Sigma_shape[2] = t.Sigma_shape[6] = S2[4] / n - mx * mz;
      t.Sigma_shape[5] = t.Sigma_shape[7] = S2[5] / n - my * mz;
      t.n_shape = static_cast<std::int64_t>(n);
      t.shape_ok = n >= static_cast<double>(cfg_.shape_min_points);
    }
  }

  const std::vector<Keypoint>& tracks() const { return tracks_; }
  const std::vector<Keypoint>& retired() const { return retired_; }
  // Index into retired() of the first track retired at scan k0 or later.  The
  // ones before it retired earlier, so their last_scan is before k0 as well.
  std::size_t retired_from(std::int64_t k0) const {
    return static_cast<std::size_t>(
        std::lower_bound(retired_at_.begin(), retired_at_.end(), k0) - retired_at_.begin());
  }
  std::int64_t n_persistent() const { return n_persistent_; }

  // One scan through the whole lane: `Pa` its points in the aligned-local frame, (n, 3) row-major (the map takes
  // what it is given; the pipeline drops the movers first), `sensor` the sensor position there, `plane` GS's plane
  // there, `stamp` its time and `k` its index.  With see_through the attached ring must already hold this scan.
  KeypointReport update(const double* Pa, std::size_t n, const double sensor[3], const Ground& plane, double stamp,
                        std::int64_t k) {
    // The scan as the map takes it: the points inside the local window, one per buffer voxel with the number of
    // input points merged into it.  The dedup is transient; its keys are packed relative to the sensor voxel purely
    // to keep the indices inside 21 bits.
    const auto inside = in_roi(Pa, n, plane, cfg_.xy_max, cfg_.z_min, cfg_.z_max);
    std::vector<double> Q;
    Q.reserve(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
      if (inside[i]) Q.insert(Q.end(), Pa + 3 * i, Pa + 3 * i + 3);
    }
    const double v = cfg_.buffer_voxel;
    const std::int64_t origin[3] = {static_cast<std::int64_t>(std::floor(sensor[0] / v)),
                                    static_cast<std::int64_t>(std::floor(sensor[1] / v)),
                                    static_cast<std::int64_t>(std::floor(sensor[2] / v))};
    std::vector<double> Pv;
    std::vector<std::int64_t> pv_cnt, pv_key;
    voxel_centroids(Q.data(), Q.size() / 3, v, origin, Pv, pv_cnt, pv_key);
    const std::size_t nv = Pv.size() / 3;

    set_ground(plane.gz, plane.gx, plane.gy);
    set_sensor(sensor[0], sensor[1], sensor[2]);
    const auto [n_marg, n_rej] = accumulate(Pv.data(), nv, pv_cnt.data(), k);

    // The fixed world lattice, windowed around the sensor: the cells are absolute and never shift under a track.
    // Square even though the ROI is a circle (the dense image extent).
    const auto ix0 = static_cast<std::int64_t>(std::floor((sensor[0] - cfg_.xy_max) / cfg_.cell_size));
    const auto iy0 = static_cast<std::int64_t>(std::floor((sensor[1] - cfg_.xy_max) / cfg_.cell_size));
    const auto W = static_cast<std::int64_t>(std::ceil(2.0 * cfg_.xy_max / cfg_.cell_size)) + 2;
    const CellTable t = cell_table(buf_.xyz.data(), buf_.size(), plane,
                                   Lattice{cfg_.z_min, cfg_.z_max, cfg_.cell_size, cfg_.N_h, ix0, iy0, W, W});
    const std::size_t C = t.keys.size();

    set_lattice(ix0, iy0, W, W);
    set_stamp(stamp);
    const auto cov = novel_counts(Pv.data(), nv, t.keys.data(), t.count.data(), C);
    const Detections d = detect(t.keys.data(), t.count.data(), t.zmin.data(), t.zmax.data(), t.sx.data(),
                                t.sy.data(), t.sz.data(), cov.data(), t.spread.data(), C);
    const std::size_t D = d.size();
    std::unique_ptr<bool[]> novel(new bool[D == 0 ? 1 : D]);
    std::int64_t n_novel = 0;
    for (std::size_t i = 0; i < D; ++i) {
      novel[i] = d.novel[i] != 0;
      n_novel += novel[i];
    }
    const auto r = associate_and_update(d.p.data(), d.slice_id.data(), d.cell.data(), d.score.data(), novel.get(),
                                        d.support.data(), d.support_n.data(), D, t.keys.data(), cov.data(), C, k);
    const std::int64_t n_dropped = prune(k);
    refresh_shapes();

    KeypointReport rep;
    rep.n_buffer_points = static_cast<std::int64_t>(buf_.size());
    rep.n_buffer_scans = static_cast<std::int64_t>(buf_.sid_uniq.size());
    rep.n_scans_marginalized = n_marg;
    rep.n_detections = static_cast<std::int64_t>(D);
    rep.n_novel_detections = n_novel;
    rep.n_matched = r[0];
    rep.n_spawned = r[1];
    rep.n_missed = r[2];
    rep.n_active = r[3];
    rep.n_dropped = n_dropped;
    rep.n_tracks = static_cast<std::int64_t>(tracks_.size() + retired_.size());
    rep.n_persistent = n_persistent_;
    rep.n_buffer_rejected = n_rej;
    return rep;
  }

  // Covariance of the mean of a track's novel detections (row-major 3x3): the standard error (Psi + M2) / n^2,
  // M2 the scatter of the detections about their mean and Psi = diag(c^2, c^2, dz^2) / 12 the covariance of a
  // position known only to its cell and slice, one prior detection (so it is defined from the first hit).
  std::array<double, 9> sigma_pos(const Keypoint& t) const {
    const double c2 = std::pow(cfg_.cell_size, 2.0) / 12.0;
    const double dz2 = std::pow((cfg_.z_max - cfg_.z_min) / static_cast<double>(cfg_.N_h), 2.0) / 12.0;
    const double psi[9] = {c2, 0.0, 0.0, 0.0, c2, 0.0, 0.0, 0.0, dz2};
    const double m = std::max(static_cast<double>(t.n_novel), 1.0);
    std::array<double, 9> out;
    for (int a = 0; a < 9; ++a) out[a] = (psi[a] + t.M2[a]) / (m * m);
    return out;
  }

  // The persistent tracks (every track with persistent_only false), chain order.  `since`: without the tracks
  // retired before that scan (their last_scan is earlier still), so the cost stays with the recent tracks.
  Keypoints keypoints(bool persistent_only = true, std::optional<std::int64_t> since = std::nullopt) const {
    Keypoints out;
    auto put = [&](const Keypoint& t) {
      if (persistent_only && t.state != KpState::kPersistent) return;
      const auto S = sigma_pos(t);
      out.p.insert(out.p.end(), t.mu, t.mu + 3);
      out.Sigma_pos.insert(out.Sigma_pos.end(), S.begin(), S.end());
      out.Sigma_shape.insert(out.Sigma_shape.end(), t.Sigma_shape, t.Sigma_shape + 9);
      out.Sigma_support.insert(out.Sigma_support.end(), t.Sigma_support, t.Sigma_support + 9);
      out.ids.push_back(t.id);
      out.t_ref.push_back(t.n_novel ? t.St / static_cast<double>(t.n_novel) : t.first_stamp);
      out.shape_ok.push_back(t.shape_ok && t.n_shape > 0);
      out.last_scan.push_back(t.last_scan);
      out.logodds.push_back(t.logodds);
      out.n_novel.push_back(t.n_novel);
      out.n_miss.push_back(t.n_miss);
      out.n_flicker.push_back(t.n_flicker);
    };
    for (const auto& t : tracks_) put(t);
    for (std::size_t r = since ? retired_from(*since) : 0; r < retired_.size(); ++r) put(retired_[r]);
    return out;
  }

 private:
  // The ground plane as the detector sees it: the scan's plane in the local
  // frame (gradient already zeroed by the caller when shear is off).
  Ground ground() const { return {gz_, gx_, gy_, sensor_[0], sensor_[1]}; }

  // Spatial ROI membership over the current track list.
  std::vector<char> active_mask() const {
    std::vector<char> m(tracks_.size(), 0);
    const double r2 = cfg_.xy_max * cfg_.xy_max;
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
      const double dx = tracks_[i].mu[0] - sensor_[0];
      const double dy = tracks_[i].mu[1] - sensor_[1];
      m[i] = (dx * dx + dy * dy <= r2) ? 1 : 0;
    }
    return m;
  }

  Keypoint& spawn(const double* p, std::int64_t slice_id,
                  const std::int64_t* cell, double score, std::int64_t k) {
    Keypoint t;
    t.id = next_id_++;
    t.mu[0] = p[0]; t.mu[1] = p[1]; t.mu[2] = p[2];
    t.slice_id = slice_id;
    t.cell[0] = cell[0]; t.cell[1] = cell[1];
    t.score = score;
    t.first_scan = k;
    t.last_scan = k;
    t.first_stamp = stamp_;
    tracks_.push_back(t);
    return tracks_.back();
  }

  // Fold one novel detection into a track: the running mean and the scatter about it, its support (the
  // covariance of the points behind this, the latest, detection), the
  // log-odds hit, then the persistence check.  Each track is touched at most
  // once per scan.
  void observe_one(Keypoint& t, const double* p, const double* sup, double n_sup,
                   std::int64_t k) {
    t.n_novel += 1;
    const double n = static_cast<double>(t.n_novel);
    const double dl[3] = {p[0] - t.mu[0], p[1] - t.mu[1], p[2] - t.mu[2]};   // against the mean of the earlier hits
    for (int a = 0; a < 3; ++a) {
      t.S1[a] += p[a];
      t.mu[a] = t.S1[a] / n;
    }
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) t.M2[3 * a + b] += dl[a] * dl[b] * (n - 1.0) / n;
    t.Sigma_support[0] = sup[0]; t.Sigma_support[4] = sup[1]; t.Sigma_support[8] = sup[2];
    t.Sigma_support[1] = t.Sigma_support[3] = sup[3];
    t.Sigma_support[2] = t.Sigma_support[6] = sup[4];
    t.Sigma_support[5] = t.Sigma_support[7] = sup[5];
    t.n_support = static_cast<std::int64_t>(n_sup);
    t.last_novel_scan = k;
    t.last_novel_stamp = stamp_;
    t.St += stamp_;
    t.logodds = std::min(std::max(t.logodds + cfg_.l_hit, -cfg_.l_clamp),
                         cfg_.l_clamp);
    decide(t);
  }

  // Persistent on evidence alone: the log-odds over tau and enough novel hits.
  void decide(Keypoint& t) {
    const bool ok = t.logodds > cfg_.tau_logodds && t.n_novel >= cfg_.m_min_novel;
    if (ok) {
      if (t.state != KpState::kPersistent) ++n_persistent_;
      t.state = KpState::kPersistent;
    } else if (t.state == KpState::kPersistent && t.logodds <= cfg_.tau_logodds) {
      t.state = KpState::kCandidate;
      --n_persistent_;
    }
  }

  // The packed (slice, cell) key of a track's own cell, and whether it is on
  // the lattice.
  bool track_cell_key(const Keypoint& t, std::int64_t& key) const {
    const double dz = (cfg_.z_max - cfg_.z_min) / static_cast<double>(cfg_.N_h);
    const Ground g = ground();
    const double zr = t.mu[2] - g.at(t.mu[0], t.mu[1]);
    const auto sl = static_cast<std::int64_t>(std::floor((zr - cfg_.z_min) / dz));
    const auto ix =
        static_cast<std::int64_t>(std::floor(t.mu[0] / cfg_.cell_size)) - ix0_;
    const auto iy =
        static_cast<std::int64_t>(std::floor(t.mu[1] / cfg_.cell_size)) - iy0_;
    const auto u = static_cast<std::uint64_t>(sl) *
                       (static_cast<std::uint64_t>(W_) *
                        static_cast<std::uint64_t>(H_)) +
                   (static_cast<std::uint64_t>(iy) *
                        static_cast<std::uint64_t>(W_) +
                    static_cast<std::uint64_t>(ix));
    key = static_cast<std::int64_t>(u);
    return sl >= 0 && sl < cfg_.N_h && ix >= 0 && ix < W_ && iy >= 0 && iy < H_;
  }

  // Did the newest scan see past this track?  Within the track cell's angular
  // footprint (half a cell either side) no non-ground return may lie nearer than the
  // track plus the margin -- that would be the structure itself or an occluder -- and
  // at least one return must lie beyond it.  Ground returns never block: a beam that
  // lands on the road short of a track says nothing about it, while road beyond it
  // is the usual proof it is empty.  No returns at all (sky, out of the field of
  // view) is no information, and neither are returns nearer than the input crop's `min_range`,
  // which the ring leaves out.
  bool seen_through(const Keypoint& t) const {
    if (ring_ == nullptr || ring_->size() == 0) return false;
    const std::vector<float>& ng = ring_->newest_nonground();
    const std::vector<float>& far = ring_->newest_far();
    if (ng.empty()) return false;
    const double dx = t.mu[0] - sensor_[0], dy = t.mu[1] - sensor_[1];
    const double dz = t.mu[2] - sensor_[2];
    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (r <= 0.0) return false;
    const double res = ring_->res();
    const std::int64_t naz = ring_->naz(), nel = ring_->nel();
    const std::int64_t row0 = ring_->newest_row0(), rows = ring_->newest_rows();
    const auto nb = std::min<std::int64_t>(
        static_cast<std::int64_t>(std::ceil(0.5 * cfg_.cell_size / r / res)), naz / 2);
    const std::size_t c = range_bin(dx, dy, dz, res, naz, nel);
    const std::int64_t ia0 = static_cast<std::int64_t>(c) % naz;
    const std::int64_t ie0 = static_cast<std::int64_t>(c) / naz;
    const auto need = static_cast<float>(r + cfg_.see_through_margin);
    bool beyond = false;
    for (std::int64_t de = -nb; de <= nb; ++de) {
      const std::int64_t ie = ie0 + de - row0;
      if (ie < 0 || ie >= rows) continue;            // a row no return reached: nothing blocks, nothing lies beyond
      for (std::int64_t da = -nb; da <= nb; ++da) {
        std::int64_t ia = ia0 + da;                  // |da| <= naz / 2: at most one step round the seam
        if (ia < 0) ia += naz; else if (ia >= naz) ia -= naz;
        const auto b = static_cast<std::size_t>(ie * naz + ia);
        if (ng[b] < need) return false;
        beyond = beyond || far[b] >= need;
      }
    }
    return beyond;
  }

  // Whether a cell key is in the novelty table with coverage >= novel_frac.
  bool is_fresh(const std::int64_t* nc_key, const double* nc_cov,
                std::size_t ncn, std::int64_t key) const {
    if (ncn == 0) return false;
    const auto* f = std::lower_bound(nc_key, nc_key + ncn, key);
    if (f == nc_key + ncn || *f != key) return false;
    return nc_cov[f - nc_key] >= cfg_.novel_frac;
  }

  EstimatorParams cfg_;
  BufferState buf_;
  double gz_ = 0.0, gx_ = 0.0, gy_ = 0.0;   // ground under the sensor: height, gradient
  const MosRing* ring_ = nullptr;           // see `attach_ring`
  double sensor_[3] = {0.0, 0.0, 0.0};
  double stamp_ = 0.0;
  std::int64_t ix0_ = 0, iy0_ = 0, W_ = 0, H_ = 0;

  std::vector<Keypoint> tracks_;
  std::vector<Keypoint> retired_;
  std::vector<std::int64_t> retired_at_;  // the scan each retired_ track retired at: prune's k, ascending
  std::vector<char> active_;        // spatial mask from the last associate
  std::int64_t next_id_ = 0;
  std::int64_t n_persistent_ = 0;
};

}  // namespace gelifish
