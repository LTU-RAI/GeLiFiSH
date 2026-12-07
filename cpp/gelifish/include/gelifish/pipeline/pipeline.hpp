// The chain: preprocess -> ground (GS) -> moving objects (MOS) -> keypoints (KP), scan by scan.
//
// The only place the lanes meet.  Per scan: preprocess the scan once, give it to GS (sensor frame, no pose),
// carry GS's plane into the aligned-local frame with the scan's pose (the sanity gate re-seeds or holds it when
// the sensor's height over it is off), give scan and plane to MOS, and give the keypoint lane the scan without
// what MOS calls moving (keypoints.clean).  Each lane reads only the ones before it; the ring of range images is
// the one declared edge from keypoints back to MOS.
//
// Frames.  Sensor: the points as the sensor delivers them.  World: the caller's, via T_ws, taken as
// gravity-aligned (z up).  Aligned-local: world minus the first sensor position (the origin never moves; second
// moments of UTM-scale coordinates would lose every significant digit).  There is no rotation anywhere: the
// lattice never rotates.
#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "gelifish/common/lattice.hpp"
#include "gelifish/config.hpp"
#include "gelifish/ground/ground.hpp"
#include "gelifish/keypoints/estimator.hpp"
#include "gelifish/mos/segmenter.hpp"
#include "gelifish/preprocess/preprocess.hpp"

namespace gelifish {

// Seconds per stage of one update: ground includes the gate's re-seeds, mos the online labels the keypoint lane
// asks for (MOS labels a scan when first asked).
struct LaneTimes {
  double preprocess = 0.0, ground = 0.0, mos = 0.0, keypoints = 0.0;
};

// Per-scan diagnostics of Pipeline::update.
struct Report {
  std::int64_t scan_index = -1;
  std::int64_t n_points_in = 0;
  std::int64_t n_points_voxelized = 0;   // the preprocessed scan
  double ground_z = 0.0;                 // GS's plane under the sensor, aligned-local frame
  double dt_ms = 0.0;
  LaneTimes lanes;
  std::optional<KeypointReport> keypoints;
};

// One firing of the sanity gate: the scan, the sensor's height over the rejected plane and over the plane taken,
// and what was taken ("": the re-seed; "kept last plane"; "cap reached": the re-seed, held hold_max scans already).
struct GateEvent {
  std::int64_t k;
  double h_rejected, h_taken;
  std::string kept;
};

class Pipeline {
 public:
  explicit Pipeline(const Config& cfg = {}) : cfg_(checked(cfg)), gs_(cfg.ground, cfg.preprocess) {
    const bool kp_on = cfg.keypoints.enabled;
    const bool see = kp_on && cfg.keypoints.see_through;
    // The ring is MOS's cue and the seen-through test's source: it exists for either.
    if (cfg.mos.enabled || see) mos_ = std::make_unique<MovingSegmenter>(cfg.mos, cfg.ground, cfg.preprocess, see);
    if (kp_on) {
      kp_ = std::make_unique<Estimator>(cfg.keypoints);
      if (see) kp_->attach_ring(&mos_->ring());
    }
  }

  // One registered scan: `points` (n, c) row-major in the sensor frame, x y z first (c >= 3); `T_ws` (4x4,
  // row-major) sensor -> world; `stamp` its time (default: the scan index); `preprocessed`: the points are
  // preprocess()'s output, taken as they are (preprocessing is not exactly idempotent, and per-point outputs are
  // per point of the scan the pipeline read).
  Report update(const double* points, std::size_t n, std::size_t c, const double* T_ws,
                std::optional<double> stamp = std::nullopt, bool preprocessed = false) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    if (c < 3) throw std::invalid_argument("scan.points must have shape (N, 3)");
    const std::int64_t k = ++k_;
    std::vector<double> xyz(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
      for (int a = 0; a < 3; ++a) xyz[3 * i + a] = points[c * i + a];
    }
    P_ = preprocessed ? std::move(xyz) : preprocess(xyz.data(), n, 3, cfg_.preprocess);
    const std::size_t V = P_.size() / 3;
    const auto t1 = clock::now();
    const double st = stamp ? *stamp : static_cast<double>(k);
    if (!origin_) origin_ = std::array<double, 3>{T_ws[3], T_ws[7], T_ws[11]};

    // GS: this scan alone, in its sensor frame.
    gs_.update(P_.data(), V);
    // sensor -> aligned-local, one rigid transform; the plane and the scan come along.
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) R_[3 * i + j] = T_ws[4 * i + j];
      t_[i] = T_ws[4 * i + 3] - (*origin_)[i];
    }
    // Pa = P R^T + t, each dot product as a fused chain: the order the BLAS product this replaced accumulated in,
    // so the aligned-local scan (and everything MOS and KP derive from it) is the same to the last bit.
    std::vector<double> Pa(3 * V);
    for (std::size_t i = 0; i < V; ++i) {
      const double* p = P_.data() + 3 * i;
      for (int j = 0; j < 3; ++j)
        Pa[3 * i + j] = std::fma(p[2], R_[3 * j + 2], std::fma(p[1], R_[3 * j + 1], p[0] * R_[3 * j])) + t_[j];
    }
    Ground plane = gs_.local_plane(R_.data(), t_.data());
    plane = gate(k, plane);
    plane_ = plane;
    const auto t2 = clock::now();

    // MOS: takes the scan first (its ring is what the seen-through test reads, and the online labels that clean
    // the map vote against the scans before it).
    if (mos_) {
      const MosConfig& mc = cfg_.mos;
      std::vector<std::uint8_t> gm;
      const bool masked = mc.enabled && mc.grow && mc.grow_ground > 0.0;
      if (masked) gm = ground_labels(mc.grow_ground);
      mos_->update(Pa.data(), V, t_.data(), plane, st, masked ? gm.data() : nullptr);
    }
    auto t3 = clock::now();

    // Keypoints: all of the scan, or without the points MOS calls moving.  The ring above keeps them: a mover is a
    // return.
    Report rep;
    if (kp_) {
      const double* Pm = Pa.data();
      std::size_t m = V;
      std::vector<double> still;
      if (cfg_.keypoints.clean) {
        const auto mov = mos_->online();
        t3 = clock::now();                     // MOS labels the scan when first asked: MOS's time
        bool any = false;
        for (const auto b : mov) any = any || b != 0;
        if (any) {
          still.reserve(Pa.size());
          for (std::size_t i = 0; i < V; ++i) {
            if (!mov[i]) still.insert(still.end(), Pa.begin() + 3 * i, Pa.begin() + 3 * i + 3);
          }
          Pm = still.data();
          m = still.size() / 3;
        }
      }
      rep.keypoints = kp_->update(Pm, m, t_.data(), plane, st, k);
    }
    const auto t4 = clock::now();

    const auto sec = [](clock::duration d) { return std::chrono::duration<double>(d).count(); };
    rep.scan_index = k;
    rep.n_points_in = static_cast<std::int64_t>(n);
    rep.n_points_voxelized = static_cast<std::int64_t>(V);
    rep.ground_z = plane.gz;
    rep.dt_ms = sec(t4 - t0) * 1e3;
    rep.lanes = LaneTimes{sec(t1 - t0), sec(t2 - t1), sec(t3 - t2), sec(t4 - t3)};
    last_ = rep;
    return rep;
  }

  // One line on the last update, for a console log: its points, ground and moving counts, keypoint counters and
  // times.  Counting the moving points labels the scan online if nothing asked for it yet (MOS caches it).
  std::string summary() {
    if (k_ < 0) return "no scan yet";
    const Report& r = last_;
    std::int64_t ground = 0;
    for (const auto g : ground_labels()) ground += g;
    char buf[512];
    int n = std::snprintf(buf, sizeof buf, "scan %lld | %lld points, %lld voxels | ground %lld | ",
                          static_cast<long long>(r.scan_index), static_cast<long long>(r.n_points_in),
                          static_cast<long long>(r.n_points_voxelized), static_cast<long long>(ground));
    std::string out(buf, n);
    if (mos_ && cfg_.mos.enabled) {
      std::int64_t moving = 0;
      for (const auto m : moving_labels()) moving += m;
      out += "moving " + std::to_string(moving) + " | ";
    }
    if (r.keypoints) {
      const KeypointReport& kr = *r.keypoints;
      n = std::snprintf(buf, sizeof buf, "keypoints %lld detected, %lld matched, %lld tracks, %lld persistent | ",
                        static_cast<long long>(kr.n_detections), static_cast<long long>(kr.n_matched),
                        static_cast<long long>(kr.n_tracks), static_cast<long long>(kr.n_persistent));
      out.append(buf, n);
    }
    n = std::snprintf(buf, sizeof buf, "%.1f ms (preprocess %.1f, ground %.1f, mos %.1f, keypoints %.1f)", r.dt_ms,
                      1e3 * r.lanes.preprocess, 1e3 * r.lanes.ground, 1e3 * r.lanes.mos, 1e3 * r.lanes.keypoints);
    return out.append(buf, n);
  }

  // ---- Outputs, for the scan update() saw last (per point of scan()) ----

  // The preprocessed scan of the last update, (V, 3) row-major, sensor frame.
  const std::vector<double>& scan() const {
    if (k_ < 0) throw std::runtime_error("no scan yet");
    return P_;
  }

  // GS: true where a point lies less than `delta` (ground.delta) above its column's patch, else the plane, and is
  // not the foot of a wall.
  std::vector<std::uint8_t> ground_labels(std::optional<double> delta = std::nullopt) const {
    const std::size_t V = scan().size() / 3;
    std::unique_ptr<bool[]> out(new bool[V == 0 ? 1 : V]);
    gs_.labels(P_.data(), V, delta ? *delta : cfg_.ground.delta, out.get());
    return std::vector<std::uint8_t>(out.get(), out.get() + V);
  }

  // Height of each point over GS's ground (what ground_labels thresholds).
  std::vector<double> ground_heights() const {
    std::vector<double> h(scan().size() / 3);
    gs_.heights(P_.data(), h.size(), h.data());
    return h;
  }

  // MOS online: true where a point of the scan is moving.
  std::vector<std::uint8_t> moving_labels() {
    if (!mos_ || !cfg_.mos.enabled) throw std::runtime_error("moving_labels needs mos.enabled");
    return mos_->online();
  }

  // MOS delayed: the labels of the scan `lag` updates back (default mos.delay); none until it exists.
  std::optional<std::vector<std::uint8_t>> moving_labels_delayed(std::optional<int> lag = std::nullopt) {
    if (!mos_ || !cfg_.mos.enabled) throw std::runtime_error("moving_labels_delayed needs mos.enabled");
    return mos_->delayed(lag);
  }

  // Keypoints in the world frame (aligned-local plus the origin); `since` as Estimator::keypoints.
  Keypoints keypoints_world(bool persistent_only = true, std::optional<std::int64_t> since = std::nullopt) const {
    if (!kp_) throw std::runtime_error("keypoints_world needs keypoints.enabled");
    Keypoints kp = kp_->keypoints(persistent_only, since);
    if (origin_) {
      for (std::size_t i = 0; i < kp.size(); ++i) {
        for (int a = 0; a < 3; ++a) kp.p[3 * i + a] += (*origin_)[a];
      }
    }
    return kp;
  }

  // (4x4, row-major) world -> gravity-aligned frame with the local ground at z = 0.
  std::array<double, 16> T_ground() const {
    std::array<double, 16> T{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    if (origin_) {
      T[3] = -(*origin_)[0] - 0.0;
      T[7] = -(*origin_)[1] - 0.0;
      T[11] = -(*origin_)[2] - plane_.gz;
    }
    return T;
  }

  // ---- Frames and lanes ----

  const std::optional<std::array<double, 3>>& origin() const { return origin_; }   // world position of the origin
  const std::array<double, 9>& R() const { return R_; }       // the last scan's rotation, row-major
  const std::array<double, 3>& t() const { return t_; }       // the last scan's sensor position, aligned-local
  const Ground& plane() const { return plane_; }              // GS's plane in the aligned-local frame
  const std::vector<GateEvent>& gate_events() const { return gate_events_; }
  GroundSegmenter& ground() { return gs_; }
  MovingSegmenter* mos() { return mos_.get(); }
  Estimator* keypoints() { return kp_.get(); }

 private:
  static const Config& checked(const Config& c) {
    c.validate();
    return c;
  }

  // The sanity gate: when the sensor's height over this scan's plane is off h_nom by more than `gate`, the fit is
  // rejected and the plane re-seeded from this scan alone.  When the re-seed is off too, the last plane within the
  // gate is kept for this scan and as the next one's prior, for at most hold_max scans in a row; past that the
  // re-seed is taken.  Logged to stderr and gate_events().
  Ground gate(std::int64_t k, Ground plane) {
    const GroundConfig& gc = cfg_.ground;
    std::string kept;
    if (gc.gate > 0.0 && std::abs((t_[2] - plane.gz) - gc.h_nom) > gc.gate) {
      const double h0 = t_[2] - plane.gz;
      gs_.reset();                                        // reject; re-seed (RANSAC) on this scan
      gs_.update(P_.data(), P_.size() / 3);
      plane = gs_.local_plane(R_.data(), t_.data());
      double h1 = t_[2] - plane.gz;
      if (std::abs(h1 - gc.h_nom) > gc.gate && good_) {
        if (held_ < gc.hold_max) {
          gs_.set_plane((*good_)[0], (*good_)[1], (*good_)[2]);   // the re-seed is off too: keep the last good plane
          plane = gs_.local_plane(R_.data(), t_.data());
          h1 = t_[2] - plane.gz;
          kept = "kept last plane";
          ++held_;
        } else {
          kept = "cap reached";                           // held hold_max scans in a row: take the re-seed
        }
      }
      gate_events_.push_back(GateEvent{k, h0, h1, kept});
      std::fprintf(stderr, "[gelifish gate] origin %.1f %.1f k %lld h %.2f -> %.2f%s\n", (*origin_)[0], (*origin_)[1],
                   static_cast<long long>(k), h0, h1, kept.empty() ? "" : (" (" + kept + ")").c_str());
      std::fflush(stderr);
    }
    if (gc.gate > 0.0 && std::abs((t_[2] - plane.gz) - gc.h_nom) <= gc.gate && kept != "kept last plane") {
      good_ = std::array<double, 3>{gs_.gz(), gs_.gx(), gs_.gy()};
      held_ = 0;
    }
    return plane;
  }

  Config cfg_;
  GroundSegmenter gs_;
  std::unique_ptr<MovingSegmenter> mos_;
  std::unique_ptr<Estimator> kp_;
  std::int64_t k_ = -1;
  std::optional<std::array<double, 3>> origin_;
  std::vector<double> P_;                       // the preprocessed scan, sensor frame
  std::array<double, 9> R_{1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::array<double, 3> t_{0, 0, 0};
  Ground plane_{0, 0, 0, 0, 0};
  std::vector<GateEvent> gate_events_;
  std::optional<std::array<double, 3>> good_;   // GS's last plane within the gate, sensor frame
  int held_ = 0;                                // scans it has been kept in a row since
  Report last_;                                 // the last update's, for summary()
};

}  // namespace gelifish
