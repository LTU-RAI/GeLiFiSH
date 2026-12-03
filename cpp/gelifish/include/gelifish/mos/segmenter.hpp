// Moving-object segmentation (MOS) scan by scan: update() takes the scan, online() / delayed() label it.
//
// Seeds: a point at least `votes` past views saw beyond (and vote_frac of the views counted by vote_den; the
// ring of range images), or whose voxel the memory saw free by the same rule; only points over the ground band
// (and, with growth, under grow_zmax) may seed.  Growth turns seeds into whole objects on the scan's own points,
// and GS's ground mask stays static.  The online labels vote the scan against the past; a delayed label waits
// `delay` scans and lets them vote too, so space an object has since left counts as free.  The ring is also
// what the keypoint lane's seen-through test reads: with `visibility` it gets each return's ground flag, and it
// exists (holding the newest scan) with MOS off.
#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gelifish/common/lattice.hpp"
#include "gelifish/config.hpp"
#include "gelifish/mos/grow.hpp"
#include "gelifish/mos/ring.hpp"
#include "gelifish/mos/voxmem.hpp"

namespace gelifish {

class MovingSegmenter {
 public:
  using Labels = std::vector<std::uint8_t>;

  MovingSegmenter(const MosConfig& cfg, const GroundConfig& ground, const PreprocessConfig& pre,
                  bool visibility = false)
      : cfg_(checked(cfg, ground.band)),
        band_(ground.band),
        margin_(cfg.margin ? *cfg.margin : ground.voxel),            // Delta r = v_g
        vm_(cfg.voxel_size ? *cfg.voxel_size : 0.5 * ground.voxel),   // v_m = v_g / 2
        visibility_(visibility),
        delaying_(cfg.enabled && cfg.delay > 0),
        ring_(cfg.enabled ? static_cast<std::size_t>(cfg.history + cfg.delay) : 1, cfg.res, cfg.fill) {
    if (cfg.enabled && cfg.voxel) {
      VoxMem::Config c;
      c.voxel = vm_;
      c.range = cfg.voxel_range;
      c.band_lo = ground.band;
      c.band_hi = cfg.grow_zmax;
      c.margin = margin_;
      c.tol = cfg.voxel_tol;
      c.min_range = pre.min_range;
      c.decay = cfg.voxel_decay;
      c.t_reset = kVoxelReset;
      c.keep = cfg.delay > 0 ? static_cast<std::size_t>(cfg.delay + 1) : 0;
      vox_ = std::make_unique<VoxMem>(c);
    }
  }

  // The ring of range images (what the keypoint lane's seen-through test reads).
  const MosRing& ring() const { return ring_; }

  // One scan: `Pa` its (preprocessed) points in the aligned-local frame, (n, 3) row-major; `sensor` the sensor
  // position there; `plane` GS's plane there; `stamp` its time; `ground_mask` GS's ground labels of the scan at
  // grow_ground (nullptr: none; growth then spares nothing).
  void update(const double* Pa, std::size_t n, const double sensor[3], const Ground& plane, double stamp,
              const std::uint8_t* ground_mask) {
    std::vector<double> h;
    if (cfg_.enabled || visibility_) {
      h.resize(n);
      for (std::size_t i = 0; i < n; ++i) h[i] = Pa[3 * i + 2] - plane.at(Pa[3 * i], Pa[3 * i + 1]);
    }
    Labels gflag;
    if (visibility_) {                       // the same pass builds the seen-through test's images
      gflag.resize(n);
      for (std::size_t i = 0; i < n; ++i) gflag[i] = h[i] < band_;
    }
    ring_.push(Pa, n, sensor, visibility_ ? gflag.data() : nullptr);
    if (!cfg_.enabled) return;
    if (vox_) {
      const double pl[5] = {plane.gz, plane.gx, plane.gy, plane.sx, plane.sy};
      vox_->step(Pa, n, sensor, pl, stamp, ring_);
    }
    auto r = std::make_shared<Record>();
    r->P.assign(Pa, Pa + 3 * n);
    r->h = std::move(h);
    if (ground_mask) r->ground.assign(ground_mask, ground_mask + n);
    if (delaying_) {
      rec_.push_back(r);
      if (rec_.size() > static_cast<std::size_t>(cfg_.delay) + 1) rec_.pop_front();
    }
    cur_ = std::move(r);
    online_.reset();
  }

  // Per point of the scan update() saw last: moving, against the `history` scans before it.  Cached per scan.
  Labels online() {
    if (!cfg_.enabled) throw std::runtime_error("online needs mos.enabled");
    if (!cur_) throw std::runtime_error("online needs an update first");
    if (!online_) {
      const Record& r = *cur_;
      auto vd = votes_where(r, can_seed(r.h), 1, static_cast<std::size_t>(cfg_.history));
      if (delaying_) cur_->before = vd;                    // its delayed label reuses these
      std::optional<Labels> extra;
      if (vox_) extra = voxel_seeds(vox_->vf(), vox_->vr(), vox_->tracked());
      online_ = grown(r, vd.first, vd.second, extra);
    }
    return *online_;
  }

  // Labels of the scan `lag` updates back (default `delay`; 0 is the newest), in that scan's point order: the
  // `lag` scans after it vote too, besides the history - 1 before it.  A smaller lag is for the last scans of a
  // sequence.  None while fewer than lag + 1 scans were updated.
  std::optional<Labels> delayed(std::optional<int> lag_arg = std::nullopt) {
    if (!delaying_) throw std::runtime_error("delayed needs mos.enabled and mos.delay > 0");
    const int lag = lag_arg ? *lag_arg : cfg_.delay;
    if (lag < 0 || lag > cfg_.delay) throw std::invalid_argument("need 0 <= lag <= delay");
    if (static_cast<std::size_t>(lag) >= rec_.size()) return std::nullopt;
    Record& r = *rec_[rec_.size() - 1 - static_cast<std::size_t>(lag)];
    const Labels can = can_seed(r.h);
    const auto after = votes_where(r, can, 0, static_cast<std::size_t>(lag));
    if (!r.before) {                                     // online labels were not asked for this scan
      r.before = votes_where(r, can, static_cast<std::size_t>(lag) + 1, static_cast<std::size_t>(lag + cfg_.history));
    }
    const std::size_t n = can.size();
    Labels v(n), d(n);
    for (std::size_t i = 0; i < n; ++i) {
      v[i] = static_cast<std::uint8_t>(after.first[i] + r.before->first[i]);
      d[i] = static_cast<std::uint8_t>(after.second[i] + r.before->second[i]);
    }
    std::optional<Labels> extra;
    if (vox_) {                                          // free observations / hits since that scan
      std::vector<float> ff, fh, vf, vr;
      Labels tr;
      if (!vox_->after(static_cast<std::size_t>(lag), ff, fh, tr, vf, vr)) {
        throw std::runtime_error("the voxel memory does not keep that scan");
      }
      std::vector<float> free_(n), reach(n);
      for (std::size_t i = 0; i < n; ++i) {
        free_[i] = vf[i] + ff[i];
        reach[i] = (vr[i] + ff[i]) + fh[i];
      }
      extra = voxel_seeds(free_, reach, tr);
    }
    return grown(r, v, d, extra);
  }

 private:
  static constexpr double kVoxelReset = 60.0;   // s a voxel may go unobserved before its memory starts over

  // A scan as the labels need it; shared by the current scan and the delayed records.
  struct Record {
    std::vector<double> P, h;
    Labels ground;                                      // empty: no ground mask
    std::optional<std::pair<Labels, Labels>> before;    // votes and denominator from the scans before it
  };

  static const MosConfig& checked(const MosConfig& c, double band) {
    c.validate(band);
    return c;
  }

  // The points grown() can take as seeds: over the ground band and, with growth, under its ceiling (it bins
  // band <= h < grow_zmax only).  A vote anywhere else is never read, so it is not asked for.
  Labels can_seed(const std::vector<double>& h) const {
    Labels c(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) {
      c[i] = cfg_.grow ? (h[i] >= band_ && h[i] < cfg_.grow_zmax) : !(h[i] < band_);
    }
    return c;
  }

  // Votes and the vote_den denominator over the ring's scans of age [skip, upto), for the points `can` selects
  // (zero for the rest).
  std::pair<Labels, Labels> votes_where(const Record& r, const Labels& can, std::size_t skip,
                                        std::size_t upto) const {
    const std::size_t n = can.size();
    Labels votes(n, 0), den(n, 0);
    std::vector<double> Q;
    std::vector<std::size_t> idx;
    for (std::size_t i = 0; i < n; ++i) {
      if (can[i]) {
        Q.insert(Q.end(), r.P.begin() + 3 * i, r.P.begin() + 3 * i + 3);
        idx.push_back(i);
      }
    }
    if (idx.empty()) return {votes, den};
    Labels seen, reach;
    const Labels v = ring_.votes(Q.data(), idx.size(), margin_, skip, &seen, upto, &reach);
    const Labels& dd = cfg_.vote_den == "reach" ? reach : seen;
    for (std::size_t k = 0; k < idx.size(); ++k) {
      votes[idx[k]] = v[k];
      den[idx[k]] = dd[k];
    }
    return {votes, den};
  }

  // The ring's vote rule on a voxel's free and reach counts, for the points whose voxel the memory tracks.
  // In float32, as the memory's counts are (numpy took vote_frac * reach in float32 too).
  Labels voxel_seeds(const std::vector<float>& free_, const std::vector<float>& reach, const Labels& tracked) const {
    const float frac = static_cast<float>(cfg_.vote_frac), need = static_cast<float>(cfg_.votes);
    Labels s(tracked.size());
    for (std::size_t i = 0; i < s.size(); ++i) s[i] = tracked[i] != 0 && free_[i] >= need && free_[i] >= frac * reach[i];
    return s;
  }

  // Seeds from the votes (and `extra`, the voxel memory's), then growth; `den` is the vote fraction's
  // denominator.  Shared by the online and delayed labels.
  Labels grown(const Record& r, const Labels& votes, const Labels& den, const std::optional<Labels>& extra) const {
    const std::size_t n = votes.size();
    Labels seed(n);
    for (std::size_t i = 0; i < n; ++i) {
      bool s = votes[i] >= cfg_.votes && static_cast<double>(votes[i]) >= cfg_.vote_frac * static_cast<double>(den[i]);
      if (extra) s = s || (*extra)[i] != 0;
      seed[i] = s && !(r.h[i] < band_);
    }
    if (!cfg_.grow) return seed;
    std::vector<double> xy(2 * n);
    for (std::size_t i = 0; i < n; ++i) {
      xy[2 * i] = r.P[3 * i];
      xy[2 * i + 1] = r.P[3 * i + 1];
    }
    Labels mov = grow_moving(xy.data(), r.h.data(), seed.data(), n, band_, vm_, cfg_.grow_zmax, cfg_.grow_frac,
                             cfg_.grow_floor, cfg_.grow_top, cfg_.grow_min_seeds);
    if (!r.ground.empty()) {
      for (std::size_t i = 0; i < n; ++i) mov[i] = mov[i] && !r.ground[i];
    }
    return mov;
  }

  MosConfig cfg_;
  double band_, margin_, vm_;
  bool visibility_, delaying_;
  MosRing ring_;
  std::unique_ptr<VoxMem> vox_;
  std::deque<std::shared_ptr<Record>> rec_;
  std::shared_ptr<Record> cur_;
  std::optional<Labels> online_;
};

}  // namespace gelifish
