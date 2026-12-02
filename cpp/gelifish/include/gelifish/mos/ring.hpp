// The ring of range images, the moving-object lane's cue (MOS, "something
// appeared"): a point of the newest scan is moving when recent past scans'
// beams went past where it now is -- that space was free then.  The keypoint
// lane's seen-through test reads the newest image too.
//
// Each past scan is kept as a range image around its own sensor position:
// per angular bin the nearest return.  Bins are on world (aligned-local)
// directions, so no sensor rotation is needed.
// The nearest return is the conservative choice: a bin mixes ranges at edges
// and at grazing incidence, and only a beam whose *nearest* return lies
// beyond the point proves the point's spot was empty.  The stored image is
// also min-filtered over the 3x3 bins around each one: from a new viewpoint an
// object's silhouette edge falls in a bin the past scan filled with whatever
// lay behind it, and a single-bin test calls that edge moving.  An empty bin
// (sky, out of the field of view) is no information.
//
// A sensor with few rings (VLP-16: 16 rings 2 deg apart) leaves whole bin rows
// empty between its rings, so a point between them meets no information and
// is never voted on.  `fill_deg` bridges such a run, up to that many degrees
// of elevation between two returns of the same azimuth column, with the
// nearer of the two -- the same conservative choice as above.  Runs that are
// not closed on both sides (sky above the top ring) stay empty.  Dense sensors
// have no runs to bridge beyond what the 3x3 filter already closes.
//
// A lidar fills a band of elevations, not the sphere (a sixth of the rows for
// the sensors in use), so an image holds only the rows its scan reaches, plus the
// filter's one on each side; every other row is empty.  `votes` and the readers
// of `newest` treat a row outside an image as empty.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "gelifish/common/rangebin.hpp"

namespace gelifish {

class MosRing {
 public:
  MosRing(std::size_t history, double res_deg, double fill_deg = 0.0)
      : res_(res_deg * M_PI / 180.0),
        naz_(static_cast<std::int64_t>(std::ceil(2.0 * M_PI / res_))),
        nel_(static_cast<std::int64_t>(std::ceil(M_PI / res_))),
        fill_(static_cast<std::int64_t>(std::floor(fill_deg / res_deg))),
        images_(history) {}

  // Store a scan (aligned-local frame) seen from `sensor`, replacing the oldest.
  // With `ground` (n flags, nonzero = a ground return) the same pass also builds the
  // newest scan's two plain images the keypoint lane's seen-through test reads
  // (`newest_nonground`, `newest_far`); they are not kept in the ring.
  void push(const double* P, std::size_t n, const double sensor[3],
            const std::uint8_t* ground = nullptr) {
    Image& im = images_[head_];
    head_ = (head_ + 1) % images_.size();
    if (count_ < images_.size()) ++count_;
    for (int a = 0; a < 3; ++a) im.s[a] = sensor[a];

    // Bin every return once: the rows they fall in are the rows the image holds.
    bin_.resize(n);
    range_.resize(n);
    std::int64_t e_lo = nel_, e_hi = -1;
    for (std::size_t i = 0; i < n; ++i) {
      const double* q = P + 3 * i;
      const double dx = q[0] - im.s[0], dy = q[1] - im.s[1], dz = q[2] - im.s[2];
      const auto r = static_cast<float>(std::sqrt(dx * dx + dy * dy + dz * dz));
      range_[i] = r;
      if (r <= 0.0f) {
        bin_[i] = -1;
        continue;
      }
      std::int64_t ie, ia;
      range_row_col(dx, dy, dz, res_, naz_, nel_, ie, ia);
      bin_[i] = ie * naz_ + ia;
      e_lo = std::min(e_lo, ie);
      e_hi = std::max(e_hi, ie);
    }
    im.r0 = e_hi < 0 ? 0 : std::max<std::int64_t>(e_lo - 1, 0);
    im.rows = e_hi < 0 ? 0 : std::min<std::int64_t>(e_hi + 1, nel_ - 1) - im.r0 + 1;
    const auto nb = static_cast<std::size_t>(im.rows * naz_);

    const float inf = std::numeric_limits<float>::infinity();
    raw_.assign(nb, inf);
    if (ground) {
      ng_.assign(nb, inf);
      far_.assign(nb, 0.0f);
    } else {
      ng_.clear();
      far_.clear();
    }
    for (std::size_t i = 0; i < n; ++i) {
      if (bin_[i] < 0) continue;
      const auto k = static_cast<std::size_t>(bin_[i] - im.r0 * naz_);
      const float r = range_[i];
      raw_[k] = std::min(raw_[k], r);
      if (ground) {
        far_[k] = std::max(far_[k], r);
        if (!ground[i]) ng_[k] = std::min(ng_[k], r);
      }
    }
    if (fill_ > 0) {                       // row by row, each azimuth column remembering its last return
      last_.assign(static_cast<std::size_t>(naz_), -1);
      for (std::int64_t e = 0; e < im.rows; ++e) {
        float* row = raw_.data() + e * naz_;
        for (std::int64_t a = 0; a < naz_; ++a) {
          if (!std::isfinite(row[a])) continue;
          const std::int64_t l = last_[a];
          if (l >= 0 && e - l - 1 <= fill_) {
            const float f = std::min(raw_[l * naz_ + a], row[a]);
            for (std::int64_t k = l + 1; k < e; ++k) raw_[k * naz_ + a] = f;
          }
          last_[a] = e;
        }
      }
    }
    // 3x3 min filter, separable: along azimuth (wrapping), then elevation.  At the first and last stored row
    // the neighbour beyond is empty, and the minimum with the row itself says the same.
    tmp_.resize(nb);
    for (std::int64_t e = 0; e < im.rows; ++e) {
      const float* row = raw_.data() + e * naz_;
      float* out = tmp_.data() + e * naz_;
      for (std::int64_t a = 0; a < naz_; ++a) {
        out[a] = std::min({row[a == 0 ? naz_ - 1 : a - 1], row[a], row[a + 1 == naz_ ? 0 : a + 1]});
      }
    }
    im.rmin.resize(nb);
    for (std::int64_t e = 0; e < im.rows; ++e) {
      const float* lo = tmp_.data() + std::max<std::int64_t>(e - 1, 0) * naz_;
      const float* mid = tmp_.data() + e * naz_;
      const float* hi = tmp_.data() + std::min<std::int64_t>(e + 1, im.rows - 1) * naz_;
      float* out = im.rmin.data() + e * naz_;
      for (std::int64_t a = 0; a < naz_; ++a) out[a] = std::min({lo[a], mid[a], hi[a]});
    }
  }

  // Per point: how many stored scans saw past it by more than `margin` m.
  // Only the stored scans of age [skip, upto) count, age 0 being the newest:
  // `skip` leaves out the scan being labelled, `upto` the oldest ones (a ring
  // that also holds the future of a delayed label is wider than the history).
  // If `seen` is given it gets, per point, how many had any return in its bin; `reach`
  // how many had a nearest return not nearer than `margin` before the point: a free
  // view (a vote) or one that hit the same surface, an occluded view is neither.
  // Counts stop at 255.  Points are independent: OpenMP splits them.
  std::vector<std::uint8_t> votes(const double* P, std::size_t n, double margin,
                                  std::size_t skip,
                                  std::vector<std::uint8_t>* seen = nullptr,
                                  std::size_t upto = static_cast<std::size_t>(-1),
                                  std::vector<std::uint8_t>* reach = nullptr) const {
    std::vector<std::uint8_t> out(n, 0);
    if (seen) seen->assign(n, 0);
    if (reach) reach->assign(n, 0);
    const std::size_t m = images_.size();
    std::vector<const Image*> ims;
    for (std::size_t back = skip; back < std::min(count_, upto); ++back)
      ims.push_back(&images_[(head_ + m - 1 - back) % m]);
    std::uint8_t* const sn = seen ? seen->data() : nullptr;
    std::uint8_t* const rc = reach ? reach->data() : nullptr;
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
      const double* q = P + 3 * i;
      std::size_t nvote = 0, nseen = 0, nreach = 0;
      for (const Image* im : ims) {
        const double dx = q[0] - im->s[0], dy = q[1] - im->s[1], dz = q[2] - im->s[2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        std::int64_t ie, ia;
        range_row_col(dx, dy, dz, res_, naz_, nel_, ie, ia);
        ie -= im->r0;
        if (static_cast<std::uint64_t>(ie) >= static_cast<std::uint64_t>(im->rows)) continue;  // an empty row
        const float b = im->rmin[static_cast<std::size_t>(ie * naz_ + ia)];
        if (!std::isfinite(b)) continue;
        ++nseen;
        if (b > r - margin) ++nreach;
        if (b > r + margin) ++nvote;
      }
      out[i] = static_cast<std::uint8_t>(std::min<std::size_t>(nvote, 255));
      if (sn) sn[i] = static_cast<std::uint8_t>(std::min<std::size_t>(nseen, 255));
      if (rc) rc[i] = static_cast<std::uint8_t>(std::min<std::size_t>(nreach, 255));
    }
    return out;
  }

  std::size_t size() const { return count_; }

  // The newest stored image: `newest_rows()` rows from row `newest_row0()` of naz() nearest returns
  // (3x3-filtered, elevation gaps bridged), the same one `votes` reads at age 0; every other row of the
  // nel() is empty.  Valid once a scan was pushed.
  const std::vector<float>& newest() const { return images_[newest_index()].rmin; }
  std::int64_t newest_row0() const { return images_[newest_index()].r0; }
  std::int64_t newest_rows() const { return images_[newest_index()].rows; }
  // The newest scan's nearest non-ground return and farthest return of any kind
  // per bin, on the rows of `newest` (no bridging, no filter; empty: infinity and 0).  Empty vectors
  // unless the scan was pushed with a ground mask.
  const std::vector<float>& newest_nonground() const { return ng_; }
  const std::vector<float>& newest_far() const { return far_; }
  std::int64_t naz() const { return naz_; }
  std::int64_t nel() const { return nel_; }
  double res() const { return res_; }                 // radians per bin

 private:
  struct Image {
    double s[3] = {0, 0, 0};
    std::int64_t r0 = 0, rows = 0;           // the rows held: [r0, r0 + rows) of nel
    std::vector<float> rmin;                 // 3x3 min filter, rows x naz
  };

  std::size_t newest_index() const { return (head_ + images_.size() - 1) % images_.size(); }

  double res_;
  std::int64_t naz_, nel_;
  std::int64_t fill_;              // widest bridged elevation run, in bins
  std::vector<Image> images_;
  std::vector<float> raw_, tmp_, range_;      // push scratch
  std::vector<std::int64_t> bin_, last_;      // push scratch
  std::vector<float> ng_, far_;    // newest scan only, see push
  std::size_t head_ = 0, count_ = 0;
};

}  // namespace gelifish
