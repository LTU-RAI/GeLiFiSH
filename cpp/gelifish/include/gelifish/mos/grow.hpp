// Region growing (MOS): whole moving objects from scattered per-point seeds.
//
// Points `band <= h < zmax` over the ground are binned on a BEV grid of `cell` metres and
// split into 8-connected components of occupied cells.  A component is moving when its seeds
// number at least max(frac x its points, max(1, min_seeds)).  Every point that falls in a
// moving component's cells -- the ground band under it (wheels, feet) and object points the
// cue missed included -- is then moving, if `h >= floor_h` and, with `top` > 0, `h < top`.
// Seeds outside moving components are dropped.
//
// Occupied cells live in an open-addressing hash, so the work and memory follow the cells
// the scan touches, not the bounding box of its points.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace gelifish {

namespace grow_detail {

inline std::int64_t cell_key(std::int64_t ix, std::int64_t iy) {
  return static_cast<std::int64_t>((static_cast<std::uint64_t>(ix) << 32) |
                                   (static_cast<std::uint64_t>(iy) & 0xFFFFFFFFull));
}

// Packed BEV cell -> dense id, open addressing with linear probing.
class CellIds {
 public:
  explicit CellIds(std::size_t max_cells) {
    std::size_t cap = 16;
    int bits = 4;
    while (cap < 2 * max_cells) {
      cap <<= 1;
      ++bits;
    }
    key_.assign(cap, 0);
    id_.assign(cap, -1);
    mask_ = cap - 1;
    shift_ = 64 - bits;
  }

  std::int32_t find(std::int64_t k) const {
    for (std::size_t s = slot(k);; s = (s + 1) & mask_) {
      if (id_[s] < 0) return -1;
      if (key_[s] == k) return id_[s];
    }
  }

  // The id of `k`; a new cell gets `next` and `fresh` is set.
  std::int32_t add(std::int64_t k, std::int32_t next, bool& fresh) {
    for (std::size_t s = slot(k);; s = (s + 1) & mask_) {
      if (id_[s] < 0) {
        key_[s] = k;
        id_[s] = next;
        fresh = true;
        return next;
      }
      if (key_[s] == k) {
        fresh = false;
        return id_[s];
      }
    }
  }

 private:
  std::size_t slot(std::int64_t k) const {
    return static_cast<std::size_t>((static_cast<std::uint64_t>(k) * 0x9E3779B97F4A7C15ull) >> shift_);
  }

  std::vector<std::int64_t> key_;
  std::vector<std::int32_t> id_;
  std::size_t mask_ = 0;
  int shift_ = 60;
};

}  // namespace grow_detail

// xy: n x 2 (BEV positions), h: height over the ground, seed: the per-point cue.
inline std::vector<std::uint8_t> grow_moving(const double* xy, const double* h, const std::uint8_t* seed,
                                             std::size_t n, double band, double cell, double zmax,
                                             double frac, double floor_h, double top,
                                             std::int64_t min_seeds) {
  if (cell <= 0.0) throw std::invalid_argument("cell must be positive");
  using grow_detail::cell_key;
  std::vector<std::uint8_t> out(n, 0);

  std::size_t n_body = 0;
  bool any_seed = false;
  for (std::size_t i = 0; i < n; ++i) {
    if (h[i] >= band && h[i] < zmax) {
      ++n_body;
      any_seed = any_seed || seed[i] != 0;
    }
  }
  if (!any_seed) return out;

  // occupied cells, with the body points and seeds they hold
  grow_detail::CellIds ids(n_body);
  std::vector<std::int32_t> cid(n, -1), total, hits;
  std::vector<std::int64_t> cx, cy;
  for (std::size_t i = 0; i < n; ++i) {
    if (!(h[i] >= band && h[i] < zmax)) continue;
    const double fx = std::floor(xy[2 * i] / cell), fy = std::floor(xy[2 * i + 1] / cell);
    if (!std::isfinite(fx) || !std::isfinite(fy)) continue;
    const auto ix = static_cast<std::int64_t>(fx), iy = static_cast<std::int64_t>(fy);
    bool fresh = false;
    const std::int32_t id = ids.add(cell_key(ix, iy), static_cast<std::int32_t>(cx.size()), fresh);
    if (fresh) {
      cx.push_back(ix);
      cy.push_back(iy);
      total.push_back(0);
      hits.push_back(0);
    }
    cid[i] = id;
    ++total[id];
    if (seed[i]) ++hits[id];
  }

  // 8-connected components: each cell joins the four neighbours ahead of it
  const auto m = static_cast<std::int32_t>(cx.size());
  std::vector<std::int32_t> parent(m);
  std::iota(parent.begin(), parent.end(), 0);
  auto root = [&parent](std::int32_t a) {
    while (parent[a] != a) {
      parent[a] = parent[parent[a]];
      a = parent[a];
    }
    return a;
  };
  static constexpr int kAhead[4][2] = {{1, -1}, {1, 0}, {1, 1}, {0, 1}};
  for (std::int32_t c = 0; c < m; ++c) {
    for (const auto& d : kAhead) {
      const std::int32_t nb = ids.find(cell_key(cx[c] + d[0], cy[c] + d[1]));
      if (nb < 0) continue;
      const std::int32_t a = root(c), b = root(nb);
      if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
  }
  std::vector<std::int64_t> rtotal(m, 0), rhits(m, 0);
  for (std::int32_t c = 0; c < m; ++c) {
    const std::int32_t r = root(c);
    rtotal[r] += total[c];
    rhits[r] += hits[c];
  }
  const double floor_seeds = static_cast<double>(std::max<std::int64_t>(1, min_seeds));
  std::vector<std::uint8_t> moving(m, 0);
  for (std::int32_t c = 0; c < m; ++c) {
    const std::int32_t r = root(c);
    const double need = std::max(frac * static_cast<double>(rtotal[r]), floor_seeds);
    moving[c] = static_cast<double>(rhits[r]) >= need;
  }

  // every point in a moving component's cells, down to the floor and under the top
  for (std::size_t i = 0; i < n; ++i) {
    if (!(h[i] >= floor_h)) continue;
    if (top > 0.0 && !(h[i] < top)) continue;
    std::int32_t c = cid[i];
    if (c < 0) {
      const double fx = std::floor(xy[2 * i] / cell), fy = std::floor(xy[2 * i + 1] / cell);
      if (!std::isfinite(fx) || !std::isfinite(fy)) continue;
      c = ids.find(cell_key(static_cast<std::int64_t>(fx), static_cast<std::int64_t>(fy)));
      if (c < 0) continue;
    }
    out[i] = moving[c];
  }
  return out;
}

}  // namespace gelifish
