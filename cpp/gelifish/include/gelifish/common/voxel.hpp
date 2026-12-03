// Voxel lattice packing and per-voxel reduction.
//
// A voxel triple is packed into one int64 key, kKeyBits bits per axis, and a
// point set is reduced to one centroid (with its count) per occupied voxel.
// Keys and counts are exact integers.
//
// Centroids are sums in a fixed (stable-sort) order; they agree with numpy's
// `np.add.reduceat` to ~1 ULP only, since that accumulates into SIMD partial
// sums whose blocking depends on the vector width.  The stable sort is still
// required: it fixes WHICH points land in a voxel and in what order, and
// getting that wrong moves a centroid by metres, not by an ULP.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace gelifish {

// The keypoint buffer sizes its re-base threshold from kKeyBits (EstimatorParams::key_rebase).
// 21 bits per axis is what lets three signed voxel indices share one int64.
inline constexpr int kKeyBits = 21;
inline constexpr std::int64_t kKeyBias = std::int64_t(1) << (kKeyBits - 1);
inline constexpr std::int64_t kKeyMask = (std::int64_t(1) << kKeyBits) - 1;

inline std::int64_t pack_voxel(std::int64_t x, std::int64_t y,
                               std::int64_t z) noexcept {
  return (((x + kKeyBias) & kKeyMask) << (2 * kKeyBits)) |
         (((y + kKeyBias) & kKeyMask) << kKeyBits) |
         ((z + kKeyBias) & kKeyMask);
}

// One key per point.  `xyz` is row-major (n, 3).
//
// Divides rather than multiplying by a precomputed reciprocal: numpy divides,
// and 1/voxel is not exact for the voxel sizes in use, so the reciprocal form
// puts points near a boundary on the other side of it for a handful of inputs.
// That is a different voxel, not a different last bit.
inline void voxel_keys(const double* xyz, std::size_t n, double voxel,
                       const std::int64_t* origin, std::int64_t* out) noexcept {
  const std::int64_t ox = origin ? origin[0] : 0;
  const std::int64_t oy = origin ? origin[1] : 0;
  const std::int64_t oz = origin ? origin[2] : 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto qx =
        static_cast<std::int64_t>(std::floor(xyz[3 * i + 0] / voxel)) - ox;
    const auto qy =
        static_cast<std::int64_t>(std::floor(xyz[3 * i + 1] / voxel)) - oy;
    const auto qz =
        static_cast<std::int64_t>(std::floor(xyz[3 * i + 2] / voxel)) - oz;
    out[i] = pack_voxel(qx, qy, qz);
  }
}

// Indices that sort `keys` ascending, ties in original order.
//
// Stable is required, not preferred: numpy is called with kind="stable" and
// the resulting point order feeds the centroid sums.
//
// LSD radix, 8 passes of one byte, because numpy's stable integer argsort is
// itself a radix sort -- std::stable_sort is a merge sort and measured SLOWER
// than the numpy call it was meant to replace (1.12x on 115k keys, i.e. the
// sort was eating the whole win).  Beating numpy here is a matter of using the
// same complexity class, not of being compiled.
//
// Passes whose byte is constant across all keys are skipped.  That is not a
// micro-optimisation on this data: the packed key puts the three voxel indices
// in the high 63 bits with the field biased, so for any one scan the top
// several bytes rarely vary, and skipping them typically halves the work.
inline std::vector<std::uint32_t> stable_key_order(
    const std::vector<std::int64_t>& keys) {
  const std::size_t n = keys.size();
  std::vector<std::uint32_t> idx(n), tmp(n);
  std::iota(idx.begin(), idx.end(), 0u);
  if (n < 2) return idx;

  // Keys are non-negative by construction (each field is biased into [0, 2^21)
  // before packing), so no sign flip is needed to make the byte order match
  // the signed order.  Asserted rather than assumed.
  for (std::size_t i = 0; i < n; ++i) {
    if (keys[i] < 0) throw std::invalid_argument("voxel key must be >= 0");
  }

  for (int shift = 0; shift < 64; shift += 8) {
    std::size_t count[257] = {0};
    for (std::size_t i = 0; i < n; ++i) {
      ++count[((static_cast<std::uint64_t>(keys[i]) >> shift) & 0xFFu) + 1];
    }
    bool constant = false;
    for (int b = 0; b < 256; ++b) {
      if (count[b + 1] == n) { constant = true; break; }
    }
    if (constant) continue;                      // every key shares this byte
    for (int b = 1; b < 257; ++b) count[b] += count[b - 1];
    for (std::size_t i = 0; i < n; ++i) {
      const auto k = static_cast<std::uint64_t>(keys[idx[i]]);
      tmp[count[(k >> shift) & 0xFFu]++] = idx[i];
    }
    idx.swap(tmp);
  }
  return idx;
}

// Per occupied voxel, in ascending key order: the centroid of its points
// (appended to `mean` as x, y, z), their count and the key.  One pass over the
// stable key order: a run of equal keys is one voxel.
inline void voxel_centroids(const double* p, std::size_t n, double voxel,
                            const std::int64_t* origin, std::vector<double>& mean,
                            std::vector<std::int64_t>& cnt,
                            std::vector<std::int64_t>& uniq) {
  mean.clear(); cnt.clear(); uniq.clear();
  if (n == 0) return;
  std::vector<std::int64_t> keys(n);
  voxel_keys(p, n, voxel, origin, keys.data());
  const auto order = stable_key_order(keys);
  mean.reserve(n * 3 / 4);
  cnt.reserve(n / 4);
  uniq.reserve(n / 4);
  std::size_t i = 0;
  while (i < n) {
    const std::int64_t k = keys[order[i]];
    double sx = 0.0, sy = 0.0, sz = 0.0;
    std::size_t j = i;
    for (; j < n && keys[order[j]] == k; ++j) {
      const double* q = p + 3 * static_cast<std::size_t>(order[j]);
      sx += q[0];
      sy += q[1];
      sz += q[2];
    }
    const auto m = static_cast<double>(j - i);
    mean.push_back(sx / m);
    mean.push_back(sy / m);
    mean.push_back(sz / m);
    cnt.push_back(static_cast<std::int64_t>(j - i));
    uniq.push_back(k);
    i = j;
  }
}

}  // namespace gelifish
