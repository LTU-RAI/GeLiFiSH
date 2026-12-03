// The preprocessing every scan goes through first, in the sensor frame: a crop by horizontal distance,
// then one centroid per voxel.  Every lane reads the result, and per-point outputs are per point of it.
//
// Points are row-major (n, c), c >= 3, x y z first; every column is averaged.  The centroid order (ascending
// voxel key) and the sums (each voxel's points in input order, as numpy's bincount adds them) are part of
// the contract: masks over the centroids line up row for row with any copy of this preprocessing.
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "gelifish/common/voxel.hpp"
#include "gelifish/config.hpp"

namespace gelifish {

// Per point: its horizontal distance from the sensor lies in [min_range, max_range], and x, y, z are finite.
inline std::vector<std::uint8_t> keep(const double* p, std::size_t n, std::size_t c, double min_range,
                                      double max_range) {
  std::vector<std::uint8_t> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double* q = p + c * i;
    const double r2 = q[0] * q[0] + q[1] * q[1];
    out[i] = r2 >= min_range * min_range && r2 <= max_range * max_range && std::isfinite(q[2]);
  }
  return out;
}

// The points keep() accepts, in input order.
inline std::vector<double> crop(const double* p, std::size_t n, std::size_t c, double min_range,
                                double max_range) {
  const auto k = keep(p, n, c, min_range, max_range);
  std::vector<double> out;
  out.reserve(c * n);
  for (std::size_t i = 0; i < n; ++i) {
    if (k[i]) out.insert(out.end(), p + c * i, p + c * (i + 1));
  }
  return out;
}

// One centroid per occupied voxel (floor of x, y, z over `voxel`), in ascending voxel order: the mean of
// every column of its points (out: (V, c)); `index` gives each point the row of its voxel.
inline void voxelize(const double* p, std::size_t n, std::size_t c, double voxel, std::vector<double>& out,
                     std::vector<std::int64_t>& index) {
  if (voxel <= 0.0) throw std::invalid_argument("voxel must be positive");
  out.clear();
  index.assign(n, 0);
  if (n == 0) return;
  std::vector<std::int64_t> keys(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double* q = p + c * i;
    if (!std::isfinite(q[0]) || !std::isfinite(q[1]) || !std::isfinite(q[2])) {
      throw std::invalid_argument("voxelize: non-finite coordinate");
    }
    keys[i] = pack_voxel(static_cast<std::int64_t>(std::floor(q[0] / voxel)),
                         static_cast<std::int64_t>(std::floor(q[1] / voxel)),
                         static_cast<std::int64_t>(std::floor(q[2] / voxel)));
  }
  const auto order = stable_key_order(keys);
  std::vector<double> sum;
  std::vector<std::int64_t> cnt;
  std::size_t i = 0;
  while (i < n) {
    const std::int64_t k = keys[order[i]];
    const std::size_t row = cnt.size();
    sum.insert(sum.end(), c, 0.0);
    std::size_t j = i;
    for (; j < n && keys[order[j]] == k; ++j) {
      const std::size_t s = order[j];
      index[s] = static_cast<std::int64_t>(row);
      for (std::size_t d = 0; d < c; ++d) sum[c * row + d] += p[c * s + d];
    }
    cnt.push_back(static_cast<std::int64_t>(j - i));
    i = j;
  }
  out.resize(sum.size());
  for (std::size_t r = 0; r < cnt.size(); ++r) {
    for (std::size_t d = 0; d < c; ++d) out[c * r + d] = sum[c * r + d] / static_cast<double>(cnt[r]);
  }
}

// The scan as every lane reads it: cropped, then one centroid per voxel; (V, c).
inline std::vector<double> preprocess(const double* p, std::size_t n, std::size_t c, const PreprocessConfig& cfg) {
  const auto kept = crop(p, n, c, cfg.min_range, cfg.max_range);
  std::vector<double> out;
  std::vector<std::int64_t> index;
  voxelize(kept.data(), kept.size() / c, c, cfg.voxel, out, index);
  return out;
}

}  // namespace gelifish
