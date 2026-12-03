// The keypoint lane's per-scan window: which points of a scan it takes (in_roi), and the per-(slice, cell)
// statistics of its map that the detector reads (cell_table).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "gelifish/common/lattice.hpp"
#include "gelifish/common/voxel.hpp"

namespace gelifish {

// Per point: within xy_max of the sensor (g.sx, g.sy), and between z_min - 2 and z_max + 2 m over the plane.
inline std::vector<std::uint8_t> in_roi(const double* p, std::size_t n, const Ground& g, double xy_max,
                                        double z_min, double z_max) {
  const double r2 = xy_max * xy_max;
  std::vector<std::uint8_t> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double* q = p + 3 * i;
    const double dx = q[0] - g.sx, dy = q[1] - g.sy;
    const double zr = q[2] - g.at(q[0], q[1]);
    out[i] = (dx * dx + dy * dy <= r2) && (zr >= z_min - 2.0) && (zr < z_max + 2.0);
  }
  return out;
}

// Per occupied (slice, cell) of the lattice, in ascending key order: the point count, z extent, coordinate sums
// and the covariance of its points about their mean (spread, 6 per cell: xx yy zz xy xz yz).
struct CellTable {
  std::vector<std::int64_t> keys;
  std::vector<double> count, zmin, zmax, sx, sy, sz, spread;
};

// One lattice pass, a stable sort, then one pass that accumulates count, z extent and sums in the sorted order
// (the order fixes the rounding of the sums), and a second over each cell's run for the covariance.
inline CellTable cell_table(const double* p, std::size_t n, const Ground& g, const Lattice& L) {
  const double dz = slice_thickness(L);
  std::vector<std::int64_t> keys;
  std::vector<std::uint32_t> keep;
  keys.reserve(n);
  keep.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::int64_t k = 0;
    if (lattice_key(p + 3 * i, g, L, dz, k)) {
      keys.push_back(k);
      keep.push_back(static_cast<std::uint32_t>(i));
    }
  }
  const std::size_t v = keys.size();
  const auto order = stable_key_order(keys);

  std::vector<double> pts(3 * v);            // the surviving points in cell order
  double* ps = pts.data();
  for (std::size_t i = 0; i < v; ++i) {
    const double* q = p + 3 * static_cast<std::size_t>(keep[order[i]]);
    ps[3 * i + 0] = q[0];
    ps[3 * i + 1] = q[1];
    ps[3 * i + 2] = q[2];
  }

  CellTable t;
  std::size_t i = 0;
  while (i < v) {
    const std::int64_t k = keys[order[i]];
    double mnz = ps[3 * i + 2], mxz = mnz;
    double ax = 0, ay = 0, az = 0;
    std::size_t j = i;
    for (; j < v && keys[order[j]] == k; ++j) {
      const double X = ps[3 * j + 0], Y = ps[3 * j + 1], Z = ps[3 * j + 2];
      mnz = std::min(mnz, Z);
      mxz = std::max(mxz, Z);
      ax += X; ay += Y; az += Z;
    }
    t.keys.push_back(k);
    t.count.push_back(static_cast<double>(j - i));
    t.zmin.push_back(mnz);
    t.zmax.push_back(mxz);
    t.sx.push_back(ax); t.sy.push_back(ay); t.sz.push_back(az);
    const double m = static_cast<double>(j - i);
    const double mx = ax / m, my = ay / m, mz = az / m;
    double xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
    for (std::size_t q = i; q < j; ++q) {
      const double X = ps[3 * q + 0] - mx, Y = ps[3 * q + 1] - my, Z = ps[3 * q + 2] - mz;
      xx += X * X; yy += Y * Y; zz += Z * Z;
      xy += X * Y; xz += X * Z; yz += Y * Z;
    }
    t.spread.insert(t.spread.end(), {xx / m, yy / m, zz / m, xy / m, xz / m, yz / m});
    i = j;
  }
  return t;
}

}  // namespace gelifish
