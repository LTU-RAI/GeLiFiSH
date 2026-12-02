// Ground reference and the (slice, cell) detector lattice.
//
// Shared by the ground segmenter and the keypoint detector.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace gelifish {

// Local ground height: plane through (sx, sy) at gz, gradient (gx, gy).
//
// Written as one fixed expression, not an algebraically equivalent one.
// Folding the sensor offset into a single constant (z - gx*x - gy*y - g0) is
// one multiply cheaper and changes the rounding, and a point that then lands
// on the other side of a slice boundary gets a different key -- a whole cell
// out, not an ULP.
//
// With shear off the caller passes gx = gy = 0, which gives the scalar gz
// exactly, since gz + 0.0*(x-sx) + 0.0*(y-sy) is gz in IEEE arithmetic.
struct Ground {
  double gz, gx, gy, sx, sy;

  double at(double x, double y) const noexcept {
    return gz + gx * (x - sx) + gy * (y - sy);
  }
};

struct Lattice {
  double z_min, z_max, cell_size;
  std::int64_t N_h, ix0, iy0, W, H;
};

// The lattice index of one point: the packed (slice, cell) key, and whether
// the point is on the lattice at all.
//
// The key is computed in unsigned arithmetic so that off-lattice points wrap
// exactly as numpy's int64 does instead of being signed overflow, which is
// undefined behaviour in C++.  Callers mask by the returned validity.
inline bool lattice_key(const double* p, const Ground& g, const Lattice& L,
                        double dz, std::int64_t& key) noexcept {
  const double zr = p[2] - g.at(p[0], p[1]);
  const auto sl = static_cast<std::int64_t>(std::floor((zr - L.z_min) / dz));
  const auto ix = static_cast<std::int64_t>(std::floor(p[0] / L.cell_size)) - L.ix0;
  const auto iy = static_cast<std::int64_t>(std::floor(p[1] / L.cell_size)) - L.iy0;

  const auto u = static_cast<std::uint64_t>(sl) *
                     (static_cast<std::uint64_t>(L.W) * static_cast<std::uint64_t>(L.H)) +
                 (static_cast<std::uint64_t>(iy) * static_cast<std::uint64_t>(L.W) +
                  static_cast<std::uint64_t>(ix));
  key = static_cast<std::int64_t>(u);
  return sl >= 0 && sl < L.N_h && ix >= 0 && ix < L.W && iy >= 0 && iy < L.H;
}

inline double slice_thickness(const Lattice& L) noexcept {
  return (L.z_max - L.z_min) / static_cast<double>(L.N_h);
}

// numpy's default `np.percentile`, method "linear": interpolate at rank
// (n-1)*q/100 between the two bracketing order statistics.  Sorts in place.
inline double percentile(std::vector<double>& v, double q) {
  std::sort(v.begin(), v.end());
  const double rank = (static_cast<double>(v.size()) - 1.0) * (q / 100.0);
  const auto lo = static_cast<std::size_t>(std::floor(rank));
  if (lo + 1 < v.size()) {
    return v[lo] + (rank - static_cast<double>(lo)) * (v[lo + 1] - v[lo]);
  }
  return v[lo];
}

}  // namespace gelifish
