// The bin of a direction in a spherical range image: azimuth atan2(dy, dx) over
// [-pi, pi), elevation over [-pi/2, pi/2], both in `res` radians, row-major
// (elevation row, azimuth column).  One formula for every image of a scan
// (`MosRing`, and the keypoint estimator's seen-through test reading it), so
// their bins agree.  The voxel memory bins voxel centres in single precision
// (`mos/voxmem.hpp`, a hot loop) and has its own copy.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace gelifish {

// The (elevation row, azimuth column) of a direction.  The horizontal range is sqrt, not hypot: the
// two differ in the last bit at most, and hypot's guard against overflow is the slower of the two.
inline void range_row_col(double dx, double dy, double dz, double res, std::int64_t naz,
                          std::int64_t nel, std::int64_t& ie, std::int64_t& ia) {
  ia = static_cast<std::int64_t>(std::floor((std::atan2(dy, dx) + M_PI) / res));
  ie = static_cast<std::int64_t>(
      std::floor((std::atan2(dz, std::sqrt(dx * dx + dy * dy)) + M_PI / 2.0) / res));
  // atan2 lands in [-pi, pi]: the column is in [0, naz] and only the seam needs the modulo.
  if (static_cast<std::uint64_t>(ia) >= static_cast<std::uint64_t>(naz)) ia = ((ia % naz) + naz) % naz;
  ie = std::min(std::max<std::int64_t>(ie, 0), nel - 1);
}

inline std::size_t range_bin(double dx, double dy, double dz, double res,
                             std::int64_t naz, std::int64_t nel) {
  std::int64_t ie, ia;
  range_row_col(dx, dy, dz, res, naz, nel, ie, ia);
  return static_cast<std::size_t>(ie * naz + ia);
}

}  // namespace gelifish
