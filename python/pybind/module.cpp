// gelifish._core: the compiled kernels of the three lanes.
//
// One extension, one binding file per lane (bind_ground, bind_mos,
// bind_keypoints), added as the lanes are ported; each exposes only what its
// Python module calls.
#include "bind.hpp"

PYBIND11_MODULE(_core, m) {
  m.doc() = "gelifish compiled core";
  gelifish::bind_ground(m);
  gelifish::bind_mos(m);
  gelifish::bind_keypoints(m);
}
