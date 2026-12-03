// gelifish._core: the compiled kernels of the three lanes.
//
// One extension: the config structs (bind_config), preprocessing
// (bind_preprocess), then one binding file per lane (bind_ground, bind_mos,
// bind_keypoints); each exposes only what its Python module calls.
#include "bind.hpp"

PYBIND11_MODULE(_core, m) {
  m.doc() = "gelifish compiled core";
  gelifish::bind_config(m);              // first: the lane classes take its structs
  gelifish::bind_preprocess(m);
  gelifish::bind_ground(m);
  gelifish::bind_mos(m);
  gelifish::bind_keypoints(m);
  gelifish::bind_pipeline(m);            // last: it hands out the lane classes above
}
