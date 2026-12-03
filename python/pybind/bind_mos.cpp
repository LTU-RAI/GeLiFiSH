// Moving-object lane: the ring of range images, the voxel memory, region growing.
#include <pybind11/stl.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <vector>

#include "bind.hpp"
#include "gelifish/common/lattice.hpp"
#include "gelifish/config.hpp"
#include "gelifish/mos/grow.hpp"
#include "gelifish/mos/ring.hpp"
#include "gelifish/mos/segmenter.hpp"
#include "gelifish/mos/voxmem.hpp"

namespace gelifish {

namespace {

template <class T>
py::array_t<T> to_array(const std::vector<T>& v) {
  py::array_t<T> out(static_cast<py::ssize_t>(v.size()));
  std::copy(v.begin(), v.end(), out.mutable_data());
  return out;
}

using Flags = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
using Floats = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Region growing: `xy` (n, 2), `h` (n,), `seed` (n,) -> moving mask (n,).
py::array_t<bool> grow_moving_py(const Floats& xy, const Floats& h, const Flags& seed, double band,
                                 double cell, double zmax, double frac, double floor_h, double top,
                                 std::int64_t min_seeds) {
  const auto xi = xy.request(), hi = h.request(), si = seed.request();
  if (xi.ndim != 2 || xi.shape[1] != 2) throw std::invalid_argument("xy must have shape (n, 2)");
  const auto n = static_cast<std::size_t>(xi.shape[0]);
  if (hi.ndim != 1 || si.ndim != 1 || static_cast<std::size_t>(hi.shape[0]) != n ||
      static_cast<std::size_t>(si.shape[0]) != n) {
    throw std::invalid_argument("h and seed must have shape (n,) like xy");
  }
  const auto mov = grow_moving(static_cast<const double*>(xi.ptr), static_cast<const double*>(hi.ptr),
                               static_cast<const std::uint8_t*>(si.ptr), n, band, cell, zmax, frac,
                               floor_h, top, min_seeds);
  py::array_t<bool> out(static_cast<py::ssize_t>(n));
  bool* o = out.mutable_data();
  for (std::size_t i = 0; i < n; ++i) o[i] = mov[i] != 0;
  return out;
}

py::array_t<bool> to_bools(const std::vector<std::uint8_t>& v) {
  py::array_t<bool> out(static_cast<py::ssize_t>(v.size()));
  std::transform(v.begin(), v.end(), out.mutable_data(), [](std::uint8_t b) { return b != 0; });
  return out;
}

}  // namespace

void bind_mos(py::module_& m) {
  m.def("grow_moving", &grow_moving_py, py::arg("xy"), py::arg("h"), py::arg("seed"),
        py::arg("band"), py::arg("cell"), py::arg("zmax"), py::arg("frac"), py::arg("floor"),
        py::arg("top"), py::arg("min_seeds"),
        "Region growing: moving mask from per-point seeds (mos/grow.hpp).");

  py::class_<MosRing>(m, "MosRing")
      .def(py::init<std::size_t, double, double>(), py::arg("history"), py::arg("res_deg"),
           py::arg("fill_deg") = 0.0)
      .def(
          "push",
          [](MosRing& r, const Points& P, const Points& sensor, std::optional<Flags> ground) {
            std::size_t n = 0, sn = 0;
            const double* p = points_ptr(P, n);
            const double* s = points_ptr(sensor, sn);
            if (sn != 1) throw std::invalid_argument("sensor must have shape (1, 3)");
            const std::uint8_t* g = nullptr;
            if (ground) {
              if (static_cast<std::size_t>(ground->size()) != n)
                throw std::invalid_argument("ground must have one flag per point");
              g = ground->data();
            }
            r.push(p, n, s, g);
          },
          py::arg("P"), py::arg("sensor"), py::arg("ground") = py::none(),
          "Store a scan's range image (aligned-local frame), replacing the oldest.")
      .def(
          "votes_seen_reach",
          [](const MosRing& r, const Points& P, double margin, std::size_t skip, std::size_t upto) {
            std::size_t n = 0;
            const double* p = points_ptr(P, n);
            std::vector<std::uint8_t> seen, reach;
            const auto v = r.votes(p, n, margin, skip, &seen, upto, &reach);
            return py::make_tuple(to_array(v), to_array(seen), to_array(reach));
          },
          py::arg("P"), py::arg("margin"), py::arg("skip"), py::arg("upto"),
          "Per point of stored scans of age [skip, upto): votes (saw past it by more than margin), "
          "seen (any return in its bin) and reach (a nearest return not nearer than margin before "
          "the point: free or on the same surface; occluded views do not).");

  py::class_<VoxMem>(m, "VoxMem")
      .def(py::init([](double voxel, double range, double band_lo, double band_hi, double margin,
                       double tol, double min_range, double decay, double t_reset,
                       std::size_t keep) {
             VoxMem::Config c;
             c.voxel = voxel;
             c.range = range;
             c.band_lo = band_lo;
             c.band_hi = band_hi;
             c.margin = margin;
             c.tol = tol;
             c.min_range = min_range;
             c.decay = decay;
             c.t_reset = t_reset;
             c.keep = keep;
             if (voxel <= 0.0 || range <= 0.0 || band_hi <= band_lo || decay <= 0.0 || decay >= 1.0)
               throw std::invalid_argument(
                   "VoxMem: need voxel, range > 0, band_hi > band_lo, 0 < decay < 1");
             return std::make_unique<VoxMem>(c);
           }),
           py::arg("voxel"), py::arg("range"), py::arg("band_lo"), py::arg("band_hi"),
           py::arg("margin"), py::arg("tol"), py::arg("min_range"), py::arg("decay"),
           py::arg("t_reset"), py::arg("keep"))
      .def(
          "step",
          [](VoxMem& v, const Points& P, const Points& sensor, const Points& plane, double t,
             const MosRing& ring) {
            std::size_t n = 0;
            const double* p = points_ptr(P, n);
            const auto si = sensor.request(), pi = plane.request();
            if (si.size != 3 || pi.size != 5)
              throw std::invalid_argument("sensor needs 3 values and plane (gz, gx, gy, sx, sy) 5");
            if (ring.size() == 0) throw std::invalid_argument("the ring holds no scan yet");
            v.step(p, n, static_cast<const double*>(si.ptr), static_cast<const double*>(pi.ptr), t,
                   ring);
          },
          py::arg("P"), py::arg("sensor"), py::arg("plane"), py::arg("t"), py::arg("ring"),
          "Read each point's voxel, then update the memory with the scan (the ring must hold it).")
      .def_property_readonly("tracked", [](const VoxMem& v) { return to_array(v.tracked()); })
      .def_property_readonly("vf", [](const VoxMem& v) { return to_array(v.vf()); })
      .def_property_readonly("vr", [](const VoxMem& v) { return to_array(v.vr()); })
      .def(
          "after",
          [](const VoxMem& v, std::size_t lag) -> py::object {
            std::vector<float> ff, fh, vf, vr;
            std::vector<std::uint8_t> tr;
            if (!v.after(lag, ff, fh, tr, vf, vr)) return py::none();
            return py::make_tuple(to_array(ff), to_array(fh), to_array(tr), to_array(vf),
                                  to_array(vr));
          },
          py::arg("lag"),
          "(free, hit, tracked, vf, vr) of the scan `lag` steps back: the observations its voxels "
          "have had since, and the evidence they held before it; None if not kept.");

  py::class_<MovingSegmenter>(m, "MovingSegmenter")
      .def(py::init<const MosConfig&, const GroundConfig&, const PreprocessConfig&, bool>(), py::arg("cfg"),
           py::arg("ground"), py::arg("pre"), py::arg("visibility") = false)
      .def(
          "update",
          [](MovingSegmenter& s, const Points& Pa, const Points& sensor, const Points& plane, double stamp,
             std::optional<Flags> ground_mask) {
            std::size_t n = 0;
            const double* p = points_ptr(Pa, n);
            if (sensor.size() != 3) throw std::invalid_argument("sensor must have 3 values");
            if (plane.size() != 5) throw std::invalid_argument("plane must be (gz, gx, gy, sx, sy)");
            const std::uint8_t* g = nullptr;
            if (ground_mask) {
              if (static_cast<std::size_t>(ground_mask->size()) != n)
                throw std::invalid_argument("ground_mask must have one flag per point");
              g = ground_mask->data();
            }
            const double* pl = plane.data();
            s.update(p, n, sensor.data(), Ground{pl[0], pl[1], pl[2], pl[3], pl[4]}, stamp, g);
          },
          py::arg("Pa"), py::arg("sensor"), py::arg("plane"), py::arg("stamp"), py::arg("ground_mask") = py::none(),
          "One scan (aligned-local), the sensor there, GS's plane (gz, gx, gy, sx, sy), its time, GS's ground mask.")
      .def("online", [](MovingSegmenter& s) { return to_bools(s.online()); },
           "Per point of the newest scan: moving, against the scans before it.")
      .def(
          "delayed",
          [](MovingSegmenter& s, std::optional<int> lag) -> py::object {
            const auto r = s.delayed(lag);
            return r ? py::object(to_bools(*r)) : py::object(py::none());
          },
          py::arg("lag") = py::none(), "Labels of the scan `lag` updates back (default delay); None until it exists.")
      .def_property_readonly("ring", &MovingSegmenter::ring, py::return_value_policy::reference_internal,
                             "The ring of range images (the keypoint lane's seen-through test reads it).");
}

}  // namespace gelifish
