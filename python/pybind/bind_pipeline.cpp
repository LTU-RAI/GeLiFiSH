// The pipeline (pipeline/pipeline.hpp): the lanes chained over one scan; the Python Gelifish wraps it.
#include <pybind11/stl.h>

#include <algorithm>
#include <vector>

#include "bind.hpp"
#include "gelifish/pipeline/pipeline.hpp"

namespace gelifish {

namespace {

py::array_t<bool> to_bools(const std::vector<std::uint8_t>& v) {
  py::array_t<bool> out(static_cast<py::ssize_t>(v.size()));
  std::transform(v.begin(), v.end(), out.mutable_data(), [](std::uint8_t b) { return b != 0; });
  return out;
}

template <std::size_t N>
py::array_t<double> matrix(const std::array<double, N>& a, std::vector<py::ssize_t> shape) {
  py::array_t<double> out(shape);
  std::copy(a.begin(), a.end(), out.mutable_data());
  return out;
}

}  // namespace

void bind_pipeline(py::module_& m) {
  py::class_<Pipeline>(m, "Pipeline")
      .def(py::init<const Config&>(), py::arg("cfg") = Config{})
      .def(
          "update",
          [](Pipeline& p, const Points& points, const Points& T_ws, std::optional<double> stamp, bool preprocessed) {
            const auto info = points.request();
            if (info.ndim != 2 || info.shape[1] < 3) throw std::invalid_argument("scan.points must have shape (N, 3)");
            if (T_ws.ndim() != 2 || T_ws.shape(0) != 4 || T_ws.shape(1) != 4)
              throw std::invalid_argument("scan.T_ws must have shape (4, 4)");
            const Report r = p.update(static_cast<const double*>(info.ptr), static_cast<std::size_t>(info.shape[0]),
                                      static_cast<std::size_t>(info.shape[1]), T_ws.data(), stamp, preprocessed);
            py::dict lanes;
            lanes["preprocess"] = r.lanes.preprocess;
            lanes["ground"] = r.lanes.ground;
            lanes["mos"] = r.lanes.mos;
            lanes["keypoints"] = r.lanes.keypoints;
            py::dict d;
            d["scan_index"] = r.scan_index;
            d["n_points_in"] = r.n_points_in;
            d["n_points_voxelized"] = r.n_points_voxelized;
            d["ground_z"] = r.ground_z;
            d["dt_ms"] = r.dt_ms;
            d["keypoints"] = r.keypoints ? py::object(report_dict(*r.keypoints)) : py::object(py::none());
            d["lanes"] = lanes;
            return d;
          },
          py::arg("points"), py::arg("T_ws"), py::arg("stamp") = py::none(), py::arg("preprocessed") = false,
          "One registered scan: (N, 3+) sensor-frame points, the 4x4 sensor -> world pose, its time, whether it is "
          "preprocessed already.  The Report fields as a dict (lanes and keypoints as dicts too).")
      .def_property_readonly(
          "scan",
          [](const Pipeline& p) {
            const auto& P = p.scan();
            py::array_t<double> a(std::vector<py::ssize_t>{static_cast<py::ssize_t>(P.size() / 3), 3});
            std::copy(P.begin(), P.end(), a.mutable_data());
            return a;
          },
          "The preprocessed scan of the last update, (V, 3), sensor frame.")
      .def("summary", &Pipeline::summary)
      .def("ground_labels", [](const Pipeline& p, std::optional<double> delta) { return to_bools(p.ground_labels(delta)); },
           py::arg("delta") = py::none())
      .def("moving_labels", [](Pipeline& p) { return to_bools(p.moving_labels()); })
      .def(
          "moving_labels_delayed",
          [](Pipeline& p, std::optional<int> lag) -> py::object {
            const auto r = p.moving_labels_delayed(lag);
            return r ? py::object(to_bools(*r)) : py::object(py::none());
          },
          py::arg("lag") = py::none())
      .def("keypoints_world",
           [](const Pipeline& p, bool persistent_only, std::optional<std::int64_t> since) {
             return keypoints_dict(p.keypoints_world(persistent_only, since));
           },
           py::arg("persistent_only") = true, py::arg("since") = py::none(),
           "Keypoints in the world frame, as the Keypoints fields.")
      .def("T_ground", [](const Pipeline& p) { return matrix(p.T_ground(), {4, 4}); },
           "(4, 4) world -> gravity-aligned frame with the local ground at z = 0.")
      .def_property_readonly("origin",
                             [](const Pipeline& p) -> py::object {
                               const auto& o = p.origin();
                               return o ? py::object(matrix(*o, {3})) : py::object(py::none());
                             },
                             "World position of the aligned-local frame's origin (None before the first scan).")
      .def_property_readonly("R", [](const Pipeline& p) { return matrix(p.R(), {3, 3}); },
                             "The last scan's rotation, sensor -> aligned-local.")
      .def_property_readonly("t", [](const Pipeline& p) { return matrix(p.t(), {3}); },
                             "The last scan's sensor position, aligned-local.")
      .def_property_readonly("plane",
                             [](const Pipeline& p) {
                               const Ground& g = p.plane();
                               return py::make_tuple(g.gz, g.gx, g.gy, g.sx, g.sy);
                             },
                             "GS's plane in the aligned-local frame, (gz, gx, gy, sx, sy).")
      .def_property_readonly("gate_events",
                             [](const Pipeline& p) {
                               py::list out;
                               for (const auto& e : p.gate_events())
                                 out.append(py::make_tuple(e.k, e.h_rejected, e.h_taken, e.kept));
                               return out;
                             },
                             "(scan index, h rejected, h taken, kept) per firing of the sanity gate.")
      .def_property_readonly("ground", &Pipeline::ground, py::return_value_policy::reference_internal)
      .def_property_readonly("mos", &Pipeline::mos, py::return_value_policy::reference_internal)
      .def_property_readonly("keypoints", &Pipeline::keypoints, py::return_value_policy::reference_internal);
}

}  // namespace gelifish
