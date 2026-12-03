// Ground lane: the pose-free segmenter (ground/ground.hpp).
#include <algorithm>
#include <vector>

#include "bind.hpp"
#include "gelifish/ground/ground.hpp"

namespace gelifish {

void bind_ground(py::module_& m) {
  py::class_<GroundSegmenter>(m, "GroundSegmenter")
      .def(py::init<const GroundConfig&, const PreprocessConfig&>(), py::arg("cfg"), py::arg("pre") = PreprocessConfig{})
      .def("update",
           [](GroundSegmenter& g, const Points& P) {
             std::size_t n = 0;
             const double* p = points_ptr(P, n);
             py::gil_scoped_release release;
             g.update(p, n);
           },
           py::arg("P"), "One scan, (N, 3) in its sensor frame: plane and patches.")
      .def("heights",
           [](const GroundSegmenter& g, const Points& P) {
             std::size_t n = 0;
             const double* p = points_ptr(P, n);
             py::array_t<double> out(static_cast<py::ssize_t>(n));
             g.heights(p, n, out.mutable_data());
             return out;
           },
           py::arg("P"), "Height of sensor-frame points over the ground (patch, else plane).")
      .def("labels",
           [](const GroundSegmenter& g, const Points& P, double delta) {
             std::size_t n = 0;
             const double* p = points_ptr(P, n);
             py::array_t<bool> out(static_cast<py::ssize_t>(n));
             g.labels(p, n, delta, out.mutable_data());
             return out;
           },
           py::arg("P"), py::arg("delta"),
           "Ground labels of sensor-frame points: height below delta, wall feet excluded.")
      .def("reset", &GroundSegmenter::reset, "Forget the plane: the next scan seeds it.")
      .def("set_plane", &GroundSegmenter::set_plane, py::arg("gz"), py::arg("gx"), py::arg("gy"),
           "Take (height under the sensor, gx, gy) as the plane; drops the scan's patches.")
      .def_property_readonly("plane",
                             [](const GroundSegmenter& g) {
                               return py::make_tuple(g.gz(), g.gx(), g.gy());
                             },
                             "(height under the sensor, gx, gy)")
      .def("local_plane",
           [](const GroundSegmenter& g, const Points& R, const Points& t) {
             std::size_t n = 0;
             const double* r = points_ptr(R, n);
             if (n != 3) throw std::invalid_argument("R must have shape (3, 3)");
             if (t.size() != 3) throw std::invalid_argument("t must have 3 elements");
             const Ground p = g.local_plane(r, t.data());
             return py::make_tuple(p.gz, p.gx, p.gy, p.sx, p.sy);
           },
           py::arg("R"), py::arg("t"),
           "(gz, gx, gy, sx, sy): the last scan's plane in the aligned-local frame, the sensor at t rotated by R.")
      .def("voxels",
           [](const GroundSegmenter& g) {
             const auto& v = g.voxels();
             py::array_t<double> out(
                 std::vector<py::ssize_t>{static_cast<py::ssize_t>(v.size() / 3), 3});
             std::copy(v.begin(), v.end(), out.mutable_data());
             return out;
           },
           "The last scan's coarse voxels (voxel) in the region of interest.");
}

}  // namespace gelifish
