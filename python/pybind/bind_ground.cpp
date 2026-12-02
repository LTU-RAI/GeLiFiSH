// Ground lane: the pose-free segmenter (ground/ground.hpp).
#include <algorithm>
#include <vector>

#include "bind.hpp"
#include "gelifish/ground/ground.hpp"

namespace gelifish {

void bind_ground(py::module_& m) {
  py::class_<GroundConfig>(m, "GroundConfig")
      .def(py::init<>())
      .def_readwrite("voxel", &GroundConfig::voxel)
      .def_readwrite("cell_size", &GroundConfig::cell_size)
      .def_readwrite("z_min", &GroundConfig::z_min)
      .def_readwrite("z_max", &GroundConfig::z_max)
      .def_readwrite("radius", &GroundConfig::radius)
      .def_readwrite("percentile", &GroundConfig::percentile)
      .def_readwrite("low_band", &GroundConfig::low_band)
      .def_readwrite("min_points", &GroundConfig::min_points)
      .def_readwrite("ransac_iters", &GroundConfig::ransac_iters)
      .def_readwrite("ransac_min_inliers", &GroundConfig::ransac_min_inliers)
      .def_readwrite("patches", &GroundConfig::patches)
      .def_readwrite("step", &GroundConfig::step)
      .def_readwrite("upright", &GroundConfig::upright)
      .def_readwrite("flat", &GroundConfig::flat)
      .def_readwrite("max_range", &GroundConfig::max_range)
      .def_readwrite("seed_band", &GroundConfig::seed_band)
      .def_readwrite("wall_cell", &GroundConfig::wall_cell)
      .def_readwrite("wall_layers", &GroundConfig::wall_layers)
      .def_readwrite("wall_need", &GroundConfig::wall_need);

  py::class_<GroundSegmenter>(m, "GroundSegmenter")
      .def(py::init<const GroundConfig&>(), py::arg("cfg"))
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
