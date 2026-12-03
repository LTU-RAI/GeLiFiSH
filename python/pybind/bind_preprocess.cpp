// Preprocessing (preprocess/preprocess.hpp): crop and voxelization of (n, c) points, c >= 3.
#include <algorithm>
#include <vector>

#include "bind.hpp"
#include "gelifish/preprocess/preprocess.hpp"

namespace gelifish {

namespace {

// Borrow (n, c) rows, c >= 3, or throw with the shape the caller passed.
const double* rows_ptr(const Points& a, std::size_t& n, std::size_t& c) {
  const auto info = a.request();
  if (info.ndim != 2 || info.shape[1] < 3) throw std::invalid_argument("points must have shape (n, 3+)");
  n = static_cast<std::size_t>(info.shape[0]);
  c = static_cast<std::size_t>(info.shape[1]);
  return static_cast<const double*>(info.ptr);
}

py::array_t<double> rows_array(const std::vector<double>& v, std::size_t c) {
  py::array_t<double> a(std::vector<py::ssize_t>{static_cast<py::ssize_t>(v.size() / c), static_cast<py::ssize_t>(c)});
  std::copy(v.begin(), v.end(), a.mutable_data());
  return a;
}

}  // namespace

void bind_preprocess(py::module_& m) {
  m.def("keep",
        [](const Points& points, double min_range, double max_range) {
          std::size_t n = 0, c = 0;
          const double* p = rows_ptr(points, n, c);
          const auto k = keep(p, n, c, min_range, max_range);
          py::array_t<bool> out(static_cast<py::ssize_t>(n));
          std::transform(k.begin(), k.end(), out.mutable_data(), [](std::uint8_t b) { return b != 0; });
          return out;
        },
        py::arg("points"), py::arg("min_range"), py::arg("max_range"),
        "Per point: horizontal distance within [min_range, max_range] and finite x, y, z.");
  m.def("crop",
        [](const Points& points, double min_range, double max_range) {
          std::size_t n = 0, c = 0;
          const double* p = rows_ptr(points, n, c);
          return rows_array(crop(p, n, c, min_range, max_range), c);
        },
        py::arg("points"), py::arg("min_range"), py::arg("max_range"), "The points keep() accepts, in order.");
  m.def("voxelize",
        [](const Points& points, double voxel) {
          std::size_t n = 0, c = 0;
          const double* p = rows_ptr(points, n, c);
          std::vector<double> out;
          std::vector<std::int64_t> index;
          voxelize(p, n, c, voxel, out, index);
          py::array_t<std::int64_t> idx(static_cast<py::ssize_t>(index.size()));
          std::copy(index.begin(), index.end(), idx.mutable_data());
          return py::make_tuple(rows_array(out, c), idx);
        },
        py::arg("points"), py::arg("voxel"),
        "(centroids, index): one centroid per occupied voxel, ascending voxel order; index maps each point to its row.");
  m.def("preprocess",
        [](const Points& points, double min_range, double max_range, double voxel) {
          std::size_t n = 0, c = 0;
          const double* p = rows_ptr(points, n, c);
          PreprocessConfig cfg;
          cfg.min_range = min_range;
          cfg.max_range = max_range;
          cfg.voxel = voxel;
          return rows_array(preprocess(p, n, c, cfg), c);
        },
        py::arg("points"), py::arg("min_range"), py::arg("max_range"), py::arg("voxel"),
        "The scan as every lane reads it: cropped, then one centroid per voxel.");
}

}  // namespace gelifish
