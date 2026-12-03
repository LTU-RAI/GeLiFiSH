// Shared by the binding files: the array types and the per-lane entry points
// module.cpp calls.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstddef>
#include <stdexcept>

namespace gelifish {

namespace py = pybind11;

using Points = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Borrow the (n, 3) point block, or throw with the shape the caller passed.
inline const double* points_ptr(const Points& xyz, std::size_t& n) {
  const auto info = xyz.request();
  if (info.ndim != 2 || info.shape[1] != 3) {
    throw std::invalid_argument("points must have shape (n, 3)");
  }
  n = static_cast<std::size_t>(info.shape[0]);
  return static_cast<const double*>(info.ptr);
}

struct KeypointReport;
struct Keypoints;

// The keypoint lane's report and keypoints as dicts (bind_keypoints.cpp); the pipeline's binding reuses them.
py::dict report_dict(const KeypointReport& r);
py::dict keypoints_dict(const Keypoints& K);

void bind_config(py::module_& m);
void bind_preprocess(py::module_& m);
void bind_ground(py::module_& m);
void bind_mos(py::module_& m);
void bind_keypoints(py::module_& m);
void bind_pipeline(py::module_& m);

}  // namespace gelifish
