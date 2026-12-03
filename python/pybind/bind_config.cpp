// The config structs (gelifish/config.hpp) as Python classes: attributes in the yaml's order (fields()),
// keyword construction that rejects unknown names, to_dict(), copies, pickling and equality.  The yaml
// loader (gelifish/config.py) fills them; their defaults are the only ones.
#include <pybind11/stl.h>

#include <algorithm>
#include <string>
#include <vector>

#include "bind.hpp"
#include "gelifish/config.hpp"

namespace gelifish {

namespace {

// `T` as a Python class.  field() adds an attribute; done() adds what every config class shares.
template <class T>
class Struct {
 public:
  Struct(py::module_& m, const char* name, const char* doc) : cls_(m, name, doc) {}

  template <class M>
  Struct& field(const char* name, M T::*member) {
    cls_.def_readwrite(name, member);
    names_.emplace_back(name);
    return *this;
  }

  py::class_<T>& done() {
    const std::vector<std::string> names = names_;
    // Every attribute; a section (a config class itself) as its dict.
    auto to_dict = [names](const py::object& self) {
      py::dict d;
      for (const auto& n : names) {
        py::object v = self.attr(n.c_str());
        d[n.c_str()] = py::hasattr(v, "to_dict") ? v.attr("to_dict")() : v;
      }
      return d;
    };
    // The defaults with `kw` set over them; a section may come as a dict (to_dict(), pickling).
    auto build = [names](const py::dict& kw) {
      py::object o = py::cast(T{});
      for (const auto& item : kw) {
        const auto key = py::cast<std::string>(item.first);
        if (std::find(names.begin(), names.end(), key) == names.end()) {
          throw py::type_error(py::cast<std::string>(o.attr("__class__").attr("__name__")) +
                               ": unexpected keyword '" + key + "'");
        }
        auto value = py::reinterpret_borrow<py::object>(item.second);
        py::object current = o.attr(key.c_str());
        if (py::hasattr(current, "to_dict") && py::isinstance<py::dict>(value)) {
          value = current.attr("__class__")(**value.cast<py::dict>());
        }
        o.attr(key.c_str()) = value;
      }
      return o.cast<T>();
    };
    cls_.def(py::init([build](const py::kwargs& kw) { return build(kw); }))
        .def_static("fields", [names] { return names; }, "The attributes, in the yaml's order.")
        .def("to_dict", to_dict, "Every attribute as a dict (a section as its dict).")
        .def("__copy__", [](const T& t) { return T(t); })
        .def("__deepcopy__", [](const T& t, const py::dict&) { return T(t); }, py::arg("memo"))
        .def("__eq__",
             [to_dict](const py::object& a, const py::object& b) {
               return py::isinstance(b, a.attr("__class__")) && to_dict(a).equal(to_dict(b));
             })
        .def("__repr__",
             [names](const py::object& self) {
               std::string s = py::cast<std::string>(self.attr("__class__").attr("__name__")) + "(";
               for (std::size_t i = 0; i < names.size(); ++i) {
                 s += (i ? ", " : "") + names[i] + "=" +
                      py::cast<std::string>(py::repr(self.attr(names[i].c_str())));
               }
               return s + ")";
             })
        .def(py::pickle([to_dict](const py::object& self) { return to_dict(self); },
                        [build](const py::dict& d) { return build(d); }));
    return cls_;
  }

 private:
  py::class_<T> cls_;
  std::vector<std::string> names_;
};

}  // namespace

void bind_config(py::module_& m) {
  Struct<PreprocessConfig>(m, "PreprocessConfig", "The scan every lane reads: crop, then one centroid per voxel.")
      .field("min_range", &PreprocessConfig::min_range)
      .field("max_range", &PreprocessConfig::max_range)
      .field("voxel", &PreprocessConfig::voxel)
      .done()
      .def("validate", &PreprocessConfig::validate);

  Struct<GroundConfig>(m, "GroundConfig", "Ground segmentation (GS), each scan alone in its sensor frame.")
      .field("voxel", &GroundConfig::voxel)
      .field("cell_size", &GroundConfig::cell_size)
      .field("radius", &GroundConfig::radius)
      .field("low_band", &GroundConfig::low_band)
      .field("step", &GroundConfig::step)
      .field("band", &GroundConfig::band)
      .field("wall_need", &GroundConfig::wall_need)
      .field("delta", &GroundConfig::delta)
      .field("flat", &GroundConfig::flat)
      .field("upright", &GroundConfig::upright)
      .field("percentile", &GroundConfig::percentile)
      .field("min_points", &GroundConfig::min_points)
      .field("wall_cell", &GroundConfig::wall_cell)
      .field("wall_layers", &GroundConfig::wall_layers)
      .field("ransac_iters", &GroundConfig::ransac_iters)
      .field("ransac_min_inliers", &GroundConfig::ransac_min_inliers)
      .field("cells", &GroundConfig::cells)
      .field("shear", &GroundConfig::shear)
      .field("z_min", &GroundConfig::z_min)
      .field("z_max", &GroundConfig::z_max)
      .field("gate", &GroundConfig::gate)
      .field("h_nom", &GroundConfig::h_nom)
      .field("hold_max", &GroundConfig::hold_max)
      .done()
      .def("validate", &GroundConfig::validate);

  Struct<MosConfig>(m, "MosConfig", "Moving-object segmentation (MOS).")
      .field("enabled", &MosConfig::enabled)
      .field("delay", &MosConfig::delay)
      .field("votes", &MosConfig::votes)
      .field("vote_frac", &MosConfig::vote_frac)
      .field("margin", &MosConfig::margin)
      .field("history", &MosConfig::history)
      .field("voxel_tol", &MosConfig::voxel_tol)
      .field("grow_frac", &MosConfig::grow_frac)
      .field("voxel_size", &MosConfig::voxel_size)
      .field("voxel_range", &MosConfig::voxel_range)
      .field("res", &MosConfig::res)
      .field("fill", &MosConfig::fill)
      .field("vote_den", &MosConfig::vote_den)
      .field("grow_min_seeds", &MosConfig::grow_min_seeds)
      .field("grow_zmax", &MosConfig::grow_zmax)
      .field("grow_top", &MosConfig::grow_top)
      .field("grow_floor", &MosConfig::grow_floor)
      .field("grow_ground", &MosConfig::grow_ground)
      .field("voxel_decay", &MosConfig::voxel_decay)
      .field("grow", &MosConfig::grow)
      .field("voxel", &MosConfig::voxel)
      .done()
      .def("validate", &MosConfig::validate, py::arg("band"),
           "`band`: the ground band (ground.band) the heights are cut at.");

  Struct<KeypointConfig>(m, "KeypointConfig", "Persistent keypoints (KP) over a rolling local map.")
      .field("enabled", &KeypointConfig::enabled)
      .field("tau_logodds", &KeypointConfig::tau_logodds)
      .field("l_hit", &KeypointConfig::l_hit)
      .field("l_miss", &KeypointConfig::l_miss)
      .field("m_min_novel", &KeypointConfig::m_min_novel)
      .field("novel_frac", &KeypointConfig::novel_frac)
      .field("N_h", &KeypointConfig::N_h)
      .field("z_min", &KeypointConfig::z_min)
      .field("z_max", &KeypointConfig::z_max)
      .field("cell_size", &KeypointConfig::cell_size)
      .field("xy_max", &KeypointConfig::xy_max)
      .field("window", &KeypointConfig::window)
      .field("max_kp_per_slice", &KeypointConfig::max_kp_per_slice)
      .field("buffer_voxel", &KeypointConfig::buffer_voxel)
      .field("buffer_update", &KeypointConfig::buffer_update)
      .field("buffer_weight", &KeypointConfig::buffer_weight)
      .field("clean", &KeypointConfig::clean)
      .field("shape_radius", &KeypointConfig::shape_radius)
      .field("shape_min_points", &KeypointConfig::shape_min_points)
      .field("gate_cells", &KeypointConfig::gate_cells)
      .field("assoc_recency", &KeypointConfig::assoc_recency)
      .field("l_clamp", &KeypointConfig::l_clamp)
      .field("see_through", &KeypointConfig::see_through)
      .field("see_through_margin", &KeypointConfig::see_through_margin)
      .done()
      .def("validate", &KeypointConfig::validate)
      .def("voxel", &KeypointConfig::voxel, "The map's voxel v_b: buffer_voxel, or half the cell.");

  Struct<Config>(m, "Config", "One section per lane; the defaults are the paper's method.")
      .field("preprocess", &Config::preprocess)
      .field("ground", &Config::ground)
      .field("mos", &Config::mos)
      .field("keypoints", &Config::keypoints)
      .done()
      .def("validate", &Config::validate, "A lane's own or a cross-lane combination that cannot work.");
}

}  // namespace gelifish
