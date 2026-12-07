// The config structs (gelifish/config.hpp) as Python classes: attributes in the yaml's order (fields()),
// keyword construction that rejects unknown names, to_dict(), copies, pickling and equality.  The yaml
// loader (gelifish/config.py) fills them; their defaults are the only ones.
#include <pybind11/stl.h>

#include <algorithm>
#include <string>
#include <vector>

#include "bind.hpp"
#include "gelifish/banner.hpp"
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

// `T` with its fields from T::for_each_field (config.hpp), the one list the ROS parameters read too.
template <class T>
py::class_<T> bind_struct(py::module_& m, const char* name, const char* doc) {
  Struct<T> s(m, name, doc);
  T::for_each_field([&s](const char* n, auto member) { s.field(n, member); });
  return s.done();
}

}  // namespace

void bind_config(py::module_& m) {
  bind_struct<PreprocessConfig>(m, "PreprocessConfig", "The scan every lane reads: crop, then one centroid per voxel.")
      .def("validate", &PreprocessConfig::validate);
  bind_struct<GroundConfig>(m, "GroundConfig", "Ground segmentation (GS), each scan alone in its sensor frame.")
      .def("validate", &GroundConfig::validate);
  bind_struct<MosConfig>(m, "MosConfig", "Moving-object segmentation (MOS).")
      .def("validate", &MosConfig::validate, py::arg("band"),
           "`band`: the ground band (ground.band) the heights are cut at.");
  bind_struct<KeypointConfig>(m, "KeypointConfig", "Persistent keypoints (KP) over a rolling local map.")
      .def("validate", &KeypointConfig::validate)
      .def("voxel", &KeypointConfig::voxel, "The map's voxel v_b: buffer_voxel, or half the cell.");
  bind_struct<Config>(m, "Config", "One section per lane; the defaults are the paper's method.")
      .def("validate", &Config::validate, "A lane's own or a cross-lane combination that cannot work.");
  m.attr("__version__") = version();
  m.def("logo", &logo, "The logo, five lines.");
  m.def("banner", &banner, py::arg("cfg"), py::arg("width") = 100,
        py::arg("extra") = std::vector<std::pair<std::string, std::string>>{}, py::arg("extra_title") = "run",
        "The startup banner: logo, version, then every field of `cfg`; `extra` (key, value) pairs first.");
}

}  // namespace gelifish
