// Keypoint lane: the map / detector / track estimator (keypoints/estimator.hpp)
// and the per-scan array kernels the Python sequences around it.
#include <pybind11/stl.h>

#include <algorithm>
#include <cstring>
#include <optional>
#include <vector>

#include "bind.hpp"
#include "gelifish/common/lattice.hpp"
#include "gelifish/common/voxel.hpp"
#include "gelifish/keypoints/estimator.hpp"

namespace gelifish {

namespace {

using Origin = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using I64 = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using F64 = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Bools = py::array_t<bool, py::array::c_style | py::array::forcecast>;

const std::int64_t* origin_ptr(const std::optional<Origin>& origin) {
  if (!origin.has_value()) return nullptr;
  const auto info = origin->request();
  if (info.size != 3) throw std::invalid_argument("origin must have 3 elements");
  return static_cast<const std::int64_t*>(info.ptr);
}

template <class T>
py::array_t<T> to_array(const std::vector<T>& v) {
  py::array_t<T> a(static_cast<py::ssize_t>(v.size()));
  std::copy(v.begin(), v.end(), a.mutable_data());
  return a;
}

// (centroid, count, key) per occupied voxel, in ascending key order.
py::tuple voxel_stats(const Points& xyz, double voxel, std::optional<Origin> origin) {
  if (voxel <= 0.0) throw std::invalid_argument("voxel must be positive");
  std::size_t n = 0;
  const double* p = points_ptr(xyz, n);
  if (n == 0) {
    return py::make_tuple(py::array_t<double>(std::vector<py::ssize_t>{0, 3}),
                          py::array_t<std::int64_t>(0), py::array_t<std::int64_t>(0));
  }
  std::vector<double> mean;
  std::vector<std::int64_t> cnt, uniq;
  voxel_centroids(p, n, voxel, origin_ptr(origin), mean, cnt, uniq);
  const auto v = static_cast<py::ssize_t>(uniq.size());
  py::array_t<double> a_mean(std::vector<py::ssize_t>{v, 3});
  std::copy(mean.begin(), mean.end(), a_mean.mutable_data());
  return py::make_tuple(a_mean, to_array(cnt), to_array(uniq));
}

// Mask of points inside the local window: within xy_max of the sensor, and
// between z_min - 2 and z_max + 2 m over the plane.
py::array_t<bool> in_roi(const Points& P, double gz, double gx, double gy, double sx, double sy,
                         double xy_max, double z_min, double z_max) {
  std::size_t n = 0;
  const double* p = points_ptr(P, n);
  const Ground g{gz, gx, gy, sx, sy};
  const double r2 = xy_max * xy_max;
  py::array_t<bool> out(static_cast<py::ssize_t>(n));
  bool* o = out.mutable_data();
  for (std::size_t i = 0; i < n; ++i) {
    const double* q = p + 3 * i;
    const double dx = q[0] - sx, dy = q[1] - sy;
    const double zr = q[2] - g.at(q[0], q[1]);
    o[i] = (dx * dx + dy * dy <= r2) && (zr >= z_min - 2.0) && (zr < z_max + 2.0);
  }
  return out;
}

// Per-(slice, cell) statistics of the buffer: one lattice pass, a sort, and one
// pass that accumulates count, z extent and coordinate sums, in the sorted order
// (the order fixes the rounding of the sums), and a second over each cell's run
// for the covariance of its points about their mean (xx yy zz xy xz yz).
py::tuple cell_table(const Points& Q, double gz, double gx, double gy, double sx, double sy,
                     double z_min, double z_max, std::int64_t N_h, double cell_size,
                     std::int64_t ix0, std::int64_t iy0, std::int64_t W, std::int64_t H) {
  std::size_t n = 0;
  const double* p = points_ptr(Q, n);
  const Ground g{gz, gx, gy, sx, sy};
  const Lattice L{z_min, z_max, cell_size, N_h, ix0, iy0, W, H};
  const double dz = slice_thickness(L);

  std::vector<std::int64_t> keys;
  std::vector<std::uint32_t> keep;
  keys.reserve(n);
  keep.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::int64_t k = 0;
    if (lattice_key(p + 3 * i, g, L, dz, k)) {
      keys.push_back(k);
      keep.push_back(static_cast<std::uint32_t>(i));
    }
  }
  const std::size_t v = keys.size();
  const auto order = stable_key_order(keys);

  // The surviving buffer in cell order.
  std::vector<double> pts(3 * v);
  double* ps = pts.data();
  for (std::size_t i = 0; i < v; ++i) {
    const double* q = p + 3 * static_cast<std::size_t>(keep[order[i]]);
    ps[3 * i + 0] = q[0];
    ps[3 * i + 1] = q[1];
    ps[3 * i + 2] = q[2];
  }

  std::vector<std::int64_t> o_keys;
  std::vector<double> o_cnt, o_zmin, o_zmax, o_sx, o_sy, o_sz, o_spread;
  std::size_t i = 0;
  while (i < v) {
    const std::int64_t k = keys[order[i]];
    double mnz = ps[3 * i + 2], mxz = mnz;
    double ax = 0, ay = 0, az = 0;
    std::size_t j = i;
    for (; j < v && keys[order[j]] == k; ++j) {
      const double X = ps[3 * j + 0], Y = ps[3 * j + 1], Z = ps[3 * j + 2];
      mnz = std::min(mnz, Z);
      mxz = std::max(mxz, Z);
      ax += X; ay += Y; az += Z;
    }
    o_keys.push_back(k);
    o_cnt.push_back(static_cast<double>(j - i));
    o_zmin.push_back(mnz);
    o_zmax.push_back(mxz);
    o_sx.push_back(ax); o_sy.push_back(ay); o_sz.push_back(az);
    const double m = static_cast<double>(j - i);
    const double mx = ax / m, my = ay / m, mz = az / m;
    double xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
    for (std::size_t q = i; q < j; ++q) {
      const double X = ps[3 * q + 0] - mx, Y = ps[3 * q + 1] - my, Z = ps[3 * q + 2] - mz;
      xx += X * X; yy += Y * Y; zz += Z * Z;
      xy += X * Y; xz += X * Z; yz += Y * Z;
    }
    o_spread.insert(o_spread.end(), {xx / m, yy / m, zz / m, xy / m, xz / m, yz / m});
    i = j;
  }

  const auto c = static_cast<py::ssize_t>(o_keys.size());
  py::array_t<double> a_spread(std::vector<py::ssize_t>{c, 6});
  std::copy(o_spread.begin(), o_spread.end(), a_spread.mutable_data());
  return py::make_tuple(to_array(o_keys), to_array(o_cnt), to_array(o_zmin), to_array(o_zmax),
                        to_array(o_sx), to_array(o_sy), to_array(o_sz), a_spread);
}

// Every track field as a dict of numpy arrays, live tracks then the retired
// ones from index `r0` on.
py::dict tracks_to_dict(const std::vector<Keypoint>& live, const std::vector<Keypoint>& retired,
                        std::size_t r0 = 0) {
  r0 = std::min(r0, retired.size());
  const auto N = static_cast<py::ssize_t>(live.size() + retired.size() - r0);
  py::array_t<std::int64_t> id(N), slice_id(N), state(N), n_novel(N), n_seen(N), n_miss(N),
      n_flicker(N), first_scan(N), last_scan(N), last_novel_scan(N), n_shape(N), n_support(N);
  py::array_t<double> logodds(N), score(N), first_stamp(N), last_novel_stamp(N), St(N), t_ref(N);
  py::array_t<bool> shape_ok(N);
  py::array_t<std::int64_t> cell(std::vector<py::ssize_t>{N, 2});
  py::array_t<double> mu(std::vector<py::ssize_t>{N, 3});
  py::array_t<double> S1(std::vector<py::ssize_t>{N, 3});
  py::array_t<double> M2(std::vector<py::ssize_t>{N, 3, 3});
  py::array_t<double> Sigma_support(std::vector<py::ssize_t>{N, 3, 3});
  py::array_t<double> Sigma_shape(std::vector<py::ssize_t>{N, 3, 3});

  auto* p_id = id.mutable_data(); auto* p_sl = slice_id.mutable_data();
  auto* p_st = state.mutable_data(); auto* p_nn = n_novel.mutable_data();
  auto* p_ns = n_seen.mutable_data(); auto* p_nm = n_miss.mutable_data();
  auto* p_nf = n_flicker.mutable_data(); auto* p_nsu = n_support.mutable_data();
  auto* p_fs = first_scan.mutable_data(); auto* p_ls = last_scan.mutable_data();
  auto* p_lns = last_novel_scan.mutable_data();
  auto* p_nsh = n_shape.mutable_data();
  auto* p_lo = logodds.mutable_data(); auto* p_sc = score.mutable_data();
  auto* p_fst = first_stamp.mutable_data();
  auto* p_lns2 = last_novel_stamp.mutable_data();
  auto* p_St = St.mutable_data(); auto* p_tr = t_ref.mutable_data();
  auto* p_ok = shape_ok.mutable_data(); auto* p_ce = cell.mutable_data();
  auto* p_mu = mu.mutable_data(); auto* p_S1 = S1.mutable_data();
  auto* p_M2 = M2.mutable_data();
  auto* p_Ssu = Sigma_support.mutable_data();
  auto* p_Ssh = Sigma_shape.mutable_data();

  std::size_t i = 0;
  auto put = [&](const Keypoint& t) {
    p_id[i] = t.id; p_sl[i] = t.slice_id;
    p_st[i] = static_cast<std::int64_t>(t.state);
    p_nn[i] = t.n_novel; p_ns[i] = t.n_seen; p_nm[i] = t.n_miss;
    p_nf[i] = t.n_flicker; p_nsu[i] = t.n_support;
    p_fs[i] = t.first_scan; p_ls[i] = t.last_scan; p_lns[i] = t.last_novel_scan;
    p_nsh[i] = t.n_shape;
    p_lo[i] = t.logodds; p_sc[i] = t.score;
    p_fst[i] = t.first_stamp; p_lns2[i] = t.last_novel_stamp; p_St[i] = t.St;
    p_tr[i] = t.n_novel ? t.St / static_cast<double>(t.n_novel) : t.first_stamp;
    p_ok[i] = t.shape_ok;
    p_ce[2 * i] = t.cell[0]; p_ce[2 * i + 1] = t.cell[1];
    for (int a = 0; a < 3; ++a) { p_mu[3 * i + a] = t.mu[a]; p_S1[3 * i + a] = t.S1[a]; }
    for (int a = 0; a < 9; ++a) {
      p_M2[9 * i + a] = t.M2[a];
      p_Ssu[9 * i + a] = t.Sigma_support[a];
      p_Ssh[9 * i + a] = t.Sigma_shape[a];
    }
    ++i;
  };
  for (const auto& t : live) put(t);
  for (std::size_t r = r0; r < retired.size(); ++r) put(retired[r]);

  py::dict d;
  d["id"] = id; d["mu"] = mu;
  d["slice_id"] = slice_id; d["cell"] = cell; d["state"] = state;
  d["n_novel"] = n_novel; d["n_seen"] = n_seen; d["n_miss"] = n_miss;
  d["n_flicker"] = n_flicker;
  d["Sigma_support"] = Sigma_support; d["n_support"] = n_support;
  d["logodds"] = logodds; d["score"] = score;
  d["first_scan"] = first_scan; d["last_scan"] = last_scan;
  d["last_novel_scan"] = last_novel_scan;
  d["first_stamp"] = first_stamp; d["last_novel_stamp"] = last_novel_stamp;
  d["St"] = St; d["t_ref"] = t_ref;
  d["S1"] = S1; d["M2"] = M2;
  d["Sigma_shape"] = Sigma_shape; d["n_shape"] = n_shape; d["shape_ok"] = shape_ok;
  return d;
}

}  // namespace

void bind_keypoints(py::module_& m) {
  m.def("voxel_stats", &voxel_stats, py::arg("xyz"), py::arg("voxel"),
        py::arg("origin") = py::none(),
        "Per-voxel centroid, contributing count and key, in key order.");
  m.def("in_roi", &in_roi, py::arg("P"), py::arg("gz"), py::arg("gx"), py::arg("gy"),
        py::arg("sx"), py::arg("sy"), py::arg("xy_max"), py::arg("z_min"), py::arg("z_max"),
        "Mask of points inside the local window.");
  m.def("cell_table", &cell_table, py::arg("Q"), py::arg("gz"), py::arg("gx"), py::arg("gy"),
        py::arg("sx"), py::arg("sy"), py::arg("z_min"), py::arg("z_max"), py::arg("N_h"),
        py::arg("cell_size"), py::arg("ix0"), py::arg("iy0"), py::arg("W"), py::arg("H"),
        "Per-(slice, cell) statistics: (keys, count, zmin, zmax, sx, sy, sz, spread).");

  py::class_<KeypointConfig>(m, "KeypointConfig")
      .def(py::init<>())
      .def_readwrite("buffer_voxel", &KeypointConfig::buffer_voxel)
      .def_readwrite("centroid", &KeypointConfig::centroid)
      .def_readwrite("range_weight", &KeypointConfig::range_weight)
      .def_readwrite("xy_max", &KeypointConfig::xy_max)
      .def_readwrite("z_min", &KeypointConfig::z_min)
      .def_readwrite("z_max", &KeypointConfig::z_max)
      .def_readwrite("N_h", &KeypointConfig::N_h)
      .def_readwrite("cell_size", &KeypointConfig::cell_size)
      .def_readwrite("window", &KeypointConfig::window)
      .def_readwrite("max_kp_per_slice", &KeypointConfig::max_kp_per_slice)
      .def_readwrite("gate_radius", &KeypointConfig::gate_radius)
      .def_readwrite("novel_frac", &KeypointConfig::novel_frac)
      .def_readwrite("l_hit", &KeypointConfig::l_hit)
      .def_readwrite("l_miss", &KeypointConfig::l_miss)
      .def_readwrite("l_clamp", &KeypointConfig::l_clamp)
      .def_readwrite("tau_logodds", &KeypointConfig::tau_logodds)
      .def_readwrite("m_min_novel", &KeypointConfig::m_min_novel)
      .def_readwrite("see_through", &KeypointConfig::see_through)
      .def_readwrite("see_through_margin", &KeypointConfig::see_through_margin)
      .def_readwrite("assoc_recency", &KeypointConfig::assoc_recency)
      .def_readwrite("shape_radius", &KeypointConfig::shape_radius)
      .def_readwrite("shape_min_points", &KeypointConfig::shape_min_points);

  py::class_<Estimator>(m, "Estimator")
      .def(py::init<const KeypointConfig&>(), py::arg("config"))
      .def("set_ground", &Estimator::set_ground, py::arg("gz"), py::arg("gx"), py::arg("gy"))
      .def("set_sensor", &Estimator::set_sensor, py::arg("x"), py::arg("y"), py::arg("z"))
      .def("set_lattice", &Estimator::set_lattice, py::arg("ix0"), py::arg("iy0"), py::arg("W"),
           py::arg("H"))
      .def("set_stamp", &Estimator::set_stamp, py::arg("stamp"))
      .def("attach_ring", [](Estimator& e, const MosRing& r) { e.attach_ring(&r); },
           py::arg("ring"), py::keep_alive<1, 2>(),
           "The ring the seen-through test reads (see_through).")
      .def("accumulate",
           [](Estimator& e, const Points& Pv, std::optional<I64> pv_cnt, std::int64_t k) {
             std::size_t nn = 0;
             const double* np_ = points_ptr(Pv, nn);
             const std::int64_t* pvc = pv_cnt.has_value() ? pv_cnt->data() : nullptr;
             if (pvc && static_cast<std::size_t>(pv_cnt->size()) != nn) {
               throw std::invalid_argument("pv_cnt length does not match Pv");
             }
             const auto [nm, nr] = e.accumulate(np_, nn, pvc, k);
             return py::make_tuple(nm, nr);
           },
           py::arg("Pv"), py::arg("pv_cnt"), py::arg("k"),
           "Fold one buffer-voxel-deduped scan into the buffer. "
           "Returns (n_marginalized, n_rejected).")
      .def_property_readonly("buffer_xyz",
                             [](const Estimator& e) {
                               const auto& b = e.buffer();
                               const auto m = static_cast<py::ssize_t>(b.size());
                               py::array_t<double> a(std::vector<py::ssize_t>{m, 3});
                               std::memcpy(a.mutable_data(), b.xyz.data(),
                                           b.xyz.size() * sizeof(double));
                               return a;
                             })
      .def_property_readonly("n_buffer_scans",
                             [](const Estimator& e) {
                               return static_cast<std::int64_t>(e.buffer().sid_uniq.size());
                             })
      .def("novel_counts",
           [](const Estimator& e, const Points& Pv, const I64& keys, const F64& count) {
             std::size_t n_pv = 0;
             const double* pv = points_ptr(Pv, n_pv);
             const auto C = static_cast<std::size_t>(keys.size());
             if (static_cast<std::size_t>(count.size()) != C) {
               throw std::invalid_argument("keys and count disagree on length");
             }
             return to_array(e.novel_counts(pv, n_pv, keys.data(), count.data(), C));
           },
           py::arg("Pv"), py::arg("keys"), py::arg("count"),
           "Per-cell resample coverage of the newest scan, aligned with keys.")
      .def("detect",
           [](const Estimator& e, const I64& keys, const F64& count, const F64& zmin,
              const F64& zmax, const F64& sx, const F64& sy, const F64& sz, const F64& cov,
              const F64& spread) {
             const auto C = static_cast<std::size_t>(keys.size());
             if (static_cast<std::size_t>(spread.size()) != 6 * C) {
               throw std::invalid_argument("spread must be (C, 6)");
             }
             const auto d = e.detect(keys.data(), count.data(), zmin.data(), zmax.data(),
                                     sx.data(), sy.data(), sz.data(), cov.data(),
                                     spread.data(), C);
             const auto D = static_cast<py::ssize_t>(d.size());
             py::array_t<double> p(std::vector<py::ssize_t>{D, 3});
             py::array_t<std::int64_t> cell(std::vector<py::ssize_t>{D, 2});
             py::array_t<bool> novel(D);
             std::copy(d.p.begin(), d.p.end(), p.mutable_data());
             std::copy(d.cell.begin(), d.cell.end(), cell.mutable_data());
             for (std::size_t i = 0; i < d.size(); ++i) novel.mutable_data()[i] = d.novel[i];
             py::array_t<double> sup(std::vector<py::ssize_t>{D, 6});
             std::copy(d.support.begin(), d.support.end(), sup.mutable_data());
             return py::make_tuple(p, to_array(d.slice_id), cell, to_array(d.score),
                                   to_array(d.key), novel, sup, to_array(d.support_n));
           },
           py::arg("keys"), py::arg("count"), py::arg("zmin"), py::arg("zmax"), py::arg("sx"),
           py::arg("sy"), py::arg("sz"), py::arg("cov"), py::arg("spread"),
           "Detections from the cell table: "
           "(p, slice_id, cell, score, key, novel, support, support_n).")
      .def("associate_and_update",
           [](Estimator& e, const Points& det_p, const I64& det_slice, const I64& det_cell,
              const F64& det_score, const Bools& det_novel, const F64& det_support,
              const F64& det_support_n, const I64& nc_key, const F64& nc_cov, std::int64_t k) {
             std::size_t nd = 0;
             const double* dp = points_ptr(det_p, nd);
             if (static_cast<std::size_t>(det_slice.size()) != nd ||
                 static_cast<std::size_t>(det_score.size()) != nd ||
                 static_cast<std::size_t>(det_novel.size()) != nd ||
                 static_cast<std::size_t>(det_cell.size()) != 2 * nd ||
                 static_cast<std::size_t>(det_support.size()) != 6 * nd ||
                 static_cast<std::size_t>(det_support_n.size()) != nd) {
               throw std::invalid_argument("detection arrays disagree on length");
             }
             const auto ncn = static_cast<std::size_t>(nc_key.size());
             if (static_cast<std::size_t>(nc_cov.size()) != ncn) {
               throw std::invalid_argument("novelty arrays disagree on length");
             }
             const auto r = e.associate_and_update(dp, det_slice.data(), det_cell.data(),
                                                   det_score.data(), det_novel.data(),
                                                   det_support.data(), det_support_n.data(), nd,
                                                   nc_key.data(), nc_cov.data(), ncn, k);
             return py::make_tuple(r[0], r[1], r[2], r[3]);
           },
           py::arg("det_p"), py::arg("det_slice"), py::arg("det_cell"), py::arg("det_score"),
           py::arg("det_novel"), py::arg("det_support"), py::arg("det_support_n"),
           py::arg("nc_key"), py::arg("nc_cov"), py::arg("k"),
           "Match detections to tracks and fold them in. "
           "Returns (n_matched, n_spawned, n_missed, n_active).")
      .def("prune", &Estimator::prune, py::arg("k"),
           "Drop ruled-out candidates and retire settled persistent tracks.")
      .def("refresh_shapes", &Estimator::refresh_shapes,
           "Refresh Sigma_shape for persistent tracks with intact neighbourhoods.")
      .def_property_readonly("n_persistent", [](const Estimator& e) { return e.n_persistent(); })
      .def_property_readonly("n_live",
                             [](const Estimator& e) {
                               return static_cast<std::int64_t>(e.tracks().size());
                             })
      .def_property_readonly("n_retired",
                             [](const Estimator& e) {
                               return static_cast<std::int64_t>(e.retired().size());
                             })
      .def("snapshot",
           [](const Estimator& e) { return tracks_to_dict(e.tracks(), e.retired()); },
           "Every track field as a dict of arrays (live then retired).")
      .def("snapshot_since",
           [](const Estimator& e, std::int64_t k0) {
             return tracks_to_dict(e.tracks(), e.retired(), e.retired_from(k0));
           },
           py::arg("k0"),
           "snapshot() without the tracks retired before scan k0 (their last_scan is before k0 too): "
           "live then retired, in snapshot()'s order.");
}

}  // namespace gelifish
