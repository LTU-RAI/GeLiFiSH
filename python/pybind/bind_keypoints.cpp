// Keypoint lane: the map / detector / track estimator (keypoints/estimator.hpp)
// and the per-scan window kernels (keypoints/window.hpp, common/voxel.hpp) the
// Python sequences around it.
#include <pybind11/stl.h>

#include <algorithm>
#include <cstring>
#include <optional>
#include <vector>

#include "bind.hpp"
#include "gelifish/common/lattice.hpp"
#include "gelifish/common/voxel.hpp"
#include "gelifish/keypoints/estimator.hpp"
#include "gelifish/keypoints/window.hpp"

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

// in_roi (keypoints/window.hpp) as a bool array.
py::array_t<bool> in_roi_py(const Points& P, double gz, double gx, double gy, double sx, double sy,
                            double xy_max, double z_min, double z_max) {
  std::size_t n = 0;
  const double* p = points_ptr(P, n);
  const auto m = in_roi(p, n, Ground{gz, gx, gy, sx, sy}, xy_max, z_min, z_max);
  py::array_t<bool> out(static_cast<py::ssize_t>(n));
  std::transform(m.begin(), m.end(), out.mutable_data(), [](std::uint8_t b) { return b != 0; });
  return out;
}

// cell_table (keypoints/window.hpp) as (keys, count, zmin, zmax, sx, sy, sz, spread (C, 6)).
py::tuple cell_table_py(const Points& Q, double gz, double gx, double gy, double sx, double sy,
                        double z_min, double z_max, std::int64_t N_h, double cell_size,
                        std::int64_t ix0, std::int64_t iy0, std::int64_t W, std::int64_t H) {
  std::size_t n = 0;
  const double* p = points_ptr(Q, n);
  const auto t = cell_table(p, n, Ground{gz, gx, gy, sx, sy},
                            Lattice{z_min, z_max, cell_size, N_h, ix0, iy0, W, H});
  const auto c = static_cast<py::ssize_t>(t.keys.size());
  py::array_t<double> spread(std::vector<py::ssize_t>{c, 6});
  std::copy(t.spread.begin(), t.spread.end(), spread.mutable_data());
  return py::make_tuple(to_array(t.keys), to_array(t.count), to_array(t.zmin), to_array(t.zmax),
                        to_array(t.sx), to_array(t.sy), to_array(t.sz), spread);
}

// Every track field as a dict of numpy arrays, live tracks then the retired
// ones from index `r0` on, with Sigma_pos (Estimator::sigma_pos).
py::dict tracks_to_dict(const Estimator& e, std::size_t r0 = 0) {
  const std::vector<Keypoint>& live = e.tracks();
  const std::vector<Keypoint>& retired = e.retired();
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
  py::array_t<double> Sigma_pos(std::vector<py::ssize_t>{N, 3, 3});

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
  auto* p_Spo = Sigma_pos.mutable_data();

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
    const auto S = e.sigma_pos(t);
    std::copy(S.begin(), S.end(), p_Spo + 9 * i);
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
  d["Sigma_pos"] = Sigma_pos;
  return d;
}

}  // namespace

py::dict report_dict(const KeypointReport& r) {
  py::dict d;
  d["n_buffer_points"] = r.n_buffer_points; d["n_buffer_scans"] = r.n_buffer_scans;
  d["n_scans_marginalized"] = r.n_scans_marginalized; d["n_detections"] = r.n_detections;
  d["n_novel_detections"] = r.n_novel_detections; d["n_matched"] = r.n_matched;
  d["n_spawned"] = r.n_spawned; d["n_missed"] = r.n_missed; d["n_active"] = r.n_active;
  d["n_dropped"] = r.n_dropped; d["n_tracks"] = r.n_tracks; d["n_persistent"] = r.n_persistent;
  d["n_buffer_rejected"] = r.n_buffer_rejected;
  return d;
}

py::dict keypoints_dict(const Keypoints& K) {
  const auto n = static_cast<py::ssize_t>(K.size());
  auto rows = [](const std::vector<double>& v, std::vector<py::ssize_t> shape) {
    py::array_t<double> a(shape);
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
  };
  py::array_t<bool> ok(n);
  std::transform(K.shape_ok.begin(), K.shape_ok.end(), ok.mutable_data(), [](std::uint8_t b) { return b != 0; });
  py::dict d;
  d["p"] = rows(K.p, {n, 3});
  d["Sigma_pos"] = rows(K.Sigma_pos, {n, 3, 3});
  d["Sigma_shape"] = rows(K.Sigma_shape, {n, 3, 3});
  d["ids"] = to_array(K.ids);
  d["t_ref"] = to_array(K.t_ref);
  d["shape_ok"] = ok;
  d["last_scan"] = to_array(K.last_scan);
  d["Sigma_support"] = rows(K.Sigma_support, {n, 3, 3});
  d["logodds"] = to_array(K.logodds);
  d["n_novel"] = to_array(K.n_novel);
  d["n_miss"] = to_array(K.n_miss);
  d["n_flicker"] = to_array(K.n_flicker);
  return d;
}

void bind_keypoints(py::module_& m) {
  m.def("voxel_stats", &voxel_stats, py::arg("xyz"), py::arg("voxel"),
        py::arg("origin") = py::none(),
        "Per-voxel centroid, contributing count and key, in key order.");
  m.def("in_roi", &in_roi_py, py::arg("P"), py::arg("gz"), py::arg("gx"), py::arg("gy"),
        py::arg("sx"), py::arg("sy"), py::arg("xy_max"), py::arg("z_min"), py::arg("z_max"),
        "Mask of points inside the local window.");
  m.def("cell_table", &cell_table_py, py::arg("Q"), py::arg("gz"), py::arg("gx"), py::arg("gy"),
        py::arg("sx"), py::arg("sy"), py::arg("z_min"), py::arg("z_max"), py::arg("N_h"),
        py::arg("cell_size"), py::arg("ix0"), py::arg("iy0"), py::arg("W"), py::arg("H"),
        "Per-(slice, cell) statistics: (keys, count, zmin, zmax, sx, sy, sz, spread).");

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
           [](const Estimator& e) { return tracks_to_dict(e); },
           "Every track field as a dict of arrays (live then retired).")
      .def("snapshot_since",
           [](const Estimator& e, std::int64_t k0) {
             return tracks_to_dict(e, e.retired_from(k0));
           },
           py::arg("k0"),
           "snapshot() without the tracks retired before scan k0 (their last_scan is before k0 too): "
           "live then retired, in snapshot()'s order.")
      .def(
          "update",
          [](Estimator& e, const Points& Pa, const Points& sensor, const Points& plane, double stamp,
             std::int64_t k) {
            std::size_t n = 0;
            const double* p = points_ptr(Pa, n);
            if (sensor.size() != 3) throw std::invalid_argument("sensor must have 3 values");
            if (plane.size() != 5) throw std::invalid_argument("plane must be (gz, gx, gy, sx, sy)");
            const double* pl = plane.data();
            return report_dict(e.update(p, n, sensor.data(), Ground{pl[0], pl[1], pl[2], pl[3], pl[4]}, stamp, k));
          },
          py::arg("Pa"), py::arg("sensor"), py::arg("plane"), py::arg("stamp"), py::arg("k"),
          "One scan through the lane (aligned-local points, the sensor, GS's plane (gz, gx, gy, sx, sy), its time "
          "and index); the KeypointReport fields as a dict.")
      .def(
          "keypoints",
          [](const Estimator& e, bool persistent_only, std::optional<std::int64_t> since) {
            return keypoints_dict(e.keypoints(persistent_only, since));
          },
          py::arg("persistent_only") = true, py::arg("since") = py::none(),
          "The persistent tracks (every track with persistent_only false), chain order, as the Keypoints fields; "
          "since: without the tracks retired before that scan.");
}

}  // namespace gelifish
