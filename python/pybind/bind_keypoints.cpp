// Keypoint lane: the estimator (keypoints/estimator.hpp) -- its per-scan update,
// the track snapshot, the keypoints -- and the report / keypoints dicts the
// pipeline's binding shares.
#include <pybind11/stl.h>

#include <algorithm>
#include <cstring>
#include <optional>
#include <vector>

#include "bind.hpp"
#include "gelifish/keypoints/estimator.hpp"

namespace gelifish {

namespace {

template <class T>
py::array_t<T> to_array(const std::vector<T>& v) {
  py::array_t<T> a(static_cast<py::ssize_t>(v.size()));
  std::copy(v.begin(), v.end(), a.mutable_data());
  return a;
}

// Every track field as a dict of numpy arrays, live tracks then the retired
// ones from index retired_from on (retire order), with Sigma_pos
// (Estimator::sigma_pos).  A retired track never changes, so a caller that
// kept the first retired_from of them asks only for the rest.
py::dict tracks_to_dict(const Estimator& e, std::size_t retired_from = 0) {
  const std::vector<Keypoint>& live = e.tracks();
  const std::vector<Keypoint>& retired = e.retired();
  retired_from = std::min(retired_from, retired.size());
  const auto N = static_cast<py::ssize_t>(live.size() + retired.size() - retired_from);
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
  for (std::size_t r = retired_from; r < retired.size(); ++r) put(retired[r]);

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
  py::class_<Estimator>(m, "Estimator")
      .def(py::init<const KeypointConfig&>(), py::arg("config"))
      .def("attach_ring", [](Estimator& e, const MosRing& r) { e.attach_ring(&r); },
           py::arg("ring"), py::keep_alive<1, 2>(),
           "The ring the seen-through test reads (see_through).")
      .def_property_readonly("buffer_xyz",
                             [](const Estimator& e) {
                               const auto& b = e.buffer();
                               const auto m = static_cast<py::ssize_t>(b.size());
                               py::array_t<double> a(std::vector<py::ssize_t>{m, 3});
                               std::memcpy(a.mutable_data(), b.xyz.data(),
                                           b.xyz.size() * sizeof(double));
                               return a;
                             })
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
           [](const Estimator& e, std::size_t retired_from) { return tracks_to_dict(e, retired_from); },
           py::arg("retired_from") = 0,
           "Every track field as a dict of arrays: the live tracks, then the retired ones from index "
           "retired_from on (retire order; they never change).")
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
