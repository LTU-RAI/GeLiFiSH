// Message conversions of the GeLiFiSH node: x y z out of any PointCloud2 layout, the clouds it publishes, and the
// RViz markers (keypoint ellipsoids coloured by shape class, GS's ground patch), as the Python viewer draws them.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <geometry_msgs/msg/point.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <visualization_msgs/msg/marker.hpp>

#include "gelifish/pipeline/pipeline.hpp"

namespace gelifish_ros {

using sensor_msgs::msg::PointCloud2;
using sensor_msgs::msg::PointField;

// x, y, z of every point of `msg` as (n, 3) doubles, in its frame.  False when a coordinate field is missing, not
// float32 / float64, or big-endian.  Any other fields (intensity, time, ring, ...) are ignored.
inline bool read_xyz(const PointCloud2& msg, std::vector<double>& out) {
  const PointField* f[3] = {nullptr, nullptr, nullptr};
  for (const auto& fld : msg.fields) {
    if (fld.name == "x") f[0] = &fld;
    if (fld.name == "y") f[1] = &fld;
    if (fld.name == "z") f[2] = &fld;
  }
  for (const auto* p : f) {
    if (!p || (p->datatype != PointField::FLOAT32 && p->datatype != PointField::FLOAT64)) return false;
  }
  if (msg.is_bigendian) return false;
  const std::size_t n = static_cast<std::size_t>(msg.width) * msg.height;
  out.resize(3 * n);
  for (std::size_t r = 0; r < msg.height; ++r) {
    const std::uint8_t* row = msg.data.data() + r * msg.row_step;
    for (std::size_t c = 0; c < msg.width; ++c) {
      const std::uint8_t* pt = row + c * msg.point_step;
      for (int a = 0; a < 3; ++a) {
        double v;
        if (f[a]->datatype == PointField::FLOAT32) {
          float x;
          std::memcpy(&x, pt + f[a]->offset, sizeof x);
          v = x;
        } else {
          std::memcpy(&v, pt + f[a]->offset, sizeof v);
        }
        out[3 * (r * msg.width + c) + a] = v;
      }
    }
  }
  return true;
}

// A dense, little-endian PointCloud2 of `n` points with the given fields packed in order.
class CloudBuilder {
 public:
  CloudBuilder(const std_msgs::msg::Header& header, std::size_t n,
               std::initializer_list<std::pair<const char*, std::uint8_t>> fields) {
    msg_.header = header;
    msg_.height = 1;
    msg_.width = static_cast<std::uint32_t>(n);
    msg_.is_bigendian = false;
    msg_.is_dense = true;
    std::uint32_t o = 0;
    for (const auto& [name, type] : fields) {
      PointField f;
      f.name = name;
      f.offset = o;
      f.datatype = type;
      f.count = 1;
      msg_.fields.push_back(f);
      off_.push_back(o);
      o += size_of(type);
    }
    msg_.point_step = o;
    msg_.row_step = o * msg_.width;
    msg_.data.resize(msg_.row_step);
  }

  template <class T>
  void set(std::size_t i, std::size_t field, T v) {
    std::memcpy(msg_.data.data() + i * msg_.point_step + off_[field], &v, sizeof v);
  }

  PointCloud2& msg() { return msg_; }

 private:
  static std::uint32_t size_of(std::uint8_t t) {
    switch (t) {
      case PointField::INT8: case PointField::UINT8: return 1;
      case PointField::INT16: case PointField::UINT16: return 2;
      case PointField::FLOAT64: return 8;
      default: return 4;
    }
  }
  PointCloud2 msg_;
  std::vector<std::uint32_t> off_;
};

// The preprocessed scan (sensor frame) with its ground and moving labels.
inline PointCloud2 scan_cloud(const std_msgs::msg::Header& h, const std::vector<double>& P,
                              const std::vector<std::uint8_t>& ground, const std::vector<std::uint8_t>& moving) {
  const std::size_t n = P.size() / 3;
  CloudBuilder b(h, n, {{"x", PointField::FLOAT32}, {"y", PointField::FLOAT32}, {"z", PointField::FLOAT32},
                        {"ground", PointField::UINT8}, {"moving", PointField::UINT8}});
  for (std::size_t i = 0; i < n; ++i) {
    for (int a = 0; a < 3; ++a) b.set(i, a, static_cast<float>(P[3 * i + a]));
    b.set(i, 3, ground[i]);
    b.set(i, 4, moving.empty() ? std::uint8_t{0} : moving[i]);
  }
  return std::move(b.msg());
}

// The points of the scan whose label is set.
inline PointCloud2 subset_cloud(const std_msgs::msg::Header& h, const std::vector<double>& P,
                                const std::vector<std::uint8_t>& label) {
  std::vector<std::size_t> idx;
  for (std::size_t i = 0; i < label.size(); ++i) {
    if (label[i]) idx.push_back(i);
  }
  CloudBuilder b(h, idx.size(), {{"x", PointField::FLOAT32}, {"y", PointField::FLOAT32}, {"z", PointField::FLOAT32}});
  for (std::size_t k = 0; k < idx.size(); ++k) {
    for (int a = 0; a < 3; ++a) b.set(k, a, static_cast<float>(P[3 * idx[k] + a]));
  }
  return std::move(b.msg());
}

// Persistent keypoints (world frame): x y z, id, logodds, n_novel, shape_ok and the upper triangles (xx xy xz yy yz
// zz) of Sigma_pos, Sigma_shape and Sigma_support.  `keep[i]`: whether keypoint i goes in.
inline PointCloud2 keypoint_cloud(const std_msgs::msg::Header& h, const gelifish::Keypoints& K,
                                  const std::vector<std::uint8_t>& keep) {
  static const char* const kTri[6] = {"xx", "xy", "xz", "yy", "yz", "zz"};
  static const int kIdx[6] = {0, 1, 2, 4, 5, 8};
  static const std::vector<std::string> names = [] {
    std::vector<std::string> v;
    for (const char* c : {"pos_", "shape_", "support_"}) {
      for (const char* t : kTri) v.push_back(std::string(c) + t);
    }
    return v;
  }();
  std::size_t n = 0;
  for (const auto k : keep) n += k != 0;
  CloudBuilder b(h, n, {{"x", PointField::FLOAT32}, {"y", PointField::FLOAT32}, {"z", PointField::FLOAT32},
                        {"id", PointField::UINT32}, {"logodds", PointField::FLOAT32},
                        {"n_novel", PointField::UINT32}, {"shape_ok", PointField::UINT8},
                        {names[0].c_str(), PointField::FLOAT32}, {names[1].c_str(), PointField::FLOAT32},
                        {names[2].c_str(), PointField::FLOAT32}, {names[3].c_str(), PointField::FLOAT32},
                        {names[4].c_str(), PointField::FLOAT32}, {names[5].c_str(), PointField::FLOAT32},
                        {names[6].c_str(), PointField::FLOAT32}, {names[7].c_str(), PointField::FLOAT32},
                        {names[8].c_str(), PointField::FLOAT32}, {names[9].c_str(), PointField::FLOAT32},
                        {names[10].c_str(), PointField::FLOAT32}, {names[11].c_str(), PointField::FLOAT32},
                        {names[12].c_str(), PointField::FLOAT32}, {names[13].c_str(), PointField::FLOAT32},
                        {names[14].c_str(), PointField::FLOAT32}, {names[15].c_str(), PointField::FLOAT32},
                        {names[16].c_str(), PointField::FLOAT32}, {names[17].c_str(), PointField::FLOAT32}});
  std::size_t j = 0;
  for (std::size_t i = 0; i < K.size(); ++i) {
    if (!keep[i]) continue;
    for (int a = 0; a < 3; ++a) b.set(j, a, static_cast<float>(K.p[3 * i + a]));
    b.set(j, 3, static_cast<std::uint32_t>(K.ids[i]));
    b.set(j, 4, static_cast<float>(K.logodds[i]));
    b.set(j, 5, static_cast<std::uint32_t>(K.n_novel[i]));
    b.set(j, 6, K.shape_ok[i]);
    const std::vector<double>* S[3] = {&K.Sigma_pos, &K.Sigma_shape, &K.Sigma_support};
    for (int s = 0; s < 3; ++s) {
      for (int t = 0; t < 6; ++t) b.set(j, 7 + 6 * s + t, static_cast<float>((*S[s])[9 * i + kIdx[t]]));
    }
    ++j;
  }
  return std::move(b.msg());
}

// The viewer's shape classes: an untrusted neighbourhood is scatter, then linearity (l2 - l1) / l2 > 0.6 is linear,
// then planarity (l1 - l0) / l2 > 0.5 planar (l0 <= l1 <= l2 the eigenvalues of Sigma_shape).
inline std::array<float, 3> shape_color(const double* Sigma_shape, bool trusted) {
  static constexpr std::array<float, 3> kLinear{0.20f, 0.85f, 0.95f}, kPlanar{0.35f, 0.90f, 0.40f},
      kScatter{0.95f, 0.60f, 0.20f};
  if (!trusted) return kScatter;
  const Eigen::Matrix3d M = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(Sigma_shape);
  const Eigen::Vector3d l = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(M, Eigen::EigenvaluesOnly).eigenvalues();
  if (!(l[2] > 1e-12)) return kScatter;
  if ((l[2] - l[1]) / l[2] > 0.6) return kLinear;
  if ((l[1] - l[0]) / l[2] > 0.5) return kPlanar;
  return kScatter;
}

// A SPHERE marker shaped as the covariance S (row-major 3x3) at p, `k` standard deviations along its axes.
inline void ellipsoid(const double* p, const double* S, double k, visualization_msgs::msg::Marker& m) {
  const Eigen::Matrix3d M = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(S);
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(M);
  Eigen::Matrix3d V = es.eigenvectors();
  if (V.determinant() < 0.0) V.col(0) *= -1.0;            // a rotation, not a reflection
  const Eigen::Quaterniond q(V);
  const Eigen::Vector3d l = es.eigenvalues().cwiseMax(1e-12);
  m.type = visualization_msgs::msg::Marker::SPHERE;
  m.pose.position.x = p[0];
  m.pose.position.y = p[1];
  m.pose.position.z = p[2];
  m.pose.orientation.w = q.w();
  m.pose.orientation.x = q.x();
  m.pose.orientation.y = q.y();
  m.pose.orientation.z = q.z();
  m.scale.x = 2.0 * k * std::sqrt(l[0]);
  m.scale.y = 2.0 * k * std::sqrt(l[1]);
  m.scale.z = 2.0 * k * std::sqrt(l[2]);
}

// GS's plane over the footprint it is supported on, as triangles in the world frame (the viewer's
// ground_patch_world): its coarse voxels of the last scan within `radius` and 0.25 m of the plane, rasterized on
// `cell` cells, one quad per occupied cell lifted onto the plane.
inline std::vector<geometry_msgs::msg::Point> ground_patch(gelifish::Pipeline& pipe, double radius, double cell) {
  std::vector<geometry_msgs::msg::Point> tri;
  const auto& origin = pipe.origin();
  if (!origin) return tri;
  const gelifish::GroundSegmenter& gs = pipe.ground();
  const std::vector<double>& V = gs.voxels();            // last scan, sensor frame
  const auto& R = pipe.R();
  const auto& t = pipe.t();
  const gelifish::Ground& pl = pipe.plane();
  std::vector<std::pair<std::int64_t, std::int64_t>> q;
  for (std::size_t i = 0; i + 2 < V.size(); i += 3) {
    const double x = V[i], y = V[i + 1], z = V[i + 2];
    if (x * x + y * y > radius * radius || std::abs(z - (gs.gz() + gs.gx() * x + gs.gy() * y)) >= 0.25) continue;
    const double bx = R[0] * x + R[1] * y + R[2] * z + t[0];   // aligned-local
    const double by = R[3] * x + R[4] * y + R[5] * z + t[1];
    q.emplace_back(static_cast<std::int64_t>(std::floor(bx / cell)), static_cast<std::int64_t>(std::floor(by / cell)));
  }
  std::sort(q.begin(), q.end());
  q.erase(std::unique(q.begin(), q.end()), q.end());
  static const int kCorner[6][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 0}, {1, 1}, {0, 1}};   // two triangles per cell
  tri.reserve(6 * q.size());
  for (const auto& [ix, iy] : q) {
    for (const auto& c : kCorner) {
      const double x = static_cast<double>(ix + c[0]) * cell, y = static_cast<double>(iy + c[1]) * cell;
      geometry_msgs::msg::Point p;
      p.x = x + (*origin)[0];
      p.y = y + (*origin)[1];
      p.z = pl.at(x, y) + (*origin)[2];
      tri.push_back(p);
    }
  }
  return tri;
}

}  // namespace gelifish_ros
