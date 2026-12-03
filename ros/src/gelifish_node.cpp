// The GeLiFiSH ROS 2 node: one gelifish::Pipeline over a PointCloud2 stream, posed by TF.
//
// Per cloud: x y z in its own (sensor) frame, the pose world_frame <- cloud frame at its stamp (TF, waiting up to
// tf_timeout), Pipeline::update, then the outputs.  ~/scan: the preprocessed scan (one centroid per voxel, sensor
// frame) with its ground and moving labels; ~/ground, ~/moving: those points alone (optional); ~/keypoints: the
// persistent keypoints in world_frame; ~/markers: keypoint ellipsoids and GS's ground patch.  A cloud nobody listens
// to is not built.  The configuration is read once at startup (every field a `section.key` parameter).
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/msg/marker_array.hpp>

#include "gelifish/pipeline/pipeline.hpp"
#include "messages.hpp"
#include "params.hpp"

namespace gelifish_ros {

using visualization_msgs::msg::Marker;
using visualization_msgs::msg::MarkerArray;

class GelifishNode : public rclcpp::Node {
 public:
  explicit GelifishNode(const rclcpp::NodeOptions& options) : rclcpp::Node("gelifish", options) {
    cloud_topic_ = declare_parameter<std::string>("cloud_topic", "/points");
    world_frame_ = declare_parameter<std::string>("world_frame", "odom");
    tf_timeout_ = declare_parameter<double>("tf_timeout", 0.1);
    publish_ground_ = declare_parameter<bool>("publish_ground_cloud", false);
    publish_moving_ = declare_parameter<bool>("publish_moving_cloud", false);
    publish_markers_ = declare_parameter<bool>("publish_markers", true);
    marker_sigma_ = declare_parameter<double>("marker_sigma", 2.0);
    marker_covariance_ = declare_parameter<std::string>("marker_covariance", "support");
    marker_window_ = declare_parameter<std::int64_t>("marker_window", 50);
    keypoints_window_ = declare_parameter<std::int64_t>("keypoints_window", 0);
    const bool reliable = declare_parameter<bool>("input_reliable", false);
    if (marker_covariance_ != "support" && marker_covariance_ != "position")
      throw std::invalid_argument("marker_covariance must be 'support' or 'position'");
    cfg_ = load_config(*this);
    pipe_ = std::make_unique<gelifish::Pipeline>(cfg_);   // validates the configuration

    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);   // its own thread: lookups may wait
    scan_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("~/scan", 10);
    if (publish_ground_) ground_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("~/ground", 10);
    if (publish_moving_) moving_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("~/moving", 10);
    kp_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("~/keypoints", 10);
    if (publish_markers_) marker_pub_ = create_publisher<MarkerArray>("~/markers", 10);
    // Best effort (SensorDataQoS) matches a sensor driver's publisher; reliable keeps every scan of a reliable
    // publisher (a bag, a replay), which best effort can drop when a cloud is several MB.
    const rclcpp::QoS qos = reliable ? rclcpp::QoS(rclcpp::KeepLast(10)).reliable() : rclcpp::SensorDataQoS();
    sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        cloud_topic_, qos,
        [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { on_cloud(*msg); });
    stats_timer_ = create_wall_timer(std::chrono::seconds(10), [this] { log_stats(); });
    RCLCPP_INFO(get_logger(), "gelifish: %s in %s -> ~/scan, ~/keypoints%s%s%s", cloud_topic_.c_str(),
                world_frame_.c_str(), publish_ground_ ? ", ~/ground" : "", publish_moving_ ? ", ~/moving" : "",
                publish_markers_ ? ", ~/markers" : "");
  }

 private:
  void on_cloud(const sensor_msgs::msg::PointCloud2& msg) {
    if (!read_xyz(msg, xyz_)) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
                            "cloud on %s has no float32 / float64 x, y, z fields (or is big-endian): skipped",
                            cloud_topic_.c_str());
      ++skipped_;
      return;
    }
    // The pose: world_frame <- the cloud's frame, at its stamp.
    double T[16];
    try {
      const auto tf = tf_buffer_->lookupTransform(world_frame_, msg.header.frame_id, msg.header.stamp,
                                                  rclcpp::Duration::from_seconds(tf_timeout_));
      const auto& r = tf.transform.rotation;
      const auto& p = tf.transform.translation;
      const Eigen::Matrix3d R = Eigen::Quaterniond(r.w, r.x, r.y, r.z).normalized().toRotationMatrix();
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) T[4 * i + j] = R(i, j);
      }
      T[3] = p.x;
      T[7] = p.y;
      T[11] = p.z;
      T[12] = T[13] = T[14] = 0.0;
      T[15] = 1.0;
    } catch (const tf2::TransformException& e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "no transform %s <- %s at the cloud's stamp: %s",
                           world_frame_.c_str(), msg.header.frame_id.c_str(), e.what());
      ++skipped_;
      return;
    }
    const double stamp = rclcpp::Time(msg.header.stamp).seconds();
    if (last_stamp_ && stamp < *last_stamp_ - 1.0) {       // a bag restarted or looped: start over
      RCLCPP_WARN(get_logger(), "time went back %.1f s: the pipeline starts over", *last_stamp_ - stamp);
      pipe_ = std::make_unique<gelifish::Pipeline>(cfg_);
    }
    last_stamp_ = stamp;

    const gelifish::Report rep = pipe_->update(xyz_.data(), xyz_.size() / 3, 3, T, stamp);
    ++processed_;
    lanes_[0] += rep.lanes.preprocess;
    lanes_[1] += rep.lanes.ground;
    lanes_[2] += rep.lanes.mos;
    lanes_[3] += rep.lanes.keypoints;
    publish(msg.header, rep.scan_index);
  }

  void publish(const std_msgs::msg::Header& sensor_header, std::int64_t k) {
    const bool want_scan = scan_pub_->get_subscription_count() > 0;
    const bool want_ground = ground_pub_ && ground_pub_->get_subscription_count() > 0;
    const bool want_moving = moving_pub_ && moving_pub_->get_subscription_count() > 0;
    if (want_scan || want_ground || want_moving) {
      const std::vector<double>& P = pipe_->scan();
      const auto ground = pipe_->ground_labels();
      const auto moving = cfg_.mos.enabled ? pipe_->moving_labels() : std::vector<std::uint8_t>{};
      if (want_scan) scan_pub_->publish(scan_cloud(sensor_header, P, ground, moving));
      if (want_ground) ground_pub_->publish(subset_cloud(sensor_header, P, ground));
      if (want_moving && !moving.empty()) moving_pub_->publish(subset_cloud(sensor_header, P, moving));
    }
    if (!cfg_.keypoints.enabled) return;
    std_msgs::msg::Header world_header = sensor_header;
    world_header.frame_id = world_frame_;
    if (kp_pub_->get_subscription_count() > 0) {
      const auto K = recent(k, keypoints_window_);
      kp_pub_->publish(keypoint_cloud(world_header, K.first, K.second));
    }
    if (marker_pub_ && marker_pub_->get_subscription_count() > 0) marker_pub_->publish(markers(world_header, k));
  }

  // The persistent keypoints in the world frame observed within the last `window` scans (all with window 0), and
  // which of them to keep.
  std::pair<gelifish::Keypoints, std::vector<std::uint8_t>> recent(std::int64_t k, std::int64_t window) const {
    const std::optional<std::int64_t> since = window > 0 ? std::optional<std::int64_t>(k - window) : std::nullopt;
    gelifish::Keypoints K = pipe_->keypoints_world(true, since);
    std::vector<std::uint8_t> keep(K.size(), 1);
    if (since) {
      for (std::size_t i = 0; i < K.size(); ++i) keep[i] = K.last_scan[i] >= *since;
    }
    return {std::move(K), std::move(keep)};
  }

  MarkerArray markers(const std_msgs::msg::Header& h, std::int64_t k) const {
    MarkerArray out;
    Marker clear;
    clear.header = h;
    clear.action = Marker::DELETEALL;
    out.markers.push_back(clear);
    const auto [K, keep] = recent(k, marker_window_);
    const std::vector<double>& S = marker_covariance_ == "support" ? K.Sigma_support : K.Sigma_pos;
    std::int32_t id = 0;
    for (std::size_t i = 0; i < K.size(); ++i) {
      if (!keep[i]) continue;
      Marker m;
      m.header = h;
      m.ns = "keypoints";
      m.id = id++;
      m.action = Marker::ADD;
      ellipsoid(&K.p[3 * i], &S[9 * i], marker_sigma_, m);
      const auto c = shape_color(&K.Sigma_shape[9 * i], K.shape_ok[i] != 0);
      m.color.r = c[0];
      m.color.g = c[1];
      m.color.b = c[2];
      m.color.a = 0.6f;
      out.markers.push_back(m);
    }
    Marker g;
    g.header = h;
    g.ns = "ground";
    g.id = 0;
    g.action = Marker::ADD;
    g.type = Marker::TRIANGLE_LIST;
    g.pose.orientation.w = 1.0;
    g.scale.x = g.scale.y = g.scale.z = 1.0;
    g.color.r = 0.30f;
    g.color.g = 0.75f;
    g.color.b = 0.35f;
    g.color.a = 0.35f;
    g.points = ground_patch(*pipe_, cfg_.ground.radius, 1.0);
    if (!g.points.empty()) out.markers.push_back(g);
    return out;
  }

  void log_stats() {
    if (processed_ == 0 && skipped_ == 0) return;
    const double n = static_cast<double>(std::max<std::int64_t>(processed_ - logged_, 1));
    RCLCPP_INFO(get_logger(),
                "scans %lld processed, %lld skipped; last 10 s, ms per scan: preprocess %.1f, ground %.1f, mos %.1f, "
                "keypoints %.1f",
                static_cast<long long>(processed_), static_cast<long long>(skipped_), 1e3 * lanes_[0] / n,
                1e3 * lanes_[1] / n, 1e3 * lanes_[2] / n, 1e3 * lanes_[3] / n);
    logged_ = processed_;
    lanes_ = {0.0, 0.0, 0.0, 0.0};
  }

  // parameters
  std::string cloud_topic_, world_frame_, marker_covariance_;
  double tf_timeout_ = 0.1, marker_sigma_ = 2.0;
  bool publish_ground_ = false, publish_moving_ = false, publish_markers_ = true;
  std::int64_t marker_window_ = 50, keypoints_window_ = 0;
  gelifish::Config cfg_;

  std::unique_ptr<gelifish::Pipeline> pipe_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr scan_pub_, ground_pub_, moving_pub_, kp_pub_;
  rclcpp::Publisher<MarkerArray>::SharedPtr marker_pub_;
  rclcpp::TimerBase::SharedPtr stats_timer_;

  std::vector<double> xyz_;
  std::optional<double> last_stamp_;
  std::int64_t processed_ = 0, skipped_ = 0, logged_ = 0;
  std::array<double, 4> lanes_{0.0, 0.0, 0.0, 0.0};
};

}  // namespace gelifish_ros

RCLCPP_COMPONENTS_REGISTER_NODE(gelifish_ros::GelifishNode)
