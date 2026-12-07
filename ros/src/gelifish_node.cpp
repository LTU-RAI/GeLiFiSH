// The GeLiFiSH ROS 2 node: one gelifish::Pipeline over a PointCloud2 stream, posed by TF.
//
// Per cloud: x y z in its own (sensor) frame, the pose world_frame <- cloud frame at its stamp (TF, waiting up to
// tf_timeout), Pipeline::update, then the outputs.  ~/scan: the preprocessed scan (one centroid per voxel, sensor
// frame) with its ground and moving labels; ~/ground, ~/moving: those points alone (optional); ~/keypoints: the
// persistent keypoints observed in this scan, ~/keypoints_global: all of them (world_frame); ~/markers,
// ~/markers_global: their covariance ellipsoids.  A topic nobody listens to is not built.  The configuration is read once at startup (every field a `section.key` parameter).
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

#include "gelifish/banner.hpp"
#include "gelifish/pipeline/pipeline.hpp"
#include "messages.hpp"
#include "params.hpp"
#include "table.hpp"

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
    marker_sigma_ = declare_parameter<double>("marker_sigma", 2.0);
    marker_covariance_ = declare_parameter<std::string>("marker_covariance", "support");
    const double log_period = declare_parameter<double>("log_period", 1.0);
    const bool log_table = declare_parameter<bool>("log_table", true);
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
    kp_global_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("~/keypoints_global", 10);
    marker_pub_ = create_publisher<MarkerArray>("~/markers", 10);
    marker_global_pub_ = create_publisher<MarkerArray>("~/markers_global", 10);
    // Best effort (SensorDataQoS) matches a sensor driver's publisher; reliable keeps every scan of a reliable
    // publisher (a bag, a replay), which best effort can drop when a cloud is several MB.
    const rclcpp::QoS qos = reliable ? rclcpp::QoS(rclcpp::KeepLast(10)).reliable() : rclcpp::SensorDataQoS();
    sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        cloud_topic_, qos,
        [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { on_cloud(*msg); });
    if (log_period > 0.0) {
      if (log_table) {
        table_ = std::make_unique<TtyTable>();
        if (!table_->ok()) table_.reset();                 // no terminal (a service, a test): the log line
      }
      stats_timer_ = create_wall_timer(std::chrono::duration<double>(log_period), [this] { log_stats(); });
    }
    const auto yes = [](bool b) { return std::string(b ? "true" : "false"); };
    const std::vector<std::pair<std::string, std::string>> node{
        {"cloud_topic", cloud_topic_},
        {"world_frame", world_frame_},
        {"tf_timeout", gelifish::detail::banner_value(tf_timeout_)},
        {"input_reliable", yes(reliable)},
        {"publish_ground_cloud", yes(publish_ground_)},
        {"publish_moving_cloud", yes(publish_moving_)},
        {"marker_sigma", gelifish::detail::banner_value(marker_sigma_)},
        {"marker_covariance", marker_covariance_},
        {"log_period", gelifish::detail::banner_value(log_period)},
        {"log_table", yes(log_table)}};
    if (table_)
      table_->print(gelifish::banner(cfg_, table_->size().first, node, "node"));
    else
      RCLCPP_INFO(get_logger(), "\n%s", gelifish::banner(cfg_, 100, node, "node").c_str());
    RCLCPP_INFO(get_logger(), "gelifish: %s in %s -> ~/scan, ~/keypoints(_global), ~/markers(_global)%s%s",
                cloud_topic_.c_str(), world_frame_.c_str(), publish_ground_ ? ", ~/ground" : "",
                publish_moving_ ? ", ~/moving" : "");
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
    dt_ms_ += rep.dt_ms;
    if (table_) table_->add(table_row(rep));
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
    if (kp_pub_->get_subscription_count() > 0 || marker_pub_->get_subscription_count() > 0) {
      const gelifish::Keypoints K = pipe_->keypoints_world(true, k);   // tracks retired before scan k skipped
      std::vector<std::uint8_t> keep(K.size());
      for (std::size_t i = 0; i < K.size(); ++i) keep[i] = K.last_scan[i] == k;   // observed in this scan
      if (kp_pub_->get_subscription_count() > 0) kp_pub_->publish(keypoint_cloud(world_header, K, keep));
      if (marker_pub_->get_subscription_count() > 0) marker_pub_->publish(markers(world_header, K, keep));
    }
    if (kp_global_pub_->get_subscription_count() > 0 || marker_global_pub_->get_subscription_count() > 0) {
      const gelifish::Keypoints K = pipe_->keypoints_world(true);
      const std::vector<std::uint8_t> keep(K.size(), 1);
      if (kp_global_pub_->get_subscription_count() > 0) kp_global_pub_->publish(keypoint_cloud(world_header, K, keep));
      if (marker_global_pub_->get_subscription_count() > 0)
        marker_global_pub_->publish(markers(world_header, K, keep));
    }
  }

  // The kept keypoints' ellipsoids (marker_covariance at marker_sigma), coloured by shape class; the previous
  // message's are cleared first.
  MarkerArray markers(const std_msgs::msg::Header& h, const gelifish::Keypoints& K,
                      const std::vector<std::uint8_t>& keep) const {
    MarkerArray out;
    Marker clear;
    clear.header = h;
    clear.action = Marker::DELETEALL;
    out.markers.push_back(clear);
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
    return out;
  }

  // The scan's row of the table: counts, then times in ms ("-": that lane is off).
  TtyTable::Row table_row(const gelifish::Report& r) {
    const auto num = [](std::int64_t v) { return std::to_string(v); };
    const auto ms = [](double v) {
      char b[32];
      std::snprintf(b, sizeof b, "%.1f", v);
      return std::string(b);
    };
    const auto count = [](const std::vector<std::uint8_t>& v) {
      std::int64_t n = 0;
      for (const auto x : v) n += x;
      return n;
    };
    const auto* kp = r.keypoints ? &*r.keypoints : nullptr;
    return {num(r.scan_index),
            num(r.n_points_in),
            num(r.n_points_voxelized),
            num(count(pipe_->ground_labels())),
            cfg_.mos.enabled ? num(count(pipe_->moving_labels())) : "-",
            kp ? num(kp->n_detections) : "-",
            kp ? num(kp->n_matched) : "-",
            kp ? num(kp->n_tracks) : "-",
            kp ? num(kp->n_persistent) : "-",
            ms(r.dt_ms),
            ms(1e3 * r.lanes.preprocess),
            ms(1e3 * r.lanes.ground),
            ms(1e3 * r.lanes.mos),
            ms(1e3 * r.lanes.keypoints)};
  }

  // Every log_period, the scans since the last time (rate, mean time, skipped): the table redrawn with them, or a
  // log line with the last scan's summary.
  void log_stats() {
    const std::int64_t n = processed_ - logged_;
    const auto now = std::chrono::steady_clock::now();
    const double period = std::chrono::duration<double>(now - logged_at_).count();
    if (table_) {
      const auto el = static_cast<long long>(std::chrono::duration<double>(now - started_).count());
      char b[256];
      std::snprintf(b, sizeof b, "%lld scans, %lld skipped | %.1f Hz, mean %.1f ms | elapsed %lld:%02lld",
                    static_cast<long long>(processed_), static_cast<long long>(skipped_), n / period,
                    n ? dt_ms_ / n : 0.0, el / 60, el % 60);
      std::vector<std::string> head = gelifish::logo();
      head.push_back(std::string(" v") + gelifish::version() + "   " + cloud_topic_ + " in " + world_frame_);
      head.push_back(b);
      head.push_back("");
      table_->draw(head);
    } else {
      if (n == 0 && skipped_ == logged_skipped_) return;
      RCLCPP_INFO(get_logger(), "%.1f Hz, mean %.1f ms, %lld skipped | %s", n / period, n ? dt_ms_ / n : 0.0,
                  static_cast<long long>(skipped_ - logged_skipped_), pipe_->summary().c_str());
    }
    logged_ = processed_;
    logged_skipped_ = skipped_;
    logged_at_ = now;
    dt_ms_ = 0.0;
  }

  // parameters
  std::string cloud_topic_, world_frame_, marker_covariance_;
  double tf_timeout_ = 0.1, marker_sigma_ = 2.0;
  bool publish_ground_ = false, publish_moving_ = false;
  gelifish::Config cfg_;

  std::unique_ptr<gelifish::Pipeline> pipe_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr scan_pub_, ground_pub_, moving_pub_, kp_pub_,
      kp_global_pub_;
  rclcpp::Publisher<MarkerArray>::SharedPtr marker_pub_, marker_global_pub_;
  rclcpp::TimerBase::SharedPtr stats_timer_;

  std::vector<double> xyz_;
  std::optional<double> last_stamp_;
  std::int64_t processed_ = 0, skipped_ = 0, logged_ = 0, logged_skipped_ = 0;
  double dt_ms_ = 0.0;                                   // summed over the scans since the last log line
  std::chrono::steady_clock::time_point logged_at_ = std::chrono::steady_clock::now(), started_ = logged_at_;
  std::unique_ptr<TtyTable> table_;                      // the live table on the terminal (log_table)
};

}  // namespace gelifish_ros

RCLCPP_COMPONENTS_REGISTER_NODE(gelifish_ros::GelifishNode)
