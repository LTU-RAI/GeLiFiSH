// GeLiFiSH's configuration as ROS parameters: every field of every section declared as `section.key` with the
// C++ default (config.hpp's for_each_field), read back once at startup.  A double field takes an integer too
// (`gate: 3`); the optional fields (mos.margin, mos.voxel_size, keypoints.buffer_voxel) read a negative value as
// unset, i.e. derived from the others.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>

#include <rclcpp/rclcpp.hpp>

#include "gelifish/config.hpp"

namespace gelifish_ros {

namespace detail {

inline rclcpp::ParameterValue declare(rclcpp::Node& node, const std::string& key, const rclcpp::ParameterValue& def,
                                      const char* what) {
  rcl_interfaces::msg::ParameterDescriptor d;
  d.description = what;
  d.dynamic_typing = true;            // checked below: a double field may be written as an integer
  return node.declare_parameter(key, def, d);
}

inline double as_double(const rclcpp::ParameterValue& v, const std::string& key) {
  if (v.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER) return static_cast<double>(v.get<std::int64_t>());
  if (v.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE) return v.get<double>();
  throw std::invalid_argument(key + ": expected a number");
}

template <class T>
void section(rclcpp::Node& node, const std::string& name, T& s) {
  T::for_each_field([&](const char* field, auto member) {
    auto& v = s.*member;
    using V = std::decay_t<decltype(v)>;
    const std::string key = name + "." + field;
    if constexpr (std::is_same_v<V, bool>) {
      const auto p = declare(node, key, rclcpp::ParameterValue(v), "");
      if (p.get_type() != rclcpp::ParameterType::PARAMETER_BOOL) throw std::invalid_argument(key + ": expected a bool");
      v = p.template get<bool>();
    } else if constexpr (std::is_integral_v<V>) {
      const auto p = declare(node, key, rclcpp::ParameterValue(static_cast<std::int64_t>(v)), "");
      if (p.get_type() != rclcpp::ParameterType::PARAMETER_INTEGER)
        throw std::invalid_argument(key + ": expected an integer");
      v = static_cast<V>(p.template get<std::int64_t>());
    } else if constexpr (std::is_same_v<V, double>) {
      v = as_double(declare(node, key, rclcpp::ParameterValue(v), ""), key);
    } else if constexpr (std::is_same_v<V, std::string>) {
      const auto p = declare(node, key, rclcpp::ParameterValue(v), "");
      if (p.get_type() != rclcpp::ParameterType::PARAMETER_STRING) throw std::invalid_argument(key + ": expected a string");
      v = p.template get<std::string>();
    } else if constexpr (std::is_same_v<V, std::optional<double>>) {
      const double d = as_double(declare(node, key, rclcpp::ParameterValue(v ? *v : -1.0), "negative: unset (derived)"), key);
      v = d < 0.0 ? std::nullopt : std::optional<double>(d);
    } else {
      static_assert(!sizeof(V), "a config field type the ROS parameters do not map");
    }
  });
}

}  // namespace detail

// The pipeline's configuration from the node's parameters (declared here), validated by the Pipeline it builds.
inline gelifish::Config load_config(rclcpp::Node& node) {
  gelifish::Config c;
  detail::section(node, "preprocess", c.preprocess);
  detail::section(node, "ground", c.ground);
  detail::section(node, "mos", c.mos);
  detail::section(node, "keypoints", c.keypoints);
  return c;
}

}  // namespace gelifish_ros
