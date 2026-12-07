// The startup banner: the logo, what GeLiFiSH is, the version, then the configuration's most important fields (the
// ones config/gelifish.yaml stars) as in use, one section at a time in as many columns as the width holds.  The Python
// runner and the ROS node print it when they start.
#pragma once

#include <algorithm>
#include <cstdio>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gelifish/config.hpp"

#ifndef GELIFISH_VERSION
#define GELIFISH_VERSION "unknown"   // set by the gelifish CMake target from its project version
#endif

namespace gelifish {

inline const char* version() { return GELIFISH_VERSION; }

// The logo (figlet standard), five lines.
inline const std::vector<std::string>& logo() {
  static const std::vector<std::string> lines{
      R"(   ____        _      _  _____  _  ____   _   _)",
      R"(  / ___|  ___ | |    (_)|  ___|(_)/ ___| | | | |)",
      R"( | |  _  / _ \| |    | || |_   | |\___ \ | |_| |)",
      R"( | |_| ||  __/| |___ | ||  _|  | | ___) ||  _  |)",
      R"(  \____| \___||_____||_||_|    |_||____/ |_| |_|)"};
  return lines;
}

namespace detail {

// `section.key` of the fields config/gelifish.yaml marks with a star (the most important to tune).
inline const std::set<std::string>& starred() {
  static const std::set<std::string> keys{
      "preprocess.min_range", "preprocess.max_range", "preprocess.voxel", "ground.voxel",
      "ground.cell_size", "ground.radius", "ground.low_band", "ground.step",
      "ground.band", "ground.wall_need", "ground.delta", "mos.delay",
      "mos.votes", "mos.vote_frac", "mos.margin", "mos.history",
      "mos.voxel_tol", "mos.grow_frac", "mos.voxel_size", "mos.voxel_range",
      "keypoints.tau_logodds", "keypoints.l_hit", "keypoints.l_miss", "keypoints.m_min_novel",
      "keypoints.novel_frac"};
  return keys;
}

template <class V>
std::string banner_value(const V& v) {
  if constexpr (std::is_same_v<V, bool>) {
    return v ? "true" : "false";
  } else if constexpr (std::is_integral_v<V>) {
    return std::to_string(v);
  } else if constexpr (std::is_floating_point_v<V>) {
    char b[32];
    std::snprintf(b, sizeof b, "%.6g", static_cast<double>(v));
    return b;
  } else if constexpr (std::is_same_v<V, std::optional<double>>) {
    return v ? banner_value(*v) : std::string("derived");
  } else {
    return std::string(v);
  }
}

// `key value` pairs as a grid: the key column padded to the longest key, as many cells per line as fit `width`.
inline void banner_grid(const std::vector<std::pair<std::string, std::string>>& kv, int width, std::string& out) {
  std::size_t kw = 0, cw = 0;
  for (const auto& [k, v] : kv) kw = std::max(kw, k.size());
  for (const auto& [k, v] : kv) cw = std::max(cw, kw + 1 + v.size());
  cw += 3;                                                // the gap between cells
  const std::size_t per = std::max<std::size_t>(1, static_cast<std::size_t>(std::max(width - 2, 1)) / cw);
  for (std::size_t i = 0; i < kv.size(); ++i) {
    std::string cell = kv[i].first + std::string(kw - kv[i].first.size() + 1, ' ') + kv[i].second;
    if (i % per == 0) out += "  ";
    const bool last = (i % per == per - 1) || i + 1 == kv.size();
    out += last ? cell + "\n" : cell + std::string(cw - cell.size(), ' ');
  }
}

}  // namespace detail

// The banner for `cfg` (its starred fields), at most `width` columns wide.  `extra`: the caller's own settings (the runner's sequence,
// the node's topics), printed first under `extra_title`.
inline std::string banner(const Config& cfg, int width = 100,
                          const std::vector<std::pair<std::string, std::string>>& extra = {},
                          const std::string& extra_title = "run") {
  const int rule_w = std::clamp(width, 50, 100);
  const std::string thick(static_cast<std::size_t>(rule_w), '='), thin(static_cast<std::size_t>(rule_w), '-');
  std::string out;
  for (const auto& l : logo()) out += l + "\n";
  out += "\n Geometric LiDAR Filter with Sequential Hypothesis testing\n\n";
  out += " (c) 2026, Luleå University of Technology, Sweden\n";
  out += std::string(" version : ") + version() + "\n" + thick + "\n";
  const auto section = [&](const std::string& title, const std::vector<std::pair<std::string, std::string>>& kv) {
    out += title + "\n" + thin + "\n";
    detail::banner_grid(kv, width, out);
  };
  if (!extra.empty()) section(extra_title, extra);
  Config::for_each_field([&](const char* name, auto sec_member) {
    const auto& sec = cfg.*sec_member;
    std::vector<std::pair<std::string, std::string>> kv;
    std::decay_t<decltype(sec)>::for_each_field(
        [&](const char* key, auto member) {
          if (detail::starred().count(std::string(name) + "." + key))
            kv.emplace_back(key, detail::banner_value(sec.*member));
        });
    if (!kv.empty()) section(name, kv);
  });
  return out + thick + "\n";
}

}  // namespace gelifish
