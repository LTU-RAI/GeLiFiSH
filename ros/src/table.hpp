// The node's live table, the one python/gelifish/table.py draws for `python -m gelifish.run`: a title, a status line,
// then one row per recent scan (as many as the window is tall; the least important columns go when it is narrow),
// redrawn in place.  It writes to the controlling terminal (/dev/tty), not stdout: under `ros2 launch` stdout is a
// pipe with a prefix on every line, while /dev/tty is the window itself, its size read at every redraw.
#pragma once

#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <deque>
#include <string>
#include <utility>
#include <vector>

namespace gelifish_ros {

class TtyTable {
 public:
  // Display order: header, group (a rule between groups), keep priority (the lowest numbers stay when narrow).
  struct Column {
    const char* header;
    int group, priority;
  };
  static constexpr std::array<Column, 14> kColumns{{{"scan", 0, 0},       {"points", 1, 9},  {"voxels", 1, 8},
                                                    {"ground", 2, 2},     {"moving", 2, 3},  {"detected", 3, 6},
                                                    {"matched", 3, 7},    {"tracks", 3, 5},  {"persistent", 3, 4},
                                                    {"ms", 4, 1},         {"pre", 4, 10},    {"gs", 4, 11},
                                                    {"mos", 4, 12},       {"kp", 4, 13}}};
  using Row = std::array<std::string, kColumns.size()>;

  TtyTable() : fd_(::open("/dev/tty", O_WRONLY | O_NOCTTY | O_CLOEXEC)) {}
  ~TtyTable() {
    if (fd_ >= 0) {
      put("\n");
      ::close(fd_);
    }
  }
  TtyTable(const TtyTable&) = delete;
  TtyTable& operator=(const TtyTable&) = delete;

  bool ok() const { return fd_ >= 0; }   // a terminal to draw on

  // The window's size (columns, rows), or 120 x 30 when the terminal does not say.
  std::pair<int, int> size() const {
    winsize ws{};
    const bool got = ::ioctl(fd_, TIOCGWINSZ, &ws) == 0;
    return {got && ws.ws_col > 0 ? ws.ws_col : 120, got && ws.ws_row > 0 ? ws.ws_row : 30};
  }

  // Plain text on the terminal, before the table starts (the banner).
  void print(const std::string& s) const { put(s); }

  void add(Row row) {
    rows_.push_back(std::move(row));
    if (rows_.size() > 500) rows_.pop_front();
  }

  // The whole screen: `head` lines, then the table.
  void draw(const std::vector<std::string>& head) {
    const auto [w, h] = size();
    const std::size_t n_rows = static_cast<std::size_t>(std::max(1, h - static_cast<int>(head.size()) - 3));
    const std::size_t first = rows_.size() > n_rows ? rows_.size() - n_rows : 0;

    std::array<int, kColumns.size()> width{};
    for (std::size_t j = 0; j < kColumns.size(); ++j) {
      width[j] = static_cast<int>(std::string(kColumns[j].header).size());
      for (std::size_t r = first; r < rows_.size(); ++r)
        width[j] = std::max(width[j], static_cast<int>(rows_[r][j].size()));
    }
    std::vector<std::size_t> keep(kColumns.size());
    for (std::size_t j = 0; j < keep.size(); ++j) keep[j] = j;
    const auto sep = [](std::size_t a, std::size_t b) { return kColumns[a].group != kColumns[b].group ? 3 : 2; };
    const auto total = [&] {
      int t = 0;
      for (std::size_t i = 0; i < keep.size(); ++i) t += width[keep[i]] + (i ? sep(keep[i - 1], keep[i]) : 0);
      return t;
    };
    while (keep.size() > 1 && total() > w) {            // drop the highest priority numbers until it fits
      keep.erase(std::max_element(keep.begin(), keep.end(), [](std::size_t a, std::size_t b) {
        return kColumns[a].priority < kColumns[b].priority;
      }));
    }
    const auto row = [&](const auto& cell) {
      std::string out;
      for (std::size_t i = 0; i < keep.size(); ++i) {
        if (i) out += sep(keep[i - 1], keep[i]) == 3 ? " │ " : "  ";
        const std::string c = cell(keep[i]);
        out += std::string(static_cast<std::size_t>(std::max(0, width[keep[i]] - static_cast<int>(c.size()))), ' ');
        out += c;
      }
      return out;
    };

    std::vector<std::string> lines = head;
    lines.push_back(row([](std::size_t j) { return std::string(kColumns[j].header); }));
    std::string rule;
    for (int i = 0, n = std::min(w, total()); i < n; ++i) rule += "─";
    lines.push_back(rule);
    for (std::size_t r = first; r < rows_.size(); ++r) lines.push_back(row([&](std::size_t j) { return rows_[r][j]; }));

    // The first draw scrolls what is on the screen (the banner, launch's lines) into the scrollback, not away.
    std::string out = drawn_ ? "\033[H" : std::string(static_cast<std::size_t>(h), '\n') + "\033[H";
    for (std::size_t i = 0; i < lines.size(); ++i) {
      out += clip(lines[i], w) + "\033[K";
      if (i + 1 < lines.size()) out += "\n";
    }
    put(out + "\033[J");
    drawn_ = true;
  }

 private:
  // The first `w` columns of `s` (a multi-byte UTF-8 character counts once).
  static std::string clip(const std::string& s, int w) {
    std::size_t i = 0;
    for (int cols = 0; i < s.size() && cols < w; ++cols) {
      ++i;
      while (i < s.size() && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) ++i;
    }
    return s.substr(0, i);
  }

  void put(const std::string& s) const {
    for (std::size_t done = 0; done < s.size();) {
      const ssize_t n = ::write(fd_, s.data() + done, s.size() - done);
      if (n <= 0) return;
      done += static_cast<std::size_t>(n);
    }
  }

  int fd_;
  bool drawn_ = false;
  std::deque<Row> rows_;
};

}  // namespace gelifish_ros
