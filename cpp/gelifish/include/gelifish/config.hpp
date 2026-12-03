// Every lane's configuration, with its defaults: the paper's method, which config/gelifish.yaml lists.
//
// Units are the yaml's: lengths in metres, angles in degrees, counts in scans unless stated; a length
// tied to a lattice is in that lattice's units (keypoints.gate_cells in cells, keypoints.shape_radius in
// buffer voxels).  The Python package binds these structs (gelifish._core) and its yaml loader fills
// them, so these are the only defaults.  validate() throws std::invalid_argument on values that cannot
// work.  Fields are declared in the yaml's order.
#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace gelifish {

// The scan every lane reads: a crop by horizontal distance, then one centroid per voxel.
struct PreprocessConfig {
  double min_range = 3.0;    // m, horizontal: inside it is the platform carrying the sensor
  double max_range = 80.0;   // m, horizontal: beyond it the returns are too sparse to use
  double voxel = 0.1;        // m, the centroid grid

  // Every field as f(name, member pointer), in the yaml's order: one list for the bindings and the ROS
  // parameters.
  template <class F>
  static void for_each_field(F&& f) {
    f("min_range", &PreprocessConfig::min_range);
    f("max_range", &PreprocessConfig::max_range);
    f("voxel", &PreprocessConfig::voxel);
  }

  void validate() const {
    if (min_range < 0.0) throw std::invalid_argument("min_range must be >= 0");
    if (max_range <= min_range) throw std::invalid_argument("max_range must exceed min_range");
    if (voxel <= 0.0) throw std::invalid_argument("voxel must be positive");
  }
};

// Ground segmentation (GS), each scan alone in its sensor frame.  Its plane: a low band (percentile of
// the heights within radius, low_band above it) of the scan's coarse voxels, least squares with two
// refits, the previous scan's plane as the prior; the first scan seeds it with RANSAC.  Its patches:
// a plane per cell_size column, linked through neighbours that meet within step; the components that
// hold a seed column are the ground.
struct GroundConfig {
  double voxel = 0.5;              // m, GS's own coarse voxels (plane, patch candidates)
  double cell_size = 1.0;          // m, patch columns
  double radius = 20.0;            // m around the sensor: plane fit, seed columns
  double low_band = 1.0;           // m above the percentile; also the RANSAC threshold
  double step = 0.25;              // m, height jump allowed between linked patches (kerbs)
  double band = 0.3;               // m: under it over the plane a point is ground downstream; GS's seed band
  int wall_need = 2;               // occupied layers (of wall_layers) that make a point a wall foot
  double delta = 0.2;              // m: ground below this height over its patch, else over the plane
  double flat = 0.1;               // m, max rms of a patch off its plane
  double upright = 0.707;          // min normal z of a patch
  double percentile = 5.0;         // the low band's reference, of the heights within radius
  std::int64_t min_points = 50;    // coarse voxels within radius; fewer keep the prior
  double wall_cell = 0.1;          // m, the wall veto's BEV cells
  int wall_layers = 6;             // 5 cm layers right above a point that the veto looks at
  int ransac_iters = 250;          // the first scan's seed
  int ransac_min_inliers = 200;
  bool cells = true;               // patches; off: labels against the plane alone
  bool shear = true;               // downstream heights follow the plane's gradient, not its height under the sensor
  double z_min = 0.0;              // m over the previous plane (with a 2 m margin): the region of interest
  double z_max = 20.0;
  double gate = 3.0;               // m, the sanity gate on the sensor's height over the plane (0: off)
  double h_nom = 2.0;              // m, the nominal mount height the gate is centred on
  int hold_max = 50;               // scans the last good plane may be kept in a row

  // Every field as f(name, member pointer), in the yaml's order.
  template <class F>
  static void for_each_field(F&& f) {
    f("voxel", &GroundConfig::voxel);
    f("cell_size", &GroundConfig::cell_size);
    f("radius", &GroundConfig::radius);
    f("low_band", &GroundConfig::low_band);
    f("step", &GroundConfig::step);
    f("band", &GroundConfig::band);
    f("wall_need", &GroundConfig::wall_need);
    f("delta", &GroundConfig::delta);
    f("flat", &GroundConfig::flat);
    f("upright", &GroundConfig::upright);
    f("percentile", &GroundConfig::percentile);
    f("min_points", &GroundConfig::min_points);
    f("wall_cell", &GroundConfig::wall_cell);
    f("wall_layers", &GroundConfig::wall_layers);
    f("ransac_iters", &GroundConfig::ransac_iters);
    f("ransac_min_inliers", &GroundConfig::ransac_min_inliers);
    f("cells", &GroundConfig::cells);
    f("shear", &GroundConfig::shear);
    f("z_min", &GroundConfig::z_min);
    f("z_max", &GroundConfig::z_max);
    f("gate", &GroundConfig::gate);
    f("h_nom", &GroundConfig::h_nom);
    f("hold_max", &GroundConfig::hold_max);
  }

  void validate() const {
    const std::pair<const char*, double> positive[] = {
        {"voxel", voxel}, {"radius", radius}, {"cell_size", cell_size}, {"wall_cell", wall_cell}, {"band", band}};
    for (const auto& [name, value] : positive) {
      if (value <= 0.0) throw std::invalid_argument(std::string("ground.") + name + " must be positive");
    }
    if (z_max <= z_min) throw std::invalid_argument("ground.z_max must exceed ground.z_min");
    if (gate < 0.0) throw std::invalid_argument("ground.gate must be >= 0");
    if (hold_max < 0) throw std::invalid_argument("ground.hold_max must be >= 0");
    if (wall_layers < 1 || wall_layers > 40) {
      throw std::invalid_argument("ground.wall_layers must be in 1..40 (the veto looks at 40 layers)");
    }
  }
};

// Moving-object segmentation (MOS).  Seeds: a point the past views saw beyond (the ring of range images)
// or whose voxel the memory saw free; growth turns them into whole objects on the scan's own points.
struct MosConfig {
  bool enabled = true;                 // off: no labels; the ring keeps the newest scan if KP asks for it
  int delay = 0;                       // scans a delayed label waits, voted by them too (0: off)
  int votes = 2;                       // past views that saw beyond a point, at least
  double vote_frac = 0.55;             // and at least this fraction of the views counted by vote_den
  std::optional<double> margin;        // m a return must lie beyond the point to vote; unset: ground.voxel
  int history = 30;                    // past scans in the ring
  double voxel_tol = 0.15;             // m of room sideways / in height for the voxel memory
  double grow_frac = 0.3;              // seeds a component needs, as a fraction of its points
  std::optional<double> voxel_size;    // m, the memory's voxel and growth's BEV cell; unset: ground.voxel / 2
  double voxel_range = 50.0;           // m, the memory's disk around the sensor
  double res = 0.3;                    // deg per range-image bin
  double fill = 4.0;                   // deg of elevation bridged between two returns (0: off)
  std::string vote_den = "reach";      // the fraction's denominator: "reach" (views that could see the point) or "seen" (views with a return in its bin)
  int grow_min_seeds = 5;              // seeds a component needs, at least (0: off)
  double grow_zmax = 2.5;              // m over the plane: the top of what growth bins
  double grow_top = 2.5;               // m over the plane above which growth labels nothing (0: off)
  double grow_floor = -0.1;            // m: grown points below it are the road under the object
  double grow_ground = 0.1;            // m: grown points GS calls ground at this delta stay static (0: off)
  double voxel_decay = 0.97;           // the memory's decay per observation of a voxel
  bool grow = true;                    // region growing
  bool voxel = true;                   // the voxel memory, the second source of seeds

  // Every field as f(name, member pointer), in the yaml's order.
  template <class F>
  static void for_each_field(F&& f) {
    f("enabled", &MosConfig::enabled);
    f("delay", &MosConfig::delay);
    f("votes", &MosConfig::votes);
    f("vote_frac", &MosConfig::vote_frac);
    f("margin", &MosConfig::margin);
    f("history", &MosConfig::history);
    f("voxel_tol", &MosConfig::voxel_tol);
    f("grow_frac", &MosConfig::grow_frac);
    f("voxel_size", &MosConfig::voxel_size);
    f("voxel_range", &MosConfig::voxel_range);
    f("res", &MosConfig::res);
    f("fill", &MosConfig::fill);
    f("vote_den", &MosConfig::vote_den);
    f("grow_min_seeds", &MosConfig::grow_min_seeds);
    f("grow_zmax", &MosConfig::grow_zmax);
    f("grow_top", &MosConfig::grow_top);
    f("grow_floor", &MosConfig::grow_floor);
    f("grow_ground", &MosConfig::grow_ground);
    f("voxel_decay", &MosConfig::voxel_decay);
    f("grow", &MosConfig::grow);
    f("voxel", &MosConfig::voxel);
  }

  // `band`: the ground band (ground.band) the heights are cut at.
  void validate(double band) const {
    if (res <= 0.0) throw std::invalid_argument("mos.res must be positive");
    if (margin && *margin < 0.0) throw std::invalid_argument("mos.margin must be >= 0");
    if (!(0.0 <= vote_frac && vote_frac <= 1.0)) throw std::invalid_argument("need 0 <= mos.vote_frac <= 1");
    if (vote_den != "seen" && vote_den != "reach") throw std::invalid_argument("mos.vote_den must be 'seen' or 'reach'");
    if (delay < 0) throw std::invalid_argument("mos.delay must be >= 0 (0 = off)");
    if (fill < 0.0) throw std::invalid_argument("mos.fill must be >= 0 (0 = off)");
    if (!(1 <= votes && votes <= history)) throw std::invalid_argument("need 1 <= mos.votes <= mos.history");
    if (!(0.0 < grow_frac && grow_frac <= 1.0)) throw std::invalid_argument("need 0 < mos.grow_frac <= 1");
    if (grow_zmax <= band) throw std::invalid_argument("mos.grow_zmax must lie above the ground band");
    if (grow_floor >= band) throw std::invalid_argument("mos.grow_floor must lie below the ground band");
    if (grow_ground < 0.0) throw std::invalid_argument("mos.grow_ground must be >= 0 (0 = off)");
    if (grow_min_seeds < 0) throw std::invalid_argument("mos.grow_min_seeds must be >= 0 (0 = off)");
    if ((voxel_size && *voxel_size <= 0.0) || voxel_range <= 0.0) {
      throw std::invalid_argument("mos.voxel_size and mos.voxel_range must be positive");
    }
    if (voxel_tol < 0.0) throw std::invalid_argument("mos.voxel_tol must be >= 0");
    if (!(0.0 < voxel_decay && voxel_decay < 1.0)) throw std::invalid_argument("need 0 < mos.voxel_decay < 1");
    if (grow_top != 0.0 && grow_top <= band) {
      throw std::invalid_argument("mos.grow_top must lie above the ground band (0 = off)");
    }
  }
};

// Persistent keypoints (KP) over a rolling local map.  N_h, z_min, z_max, cell_size, xy_max and window are
// base InLiER's detector: anything that builds InLiER descriptors from these keypoints keeps them equal.
struct KeypointConfig {
  bool enabled = true;                   // off: ground and moving objects only
  double tau_logodds = 2.0;              // persistent above +tau; candidates dropped below -tau
  double l_hit = 0.85;                   // log-odds per novel detection
  double l_miss = -0.3;                  // log-odds per seen-through miss
  std::int64_t m_min_novel = 4;          // novel detections a persistent track needs
  double novel_frac = 0.3;               // a detection is evidence when the newest scan resampled this fraction of its cell's occupied buffer voxels
  std::int64_t N_h = 10;                 // height slices
  double z_min = 0.0;                    // m over the local ground
  double z_max = 20.0;
  double cell_size = 1.0;                // m per BEV cell
  double xy_max = 100.0;                 // m, the window's half-extent around the sensor
  std::int64_t window = 3;               // local-maxima window in cells (odd)
  std::int64_t max_kp_per_slice = 0;     // per-slice detection cap (0: none)
  std::optional<double> buffer_voxel;    // m, the map's voxel; unset: cell_size / 2
  std::string buffer_update = "centroid";   // a re-observed voxel's point: "centroid" (weighted running mean) or "first"
  std::string buffer_weight = "range";      // a scan's weight in that mean: "range" (count / max(r, 1 m)^2) or "count"
  bool clean = true;                     // points MOS labels moving stay out of the map
  double shape_radius = 3.0;             // Sigma_shape's ball, in buffer voxels
  std::int64_t shape_min_points = 4;     // points the ball needs before its shape is trusted
  double gate_cells = 0.75;              // association gate, in cells (at most 1)
  std::int64_t assoc_recency = 50;       // scans since its last observation within which a track may be matched or missed
  double l_clamp = 8.0;                  // log-odds saturation; also the demotion hysteresis
  bool see_through = true;               // miss a track the scan saw past (reads MOS's ring)
  double see_through_margin = 1.0;       // m beyond the track the return must lie

  // Every field as f(name, member pointer), in the yaml's order.
  template <class F>
  static void for_each_field(F&& f) {
    f("enabled", &KeypointConfig::enabled);
    f("tau_logodds", &KeypointConfig::tau_logodds);
    f("l_hit", &KeypointConfig::l_hit);
    f("l_miss", &KeypointConfig::l_miss);
    f("m_min_novel", &KeypointConfig::m_min_novel);
    f("novel_frac", &KeypointConfig::novel_frac);
    f("N_h", &KeypointConfig::N_h);
    f("z_min", &KeypointConfig::z_min);
    f("z_max", &KeypointConfig::z_max);
    f("cell_size", &KeypointConfig::cell_size);
    f("xy_max", &KeypointConfig::xy_max);
    f("window", &KeypointConfig::window);
    f("max_kp_per_slice", &KeypointConfig::max_kp_per_slice);
    f("buffer_voxel", &KeypointConfig::buffer_voxel);
    f("buffer_update", &KeypointConfig::buffer_update);
    f("buffer_weight", &KeypointConfig::buffer_weight);
    f("clean", &KeypointConfig::clean);
    f("shape_radius", &KeypointConfig::shape_radius);
    f("shape_min_points", &KeypointConfig::shape_min_points);
    f("gate_cells", &KeypointConfig::gate_cells);
    f("assoc_recency", &KeypointConfig::assoc_recency);
    f("l_clamp", &KeypointConfig::l_clamp);
    f("see_through", &KeypointConfig::see_through);
    f("see_through_margin", &KeypointConfig::see_through_margin);
  }

  // The map's voxel v_b: buffer_voxel, or half the cell.
  double voxel() const { return buffer_voxel ? *buffer_voxel : 0.5 * cell_size; }

  void validate() const {
    if (window % 2 == 0) throw std::invalid_argument("keypoints.window must be odd");
    if (buffer_update != "centroid" && buffer_update != "first") {
      throw std::invalid_argument("keypoints.buffer_update must be 'centroid' or 'first', got '" + buffer_update + "'");
    }
    if (buffer_weight != "range" && buffer_weight != "count") {
      throw std::invalid_argument("keypoints.buffer_weight must be 'range' or 'count', got '" + buffer_weight + "'");
    }
    if (m_min_novel < 1) throw std::invalid_argument("m_min_novel must be >= 1");
    if (see_through_margin < 0.0) throw std::invalid_argument("see_through_margin must be >= 0");
    if (max_kp_per_slice < 0) throw std::invalid_argument("max_kp_per_slice must be >= 0 (0 = no cap)");
    if (N_h < 1) throw std::invalid_argument("N_h must be >= 1");
    if (z_max <= z_min) throw std::invalid_argument("keypoints.z_max must exceed keypoints.z_min");
    if (cell_size <= 0.0) throw std::invalid_argument("keypoints.cell_size must be positive");
    // Detections within a slice are at least a cell apart (the NMS window), so a wider gate can steal a neighbour.
    if (!(0.0 < gate_cells && gate_cells <= 1.0)) throw std::invalid_argument("gate_cells must be in (0, 1]");
    if (assoc_recency < 1) throw std::invalid_argument("assoc_recency must be >= 1");
    if (shape_radius <= 0.0) throw std::invalid_argument("shape_radius must be positive");
    if (xy_max <= cell_size) throw std::invalid_argument("xy_max must exceed cell_size");
    // At or above a cell the extremal statistic collapses.
    if (voxel() >= cell_size) throw std::invalid_argument("buffer_voxel must be smaller than cell_size");
  }
};

// One section per lane.
struct Config {
  PreprocessConfig preprocess;
  GroundConfig ground;
  MosConfig mos;
  KeypointConfig keypoints;

  // Every field as f(name, member pointer), in the yaml's order.
  template <class F>
  static void for_each_field(F&& f) {
    f("preprocess", &Config::preprocess);
    f("ground", &Config::ground);
    f("mos", &Config::mos);
    f("keypoints", &Config::keypoints);
  }

  // A lane's own or a cross-lane combination that cannot work.
  void validate() const {
    preprocess.validate();
    ground.validate();
    mos.validate(ground.band);
    keypoints.validate();
    if (keypoints.voxel() < preprocess.voxel) {
      throw std::invalid_argument("keypoints.buffer_voxel must be at least preprocess.voxel");
    }
    if (keypoints.enabled && keypoints.clean && !mos.enabled) {
      throw std::invalid_argument("keypoints.clean needs mos.enabled");
    }
  }
};

}  // namespace gelifish
