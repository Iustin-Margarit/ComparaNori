#include "cnori/cloud_ops.hpp"
#include "cnori/file_io.hpp"
#include "cnori/gis_lidar.hpp"
#include "cnori/platform.hpp"
#include "cnori/simd_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <queue>
#include <sstream>
#include <unordered_map>

namespace cnori {

namespace {

constexpr double kPi = 3.14159265358979323846;

bool is_valid_cell(float v, float nodata) noexcept {
  return std::isfinite(v) && std::fabs(v - nodata) > 1e-3f;
}

/// Largest |absolute height| over the valid cells (0 when there are none).
double max_abs_height(const RasterGrid& grid) noexcept {
  double m = 0.0;
  for (const float hv : grid.heights) {
    if (is_valid_cell(hv, grid.nodata_value)) m = std::max(m, std::fabs(static_cast<double>(hv) + grid.height_shift));
  }
  return m;
}

/// H-32: how a DEM's "Elevation" scalar field stores heights. Absolute when float32 holds every
/// absolute height to <= 1 mm; otherwise local (exact) with the offset in the field's name, so no
/// precision is lost to a large shift (UTM easting / northing, ECEF) and the meaning survives every
/// export path.
struct ElevationEncoding {
  std::string name = "Elevation";
  double offset = 0.0;  ///< added to the local height before storing
  float value(float local_height) const noexcept {
    return static_cast<float>(static_cast<double>(local_height) + offset);
  }
};

ElevationEncoding elevation_encoding(const RasterGrid& grid) {
  ElevationEncoding e;
  if (grid.height_shift == 0.0 || max_abs_height(grid) < kFloat32ExactHeight) {
    e.offset = grid.height_shift;
    return e;
  }
  char buf[64]{};
  // local = absolute - shift: "Elevation - 500 m" for a positive shift, "+" for a negative one
  // (review F-05: a negative shift gave "Elevation - -500 m").
  std::snprintf(buf, sizeof(buf), "%.3f", std::fabs(grid.height_shift));
  std::string s = buf;
  while (!s.empty() && s.back() == '0') s.pop_back();
  if (!s.empty() && s.back() == '.') s.pop_back();
  e.name = std::string(grid.height_shift < 0.0 ? "Elevation + " : "Elevation - ") + s + " m";
  return e;
}

/// Maps a contour point (u, v in global grid coordinates, h absolute) back to world x / y / z.
std::array<double, 3> grid_to_world(int axis, double u, double v, double h) noexcept {
  if (axis == 0) return {h, u, v};
  if (axis == 1) return {u, h, v};
  return {u, v, h};
}

/// Builds a binary mask of cells lying inside or on the 2D convex hull of all `known` cells.
/// Uses per-row extreme columns (<= 2*h points) + exact int64 Andrew's monotone chain + scanline fill,
/// so interpolation fills interior holes without extrapolating phantom heights into empty exterior corners
/// of tilted or irregular scans (matching CloudCompare's Delaunay empty-cell interpolation).
std::vector<uint8_t> build_convex_hull_mask(const std::vector<uint8_t>& known, uint32_t w, uint32_t h) {
  const size_t total = static_cast<size_t>(w) * h;
  std::vector<uint8_t> mask(total, 0u);
  if (w == 0 || h == 0) return mask;

  struct Pt2i { int64_t x, y; };
  std::vector<Pt2i> pts;
  pts.reserve(static_cast<size_t>(h) * 2u);
  for (uint32_t r = 0; r < h; ++r) {
    const uint8_t* row = known.data() + static_cast<size_t>(r) * w;
    uint32_t c_min = w, c_max = 0;
    for (uint32_t c = 0; c < w; ++c) {
      if (row[c]) {
        c_min = c;
        break;
      }
    }
    if (c_min == w) continue;
    for (uint32_t c = w; c-- > c_min;) {
      if (row[c]) {
        c_max = c;
        break;
      }
    }
    pts.push_back({static_cast<int64_t>(c_min), static_cast<int64_t>(r)});
    if (c_max != c_min) {
      pts.push_back({static_cast<int64_t>(c_max), static_cast<int64_t>(r)});
    }
  }
  if (pts.empty()) return mask;

  // Sort by (x, y) for Andrew's monotone chain
  std::sort(pts.begin(), pts.end(), [](const Pt2i& a, const Pt2i& b) {
    return (a.x != b.x) ? (a.x < b.x) : (a.y < b.y);
  });
  pts.erase(std::unique(pts.begin(), pts.end(), [](const Pt2i& a, const Pt2i& b) {
    return a.x == b.x && a.y == b.y;
  }), pts.end());

  if (pts.size() <= 2) {
    return known;
  }

  auto cross = [](const Pt2i& o, const Pt2i& a, const Pt2i& b) noexcept -> int64_t {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  };

  std::vector<Pt2i> hull;
  hull.reserve(pts.size() * 2u);
  for (const Pt2i& p : pts) {
    while (hull.size() >= 2 && cross(hull[hull.size() - 2], hull.back(), p) <= 0) {
      hull.pop_back();
    }
    hull.push_back(p);
  }
  const size_t lower_sz = hull.size();
  for (size_t i = pts.size(); i-- > 0;) {
    const Pt2i& p = pts[i];
    while (hull.size() > lower_sz && cross(hull[hull.size() - 2], hull.back(), p) <= 0) {
      hull.pop_back();
    }
    hull.push_back(p);
  }
  if (!hull.empty()) hull.pop_back();  // Remove duplicate start point
  if (hull.size() < 3) {
    return known;
  }

  int64_t y_min = hull[0].y, y_max = hull[0].y;
  for (const Pt2i& p : hull) {
    if (p.y < y_min) y_min = p.y;
    if (p.y > y_max) y_max = p.y;
  }
  const uint32_t r0 = static_cast<uint32_t>(std::max<int64_t>(0, y_min));
  const uint32_t r1 = static_cast<uint32_t>(std::min<int64_t>(static_cast<int64_t>(h) - 1, y_max));

  const size_t m = hull.size();
  for (uint32_t r = r0; r <= r1; ++r) {
    const double yr = static_cast<double>(r);
    double xl = std::numeric_limits<double>::infinity();
    double xr = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < m; ++i) {
      const Pt2i& a = hull[i];
      const Pt2i& b = hull[(i + 1) % m];
      const int64_t ay = a.y, by = b.y;
      if (ay == by) {
        if (ay == static_cast<int64_t>(r)) {
          const double lo = static_cast<double>(std::min(a.x, b.x));
          const double hi = static_cast<double>(std::max(a.x, b.x));
          if (lo < xl) xl = lo;
          if (hi > xr) xr = hi;
        }
        continue;
      }
      const int64_t lo_y = std::min(ay, by);
      const int64_t hi_y = std::max(ay, by);
      if (static_cast<int64_t>(r) < lo_y || static_cast<int64_t>(r) > hi_y) continue;
      const double t = (yr - static_cast<double>(ay)) / static_cast<double>(by - ay);
      const double x_int = static_cast<double>(a.x) + t * static_cast<double>(b.x - a.x);
      if (x_int < xl) xl = x_int;
      if (x_int > xr) xr = x_int;
    }
    if (xl <= xr) {
      const int64_t c0 = std::max<int64_t>(0, static_cast<int64_t>(std::ceil(xl - 1e-9)));
      const int64_t c1 = std::min<int64_t>(static_cast<int64_t>(w) - 1, static_cast<int64_t>(std::floor(xr + 1e-9)));
      if (c0 <= c1) {
        uint8_t* dst = mask.data() + static_cast<size_t>(r) * w;
        std::memset(dst + c0, 1, static_cast<size_t>(c1 - c0 + 1));
      }
    }
  }
  // Ensure every originally known cell is always included
  for (size_t i = 0; i < total; ++i) {
    if (known[i]) mask[i] = 1u;
  }
  return mask;
}

/// Polls `cancel` per row / every 65,536 BFS steps and returns early; callers check the token.
void fill_empty_cells(RasterGrid& grid, EmptyCellFill mode, const CancellationToken* cancel) {
  if (mode == EmptyCellFill::LeaveEmpty) return;
  const auto is_cancelled = [cancel]() noexcept { return cancel && cancel->is_cancelled(); };
  const uint32_t w = grid.width;
  const uint32_t h = grid.height;
  const size_t total = static_cast<size_t>(w) * h;
  const float nd = grid.nodata_value;

  if (mode == EmptyCellFill::MinHeight || mode == EmptyCellFill::MaxHeight) {
    const float fill_val = (mode == EmptyCellFill::MinHeight) ? grid.min_height : grid.max_height;
    for (size_t i = 0; i < total; ++i) {
      if (!is_valid_cell(grid.heights[i], nd)) {
        grid.heights[i] = fill_val;
      }
    }
    return;
  }

  std::vector<uint8_t> known(total, 0u);
  std::queue<uint32_t> bfs;
  std::vector<uint8_t> seeded(total, 0u);

  for (uint32_t r = 0; r < h; ++r) {
    for (uint32_t c = 0; c < w; ++c) {
      const size_t idx = static_cast<size_t>(r) * w + c;
      if (is_valid_cell(grid.heights[idx], nd)) {
        known[idx] = 1u;
        seeded[idx] = 1u;
        bfs.push(static_cast<uint32_t>(idx));
      }
    }
  }
  if (bfs.empty()) return;

  // 11.0d: restrict interpolation to the 2D convex hull of occupied cells (matching CloudCompare's INTERP)
  const std::vector<uint8_t> in_hull = build_convex_hull_mask(known, w, h);

  if (mode == EmptyCellFill::LinearInterpolate) {
    // Seed empty cells inside convex hull via nearest-neighbor BFS, then Laplace smooth inside hull
    constexpr int kDx[4] = {-1, 1, 0, 0};
    constexpr int kDy[4] = {0, 0, -1, 1};
    uint64_t steps = 0;
    while (!bfs.empty()) {
      if ((++steps & 0xFFFFu) == 0 && is_cancelled()) return;
      const uint32_t cur = bfs.front();
      bfs.pop();
      const int cx = static_cast<int>(cur % w);
      const int cy = static_cast<int>(cur / w);
      const float val = grid.heights[cur];
      for (int d = 0; d < 4; ++d) {
        const int nx = cx + kDx[d];
        const int ny = cy + kDy[d];
        if (nx < 0 || ny < 0 || nx >= static_cast<int>(w) || ny >= static_cast<int>(h)) continue;
        const size_t nidx = static_cast<size_t>(ny) * w + static_cast<size_t>(nx);
        if (!seeded[nidx] && in_hull[nidx]) {
          seeded[nidx] = 1u;
          grid.heights[nidx] = val;
          bfs.push(static_cast<uint32_t>(nidx));
        }
      }
    }
    // 24 Jacobi harmonic smoothing iterations for clean C1 linear interpolation across interior gaps
    std::vector<float> tmp = grid.heights;
    for (int it = 0; it < 24; ++it) {
      if (is_cancelled()) return;
      for (uint32_t r = 0; r < h; ++r) {
        for (uint32_t c = 0; c < w; ++c) {
          const size_t idx = static_cast<size_t>(r) * w + c;
          if (known[idx] || !in_hull[idx]) continue;
          float sum = 0.0f;
          int cnt = 0;
          if (c > 0 && in_hull[idx - 1]) { sum += grid.heights[idx - 1]; ++cnt; }
          if (c + 1 < w && in_hull[idx + 1]) { sum += grid.heights[idx + 1]; ++cnt; }
          if (r > 0 && in_hull[idx - w]) { sum += grid.heights[idx - w]; ++cnt; }
          if (r + 1 < h && in_hull[idx + w]) { sum += grid.heights[idx + w]; ++cnt; }
          if (cnt > 0) tmp[idx] = sum / static_cast<float>(cnt);
        }
      }
      grid.heights.swap(tmp);
    }
    return;
  }

  // Kriging / IDW local interpolation: expanding ring search around each empty cell inside convex hull
  const int max_rad = std::max(4, std::min<int>(32, static_cast<int>(std::max(w, h) / 4)));
  for (uint32_t r = 0; r < h; ++r) {
    if (is_cancelled()) return;
    for (uint32_t c = 0; c < w; ++c) {
      const size_t idx = static_cast<size_t>(r) * w + c;
      if (known[idx] || !in_hull[idx]) continue;

      double wsum = 0.0;
      double vsum = 0.0;
      int found = 0;
      for (int rad = 1; rad <= max_rad && found < 8; ++rad) {
        const int r0 = std::max(0, static_cast<int>(r) - rad);
        const int r1 = std::min(static_cast<int>(h) - 1, static_cast<int>(r) + rad);
        const int c0 = std::max(0, static_cast<int>(c) - rad);
        const int c1 = std::min(static_cast<int>(w) - 1, static_cast<int>(c) + rad);
        for (int rr = r0; rr <= r1; ++rr) {
          for (int cc = c0; cc <= c1; ++cc) {
            if (rr != r0 && rr != r1 && cc != c0 && cc != c1) continue;
            const size_t nidx = static_cast<size_t>(rr) * w + static_cast<size_t>(cc);
            if (!known[nidx]) continue;
            const double dx = static_cast<double>(cc - static_cast<int>(c));
            const double dy = static_cast<double>(rr - static_cast<int>(r));
            const double d2 = dx * dx + dy * dy;
            const double wt = 1.0 / (d2 + 1e-6);
            wsum += wt;
            vsum += wt * static_cast<double>(grid.heights[nidx]);
            ++found;
          }
        }
      }
      if (wsum > 0.0) {
        grid.heights[idx] = static_cast<float>(vsum / wsum);
      }
    }
  }
}

void compute_hillshade(RasterGrid& grid, float azimuth_deg, float altitude_deg) {
  const uint32_t w = grid.width;
  const uint32_t h = grid.height;
  const float nd = grid.nodata_value;
  grid.hillshade_rgba.assign(static_cast<size_t>(w) * h * 4u, 0u);
  if (w == 0 || h == 0) return;

  const double zen_rad = (90.0 - static_cast<double>(altitude_deg)) * kPi / 180.0;
  const double az_rad = (360.0 - static_cast<double>(azimuth_deg) + 90.0) * kPi / 180.0;
  const double cos_zen = std::cos(zen_rad);
  const double sin_zen = std::sin(zen_rad);
  const double inv_8step = 1.0 / (8.0 * std::max(static_cast<double>(grid.grid_step), 1e-6));

  auto sample = [&](int c, int r, float fallback) noexcept -> float {
    c = std::clamp(c, 0, static_cast<int>(w) - 1);
    r = std::clamp(r, 0, static_cast<int>(h) - 1);
    const float v = grid.heights[static_cast<size_t>(r) * w + static_cast<size_t>(c)];
    return is_valid_cell(v, nd) ? v : fallback;
  };

  for (uint32_t r = 0; r < h; ++r) {
    // Store hillshade top-down (display row 0 = north = grid row h-1)
    const uint32_t disp_r = h - 1u - r;
    for (uint32_t c = 0; c < w; ++c) {
      const float z_e = grid.heights[static_cast<size_t>(r) * w + c];
      const size_t pix = (static_cast<size_t>(disp_r) * w + c) * 4u;
      if (!is_valid_cell(z_e, nd)) {
        grid.hillshade_rgba[pix + 0] = 20;
        grid.hillshade_rgba[pix + 1] = 24;
        grid.hillshade_rgba[pix + 2] = 32;
        grid.hillshade_rgba[pix + 3] = 0;
        continue;
      }

      // Horn 3x3 kernel (a b c = north row r+1, d e f = row r, g h i = south row r-1)
      const int ic = static_cast<int>(c);
      const int ir = static_cast<int>(r);
      const double a = sample(ic - 1, ir + 1, z_e);
      const double b = sample(ic,     ir + 1, z_e);
      const double cc = sample(ic + 1, ir + 1, z_e);
      const double d = sample(ic - 1, ir,     z_e);
      const double f = sample(ic + 1, ir,     z_e);
      const double g = sample(ic - 1, ir - 1, z_e);
      const double hh = sample(ic,    ir - 1, z_e);
      const double ii = sample(ic + 1, ir - 1, z_e);

      const double dz_dx = ((cc + 2.0 * f + ii) - (a + 2.0 * d + g)) * inv_8step;
      const double dz_dy = ((g + 2.0 * hh + ii) - (a + 2.0 * b + cc)) * inv_8step;

      const double slope = std::atan(std::sqrt(dz_dx * dz_dx + dz_dy * dz_dy));
      double aspect = 0.0;
      if (dz_dx != 0.0 || dz_dy != 0.0) {
        aspect = std::atan2(dz_dy, -dz_dx);
        if (aspect < 0.0) aspect += 2.0 * kPi;
      }
      const double hs = std::clamp(
          cos_zen * std::cos(slope) + sin_zen * std::sin(slope) * std::cos(az_rad - aspect),
          0.0, 1.0);
      const uint8_t shade = static_cast<uint8_t>(std::round(hs * 255.0));

      // Hypsometric tint modulated by hillshade for intuitive DEM visualization
      const double t = (grid.max_height > grid.min_height)
                           ? std::clamp(static_cast<double>(z_e - grid.min_height) / (grid.max_height - grid.min_height), 0.0, 1.0)
                           : 0.5;
      const double lum = 0.35 + 0.65 * (static_cast<double>(shade) / 255.0);
      const uint8_t cr = static_cast<uint8_t>(std::clamp((60.0 + 190.0 * t) * lum, 0.0, 255.0));
      const uint8_t cg = static_cast<uint8_t>(std::clamp((130.0 + 95.0 * (1.0 - std::fabs(t - 0.5) * 1.5)) * lum, 0.0, 255.0));
      const uint8_t cb = static_cast<uint8_t>(std::clamp((195.0 * (1.0 - t) + 50.0) * lum, 0.0, 255.0));

      grid.hillshade_rgba[pix + 0] = cr;
      grid.hillshade_rgba[pix + 1] = cg;
      grid.hillshade_rgba[pix + 2] = cb;
      grid.hillshade_rgba[pix + 3] = 255;
    }
  }
}

uint16_t parse_epsg_from_wkt(const std::string& wkt) noexcept {
  const size_t pos = wkt.find("EPSG");
  if (pos == std::string::npos) return 0;
  size_t i = pos + 4;
  while (i < wkt.size() && !std::isdigit(static_cast<unsigned char>(wkt[i]))) ++i;
  if (i >= wkt.size()) return 0;
  unsigned long code = 0;
  while (i < wkt.size() && std::isdigit(static_cast<unsigned char>(wkt[i]))) {
    code = code * 10ul + static_cast<unsigned long>(wkt[i] - '0');
    ++i;
  }
  return (code > 0 && code <= 65535ul) ? static_cast<uint16_t>(code) : 0;
}

} // namespace

// =============================================================================
// 7.3 2.5D Rasterize / DEM
// =============================================================================

RasterizeResult rasterize_cloud(
    const PointCloud& cloud,
    const RasterizeParams& params,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  RasterizeResult res;
  const auto is_cancelled = [cancel]() noexcept { return cancel && cancel->is_cancelled(); };
  const auto cancelled_result = []() {
    RasterizeResult r;
    r.cancelled = true;
    r.error = "Rasterize cancelled";
    return r;
  };

  const size_t n = cloud.size();
  if (n == 0) {
    res.error = "Cannot rasterize an empty point cloud";
    return res;
  }

  const int axis = std::clamp(params.projection_axis, 0, 2);
  const float* u_ptr = (axis == 0) ? cloud.y.data() : cloud.x.data();
  const float* v_ptr = (axis == 1) ? cloud.z.data() : ((axis == 0) ? cloud.z.data() : cloud.y.data());
  const float* h_ptr = (axis == 0) ? cloud.x.data() : ((axis == 1) ? cloud.y.data() : cloud.z.data());
  const double u_shift = (axis == 0) ? cloud.global_shift[1] : cloud.global_shift[0];
  const double v_shift = (axis == 1) ? cloud.global_shift[2] : ((axis == 0) ? cloud.global_shift[2] : cloud.global_shift[1]);
  const double h_shift = (axis == 0) ? cloud.global_shift[0] : ((axis == 1) ? cloud.global_shift[1] : cloud.global_shift[2]);

  AABB3f b = cloud.bounds;
  if (!b.valid) b = compute_bounds_soa(cloud.x.data(), cloud.y.data(), cloud.z.data(), n);
  const float u_min = (axis == 0) ? b.min_y : b.min_x;
  const float u_max = (axis == 0) ? b.max_y : b.max_x;
  const float v_min = (axis == 1) ? b.min_z : ((axis == 0) ? b.min_z : b.min_y);
  const float v_max = (axis == 1) ? b.max_z : ((axis == 0) ? b.max_z : b.max_y);

  float step = std::max(params.grid_step, 1e-4f);
  const float span_u = std::max(u_max - u_min, step);
  const float span_v = std::max(v_max - v_min, step);

  constexpr double kMaxRasterCells = 16'000'000.0;
  const double est = (static_cast<double>(span_u) / step + 1.0) * (static_cast<double>(span_v) / step + 1.0);
  if (est > kMaxRasterCells) {
    step = static_cast<float>(step * std::sqrt(est / kMaxRasterCells));
  }

  const uint32_t w = static_cast<uint32_t>(std::floor(span_u / step)) + 1u;
  const uint32_t h = static_cast<uint32_t>(std::floor(span_v / step)) + 1u;
  const size_t total = static_cast<size_t>(w) * h;

  RasterGrid& grid = res.grid;
  grid.width = w;
  grid.height = h;
  grid.grid_step = step;
  grid.origin_x = static_cast<double>(u_min) + u_shift;
  grid.origin_y = static_cast<double>(v_min) + v_shift;
  grid.global_shift = cloud.global_shift;
  grid.crs_wkt = cloud.crs_wkt;
  grid.nodata_value = -9999.0f;
  grid.projection_axis = axis;
  grid.height_shift = h_shift;
  grid.heights.assign(total, grid.nodata_value);
  grid.stddevs.assign(total, 0.0f);
  grid.counts.assign(total, 0u);

  ScalarChannelView sf_view{};
  if (!params.scalar_field_name.empty()) {
    sf_view = resolve_scalar_view(cloud, params.scalar_field_name, false);
  }
  const bool has_sf = sf_view.valid();
  if (has_sf) grid.scalar_values.assign(total, grid.nodata_value);

  const float inv_step = 1.0f / step;
  if (progress) progress->report(0.10f, "Rasterize: Binning points into 2.5D grid...");

  if (params.height_stat == RasterStat::Median) {
    // Two-pass CSR bucket sort for exact O(N) per-cell median
    for (size_t i = 0; i < n; ++i) {
      if ((i & 0x3FFFFu) == 0 && is_cancelled()) return cancelled_result();
      const uint32_t c = std::min(w - 1u, static_cast<uint32_t>(std::max(0.0f, (u_ptr[i] - u_min) * inv_step)));
      const uint32_t r = std::min(h - 1u, static_cast<uint32_t>(std::max(0.0f, (v_ptr[i] - v_min) * inv_step)));
      grid.counts[static_cast<size_t>(r) * w + c]++;
    }
    std::vector<uint32_t> offsets(total + 1, 0u);
    for (size_t i = 0; i < total; ++i) offsets[i + 1] = offsets[i] + grid.counts[i];
    std::vector<uint32_t> cursor = offsets;
    std::vector<float> bucket_h(n);
    std::vector<double> sf_sum(has_sf ? total : 0, 0.0);

    for (size_t i = 0; i < n; ++i) {
      if ((i & 0x3FFFFu) == 0 && is_cancelled()) return cancelled_result();
      const uint32_t c = std::min(w - 1u, static_cast<uint32_t>(std::max(0.0f, (u_ptr[i] - u_min) * inv_step)));
      const uint32_t r = std::min(h - 1u, static_cast<uint32_t>(std::max(0.0f, (v_ptr[i] - v_min) * inv_step)));
      const size_t idx = static_cast<size_t>(r) * w + c;
      bucket_h[cursor[idx]++] = h_ptr[i];
      if (has_sf) sf_sum[idx] += static_cast<double>(sf_view.at(i));
    }
    ThreadPool::global().parallel_for(total, 4096, [&](size_t b0, size_t b1, uint32_t) {
      if (is_cancelled()) return;
      for (size_t idx = b0; idx < b1; ++idx) {
        const uint32_t cnt = grid.counts[idx];
        if (cnt == 0) continue;
        float* ptr = bucket_h.data() + offsets[idx];
        const size_t mid = cnt / 2;
        std::nth_element(ptr, ptr + mid, ptr + cnt);
        grid.heights[idx] = ptr[mid];
        double sum = 0.0, sum2 = 0.0;
        for (uint32_t k = 0; k < cnt; ++k) {
          sum += ptr[k];
          sum2 += static_cast<double>(ptr[k]) * ptr[k];
        }
        const double mean = sum / cnt;
        grid.stddevs[idx] = static_cast<float>(std::sqrt(std::max(0.0, sum2 / cnt - mean * mean)));
        if (has_sf) grid.scalar_values[idx] = static_cast<float>(sf_sum[idx] / cnt);
      }
    });
  } else {
    std::vector<float> cell_min(total, std::numeric_limits<float>::infinity());
    std::vector<float> cell_max(total, -std::numeric_limits<float>::infinity());
    std::vector<double> cell_sum(total, 0.0);
    std::vector<double> cell_sum2(total, 0.0);
    std::vector<double> sf_sum(has_sf ? total : 0, 0.0);

    for (size_t i = 0; i < n; ++i) {
      if ((i & 0x3FFFFu) == 0 && is_cancelled()) return cancelled_result();
      const uint32_t c = std::min(w - 1u, static_cast<uint32_t>(std::max(0.0f, (u_ptr[i] - u_min) * inv_step)));
      const uint32_t r = std::min(h - 1u, static_cast<uint32_t>(std::max(0.0f, (v_ptr[i] - v_min) * inv_step)));
      const size_t idx = static_cast<size_t>(r) * w + c;
      const float hv = h_ptr[i];
      grid.counts[idx]++;
      if (hv < cell_min[idx]) cell_min[idx] = hv;
      if (hv > cell_max[idx]) cell_max[idx] = hv;
      cell_sum[idx] += hv;
      cell_sum2[idx] += static_cast<double>(hv) * hv;
      if (has_sf) sf_sum[idx] += static_cast<double>(sf_view.at(i));
    }

    for (size_t idx = 0; idx < total; ++idx) {
      const uint32_t cnt = grid.counts[idx];
      if (cnt == 0) continue;
      const double mean = cell_sum[idx] / cnt;
      const double var = std::max(0.0, cell_sum2[idx] / cnt - mean * mean);
      const float sd = static_cast<float>(std::sqrt(var));
      grid.stddevs[idx] = sd;
      switch (params.height_stat) {
        case RasterStat::Min:    grid.heights[idx] = cell_min[idx]; break;
        case RasterStat::Max:    grid.heights[idx] = cell_max[idx]; break;
        case RasterStat::Mean:   grid.heights[idx] = static_cast<float>(mean); break;
        case RasterStat::StdDev: grid.heights[idx] = sd; break;
        default:                 grid.heights[idx] = static_cast<float>(mean); break;
      }
      if (has_sf) grid.scalar_values[idx] = static_cast<float>(sf_sum[idx] / cnt);
    }
  }

  if (is_cancelled()) return cancelled_result();

  // Compute height range before empty-cell fill
  float mn = std::numeric_limits<float>::infinity();
  float mx = -std::numeric_limits<float>::infinity();
  size_t valid_cnt = 0;
  for (size_t i = 0; i < total; ++i) {
    if (is_valid_cell(grid.heights[i], grid.nodata_value)) {
      mn = std::min(mn, grid.heights[i]);
      mx = std::max(mx, grid.heights[i]);
      ++valid_cnt;
    }
  }
  if (valid_cnt == 0) {
    res.error = "Rasterize produced 0 valid cells";
    return res;
  }
  grid.min_height = mn;
  grid.max_height = mx;

  if (progress) progress->report(0.45f, "Rasterize: Filling empty cells...");
  fill_empty_cells(grid, params.empty_fill, cancel);
  if (is_cancelled()) return cancelled_result();

  // Recompute valid count & range post-fill
  mn = std::numeric_limits<float>::infinity();
  mx = -std::numeric_limits<float>::infinity();
  valid_cnt = 0;
  for (size_t i = 0; i < total; ++i) {
    if (is_valid_cell(grid.heights[i], grid.nodata_value)) {
      mn = std::min(mn, grid.heights[i]);
      mx = std::max(mx, grid.heights[i]);
      ++valid_cnt;
    }
  }
  grid.min_height = mn;
  grid.max_height = mx;
  grid.valid_cells = valid_cnt;

  if (params.generate_hillshade) {
    if (progress) progress->report(0.60f, "Rasterize: Computing Horn hillshade...");
    compute_hillshade(grid, params.hillshade_azimuth_deg, params.hillshade_altitude_deg);
    if (is_cancelled()) return cancelled_result();
  }

  if (params.contour_interval > 0.0) {
    auto contour_progress = sub_progress(progress, 0.70f, 0.80f);
    res.contours = extract_contours(grid, params.contour_interval, params.contour_start, cancel, &contour_progress,
                                    &res.contour_levels_skipped);
    if (is_cancelled()) return cancelled_result();
  }

  if (params.generate_cloud) {
    PointCloud rc;
    rc.name = cloud.name + "_DEM";
    rc.crs_wkt = cloud.crs_wkt;
    rc.las_meta.crs_vlrs = cloud.las_meta.crs_vlrs;  // same CRS; not the source's point format
    rc.global_shift = cloud.global_shift;
    rc.resize_xyz_uninitialized(valid_cnt);
    rc.enable_rgb_uninitialized(valid_cnt);
    const ElevationEncoding elev = elevation_encoding(grid);
    rc.add_scalar_field(elev.name, valid_cnt);
    rc.add_scalar_field("Population", valid_cnt);
    rc.add_scalar_field("HeightStdDev", valid_cnt);
    auto& sf_elev = rc.scalar_fields[rc.scalar_fields.size() - 3];
    auto& sf_pop = rc.scalar_fields[rc.scalar_fields.size() - 2];
    auto& sf_sd = rc.scalar_fields[rc.scalar_fields.size() - 1];

    if (progress) progress->report(0.80f, "Rasterize: Building DEM cloud...");
    size_t k = 0;
    for (uint32_t r = 0; r < h; ++r) {
      if (is_cancelled()) return cancelled_result();
      const float vc = v_min + (static_cast<float>(r) + 0.5f) * step;
      const uint32_t disp_r = h - 1u - r;
      for (uint32_t c = 0; c < w; ++c) {
        const size_t idx = static_cast<size_t>(r) * w + c;
        const float hv = grid.heights[idx];
        if (!is_valid_cell(hv, grid.nodata_value)) continue;
        const float uc = u_min + (static_cast<float>(c) + 0.5f) * step;
        if (axis == 2) {
          rc.x[k] = uc; rc.y[k] = vc; rc.z[k] = hv;
        } else if (axis == 1) {
          rc.x[k] = uc; rc.y[k] = hv; rc.z[k] = vc;
        } else {
          rc.x[k] = hv; rc.y[k] = uc; rc.z[k] = vc;
        }
        if (!grid.hillshade_rgba.empty()) {
          const size_t pix = (static_cast<size_t>(disp_r) * w + c) * 4u;
          rc.r[k] = grid.hillshade_rgba[pix + 0];
          rc.g[k] = grid.hillshade_rgba[pix + 1];
          rc.b[k] = grid.hillshade_rgba[pix + 2];
        } else {
          rc.r[k] = rc.g[k] = rc.b[k] = 200;
        }
        sf_elev.values[k] = elev.value(hv);
        sf_pop.values[k] = static_cast<float>(grid.counts[idx]);
        sf_sd.values[k] = grid.stddevs[idx];
        ++k;
      }
    }
    sf_elev.recompute_stats();
    sf_pop.recompute_stats();
    sf_sd.recompute_stats();
    rc.recompute_bounds();
    res.raster_cloud = std::move(rc);
    res.has_cloud = true;
  }

  if (params.generate_mesh) {
    TriangleMesh mesh;
    mesh.name = cloud.name + "_DEM_Mesh";
    mesh.global_shift = cloud.global_shift;

    std::vector<int32_t> cell_to_vert(total, -1);
    mesh.resize_vertices(valid_cnt);
    mesh.enable_rgb(valid_cnt);
    const ElevationEncoding elev = elevation_encoding(grid);
    ScalarField sf_h;
    sf_h.name = elev.name;
    sf_h.values.resize_uninitialized(valid_cnt);

    if (progress) progress->report(0.90f, "Rasterize: Building DEM mesh...");
    uint32_t vi = 0;
    for (uint32_t r = 0; r < h; ++r) {
      if (is_cancelled()) return cancelled_result();
      const float vc = v_min + (static_cast<float>(r) + 0.5f) * step;
      const uint32_t disp_r = h - 1u - r;
      for (uint32_t c = 0; c < w; ++c) {
        const size_t idx = static_cast<size_t>(r) * w + c;
        const float hv = grid.heights[idx];
        if (!is_valid_cell(hv, grid.nodata_value)) continue;
        cell_to_vert[idx] = static_cast<int32_t>(vi);
        const float uc = u_min + (static_cast<float>(c) + 0.5f) * step;
        if (axis == 2) {
          mesh.vx[vi] = uc; mesh.vy[vi] = vc; mesh.vz[vi] = hv;
        } else if (axis == 1) {
          mesh.vx[vi] = uc; mesh.vy[vi] = hv; mesh.vz[vi] = vc;
        } else {
          mesh.vx[vi] = hv; mesh.vy[vi] = uc; mesh.vz[vi] = vc;
        }
        if (!grid.hillshade_rgba.empty()) {
          const size_t pix = (static_cast<size_t>(disp_r) * w + c) * 4u;
          mesh.vr[vi] = grid.hillshade_rgba[pix + 0];
          mesh.vg[vi] = grid.hillshade_rgba[pix + 1];
          mesh.vb[vi] = grid.hillshade_rgba[pix + 2];
        } else {
          mesh.vr[vi] = mesh.vg[vi] = mesh.vb[vi] = 190;
        }
        sf_h.values[vi] = elev.value(hv);
        ++vi;
      }
    }
    sf_h.recompute_stats();
    mesh.scalar_fields.push_back(std::move(sf_h));

    for (uint32_t r = 0; r + 1 < h; ++r) {
      for (uint32_t c = 0; c + 1 < w; ++c) {
        const size_t i00 = static_cast<size_t>(r) * w + c;
        const int32_t v00 = cell_to_vert[i00];
        const int32_t v10 = cell_to_vert[i00 + 1];
        const int32_t v01 = cell_to_vert[i00 + w];
        const int32_t v11 = cell_to_vert[i00 + w + 1];
        if (v00 >= 0 && v10 >= 0 && v11 >= 0 && v01 >= 0) {
          mesh.indices.push_back(static_cast<uint32_t>(v00));
          mesh.indices.push_back(static_cast<uint32_t>(v10));
          mesh.indices.push_back(static_cast<uint32_t>(v11));
          mesh.indices.push_back(static_cast<uint32_t>(v00));
          mesh.indices.push_back(static_cast<uint32_t>(v11));
          mesh.indices.push_back(static_cast<uint32_t>(v01));
        }
      }
    }
    if (is_cancelled()) return cancelled_result();
    mesh.recompute_bounds();
    mesh.compute_normals_and_pseudonormals();
    res.raster_mesh = std::move(mesh);
    res.has_mesh = true;
  }

  if (is_cancelled()) return cancelled_result();
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

// =============================================================================
// Marching Squares Contour Extraction (16-case + Saddle Disambiguation + Stitching)
// =============================================================================

std::vector<Polyline3D> extract_contours(
    const RasterGrid& grid,
    double interval,
    double start_elevation,
    const CancellationToken* cancel,
    ProgressReporter* progress,
    uint64_t* levels_skipped) {
  std::vector<Polyline3D> contours;
  if (levels_skipped) *levels_skipped = 0;
  if (!(interval > 0.0) || !std::isfinite(interval) || grid.width < 2 || grid.height < 2) return contours;

  const uint32_t w = grid.width;
  const uint32_t h = grid.height;
  const float nd = grid.nodata_value;
  const double step = static_cast<double>(grid.grid_step);

  // H-32: levels are round *absolute* heights (and a given start elevation is absolute), computed
  // in double; each is compared with the local float cells after subtracting the height shift.
  const double shift = grid.height_shift;
  const double abs_min = static_cast<double>(grid.min_height) + shift;
  const double abs_max = static_cast<double>(grid.max_height) + shift;
  // Level k is `base + k * interval` (no running sum, so no drift over many levels).
  const bool from_start = std::isfinite(start_elevation);
  // Levels below the grid's lowest cell draw nothing, so they are not counted against the limit.
  const double base = from_start ? start_elevation : 0.0;
  const double lowest_k = std::ceil((abs_min - base) / interval);
  const double first_k = from_start ? std::max(0.0, lowest_k) : lowest_k;
  const double z_start = base + first_k * interval;
  const int max_levels = kMaxContourLevels;
  const auto is_cancelled = [cancel]() noexcept { return cancel && cancel->is_cancelled(); };
  const double level_span = (abs_max - z_start) / interval;
  const uint64_t level_total = level_span >= 0.0
      ? static_cast<uint64_t>(std::min(static_cast<double>(max_levels), std::floor(level_span) + 1.0))
      : 0u;
  if (levels_skipped && level_span >= static_cast<double>(max_levels)) {
    *levels_skipped = static_cast<uint64_t>(std::min(1e15, std::floor(level_span) + 1.0 - max_levels));
  }
  StageProgress stage(progress, "Extracting contours", level_total);
  stage.begin();

  struct Seg {
    std::array<double, 2> a;
    std::array<double, 2> b;
  };

  auto quant_key = [&](const std::array<double, 2>& pt) noexcept -> uint64_t {
    const int64_t qx = static_cast<int64_t>(std::llround((pt[0] - grid.origin_x) / (step * 1e-4)));
    const int64_t qy = static_cast<int64_t>(std::llround((pt[1] - grid.origin_y) / (step * 1e-4)));
    return (static_cast<uint64_t>(static_cast<uint32_t>(qx)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(qy));
  };

  for (int lv = 0; lv < max_levels; ++lv) {
    const double abs_level = base + (first_k + static_cast<double>(lv)) * interval;
    if (abs_level > abs_max) break;
    const float level = static_cast<float>(abs_level - shift);  // in the cells' local frame
    if (is_cancelled()) return {};
    stage.set(static_cast<uint64_t>(lv));
    if (level < grid.min_height) continue;

    std::vector<Seg> segs;
    for (uint32_t r = 0; r + 1 < h; ++r) {
      const double y0 = grid.origin_y + (static_cast<double>(r) + 0.5) * step;
      const double y1 = y0 + step;
      for (uint32_t c = 0; c + 1 < w; ++c) {
        const size_t i00 = static_cast<size_t>(r) * w + c;
        const float z0 = grid.heights[i00];          // bottom-left (bit 0)
        const float z1 = grid.heights[i00 + 1];      // bottom-right (bit 1)
        const float z2 = grid.heights[i00 + w + 1];  // top-right (bit 2)
        const float z3 = grid.heights[i00 + w];      // top-left (bit 3)
        if (!is_valid_cell(z0, nd) || !is_valid_cell(z1, nd) ||
            !is_valid_cell(z2, nd) || !is_valid_cell(z3, nd)) {
          continue;
        }

        const int mask =
            ((z0 >= level) ? 1 : 0) |
            ((z1 >= level) ? 2 : 0) |
            ((z2 >= level) ? 4 : 0) |
            ((z3 >= level) ? 8 : 0);
        if (mask == 0 || mask == 15) continue;

        const double x0 = grid.origin_x + (static_cast<double>(c) + 0.5) * step;
        const double x1 = x0 + step;

        auto interp = [&](double ax, double ay, float za, double bx, double by, float zb) -> std::array<double, 2> {
          const double denom = static_cast<double>(zb - za);
          const double t = (std::fabs(denom) > 1e-12) ? std::clamp((static_cast<double>(level) - za) / denom, 0.0, 1.0) : 0.5;
          return {ax + (bx - ax) * t, ay + (by - ay) * t};
        };

        // Edge 0: bottom (z0-z1), Edge 1: right (z1-z2), Edge 2: top (z3-z2), Edge 3: left (z0-z3)
        const std::array<double, 2> e[4] = {
            interp(x0, y0, z0, x1, y0, z1),
            interp(x1, y0, z1, x1, y1, z2),
            interp(x0, y1, z3, x1, y1, z2),
            interp(x0, y0, z0, x0, y1, z3),
        };

        switch (mask) {
          case 1:  case 14: segs.push_back({e[3], e[0]}); break;
          case 2:  case 13: segs.push_back({e[0], e[1]}); break;
          case 3:  case 12: segs.push_back({e[3], e[1]}); break;
          case 4:  case 11: segs.push_back({e[1], e[2]}); break;
          case 6:  case 9:  segs.push_back({e[0], e[2]}); break;
          case 7:  case 8:  segs.push_back({e[3], e[2]}); break;
          case 5: {
            const float avg = 0.25f * (z0 + z1 + z2 + z3);
            if (avg >= level) {
              segs.push_back({e[3], e[2]});
              segs.push_back({e[0], e[1]});
            } else {
              segs.push_back({e[3], e[0]});
              segs.push_back({e[1], e[2]});
            }
            break;
          }
          case 10: {
            const float avg = 0.25f * (z0 + z1 + z2 + z3);
            if (avg >= level) {
              segs.push_back({e[3], e[0]});
              segs.push_back({e[1], e[2]});
            } else {
              segs.push_back({e[3], e[2]});
              segs.push_back({e[0], e[1]});
            }
            break;
          }
          default: break;
        }
      }
    }

    if (segs.empty()) continue;

    // Stitch segments into continuous polylines
    std::unordered_map<uint64_t, std::vector<size_t>> adj;
    adj.reserve(segs.size() * 2);
    for (size_t i = 0; i < segs.size(); ++i) {
      adj[quant_key(segs[i].a)].push_back(i);
      adj[quant_key(segs[i].b)].push_back(i);
    }

    std::vector<uint8_t> used(segs.size(), 0u);
    const double global_z = abs_level;

    for (size_t si = 0; si < segs.size(); ++si) {
      if ((si & 0xFFFu) == 0 && is_cancelled()) return {};
      if (used[si]) continue;
      used[si] = 1u;

      std::vector<std::array<double, 2>> chain = {segs[si].a, segs[si].b};

      // Extend forward
      for (;;) {
        const uint64_t k = quant_key(chain.back());
        auto it = adj.find(k);
        if (it == adj.end()) break;
        bool extended = false;
        for (size_t ni : it->second) {
          if (used[ni]) continue;
          used[ni] = 1u;
          const uint64_t ka = quant_key(segs[ni].a);
          chain.push_back((ka == k) ? segs[ni].b : segs[ni].a);
          extended = true;
          break;
        }
        if (!extended) break;
      }

      // Extend backward
      std::vector<std::array<double, 2>> prefix;
      for (;;) {
        const uint64_t k = quant_key(prefix.empty() ? chain.front() : prefix.back());
        auto it = adj.find(k);
        if (it == adj.end()) break;
        bool extended = false;
        for (size_t ni : it->second) {
          if (used[ni]) continue;
          used[ni] = 1u;
          const uint64_t ka = quant_key(segs[ni].a);
          prefix.push_back((ka == k) ? segs[ni].b : segs[ni].a);
          extended = true;
          break;
        }
        if (!extended) break;
      }

      Polyline3D pl;
      char name_buf[64]{};
      std::snprintf(name_buf, sizeof(name_buf), "Contour_%.2f", global_z);
      pl.name = name_buf;
      pl.layer = "CONTOURS";
      pl.elevation = global_z;
      pl.points.reserve(prefix.size() + chain.size());
      for (auto rit = prefix.rbegin(); rit != prefix.rend(); ++rit) {
        pl.points.push_back(grid_to_world(grid.projection_axis, (*rit)[0], (*rit)[1], global_z));
      }
      for (const auto& pt : chain) {
        pl.points.push_back(grid_to_world(grid.projection_axis, pt[0], pt[1], global_z));
      }
      if (pl.points.size() >= 3) {
        // Closure in the grid plane (u, v): world axes differ when projecting along X or Y.
        const auto& first2d = prefix.empty() ? chain.front() : prefix.back();
        const auto& last2d = chain.back();
        const double dx = first2d[0] - last2d[0];
        const double dy = first2d[1] - last2d[1];
        if (dx * dx + dy * dy <= (step * 1e-3) * (step * 1e-3)) {
          pl.closed = true;
          pl.points.pop_back();
        }
      }
      if (pl.points.size() >= 2) {
        contours.push_back(std::move(pl));
      }
    }
  }

  if (is_cancelled()) return {};
  stage.finish();
  return contours;
}

// =============================================================================
// OGC GeoTIFF 1.1 Writer & Validator (Float32 DEM & RGB Hillshade + CRS GeoKeys)
// =============================================================================

namespace {

struct TiffTag {
  uint16_t id = 0;
  uint16_t type = 0; // 1=BYTE, 2=ASCII, 3=SHORT, 4=LONG, 12=DOUBLE
  uint32_t count = 0;
  uint32_t inline_val = 0;
  std::vector<uint8_t> extra_bytes;
};

} // namespace

bool save_geotiff(
    const RasterGrid& grid,
    const std::string& path,
    bool export_hillshade_rgb,
    std::string* err,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  if (grid.width == 0 || grid.height == 0) {
    if (err) *err = "Cannot export empty RasterGrid to GeoTIFF";
    return false;
  }

  const uint32_t w = grid.width;
  const uint32_t h = grid.height;

  // Prepare top-down image buffer (GeoTIFF row 0 = north = max Y!)
  std::vector<uint8_t> pixel_data;
  uint16_t samples_per_pixel = 1;
  uint16_t bits_per_sample = 32;
  uint16_t photometric = 1; // MinIsBlack
  uint16_t sample_format = 3; // IEEEFP

  if (export_hillshade_rgb) {
    samples_per_pixel = 3;
    bits_per_sample = 8;
    photometric = 2; // RGB
    sample_format = 1; // UINT
    pixel_data.resize(static_cast<size_t>(w) * h * 3u, 0u);
    if (grid.hillshade_rgba.size() >= static_cast<size_t>(w) * h * 4u) {
      for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        pixel_data[i * 3 + 0] = grid.hillshade_rgba[i * 4 + 0];
        pixel_data[i * 3 + 1] = grid.hillshade_rgba[i * 4 + 1];
        pixel_data[i * 3 + 2] = grid.hillshade_rgba[i * 4 + 2];
      }
    }
  } else {
    // H-32: absolute heights (local + the projection axis's shift, in double). Float32 holds any
    // terrain elevation to <= 1 mm; larger magnitudes (ECEF, a projection along X / Y) get Float64.
    const bool wide = max_abs_height(grid) >= kFloat32ExactHeight;
    const size_t bytes = wide ? 8u : 4u;
    bits_per_sample = static_cast<uint16_t>(bytes * 8u);
    pixel_data.resize(static_cast<size_t>(w) * h * bytes, 0u);
    for (uint32_t top_r = 0; top_r < h; ++top_r) {
      const uint32_t src_r = h - 1u - top_r;
      for (uint32_t c = 0; c < w; ++c) {
        const float hv = grid.heights[static_cast<size_t>(src_r) * w + c];
        const bool valid = is_valid_cell(hv, grid.nodata_value);
        const double abs_v = valid ? static_cast<double>(hv) + grid.height_shift : static_cast<double>(grid.nodata_value);
        uint8_t* dst = pixel_data.data() + (static_cast<size_t>(top_r) * w + c) * bytes;
        if (wide) {
          std::memcpy(dst, &abs_v, 8);
        } else {
          const float out_v = static_cast<float>(abs_v);
          std::memcpy(dst, &out_v, 4);
        }
      }
    }
  }

  std::vector<TiffTag> tags;
  auto add_short = [&](uint16_t id, uint16_t val) {
    tags.push_back({id, 3, 1, static_cast<uint32_t>(val), {}});
  };
  auto add_long = [&](uint16_t id, uint32_t val) {
    tags.push_back({id, 4, 1, val, {}});
  };
  auto add_shorts = [&](uint16_t id, const std::vector<uint16_t>& vals) {
    TiffTag t{id, 3, static_cast<uint32_t>(vals.size()), 0, {}};
    if (vals.size() <= 2) {
      uint32_t v = 0;
      std::memcpy(&v, vals.data(), vals.size() * 2);
      t.inline_val = v;
    } else {
      t.extra_bytes.resize(vals.size() * 2);
      std::memcpy(t.extra_bytes.data(), vals.data(), vals.size() * 2);
    }
    tags.push_back(std::move(t));
  };
  auto add_doubles = [&](uint16_t id, const std::vector<double>& vals) {
    TiffTag t{id, 12, static_cast<uint32_t>(vals.size()), 0, {}};
    t.extra_bytes.resize(vals.size() * 8);
    std::memcpy(t.extra_bytes.data(), vals.data(), vals.size() * 8);
    tags.push_back(std::move(t));
  };
  auto add_ascii = [&](uint16_t id, const std::string& s) {
    std::string z = s;
    z.push_back('\0');
    TiffTag t{id, 2, static_cast<uint32_t>(z.size()), 0, {}};
    if (z.size() <= 4) {
      uint32_t v = 0;
      std::memcpy(&v, z.data(), z.size());
      t.inline_val = v;
    } else {
      t.extra_bytes.assign(z.begin(), z.end());
    }
    tags.push_back(std::move(t));
  };

  add_long(256, w); // ImageWidth
  add_long(257, h); // ImageLength
  if (samples_per_pixel == 3) {
    add_shorts(258, {8, 8, 8}); // BitsPerSample
  } else {
    add_short(258, bits_per_sample);
  }
  add_short(259, 1); // Compression = Uncompressed
  add_short(262, photometric);
  add_long(273, 0); // StripOffsets placeholder (patched below)
  add_short(277, samples_per_pixel);
  add_long(278, h); // RowsPerStrip (single strip)
  add_long(279, static_cast<uint32_t>(pixel_data.size())); // StripByteCounts
  if (samples_per_pixel == 3) {
    add_shorts(339, {1, 1, 1});
  } else {
    add_short(339, sample_format);
  }

  // OGC GeoTIFF Tags
  const double step = static_cast<double>(grid.grid_step);
  const double top_y = grid.origin_y + static_cast<double>(h) * step;
  add_doubles(33550, {step, step, 0.0}); // ModelPixelScaleTag
  add_doubles(33922, {0.0, 0.0, 0.0, grid.origin_x, top_y, 0.0}); // ModelTiepointTag

  const uint16_t epsg = parse_epsg_from_wkt(grid.crs_wkt);
  const std::string geo_ascii = (grid.crs_wkt.empty() ? "ComparaNori Local Projected DEM" : grid.crs_wkt) + "|";
  const bool is_geographic = (grid.crs_wkt.find("GEOGCS") != std::string::npos &&
                              grid.crs_wkt.find("PROJCS") == std::string::npos);

  std::vector<uint16_t> geokeys;
  // Header: KeyDirectoryVersion=1, KeyRevision=1, MinorRevision=0, NumberOfKeys
  const uint16_t num_keys = static_cast<uint16_t>(epsg != 0 ? 4 : 3);
  geokeys.insert(geokeys.end(), {1, 1, 0, num_keys});
  // GTModelTypeGeoKey (1024): 1 = Projected, 2 = Geographic
  geokeys.insert(geokeys.end(), {1024, 0, 1, static_cast<uint16_t>(is_geographic ? 2 : 1)});
  // GTRasterTypeGeoKey (1025): 1 = PixelIsArea
  geokeys.insert(geokeys.end(), {1025, 0, 1, 1});
  // GTCitationGeoKey (1026): stored in GeoAsciiParamsTag (34737)
  geokeys.insert(geokeys.end(), {1026, 34737, static_cast<uint16_t>(geo_ascii.size()), 0});
  if (epsg != 0) {
    // ProjectedCSTypeGeoKey (3072) or GeographicTypeGeoKey (2048)
    geokeys.insert(geokeys.end(), {static_cast<uint16_t>(is_geographic ? 2048 : 3072), 0, 1, epsg});
  }
  add_shorts(34735, geokeys);
  add_ascii(34737, geo_ascii);

  if (!export_hillshade_rgb) {
    char nd_buf[32]{};
    std::snprintf(nd_buf, sizeof(nd_buf), "%.0f", grid.nodata_value);
    add_ascii(42113, nd_buf); // GDAL_NODATA
  }

  std::sort(tags.begin(), tags.end(), [](const TiffTag& a, const TiffTag& b) {
    return a.id < b.id;
  });

  // Layout: [8B TIFF header] [IFD: 2B count + 12*N entries + 4B nextIFD] [Extra tag values] [Pixel strip]
  const uint32_t ifd_offset = 8;
  const uint32_t ifd_size = 2u + static_cast<uint32_t>(tags.size()) * 12u + 4u;
  uint32_t extra_cursor = ifd_offset + ifd_size;
  if (extra_cursor & 1u) ++extra_cursor;

  std::vector<uint32_t> tag_offsets(tags.size(), 0u);
  for (size_t i = 0; i < tags.size(); ++i) {
    if (!tags[i].extra_bytes.empty()) {
      tag_offsets[i] = extra_cursor;
      extra_cursor += static_cast<uint32_t>(tags[i].extra_bytes.size());
      if (extra_cursor & 1u) ++extra_cursor;
    }
  }
  const uint32_t strip_offset = (extra_cursor + 3u) & ~3u;

  for (auto& t : tags) {
    if (t.id == 273) t.inline_val = strip_offset;
  }

  std::vector<uint8_t> out(strip_offset, 0u);
  out[0] = 'I'; out[1] = 'I';
  const uint16_t magic = 42;
  std::memcpy(out.data() + 2, &magic, 2);
  std::memcpy(out.data() + 4, &ifd_offset, 4);

  const uint16_t ntags = static_cast<uint16_t>(tags.size());
  std::memcpy(out.data() + ifd_offset, &ntags, 2);
  for (size_t i = 0; i < tags.size(); ++i) {
    uint8_t* ent = out.data() + ifd_offset + 2u + i * 12u;
    std::memcpy(ent + 0, &tags[i].id, 2);
    std::memcpy(ent + 2, &tags[i].type, 2);
    std::memcpy(ent + 4, &tags[i].count, 4);
    const uint32_t val_or_off = tags[i].extra_bytes.empty() ? tags[i].inline_val : tag_offsets[i];
    std::memcpy(ent + 8, &val_or_off, 4);
    if (!tags[i].extra_bytes.empty()) {
      std::memcpy(out.data() + tag_offsets[i], tags[i].extra_bytes.data(), tags[i].extra_bytes.size());
    }
  }

  // The raster is encoded in memory (bounded by the grid): cancel checks before touching disk and
  // before the final rename.
  report_progress(progress, 0.0f, "Writing GeoTIFF");
  if (cancel && cancel->is_cancelled()) {
    if (err) *err = kWriteCancelled;
    return false;
  }
  StagedFile staged(path);
  std::ofstream ofs(staged.temp_path(), std::ios::binary | std::ios::trunc);
  if (!ofs) {
    if (err) *err = "Failed to open GeoTIFF output file: " + path;
    return false;
  }
  ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
  ofs.write(reinterpret_cast<const char*>(pixel_data.data()), static_cast<std::streamsize>(pixel_data.size()));
  ofs.close();
  if (!ofs) {
    if (err) *err = "Failed while writing GeoTIFF: " + path;
    return false;
  }
  if (cancel && cancel->is_cancelled()) {
    if (err) *err = kWriteCancelled;
    return false;
  }
  if (!staged.commit(err)) return false;
  report_progress(progress, 1.0f, "Writing GeoTIFF");
  return true;
}

GeoTiffInfo read_geotiff_info(const std::string& path) {
  GeoTiffInfo info;
  MappedFile mf;
  std::string err;
  if (!mf.open(path, &err)) {
    info.error = err;
    return info;
  }
  if (mf.size() < 16 || mf.data()[0] != 'I' || mf.data()[1] != 'I') {
    info.error = "Not a valid little-endian TIFF/GeoTIFF file: " + path;
    return info;
  }
  uint16_t magic = 0;
  uint32_t ifd_off = 0;
  std::memcpy(&magic, mf.data() + 2, 2);
  std::memcpy(&ifd_off, mf.data() + 4, 4);
  if (magic != 42 || uint64_t{ifd_off} + 2 > mf.size()) {
    info.error = "Invalid TIFF magic/IFD offset";
    return info;
  }

  uint16_t ntags = 0;
  std::memcpy(&ntags, mf.data() + ifd_off, 2);
  uint32_t strip_off = 0, strip_bytes = 0;

  for (uint16_t i = 0; i < ntags; ++i) {
    const size_t eoff = static_cast<size_t>(ifd_off) + 2u + static_cast<size_t>(i) * 12u;
    if (eoff + 12 > mf.size()) break;
    uint16_t id = 0, type = 0;
    uint32_t count = 0, val = 0;
    std::memcpy(&id, mf.data() + eoff + 0, 2);
    std::memcpy(&type, mf.data() + eoff + 2, 2);
    std::memcpy(&count, mf.data() + eoff + 4, 4);
    std::memcpy(&val, mf.data() + eoff + 8, 4);

    if (id == 256) info.width = val;
    else if (id == 257) info.height = val;
    else if (id == 258) info.bits_per_sample = (count == 1) ? static_cast<uint16_t>(val & 0xFFFFu) : 8;
    else if (id == 273) strip_off = val;
    else if (id == 277) info.samples_per_pixel = static_cast<uint16_t>(val & 0xFFFFu);
    else if (id == 279) strip_bytes = val;
    else if (id == 339) info.sample_format = (count == 1) ? static_cast<uint16_t>(val & 0xFFFFu) : 1;
    else if (id == 33550 && type == 12 && count >= 2 && uint64_t{val} + uint64_t{count} * 8 <= mf.size()) {
      std::memcpy(&info.pixel_scale_x, mf.data() + val, 8);
      std::memcpy(&info.pixel_scale_y, mf.data() + val + 8, 8);
    } else if (id == 33922 && type == 12 && count >= 6 && uint64_t{val} + uint64_t{count} * 8 <= mf.size()) {
      std::memcpy(&info.tiepoint_x, mf.data() + val + 24, 8);
      std::memcpy(&info.tiepoint_y, mf.data() + val + 32, 8);
    } else if (id == 34735 && type == 3 && count >= 4 && uint64_t{val} + uint64_t{count} * 2 <= mf.size()) {
      std::vector<uint16_t> gk(count);
      std::memcpy(gk.data(), mf.data() + val, count * 2);
      const uint16_t nkeys = gk[3];
      for (uint16_t k = 0; k < nkeys && (4u + k * 4u + 3u) < count; ++k) {
        const uint16_t kid = gk[4 + k * 4];
        const uint16_t tloc = gk[4 + k * 4 + 1];
        const uint16_t voff = gk[4 + k * 4 + 3];
        if ((kid == 3072 || kid == 2048) && tloc == 0) {
          info.projected_epsg = voff;
        }
      }
    } else if (id == 34737 && type == 2 && count > 0) {
      if (count <= 4) {
        info.geo_ascii_params.assign(reinterpret_cast<const char*>(mf.data() + eoff + 8), count);
      } else if (uint64_t{val} + count <= mf.size()) {
        info.geo_ascii_params.assign(reinterpret_cast<const char*>(mf.data() + val), count);
      }
      while (!info.geo_ascii_params.empty() && info.geo_ascii_params.back() == '\0') {
        info.geo_ascii_params.pop_back();
      }
    } else if (id == 42113 && type == 2 && count > 0) {
      if (count <= 4) {
        info.nodata_str.assign(reinterpret_cast<const char*>(mf.data() + eoff + 8), count);
      } else if (uint64_t{val} + count <= mf.size()) {
        info.nodata_str.assign(reinterpret_cast<const char*>(mf.data() + val), count);
      }
      while (!info.nodata_str.empty() && info.nodata_str.back() == '\0') {
        info.nodata_str.pop_back();
      }
    }
  }

  const uint64_t cells = uint64_t{info.width} * info.height;
  const bool strip_ok = strip_off > 0 && uint64_t{strip_off} + strip_bytes <= mf.size();
  if (info.samples_per_pixel == 1 && info.sample_format == 3 && strip_ok) {
    if (info.bits_per_sample == 32 && strip_bytes == cells * 4u) {
      info.float_pixels.resize(static_cast<size_t>(cells));
      std::memcpy(info.float_pixels.data(), mf.data() + strip_off, strip_bytes);
    } else if (info.bits_per_sample == 64 && strip_bytes == cells * 8u) {
      info.double_pixels.resize(static_cast<size_t>(cells));
      std::memcpy(info.double_pixels.data(), mf.data() + strip_off, strip_bytes);
    }
  }

  info.ok = (info.width > 0 && info.height > 0);
  return info;
}

// =============================================================================
// 7.4 2.5D Volume Calculation (Cut / Fill / Net)
// =============================================================================

Volume2d5Result compute_volume_2d5(
    const PointCloud* ground_cloud,
    const PointCloud& ceil_cloud,
    const Volume2d5Params& params,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  Volume2d5Result res;

  if (ceil_cloud.empty()) {
    res.error = "Ceil / Compare cloud is empty";
    return res;
  }
  if (!params.use_constant_plane && (!ground_cloud || ground_cloud->empty())) {
    res.error = "Ground / Reference cloud is empty (or enable constant reference plane)";
    return res;
  }

  const AABB3d cb = ceil_cloud.global_bounds();
  double min_x = cb.min_x, max_x = cb.max_x;
  double min_y = cb.min_y, max_y = cb.max_y;

  if (!params.use_constant_plane && ground_cloud) {
    const AABB3d gb = ground_cloud->global_bounds();
    // Use overlapping XY bounding box for accurate comparison
    min_x = std::max(min_x, gb.min_x);
    max_x = std::min(max_x, gb.max_x);
    min_y = std::max(min_y, gb.min_y);
    max_y = std::min(max_y, gb.max_y);
    if (max_x <= min_x || max_y <= min_y) {
      res.error = "Ground and Ceil clouds have zero overlapping XY extent";
      return res;
    }
  }

  float step = std::max(params.grid_step, 1e-4f);
  const double span_x = std::max(max_x - min_x, static_cast<double>(step));
  const double span_y = std::max(max_y - min_y, static_cast<double>(step));
  constexpr double kMaxCells = 16'000'000.0;
  const double est = (span_x / step + 1.0) * (span_y / step + 1.0);
  if (est > kMaxCells) {
    step = static_cast<float>(step * std::sqrt(est / kMaxCells));
  }

  const uint32_t w = static_cast<uint32_t>(std::floor(span_x / step)) + 1u;
  const uint32_t h = static_cast<uint32_t>(std::floor(span_y / step)) + 1u;
  const size_t total = static_cast<size_t>(w) * h;
  const double inv_step = 1.0 / static_cast<double>(step);
  const float nd = -9999.0f;

  auto rasterize_global_z = [&](const PointCloud& c, RasterStat stat) -> RasterGrid {
    RasterGrid g;
    g.width = w;
    g.height = h;
    g.grid_step = step;
    g.origin_x = min_x;
    g.origin_y = min_y;
    g.global_shift = {min_x, min_y, ceil_cloud.global_shift[2]};
    g.height_shift = ceil_cloud.global_shift[2];  // heights are z relative to the ceil cloud's shift
    g.nodata_value = nd;
    g.heights.assign(total, nd);
    g.counts.assign(total, 0u);

    std::vector<double> cmin(total, std::numeric_limits<double>::infinity());
    std::vector<double> cmax(total, -std::numeric_limits<double>::infinity());
    std::vector<double> csum(total, 0.0);

    const double sx = c.global_shift[0];
    const double sy = c.global_shift[1];
    const double sz = c.global_shift[2] - ceil_cloud.global_shift[2];

    for (size_t i = 0; i < c.size(); ++i) {
      if ((i & 0x3FFFFu) == 0 && cancel && cancel->is_cancelled()) return g;
      const double gx = static_cast<double>(c.x[i]) + sx;
      const double gy = static_cast<double>(c.y[i]) + sy;
      if (gx < min_x || gx > max_x || gy < min_y || gy > max_y) continue;
      const uint32_t col = std::min(w - 1u, static_cast<uint32_t>((gx - min_x) * inv_step));
      const uint32_t row = std::min(h - 1u, static_cast<uint32_t>((gy - min_y) * inv_step));
      const size_t idx = static_cast<size_t>(row) * w + col;
      const double z = static_cast<double>(c.z[i]) + sz;
      g.counts[idx]++;
      if (z < cmin[idx]) cmin[idx] = z;
      if (z > cmax[idx]) cmax[idx] = z;
      csum[idx] += z;
    }

    float mn = std::numeric_limits<float>::infinity();
    float mx = -std::numeric_limits<float>::infinity();
    for (size_t idx = 0; idx < total; ++idx) {
      if (g.counts[idx] == 0) continue;
      float val = static_cast<float>(csum[idx] / g.counts[idx]);
      if (stat == RasterStat::Min) val = static_cast<float>(cmin[idx]);
      else if (stat == RasterStat::Max) val = static_cast<float>(cmax[idx]);
      g.heights[idx] = val;
      mn = std::min(mn, val);
      mx = std::max(mx, val);
    }
    g.min_height = std::isfinite(mn) ? mn : 0.0f;
    g.max_height = std::isfinite(mx) ? mx : 0.0f;
    fill_empty_cells(g, params.empty_fill, cancel);
    return g;
  };

  if (progress) progress->report(0.15f, "Volume 2.5D: Rasterizing Ceil cloud...");
  RasterGrid ceil_grid = rasterize_global_z(ceil_cloud, params.ceil_stat);
  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Volume calculation cancelled";
    return res;
  }

  RasterGrid ground_grid;
  const float plane_z_rel = static_cast<float>(params.constant_plane_z - ceil_cloud.global_shift[2]);
  if (!params.use_constant_plane && ground_cloud) {
    if (progress) progress->report(0.45f, "Volume 2.5D: Rasterizing Ground cloud...");
    ground_grid = rasterize_global_z(*ground_cloud, params.ground_stat);
    if (cancel && cancel->is_cancelled()) {
      res.cancelled = true;
      res.error = "Volume calculation cancelled";
      return res;
    }
  }

  if (progress) progress->report(0.75f, "Volume 2.5D: Integrating Cut & Fill volumes...");
  RasterGrid& diff = res.diff_grid;
  diff.width = w;
  diff.height = h;
  diff.grid_step = step;
  diff.origin_x = min_x;
  diff.origin_y = min_y;
  diff.global_shift = ceil_cloud.global_shift;
  diff.height_shift = 0.0;  // H-32: cells are ceil - ground differences, not heights
  diff.crs_wkt = ceil_cloud.crs_wkt;
  diff.nodata_value = nd;
  diff.heights.assign(total, nd);
  diff.counts.assign(total, 0u);

  const double cell_area = static_cast<double>(step) * static_cast<double>(step);
  double cut_vol = 0.0;
  double fill_vol = 0.0;
  double diff_sum = 0.0;
  double min_d = std::numeric_limits<double>::infinity();
  double max_d = -std::numeric_limits<double>::infinity();
  size_t valid = 0;

  for (size_t i = 0; i < total; ++i) {
    const float zc = ceil_grid.heights[i];
    if (!is_valid_cell(zc, nd)) continue;
    const float zg = params.use_constant_plane ? plane_z_rel : ground_grid.heights[i];
    if (!params.use_constant_plane && !is_valid_cell(zg, nd)) continue;

    const double dh = static_cast<double>(zc) - static_cast<double>(zg);
    diff.heights[i] = static_cast<float>(dh);
    diff.counts[i] = 1u;
    if (dh >= 0.0) fill_vol += dh * cell_area;
    else cut_vol += (-dh) * cell_area;
    diff_sum += dh;
    min_d = std::min(min_d, dh);
    max_d = std::max(max_d, dh);
    ++valid;
  }

  if (valid == 0) {
    res.error = "No matching valid cells found between Ground and Ceil surfaces";
    return res;
  }

  res.cut_volume = cut_vol;
  res.fill_volume = fill_vol;
  res.net_volume = fill_vol - cut_vol;
  res.matched_area = static_cast<double>(valid) * cell_area;
  res.grid_width = w;
  res.grid_height = h;
  res.valid_cells = valid;
  res.min_diff = min_d;
  res.max_diff = max_d;
  res.mean_diff = diff_sum / static_cast<double>(valid);

  diff.min_height = static_cast<float>(min_d);
  diff.max_height = static_cast<float>(max_d);
  diff.valid_cells = valid;

  std::ostringstream rep;
  const std::string& unit = params.unit;
  rep << std::fixed << std::setprecision(4);
  rep << "=== ComparaNori 2.5D Volume Report ===\n";
  rep << "Grid: " << w << " x " << h << " cells (step = " << step << " " << unit << ")\n";
  rep << "Matched Cells: " << valid << " / " << total << " (" << (100.0 * valid / total) << "%)\n";
  rep << "Matched Surface Area: " << res.matched_area << " " << unit << "^2\n";
  rep << "Added Volume (Fill):  +" << res.fill_volume << " " << unit << "^3\n";
  rep << "Removed Volume (Cut): -" << res.cut_volume << " " << unit << "^3\n";
  rep << "Net Volume (Fill-Cut): " << res.net_volume << " " << unit << "^3\n";
  rep << "Height Diff Range: [" << res.min_diff << ", " << res.max_diff << "] " << unit << " (Mean = " << res.mean_diff << " " << unit << ")\n";
  res.report = rep.str();

  const double abs_max = std::max({std::fabs(min_d), std::fabs(max_d), 1e-6});
  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Volume calculation cancelled";
    return res;
  }
  if (progress && (params.generate_diff_cloud || params.generate_diff_mesh)) {
    progress->report(0.90f, "Volume 2.5D: Building difference cloud / mesh...");
  }

  if (params.generate_diff_cloud) {
    PointCloud dc;
    dc.name = ceil_cloud.name + "_VolumeDiff";
    dc.crs_wkt = ceil_cloud.crs_wkt;
    dc.las_meta.crs_vlrs = ceil_cloud.las_meta.crs_vlrs;
    dc.global_shift = ceil_cloud.global_shift;
    dc.resize_xyz_uninitialized(valid);
    dc.enable_rgb_uninitialized(valid);
    auto& sf_d = dc.add_scalar_field("HeightDiff", valid);

    size_t k = 0;
    for (uint32_t r = 0; r < h; ++r) {
      const float ly = static_cast<float>(min_y + (static_cast<double>(r) + 0.5) * step - dc.global_shift[1]);
      for (uint32_t c = 0; c < w; ++c) {
        const size_t idx = static_cast<size_t>(r) * w + c;
        if (diff.counts[idx] == 0) continue;
        const float dh = diff.heights[idx];
        dc.x[k] = static_cast<float>(min_x + (static_cast<double>(c) + 0.5) * step - dc.global_shift[0]);
        dc.y[k] = ly;
        dc.z[k] = ceil_grid.heights[idx];
        sf_d.values[k] = dh;

        // Diverging color ramp: Blue (Cut < 0) -> White (0) -> Red/Orange (Fill > 0)
        const double t = std::clamp(static_cast<double>(dh) / abs_max, -1.0, 1.0);
        if (t >= 0.0) {
          dc.r[k] = 245;
          dc.g[k] = static_cast<uint8_t>(std::round(240.0 * (1.0 - 0.72 * t)));
          dc.b[k] = static_cast<uint8_t>(std::round(240.0 * (1.0 - 0.90 * t)));
        } else {
          const double nt = -t;
          dc.r[k] = static_cast<uint8_t>(std::round(240.0 * (1.0 - 0.85 * nt)));
          dc.g[k] = static_cast<uint8_t>(std::round(240.0 * (1.0 - 0.45 * nt)));
          dc.b[k] = 245;
        }
        ++k;
      }
    }
    sf_d.recompute_stats();
    dc.recompute_bounds();
    res.diff_cloud = std::move(dc);
    res.has_diff_cloud = true;
  }

  if (params.generate_diff_mesh) {
    TriangleMesh dm;
    dm.name = ceil_cloud.name + "_VolumeDiff_Mesh";
    dm.global_shift = ceil_cloud.global_shift;
    dm.resize_vertices(valid);
    dm.enable_rgb(valid);
    ScalarField sf_d;
    sf_d.name = "HeightDiff";
    sf_d.values.resize_uninitialized(valid);
    std::vector<int32_t> cell_to_v(total, -1);

    uint32_t vi = 0;
    for (uint32_t r = 0; r < h; ++r) {
      const float ly = static_cast<float>(min_y + (static_cast<double>(r) + 0.5) * step - dm.global_shift[1]);
      for (uint32_t c = 0; c < w; ++c) {
        const size_t idx = static_cast<size_t>(r) * w + c;
        if (diff.counts[idx] == 0) continue;
        cell_to_v[idx] = static_cast<int32_t>(vi);
        const float dh = diff.heights[idx];
        dm.vx[vi] = static_cast<float>(min_x + (static_cast<double>(c) + 0.5) * step - dm.global_shift[0]);
        dm.vy[vi] = ly;
        dm.vz[vi] = ceil_grid.heights[idx];
        sf_d.values[vi] = dh;
        const double t = std::clamp(static_cast<double>(dh) / abs_max, -1.0, 1.0);
        if (t >= 0.0) {
          dm.vr[vi] = 245;
          dm.vg[vi] = static_cast<uint8_t>(std::round(240.0 * (1.0 - 0.72 * t)));
          dm.vb[vi] = static_cast<uint8_t>(std::round(240.0 * (1.0 - 0.90 * t)));
        } else {
          const double nt = -t;
          dm.vr[vi] = static_cast<uint8_t>(std::round(240.0 * (1.0 - 0.85 * nt)));
          dm.vg[vi] = static_cast<uint8_t>(std::round(240.0 * (1.0 - 0.45 * nt)));
          dm.vb[vi] = 245;
        }
        ++vi;
      }
    }
    sf_d.recompute_stats();
    dm.scalar_fields.push_back(std::move(sf_d));

    for (uint32_t r = 0; r + 1 < h; ++r) {
      for (uint32_t c = 0; c + 1 < w; ++c) {
        const size_t i00 = static_cast<size_t>(r) * w + c;
        const int32_t v00 = cell_to_v[i00];
        const int32_t v10 = cell_to_v[i00 + 1];
        const int32_t v01 = cell_to_v[i00 + w];
        const int32_t v11 = cell_to_v[i00 + w + 1];
        if (v00 >= 0 && v10 >= 0 && v11 >= 0 && v01 >= 0) {
          dm.indices.push_back(static_cast<uint32_t>(v00));
          dm.indices.push_back(static_cast<uint32_t>(v10));
          dm.indices.push_back(static_cast<uint32_t>(v11));
          dm.indices.push_back(static_cast<uint32_t>(v00));
          dm.indices.push_back(static_cast<uint32_t>(v11));
          dm.indices.push_back(static_cast<uint32_t>(v01));
        }
      }
    }
    dm.recompute_bounds();
    dm.compute_normals_and_pseudonormals();
    res.diff_mesh = std::move(dm);
    res.has_diff_mesh = true;
  }

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Volume calculation cancelled";
    return res;
  }
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

} // namespace cnori
