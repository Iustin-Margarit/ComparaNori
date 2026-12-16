#include "cnori/file_io.hpp"
#include "cnori/io.hpp"
#include "cnori/line_scan.hpp"
#include "cnori/platform.hpp"
#include "cnori/sensor_pose.hpp"
#include "cnori/simd_kernels.hpp"

#include <fast_float/fast_float.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string_view>
#include <vector>

namespace cnori {

namespace {

inline const char* skip_ws_inline(const char* p, const char* end) noexcept {
  while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
  return p;
}

inline bool read_f64(const char*& p, const char* end, double& out) noexcept {
  p = skip_ws_inline(p, end);
  if (p >= end) return false;
  auto r = fast_float::from_chars(p, end, out);
  if (r.ec != std::errc{}) return false;
  p = r.ptr;
  return true;
}

inline bool read_u32(const char*& p, const char* end, uint32_t& out) noexcept {
  p = skip_ws_inline(p, end);
  if (p >= end) return false;
  uint64_t val = 0;
  const char* start = p;
  while (p < end && *p >= '0' && *p <= '9') {
    val = val * 10 + static_cast<uint64_t>(*p - '0');
    ++p;
  }
  if (p == start) return false;
  out = static_cast<uint32_t>(val);
  return true;
}

bool read_line_sv(const uint8_t* base, size_t total, size_t& pos, std::string_view& out) noexcept {
  if (pos >= total) return false;
  const size_t nl = find_next_newline(base, total, pos);
  size_t end = nl;
  if (end > pos && base[end - 1] == '\r') --end;
  out = std::string_view(reinterpret_cast<const char*>(base + pos), end - pos);
  pos = (nl < total) ? (nl + 1) : total;
  return true;
}

} // namespace

LoadResult load_ptx(
    const std::string& path,
    const LoadOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t_start = now_seconds();
  LoadResult res;

  MappedFile mf;
  std::string map_err;
  if (!mf.open(path, &map_err)) {
    res.error = map_err;
    return res;
  }
  if (mf.size() == 0) {
    res.error = "Empty PTX file: " + path;
    return res;
  }

  const uint8_t* base = mf.data();
  const size_t total_size = mf.size();
  const std::string base_name = utf8_stem(path);

  size_t pos = 0;
  int scan_index = 0;

  while (pos < total_size) {
    if (cancel && cancel->is_cancelled()) {
      res.cancelled = true;
      res.error = "PTX load cancelled";
      return res;
    }

    // Skip blank lines between scan blocks
    std::string_view line;
    while (pos < total_size) {
      if (!read_line_sv(base, total_size, pos, line)) break;
      const char* p = skip_ws_inline(line.data(), line.data() + line.size());
      if (p < line.data() + line.size()) break;
    }
    if (line.empty()) break;

    // 10-line Leica PTX header:
    // Line 1: cols, Line 2: rows, Lines 3..6: scanner pose (origin + 3 axes), Lines 7..10: 4x4 matrix
    uint32_t cols = 0, rows = 0;
    {
      const char* p = line.data();
      if (!read_u32(p, line.data() + line.size(), cols) || cols == 0) {
        if (scan_index > 0) break; // trailing garbage after valid scan(s)
        res.error = "Invalid PTX header (cols): " + path;
        return res;
      }
    }
    if (!read_line_sv(base, total_size, pos, line)) {
      res.error = "Truncated PTX header (rows): " + path;
      return res;
    }
    {
      const char* p = line.data();
      if (!read_u32(p, line.data() + line.size(), rows) || rows == 0) {
        res.error = "Invalid PTX header (rows): " + path;
        return res;
      }
    }

    SensorMetadata sensor{};
    sensor.has_pose = true;
    sensor.grid_cols = cols;
    sensor.grid_rows = rows;

    // Line 3: scanner origin (tx, ty, tz)
    if (!read_line_sv(base, total_size, pos, line)) { res.error = "Truncated PTX header"; return res; }
    {
      const char* p = line.data();
      const char* pe = p + line.size();
      read_f64(p, pe, sensor.origin[0]);
      read_f64(p, pe, sensor.origin[1]);
      read_f64(p, pe, sensor.origin[2]);
    }

    // Lines 4..6: scanner X, Y, Z axes (skip or keep)
    for (int a = 0; a < 3; ++a) {
      if (!read_line_sv(base, total_size, pos, line)) { res.error = "Truncated PTX header"; return res; }
    }

    // Lines 7..10: 4x4 transformation matrix (stored transposed/row-vector convention in PTX:
    // v' = [x y z 1] * M_ptx, so row-major column-vector matrix is M_ptx^T!)
    double m_ptx[16]{};
    for (int r = 0; r < 4; ++r) {
      if (!read_line_sv(base, total_size, pos, line)) { res.error = "Truncated PTX 4x4 matrix"; return res; }
      const char* p = line.data();
      const char* pe = p + line.size();
      for (int c = 0; c < 4; ++c) {
        read_f64(p, pe, m_ptx[r * 4 + c]);
      }
    }
    // Transpose into standard column-vector row-major 4x4 matrix
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        sensor.transform[static_cast<size_t>(r * 4 + c)] = m_ptx[c * 4 + r];
      }
    }

    const size_t grid_points = static_cast<size_t>(cols) * static_cast<size_t>(rows);
    if (progress) {
      progress->report(0.1f, "Decoding Leica PTX scan #" + std::to_string(scan_index + 1), true);
    }

    // Peek first point line to check 4 columns (x y z i) vs 7 columns (x y z i r g b)
    const size_t data_start = pos;
    bool has_rgb = false;
    {
      size_t peek_pos = data_start;
      std::string_view first_pt;
      if (read_line_sv(base, total_size, peek_pos, first_pt)) {
        const char* p = first_pt.data();
        const char* pe = p + first_pt.size();
        double tmp = 0.0;
        int count_nums = 0;
        while (read_f64(p, pe, tmp)) ++count_nums;
        has_rgb = (count_nums >= 7);
      }
    }

    // Locate the exact byte end of this scan block (`grid_points` lines)
    // Fast scan using AVX2 newline counter in 64 KB blocks until we reach `grid_points` lines
    size_t scan_end = data_start;
    size_t lines_found = 0;
    constexpr size_t kStep = 65536;
    while (scan_end < total_size && lines_found < grid_points) {
      const size_t rem_bytes = total_size - scan_end;
      const size_t chunk_len = std::min(kStep, rem_bytes);
      const size_t nl_in_chunk = count_newlines(base + scan_end, chunk_len);
      if (lines_found + nl_in_chunk < grid_points) {
        lines_found += nl_in_chunk;
        scan_end += chunk_len;
      } else {
        // Step line-by-line for the final partial block
        while (scan_end < total_size && lines_found < grid_points) {
          const size_t nl = find_next_newline(base, total_size, scan_end);
          scan_end = (nl < total_size) ? (nl + 1) : total_size;
          ++lines_found;
        }
        break;
      }
    }
    pos = scan_end;

    // Determine Global Shift (from sensor transform translation if applying transform, else first non-zero point)
    PointCloud cloud;
    cloud.name = (scan_index == 0) ? base_name : (base_name + "_scan" + std::to_string(scan_index + 1));
    cloud.source_path = path;
    cloud.sensor = sensor;

    const auto& tr = sensor.transform;
    const bool apply_tr = opts.apply_ptx_transform;
    if (!apply_tr) {
      // H-11: points stay in the scanner frame, so that frame is the cloud's world: identity pose.
      cloud.sensor.transform = Mat4{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
      cloud.sensor.origin = {0.0, 0.0, 0.0};
    }
    if (opts.auto_global_shift) {
      // H-11: shift from the first real point as it will be stored (world when the pose is
      // applied): files with an identity matrix often hold UTM-sized points, and a shift taken from
      // the matrix alone left them at full magnitude in float32.
      bool found = false;
      size_t q = data_start;
      // H-11 review: no line cap. Structured scans can open with thousands of missing (0 0 0)
      // sky returns; the search stops at the first real point.
      while (q < scan_end && !found) {
        const size_t nl = find_next_newline(base, scan_end, q);
        const char* cur = reinterpret_cast<const char*>(base + q);
        const char* lend = reinterpret_cast<const char*>(base + nl);
        q = (nl < scan_end) ? (nl + 1) : scan_end;
        double px = 0.0, py = 0.0, pz = 0.0;
        if (!read_f64(cur, lend, px) || !read_f64(cur, lend, py) || !read_f64(cur, lend, pz)) continue;
        if (px == 0.0 && py == 0.0 && pz == 0.0) continue;  // missing grid return
        if (apply_tr) pose_apply_point(tr, px, py, pz);
        cloud.global_shift = compute_auto_global_shift(px, py, pz);
        found = true;
      }
      if (!found && apply_tr) cloud.global_shift = compute_auto_global_shift(tr[3], tr[7], tr[11]);
    }

    // Split [data_start, scan_end) across worker threads cleanly at newline boundaries
    const size_t block_bytes = scan_end - data_start;
    const uint32_t num_threads = (block_bytes < 256 * 1024) ? 1u : ThreadPool::global().thread_count();
    std::vector<size_t> t_bounds(num_threads + 1, scan_end);
    t_bounds[0] = data_start;
    for (uint32_t t = 1; t < num_threads; ++t) {
      const size_t approx = data_start + (block_bytes * t) / num_threads;
      const size_t nl = find_next_newline(base, scan_end, approx);
      t_bounds[t] = (nl < scan_end) ? (nl + 1) : scan_end;
    }

    struct PtxChunk {
      std::vector<float> x, y, z, intensity;
      std::vector<uint8_t> r, g, b;
    };
    std::vector<PtxChunk> chunks(num_threads);

    const double sx = cloud.global_shift[0];
    const double sy = cloud.global_shift[1];
    const double sz = cloud.global_shift[2];
    const bool skip_empty = opts.skip_ptx_empty_points;

    ThreadPool::global().parallel_for(
        num_threads,
        1,
        [&](size_t tb, size_t te, uint32_t /*w*/) {
          for (size_t t = tb; t < te; ++t) {
            const size_t b = t_bounds[t];
            const size_t e = t_bounds[t + 1];
            if (b >= e) continue;

            const size_t est = count_newlines(base + b, e - b) + 1;
            auto& ch = chunks[t];
            ch.x.reserve(est);
            ch.y.reserve(est);
            ch.z.reserve(est);
            ch.intensity.reserve(est);
            if (has_rgb) {
              ch.r.reserve(est);
              ch.g.reserve(est);
              ch.b.reserve(est);
            }

            size_t p = b;
            size_t cnt = 0;
            while (p < e) {
              if ((cnt++ & 16383u) == 0 && cancel && cancel->is_cancelled()) return;
              const size_t nl = find_next_newline(base, e, p);
              const char* cur = reinterpret_cast<const char*>(base + p);
              const char* lend = reinterpret_cast<const char*>(base + nl);
              p = (nl < e) ? (nl + 1) : e;

              double px = 0.0, py = 0.0, pz = 0.0, pi = 0.0;
              if (!read_f64(cur, lend, px) ||
                  !read_f64(cur, lend, py) ||
                  !read_f64(cur, lend, pz)) {
                continue;
              }
              read_f64(cur, lend, pi);

              // Leica PTX marks missing grid returns with exact (0, 0, 0)
              if (skip_empty && px == 0.0 && py == 0.0 && pz == 0.0) {
                continue;
              }

              double fx = px, fy = py, fz = pz;
              if (apply_tr) {
                fx = tr[0] * px + tr[1] * py + tr[2] * pz + tr[3];
                fy = tr[4] * px + tr[5] * py + tr[6] * pz + tr[7];
                fz = tr[8] * px + tr[9] * py + tr[10] * pz + tr[11];
              }

              ch.x.push_back(static_cast<float>(fx - sx));
              ch.y.push_back(static_cast<float>(fy - sy));
              ch.z.push_back(static_cast<float>(fz - sz));
              ch.intensity.push_back(static_cast<float>(pi));

              if (has_rgb) {
                uint32_t vr = 255, vg = 255, vb = 255;
                read_u32(cur, lend, vr);
                read_u32(cur, lend, vg);
                read_u32(cur, lend, vb);
                ch.r.push_back(static_cast<uint8_t>(std::min(vr, 255u)));
                ch.g.push_back(static_cast<uint8_t>(std::min(vg, 255u)));
                ch.b.push_back(static_cast<uint8_t>(std::min(vb, 255u)));
              }
            }
          }
        },
        cancel);

    if (cancel && cancel->is_cancelled()) {
      res.cancelled = true;
      res.error = "PTX load cancelled";
      return res;
    }

    size_t valid_pts = 0;
    std::vector<size_t> offs(num_threads, 0);
    for (uint32_t t = 0; t < num_threads; ++t) {
      offs[t] = valid_pts;
      valid_pts += chunks[t].x.size();
    }

    cloud.resize_xyz_uninitialized(valid_pts);
    cloud.enable_intensity_uninitialized(valid_pts);
    if (has_rgb) cloud.enable_rgb_uninitialized(valid_pts);

    for (uint32_t t = 0; t < num_threads; ++t) {
      const auto& ch = chunks[t];
      const size_t n = ch.x.size();
      if (n == 0) continue;
      const size_t off = offs[t];
      std::memcpy(cloud.x.data() + off, ch.x.data(), n * sizeof(float));
      std::memcpy(cloud.y.data() + off, ch.y.data(), n * sizeof(float));
      std::memcpy(cloud.z.data() + off, ch.z.data(), n * sizeof(float));
      std::memcpy(cloud.intensity.data() + off, ch.intensity.data(), n * sizeof(float));
      if (has_rgb) {
        std::memcpy(cloud.r.data() + off, ch.r.data(), n);
        std::memcpy(cloud.g.data() + off, ch.g.data(), n);
        std::memcpy(cloud.b.data() + off, ch.b.data(), n);
      }
    }

    cloud.recompute_bounds();
    res.clouds.push_back(std::move(cloud));
    ++scan_index;
  }

  if (res.clouds.empty()) {
    res.error = "No valid PTX scan blocks found in: " + path;
    return res;
  }

  if (progress) progress->report(1.0f, "PTX loaded", true);
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t_start) * 1000.0;
  return res;
}

bool save_ptx(const PointCloud& cloud, const std::string& path, std::string* err,
              const CancellationToken* cancel, ProgressReporter* progress) {
  StagedFile staged(path);
  std::ofstream ofs(staged.temp_path(), std::ios::binary | std::ios::trunc);
  if (!ofs) {
    if (err) *err = "Failed to open PTX for writing: " + path;
    return false;
  }
  WriteProgress wp(cancel, progress, "Writing PTX", cloud.size());
  wp.begin();

  const size_t n = cloud.size();
  const bool has_rgb = cloud.has_rgb();
  const bool has_int = cloud.has_intensity();
  const double sx = cloud.global_shift[0];
  const double sy = cloud.global_shift[1];
  const double sz = cloud.global_shift[2];

  // H-11: with a rigid pose, points are written scanner-local and the pose is the registration
  // matrix (a re-import applies it once). Otherwise world points with an identity matrix.
  const bool local = cloud.sensor.has_pose && pose_is_rigid(cloud.sensor.transform) &&
                     !pose_is_identity(cloud.sensor.transform);
  const Mat4 identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  const Mat4 tr = local ? cloud.sensor.transform : identity;
  const Mat4 inv = local ? pose_inverse_rigid(tr) : identity;

  // Write valid 10-line PTX header (cols = 1, rows = n for unstructured export)
  ofs << std::setprecision(17);
  ofs << "1\n" << n << "\n";
  // H-11 review: the scanner position is the translation of the matrix actually written, so the
  // header never disagrees with it (non-rigid pose -> identity matrix; a stale sensor.origin).
  ofs << tr[3] << " " << tr[7] << " " << tr[11] << "\n";
  // scanner axes in the world frame: the pose's rotation columns
  for (int a = 0; a < 3; ++a) {
    ofs << tr[static_cast<size_t>(a)] << " " << tr[static_cast<size_t>(4 + a)] << " " << tr[static_cast<size_t>(8 + a)] << "\n";
  }
  // Write transposed 4x4 matrix per PTX spec
  for (int c = 0; c < 4; ++c) {
    ofs << tr[static_cast<size_t>(0 * 4 + c)] << " "
        << tr[static_cast<size_t>(1 * 4 + c)] << " "
        << tr[static_cast<size_t>(2 * 4 + c)] << " "
        << tr[static_cast<size_t>(3 * 4 + c)] << "\n";
  }

  char buf[256];
  for (size_t i = 0; i < n; ++i) {
    if (!wp.keep_going(i)) {
      if (err) *err = kWriteCancelled;
      return false;
    }
    double gx = static_cast<double>(cloud.x[i]) + sx;
    double gy = static_cast<double>(cloud.y[i]) + sy;
    double gz = static_cast<double>(cloud.z[i]) + sz;
    if (local) pose_apply_point(inv, gx, gy, gz);
    const float inten = has_int ? cloud.intensity[i] : 0.5f;
    int len = 0;
    if (has_rgb) {
      len = std::snprintf(buf, sizeof(buf), "%.6f %.6f %.6f %.6f %u %u %u\n",
                          gx, gy, gz, inten, cloud.r[i], cloud.g[i], cloud.b[i]);
    } else {
      len = std::snprintf(buf, sizeof(buf), "%.6f %.6f %.6f %.6f\n",
                          gx, gy, gz, inten);
    }
    ofs.write(buf, len);
  }
  ofs.close();
  if (!ofs) {
    if (err) *err = "Failed while writing PTX: " + path;
    return false;
  }
  return wp.commit(staged, err);
}

} // namespace cnori
