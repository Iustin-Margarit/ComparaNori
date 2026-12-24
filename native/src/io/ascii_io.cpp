#include "cnori/file_io.hpp"
#include "cnori/io.hpp"
#include "cnori/line_scan.hpp"
#include "cnori/platform.hpp"
#include "scalar_columns.hpp"

#include <fast_float/fast_float.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <vector>

namespace cnori {

namespace {

enum class ColRole { Ignore, Label, X, Y, Z, R, G, B, Nx, Ny, Nz, Intensity, Scalar };

struct ColSpec {
  ColRole role = ColRole::Ignore;
  std::string name;
};

std::string to_lower_str(std::string_view sv) {
  std::string out(sv.size(), '\0');
  for (size_t i = 0; i < sv.size(); ++i) {
    out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
  }
  return out;
}

std::string_view trim_sv(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r')) sv.remove_prefix(1);
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r')) sv.remove_suffix(1);
  return sv;
}

void split_tokens(std::string_view line, char delim, std::vector<std::string_view>& out) {
  out.clear();
  const char* p = line.data();
  const char* end = p + line.size();
  if (delim == ' ' || delim == 0) {
    while (p < end) {
      while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
      if (p >= end) break;
      const char* start = p;
      while (p < end && *p != ' ' && *p != '\t' && *p != '\r') ++p;
      out.emplace_back(start, static_cast<size_t>(p - start));
    }
  } else {
    while (p <= end) {
      const char* start = p;
      while (p < end && *p != delim && *p != '\r') ++p;
      out.push_back(trim_sv(std::string_view(start, static_cast<size_t>(p - start))));
      if (p >= end) break;
      ++p; // skip delim
    }
  }
}

bool is_number_sv(std::string_view sv, double& out) noexcept {
  sv = trim_sv(sv);
  if (sv.empty()) return false;
  auto res = fast_float::from_chars(sv.data(), sv.data() + sv.size(), out);
  return res.ec == std::errc{} && res.ptr == sv.data() + sv.size();
}

char detect_delimiter(std::string_view line) noexcept {
  if (line.find(',') != std::string_view::npos) return ',';
  if (line.find(';') != std::string_view::npos) return ';';
  if (line.find('\t') != std::string_view::npos) return '\t';
  return ' ';
}

} // namespace

LoadResult load_ascii(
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

  PointCloud cloud;
  cloud.name = utf8_stem(path);
  cloud.source_path = path;

  if (mf.size() == 0) {
    res.ok = true;
    res.clouds.push_back(std::move(cloud));
    res.elapsed_ms = (now_seconds() - t_start) * 1000.0;
    return res;
  }

  const uint8_t* base = mf.data();
  const size_t total_size = mf.size();

  // Read first few non-empty lines to auto-detect delimiter, header, and column mapping
  struct SampleLine {
    size_t offset;
    std::string_view text;
  };
  std::vector<SampleLine> samples;
  std::string_view slash_header;  // BL-118: CloudCompare names the columns in a line "//X Y Z ..."
  size_t scan = 0;
  // Skip UTF-8 BOM if present
  if (total_size >= 3 && base[0] == 0xEF && base[1] == 0xBB && base[2] == 0xBF) {
    scan = 3;
  }
  while (scan < total_size && samples.size() < 4) {
    const size_t nl = find_next_newline(base, total_size, scan);
    std::string_view sv(reinterpret_cast<const char*>(base + scan), nl - scan);
    sv = trim_sv(sv);
    if (!sv.empty() && sv[0] != '#' && !(sv.size() >= 2 && sv[0] == '/' && sv[1] == '/')) {
      samples.push_back({scan, sv});
    } else if (samples.empty() && sv.size() > 2 && sv[0] == '/' && sv[1] == '/') {
      slash_header = trim_sv(sv.substr(2));
    }
    scan = (nl < total_size) ? (nl + 1) : total_size;
  }

  if (samples.empty()) {
    res.ok = true;
    res.clouds.push_back(std::move(cloud));
    res.elapsed_ms = (now_seconds() - t_start) * 1000.0;
    return res;
  }

  char delim = opts.ascii_delimiter;
  if (delim == 0) {
    // Prefer delimiter detected on data line (second line if header present, else first)
    delim = detect_delimiter(samples.size() >= 2 ? samples[1].text : samples[0].text);
  }

  std::vector<std::string_view> tok0;
  split_tokens(samples[0].text, delim, tok0);

  size_t data_offset = samples[0].offset;
  std::vector<ColSpec> cols;

  // Detect header row or PTS single-integer point count line
  bool first_is_header = false;
  size_t first_data_sample = 1;  // with a header: the sample line that holds the first point
  if (opts.ascii_skip_lines > 0) {
    size_t skipped = 0;
    size_t p = (total_size >= 3 && base[0] == 0xEF && base[1] == 0xBB && base[2] == 0xBF) ? 3 : 0;
    while (p < total_size && static_cast<int>(skipped) < opts.ascii_skip_lines) {
      const size_t nl = find_next_newline(base, total_size, p);
      p = (nl < total_size) ? (nl + 1) : total_size;
      ++skipped;
    }
    data_offset = p;
  } else if (opts.ascii_skip_lines < 0) {
    // Check if first line is a single integer (Leica .pts header count)
    double dummy = 0.0;
    if (tok0.size() == 1 && is_number_sv(tok0[0], dummy) && samples.size() >= 2) {
      data_offset = samples[1].offset;
    } else {
      // Check if line 0 has alphabetic column headers (e.g., TargetID,X,Y,Z or x y z r g b)
      size_t num_numeric = 0;
      for (auto t : tok0) {
        if (is_number_sv(t, dummy)) ++num_numeric;
      }
      if (num_numeric == 0 && samples.size() >= 2) {
        first_is_header = true;
        data_offset = samples[1].offset;
      }
    }
    // Any comment may start with "//": it is a header only if it names X, Y and Z and has one name
    // per column of the first data line.
    if (!first_is_header && !slash_header.empty()) {
      const size_t data_line = data_offset == samples[0].offset ? 0 : 1;
      std::vector<std::string_view> names, values;
      split_tokens(slash_header, delim, names);
      split_tokens(samples[data_line].text, delim, values);
      const auto has = [&](const char* axis) {
        return std::any_of(names.begin(), names.end(), [&](std::string_view t) { return to_lower_str(t) == axis; });
      };
      if (names.size() == values.size() && has("x") && has("y") && has("z")) {
        first_is_header = true;
        tok0 = names;
        first_data_sample = data_line;
      }
    }
  }

  if (first_is_header) {
    for (auto t : tok0) {
      const std::string low = to_lower_str(t);
      if (low == "x" || low == "coord_x" || low == "easting") cols.push_back({ColRole::X, "x"});
      else if (low == "y" || low == "coord_y" || low == "northing") cols.push_back({ColRole::Y, "y"});
      else if (low == "z" || low == "coord_z" || low == "elevation") cols.push_back({ColRole::Z, "z"});
      else if (low == "r" || low == "red") cols.push_back({ColRole::R, "r"});
      else if (low == "g" || low == "green") cols.push_back({ColRole::G, "g"});
      else if (low == "b" || low == "blue") cols.push_back({ColRole::B, "b"});
      else if (low == "nx" || low == "normal_x") cols.push_back({ColRole::Nx, "nx"});
      else if (low == "ny" || low == "normal_y") cols.push_back({ColRole::Ny, "ny"});
      else if (low == "nz" || low == "normal_z") cols.push_back({ColRole::Nz, "nz"});
      else if (low == "i" || low == "intensity") cols.push_back({ColRole::Intensity, "intensity"});
      else if (low == "id" || low == "label" || low == "targetid" || low == "name" || low == "pct" || low == "point" ||
               low == "pointid" || low == "point_id" || low == "pointname" || low == "point_name" ||
               low == "target" || low == "target_id" || low == "station") {
        cols.push_back({ColRole::Label, std::string(t)});
      } else {
        cols.push_back({ColRole::Scalar, std::string(t)});
      }
    }
    // 11.0 review U-04: a column whose first value is text (P1, T07, ...) is a point name, not a
    // number: the first such column becomes the label, any other is ignored, whatever its header.
    if (samples.size() > first_data_sample) {
      std::vector<std::string_view> dtoks;
      split_tokens(samples[first_data_sample].text, delim, dtoks);
      bool have_label = false;
      for (const auto& c : cols) have_label = have_label || c.role == ColRole::Label;
      for (size_t i = 0; i < cols.size() && i < dtoks.size(); ++i) {
        double v = 0.0;
        if (cols[i].role != ColRole::Scalar || is_number_sv(dtoks[i], v)) continue;
        cols[i].role = have_label ? ColRole::Ignore : ColRole::Label;
        have_label = true;
      }
    }
  } else {
    // Infer column roles from first data line
    const size_t first_nl = find_next_newline(base, total_size, data_offset);
    std::string_view first_data = trim_sv(std::string_view(reinterpret_cast<const char*>(base + data_offset), first_nl - data_offset));
    std::vector<std::string_view> dtoks;
    split_tokens(first_data, delim, dtoks);

    double dummy = 0.0;
    size_t start_num = 0;
    if (dtoks.size() >= 4 && !is_number_sv(dtoks[0], dummy)) {
      cols.push_back({ColRole::Label, "Label"});
      start_num = 1;
    }

    const size_t nnum = dtoks.size() - start_num;
    if (nnum < 3) {
      res.error = "ASCII point cloud requires at least 3 numeric columns (X Y Z): " + path;
      return res;
    }
    cols.push_back({ColRole::X, "x"});
    cols.push_back({ColRole::Y, "y"});
    cols.push_back({ColRole::Z, "z"});
    if (nnum == 4) {
      cols.push_back({ColRole::Intensity, "intensity"});
    } else if (nnum == 6) {
      cols.push_back({ColRole::R, "r"});
      cols.push_back({ColRole::G, "g"});
      cols.push_back({ColRole::B, "b"});
    } else if (nnum == 7) {
      // Standard Leica PTS / PTX layout: X Y Z Intensity R G B
      cols.push_back({ColRole::Intensity, "intensity"});
      cols.push_back({ColRole::R, "r"});
      cols.push_back({ColRole::G, "g"});
      cols.push_back({ColRole::B, "b"});
    } else if (nnum >= 9) {
      cols.push_back({ColRole::R, "r"});
      cols.push_back({ColRole::G, "g"});
      cols.push_back({ColRole::B, "b"});
      cols.push_back({ColRole::Nx, "nx"});
      cols.push_back({ColRole::Ny, "ny"});
      cols.push_back({ColRole::Nz, "nz"});
      for (size_t k = 9; k < nnum; ++k) {
        cols.push_back({ColRole::Scalar, "scalar_" + std::to_string(k - 8)});
      }
    } else {
      for (size_t k = 3; k < nnum; ++k) {
        cols.push_back({ColRole::Scalar, "scalar_" + std::to_string(k - 2)});
      }
    }
  }

  int col_x = -1, col_y = -1, col_z = -1;
  int col_r = -1, col_g = -1, col_b = -1;
  int col_nx = -1, col_ny = -1, col_nz = -1;
  int col_int = -1, col_lbl = -1;
  int col_gps = -1;  // BL-118: "GpsTime" keeps its double precision
  std::vector<int> col_scalars;
  for (int i = 0; i < static_cast<int>(cols.size()); ++i) {
    switch (cols[static_cast<size_t>(i)].role) {
      case ColRole::X: col_x = i; break;
      case ColRole::Y: col_y = i; break;
      case ColRole::Z: col_z = i; break;
      case ColRole::R: col_r = i; break;
      case ColRole::G: col_g = i; break;
      case ColRole::B: col_b = i; break;
      case ColRole::Nx: col_nx = i; break;
      case ColRole::Ny: col_ny = i; break;
      case ColRole::Nz: col_nz = i; break;
      case ColRole::Intensity: col_int = i; break;
      case ColRole::Label: col_lbl = i; break;
      case ColRole::Scalar:
        if (col_gps < 0 && cols[static_cast<size_t>(i)].name == "GpsTime") col_gps = i;
        else col_scalars.push_back(i);
        break;
      case ColRole::Ignore: break;
    }
  }

  if (col_x < 0 || col_y < 0 || col_z < 0) {
    res.error = "Could not identify X, Y, Z columns in ASCII file: " + path;
    return res;
  }

  const bool has_rgb = (col_r >= 0 && col_g >= 0 && col_b >= 0);
  const bool has_normals = (col_nx >= 0 && col_ny >= 0 && col_nz >= 0);
  const bool has_intensity = (col_int >= 0);
  const bool has_labels = (col_lbl >= 0);
  const bool has_gps = (col_gps >= 0);

  // Peek first valid data row for auto Global Shift
  if (opts.auto_global_shift && data_offset < total_size) {
    const size_t first_nl = find_next_newline(base, total_size, data_offset);
    std::string_view first_line = trim_sv(std::string_view(reinterpret_cast<const char*>(base + data_offset), first_nl - data_offset));
    std::vector<std::string_view> ft;
    split_tokens(first_line, delim, ft);
    const size_t need = static_cast<size_t>(std::max({col_x, col_y, col_z}) + 1);
    if (ft.size() >= need) {
      double gx = 0.0, gy = 0.0, gz = 0.0;
      if (is_number_sv(ft[static_cast<size_t>(col_x)], gx) &&
          is_number_sv(ft[static_cast<size_t>(col_y)], gy) &&
          is_number_sv(ft[static_cast<size_t>(col_z)], gz)) {
        cloud.global_shift = compute_auto_global_shift(gx, gy, gz);
      }
    }
  }

  const double sx = cloud.global_shift[0];
  const double sy = cloud.global_shift[1];
  const double sz = cloud.global_shift[2];

  if (progress) progress->report(0.1f, "Scanning ASCII byte chunks (AVX2)", true);

  // Partition [data_offset, total_size) into balanced newline-aligned byte chunks for parallel parsing
  const size_t data_bytes = total_size - data_offset;
  const uint32_t num_threads = (data_bytes < 256 * 1024) ? 1u : ThreadPool::global().thread_count();
  std::vector<size_t> chunk_bounds(num_threads + 1, total_size);
  chunk_bounds[0] = data_offset;
  for (uint32_t t = 1; t < num_threads; ++t) {
    const size_t approx = data_offset + (data_bytes * t) / num_threads;
    const size_t nl = find_next_newline(base, total_size, approx);
    chunk_bounds[t] = (nl < total_size) ? (nl + 1) : total_size;
  }

  struct ThreadChunk {
    std::vector<float> x, y, z;
    std::vector<uint8_t> r, g, b;
    std::vector<float> nx, ny, nz;
    std::vector<float> intensity;
    std::vector<double> gps;
    std::vector<std::vector<float>> scalars;
    std::vector<std::string> labels;
  };
  std::vector<ThreadChunk> chunks(num_threads);

  ThreadPool::global().parallel_for(
      num_threads,
      1,
      [&](size_t tb, size_t te, uint32_t /*w*/) {
        std::vector<std::string_view> toks;
        toks.reserve(16);
        const size_t min_cols = static_cast<size_t>(std::max({col_x, col_y, col_z}) + 1);

        for (size_t t = tb; t < te; ++t) {
          const size_t b = chunk_bounds[t];
          const size_t e = chunk_bounds[t + 1];
          if (b >= e) continue;

          // AVX2 line count pre-reserves exact chunk capacity (zero reallocs!)
          const size_t est_lines = count_newlines(base + b, e - b) + 1;
          auto& tc = chunks[t];
          tc.x.reserve(est_lines);
          tc.y.reserve(est_lines);
          tc.z.reserve(est_lines);
          if (has_rgb) { tc.r.reserve(est_lines); tc.g.reserve(est_lines); tc.b.reserve(est_lines); }
          if (has_normals) { tc.nx.reserve(est_lines); tc.ny.reserve(est_lines); tc.nz.reserve(est_lines); }
          if (has_intensity) tc.intensity.reserve(est_lines);
          if (has_labels) tc.labels.reserve(est_lines);
          if (has_gps) tc.gps.reserve(est_lines);
          tc.scalars.resize(col_scalars.size());
          for (auto& sv : tc.scalars) sv.reserve(est_lines);

          size_t p = b;
          size_t line_idx = 0;
          while (p < e) {
            if ((line_idx++ & 16383u) == 0 && cancel && cancel->is_cancelled()) return;
            const size_t nl = find_next_newline(base, e, p);
            std::string_view line = trim_sv(std::string_view(reinterpret_cast<const char*>(base + p), nl - p));
            p = (nl < e) ? (nl + 1) : e;
            if (line.empty() || line[0] == '#') continue;

            split_tokens(line, delim, toks);
            if (toks.size() < min_cols) continue;

            double vx = 0.0, vy = 0.0, vz = 0.0;
            if (!is_number_sv(toks[static_cast<size_t>(col_x)], vx) ||
                !is_number_sv(toks[static_cast<size_t>(col_y)], vy) ||
                !is_number_sv(toks[static_cast<size_t>(col_z)], vz)) {
              continue;
            }

            tc.x.push_back(static_cast<float>(vx - sx));
            tc.y.push_back(static_cast<float>(vy - sy));
            tc.z.push_back(static_cast<float>(vz - sz));

            if (has_rgb) {
              double vr = 255.0, vg = 255.0, vb = 255.0;
              if (static_cast<size_t>(col_b) < toks.size()) {
                is_number_sv(toks[static_cast<size_t>(col_r)], vr);
                is_number_sv(toks[static_cast<size_t>(col_g)], vg);
                is_number_sv(toks[static_cast<size_t>(col_b)], vb);
              }
              tc.r.push_back(static_cast<uint8_t>(std::clamp(vr, 0.0, 255.0)));
              tc.g.push_back(static_cast<uint8_t>(std::clamp(vg, 0.0, 255.0)));
              tc.b.push_back(static_cast<uint8_t>(std::clamp(vb, 0.0, 255.0)));
            }
            if (has_normals) {
              double vnx = 0.0, vny = 0.0, vnz = 1.0;
              if (static_cast<size_t>(col_nz) < toks.size()) {
                is_number_sv(toks[static_cast<size_t>(col_nx)], vnx);
                is_number_sv(toks[static_cast<size_t>(col_ny)], vny);
                is_number_sv(toks[static_cast<size_t>(col_nz)], vnz);
              }
              tc.nx.push_back(static_cast<float>(vnx));
              tc.ny.push_back(static_cast<float>(vny));
              tc.nz.push_back(static_cast<float>(vnz));
            }
            if (has_intensity) {
              double vi = 0.0;
              if (static_cast<size_t>(col_int) < toks.size()) is_number_sv(toks[static_cast<size_t>(col_int)], vi);
              tc.intensity.push_back(static_cast<float>(vi));
            }
            if (has_labels) {
              if (static_cast<size_t>(col_lbl) < toks.size()) {
                const std::string_view lbl = toks[static_cast<size_t>(col_lbl)];
                tc.labels.emplace_back(lbl == "-" ? std::string_view{} : lbl);  // "-": no name
              } else {
                tc.labels.emplace_back();
              }
            }
            if (has_gps) {
              double vt = 0.0;
              if (static_cast<size_t>(col_gps) < toks.size()) is_number_sv(toks[static_cast<size_t>(col_gps)], vt);
              tc.gps.push_back(vt);
            }
            for (size_t s = 0; s < col_scalars.size(); ++s) {
              double vs = 0.0;
              const size_t ci = static_cast<size_t>(col_scalars[s]);
              if (ci < toks.size()) is_number_sv(toks[ci], vs);
              tc.scalars[s].push_back(static_cast<float>(vs));
            }
          }
        }
      },
      cancel);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "ASCII load cancelled";
    return res;
  }

  // Merge thread-local chunks into 64-byte aligned SoA PointCloud buffers
  size_t total_pts = 0;
  std::vector<size_t> offsets(num_threads, 0);
  for (uint32_t t = 0; t < num_threads; ++t) {
    offsets[t] = total_pts;
    total_pts += chunks[t].x.size();
  }

  cloud.resize_xyz_uninitialized(total_pts);
  if (has_rgb) cloud.enable_rgb_uninitialized(total_pts);
  if (has_normals) cloud.enable_normals_uninitialized(total_pts);
  if (has_intensity) cloud.enable_intensity_uninitialized(total_pts);
  if (has_labels) cloud.point_labels.resize(total_pts);
  if (has_gps) cloud.gps_time.resize_uninitialized(total_pts);
  for (int ci : col_scalars) {
    cloud.add_scalar_field(cols[static_cast<size_t>(ci)].name, total_pts);
  }

  for (uint32_t t = 0; t < num_threads; ++t) {
    const auto& tc = chunks[t];
    const size_t cnt = tc.x.size();
    if (cnt == 0) continue;
    const size_t off = offsets[t];
    std::memcpy(cloud.x.data() + off, tc.x.data(), cnt * sizeof(float));
    std::memcpy(cloud.y.data() + off, tc.y.data(), cnt * sizeof(float));
    std::memcpy(cloud.z.data() + off, tc.z.data(), cnt * sizeof(float));
    if (has_rgb) {
      std::memcpy(cloud.r.data() + off, tc.r.data(), cnt);
      std::memcpy(cloud.g.data() + off, tc.g.data(), cnt);
      std::memcpy(cloud.b.data() + off, tc.b.data(), cnt);
    }
    if (has_normals) {
      std::memcpy(cloud.nx.data() + off, tc.nx.data(), cnt * sizeof(float));
      std::memcpy(cloud.ny.data() + off, tc.ny.data(), cnt * sizeof(float));
      std::memcpy(cloud.nz.data() + off, tc.nz.data(), cnt * sizeof(float));
    }
    if (has_intensity) {
      std::memcpy(cloud.intensity.data() + off, tc.intensity.data(), cnt * sizeof(float));
    }
    if (has_gps) std::memcpy(cloud.gps_time.data() + off, tc.gps.data(), cnt * sizeof(double));
    if (has_labels) {
      for (size_t k = 0; k < cnt; ++k) cloud.point_labels[off + k] = tc.labels[k];
    }
    for (size_t s = 0; s < col_scalars.size(); ++s) {
      std::memcpy(cloud.scalar_fields[s].values.data() + off, tc.scalars[s].data(), cnt * sizeof(float));
    }
  }

  adopt_las_scalar_fields(cloud);
  cloud.las_meta.gps_time_shift = compute_gps_time_display_shift(cloud);
  cloud.recompute_bounds();
  for (auto& sf : cloud.scalar_fields) sf.recompute_stats();
  if (progress) progress->report(1.0f, "ASCII loaded", true);

  res.ok = true;
  res.clouds.push_back(std::move(cloud));
  res.elapsed_ms = (now_seconds() - t_start) * 1000.0;
  return res;
}

bool save_ascii(const PointCloud& cloud, const std::string& path, char delimiter, std::string* err,
                const CancellationToken* cancel, ProgressReporter* progress) {
  StagedFile staged(path);
  std::ofstream ofs(staged.temp_path(), std::ios::binary | std::ios::trunc);
  if (!ofs) {
    if (err) *err = "Failed to open ASCII file for writing: " + path;
    return false;
  }
  WriteProgress wp(cancel, progress, "Writing ASCII", cloud.size());
  wp.begin();

  const size_t n = cloud.size();
  const bool has_rgb = cloud.has_rgb();
  const bool has_intensity = cloud.has_intensity();
  const bool has_labels = cloud.has_labels();
  const double sx = cloud.global_shift[0];
  const double sy = cloud.global_shift[1];
  const double sz = cloud.global_shift[2];

  // BL-118: named columns need a header line. A cloud without any keeps the plain "X Y Z [I] [R G B]"
  // layout, which every program reads.
  const std::vector<LasColumn> las_cols = las_columns_to_write(cloud, true);
  const std::vector<const ScalarField*> fields = scalar_fields_to_write(cloud);
  if (n > 0 && (has_labels || !las_cols.empty() || !fields.empty())) {
    std::vector<std::string> head;
    if (has_labels) head.emplace_back("TargetID");
    for (const char* c : {"X", "Y", "Z"}) head.emplace_back(c);
    if (has_intensity) head.emplace_back("Intensity");
    if (has_rgb) {
      for (const char* c : {"R", "G", "B"}) head.emplace_back(c);
    }
    for (const LasColumn& c : las_cols) head.emplace_back(c.name);
    ColumnNameRules rules;
    rules.separator = delimiter;
    rules.reserved = {"x", "coord_x", "easting", "y", "coord_y", "northing", "z", "coord_z", "elevation", "r", "red",
                      "g", "green", "b", "blue", "nx", "normal_x", "ny", "normal_y", "nz", "normal_z", "i",
                      "intensity", "id", "label", "targetid", "name", "pct", "point", "pointid", "point_id",
                      "pointname", "point_name", "target", "target_id", "station"};
    for (std::string& name : scalar_column_names(fields, rules, head)) head.push_back(std::move(name));
    // CloudCompare takes the names only from a header that starts with "//". Tables (comma, tab) and
    // named targets keep the plain header other programs expect.
    if (delimiter == ' ' && !has_labels) ofs << "//";
    for (size_t k = 0; k < head.size(); ++k) {
      if (k > 0) ofs << delimiter;
      ofs << head[k];
    }
    ofs << '\n';
  }

  char buf[512];
  for (size_t i = 0; i < n; ++i) {
    if (!wp.keep_going(i)) {
      if (err) *err = kWriteCancelled;
      return false;
    }
    const double gx = static_cast<double>(cloud.x[i]) + sx;
    const double gy = static_cast<double>(cloud.y[i]) + sy;
    const double gz = static_cast<double>(cloud.z[i]) + sz;
    if (has_labels) {
      // A separator inside a name would move every column after it.
      std::string label = cloud.point_labels[i];
      if (label.empty() && delimiter == ' ') label = "-";
      std::replace(label.begin(), label.end(), delimiter, '_');
      ofs << label << delimiter;
    }
    int len = std::snprintf(buf, sizeof(buf), "%.6f%c%.6f%c%.6f", gx, delimiter, gy, delimiter, gz);
    ofs.write(buf, len);
    if (has_intensity) {
      len = std::snprintf(buf, sizeof(buf), "%c%.6f", delimiter, cloud.intensity[i]);
      ofs.write(buf, len);
    }
    if (has_rgb) {
      len = std::snprintf(buf, sizeof(buf), "%c%u%c%u%c%u", delimiter, cloud.r[i], delimiter, cloud.g[i], delimiter, cloud.b[i]);
      ofs.write(buf, len);
    }
    for (const LasColumn& c : las_cols) {
      ofs.put(delimiter);
      len = las_column_text(cloud, c, i, buf);
      ofs.write(buf, len);
    }
    for (const ScalarField* sf : fields) {
      ofs.put(delimiter);
      len = float_text(sf->values[i], buf, sizeof(buf));
      ofs.write(buf, len);
    }
    ofs.put('\n');
  }
  ofs.close();
  if (!ofs) {
    if (err) *err = "Failed while writing ASCII: " + path;
    return false;
  }
  return wp.commit(staged, err);
}

} // namespace cnori
