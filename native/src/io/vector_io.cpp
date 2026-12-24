#include "cnori/checked_parse.hpp"
#include "cnori/file_io.hpp"
#include "cnori/geospatial_io.hpp"
#include "cnori/platform.hpp"
#include "cnori/point_cloud.hpp"

#include <fast_float/fast_float.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace cnori {

namespace {

std::string trim_str(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

std::string lower_ext(const std::string& path) {
  std::string ext = utf8_extension(path);
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return ext;
}

double parse_double_safe(const std::string& s, double def = 0.0) noexcept {
  const std::string t = trim_str(s);
  if (t.empty()) return def;
  double v = def;
  auto res = fast_float::from_chars(t.data(), t.data() + t.size(), v);
  return (res.ec == std::errc()) ? v : def;
}

int parse_int_safe(const std::string& s, int def = 0) noexcept {
  const std::string t = trim_str(s);
  if (t.empty()) return def;
  int64_t v = 0;  // H-13: strict, no exceptions; out-of-int-range is malformed
  if (!parse_i64(t, v) || v < INT32_MIN || v > INT32_MAX) return def;
  return static_cast<int>(v);
}

void write_be32(std::vector<uint8_t>& buf, int32_t v) {
  const uint32_t u = static_cast<uint32_t>(v);
  buf.push_back(static_cast<uint8_t>((u >> 24) & 0xFFu));
  buf.push_back(static_cast<uint8_t>((u >> 16) & 0xFFu));
  buf.push_back(static_cast<uint8_t>((u >> 8) & 0xFFu));
  buf.push_back(static_cast<uint8_t>(u & 0xFFu));
}

void write_le32(std::vector<uint8_t>& buf, int32_t v) {
  const uint32_t u = static_cast<uint32_t>(v);
  buf.push_back(static_cast<uint8_t>(u & 0xFFu));
  buf.push_back(static_cast<uint8_t>((u >> 8) & 0xFFu));
  buf.push_back(static_cast<uint8_t>((u >> 16) & 0xFFu));
  buf.push_back(static_cast<uint8_t>((u >> 24) & 0xFFu));
}

void write_le64_f(std::vector<uint8_t>& buf, double d) {
  uint8_t b[8]{};
  std::memcpy(b, &d, 8);
  buf.insert(buf.end(), b, b + 8);
}

int32_t read_be32(const uint8_t* p) noexcept {
  const uint32_t u = (static_cast<uint32_t>(p[0]) << 24) |
                     (static_cast<uint32_t>(p[1]) << 16) |
                     (static_cast<uint32_t>(p[2]) << 8) |
                     static_cast<uint32_t>(p[3]);
  return static_cast<int32_t>(u);
}

int32_t read_le32(const uint8_t* p) noexcept {
  int32_t v = 0;
  std::memcpy(&v, p, 4);
  return v;
}

double read_le64_f(const uint8_t* p) noexcept {
  double v = 0.0;
  std::memcpy(&v, p, 8);
  return v;
}

} // namespace

// =============================================================================
// AutoCAD DXF Polylines / Contours Reader & Writer
// =============================================================================

VectorLoadResult load_dxf_polylines(const std::string& path, const CancellationToken* cancel, ProgressReporter* progress) {
  const double t0 = now_seconds();
  VectorLoadResult res;

  std::error_code size_ec;
  const uint64_t file_bytes = std::filesystem::file_size(utf8_path(path), size_ec);
  StageProgress read_progress(progress, "Reading DXF", size_ec ? 0 : file_bytes);
  read_progress.begin();
  uint64_t line_pairs = 0;
  std::ifstream ifs(utf8_path(path));
  if (!ifs) {
    res.error = "Failed to open DXF file: " + path;
    return res;
  }

  std::string code_line, val_line;
  bool in_entities = false;
  std::string cur_entity;
  Polyline3D cur_poly;
  bool has_cur_poly = false;
  bool in_vertex = false;
  double vx = 0, vy = 0, vz = 0;
  double lx0 = 0, ly0 = 0, lz0 = 0, lx1 = 0, ly1 = 0, lz1 = 0;
  bool has_lw_x = false;
  double lw_x = 0.0;

  auto flush_poly = [&]() {
    if (has_cur_poly && cur_poly.points.size() >= 2) {
      if (cur_poly.name.empty()) {
        cur_poly.name = "Polyline_" + std::to_string(res.polylines.size() + 1);
      }
      res.polylines.push_back(std::move(cur_poly));
    }
    cur_poly = Polyline3D{};
    has_cur_poly = false;
  };

  while (std::getline(ifs, code_line) && std::getline(ifs, val_line)) {
    if ((++line_pairs & 0xFFFFu) == 0) {
      if (cancel && cancel->is_cancelled()) {
        res = VectorLoadResult{};
        res.cancelled = true;
        res.error = "DXF load cancelled";
        return res;
      }
      const auto pos = ifs.tellg();
      if (pos >= 0) read_progress.set(static_cast<uint64_t>(pos));
    }
    const int code = parse_int_safe(code_line, -999);
    const std::string val = trim_str(val_line);

    if (code == 2 && val == "ENTITIES") {
      in_entities = true;
      continue;
    }
    if (code == 0 && val == "ENDSEC") {
      if (cur_entity == "LWPOLYLINE") flush_poly();
      if (cur_entity == "LINE") {
        cur_poly.points = {{lx0, ly0, lz0}, {lx1, ly1, lz1}};
        has_cur_poly = true;
        flush_poly();
      }
      in_entities = false;
      cur_entity.clear();
      continue;
    }
    if (!in_entities) continue;

    if (code == 0) {
      if (cur_entity == "LINE") {
        cur_poly.points = {{lx0, ly0, lz0}, {lx1, ly1, lz1}};
        has_cur_poly = true;
        flush_poly();
      } else if (cur_entity == "LWPOLYLINE") {
        flush_poly();
      } else if (in_vertex) {
        cur_poly.points.push_back({vx, vy, vz});
        in_vertex = false;
      }

      if (val == "POLYLINE") {
        flush_poly();
        cur_entity = "POLYLINE";
        cur_poly = Polyline3D{};
        has_cur_poly = true;
      } else if (val == "VERTEX" && cur_entity == "POLYLINE") {
        in_vertex = true;
        vx = vy = 0.0;
        vz = cur_poly.elevation;
      } else if (val == "SEQEND") {
        flush_poly();
        cur_entity.clear();
      } else if (val == "LWPOLYLINE") {
        cur_entity = "LWPOLYLINE";
        cur_poly = Polyline3D{};
        has_cur_poly = true;
        has_lw_x = false;
      } else if (val == "LINE") {
        cur_entity = "LINE";
        cur_poly = Polyline3D{};
        lx0 = ly0 = lz0 = lx1 = ly1 = lz1 = 0.0;
      } else {
        cur_entity = val;
      }
      continue;
    }

    if (cur_entity == "POLYLINE") {
      if (in_vertex) {
        if (code == 10) vx = parse_double_safe(val);
        else if (code == 20) vy = parse_double_safe(val);
        else if (code == 30) vz = parse_double_safe(val);
      } else {
        if (code == 8) cur_poly.layer = val;
        else if (code == 30 || code == 38) cur_poly.elevation = parse_double_safe(val);
        else if (code == 70) cur_poly.closed = (parse_int_safe(val) & 1) != 0;
      }
    } else if (cur_entity == "LWPOLYLINE") {
      if (code == 8) cur_poly.layer = val;
      else if (code == 38) cur_poly.elevation = parse_double_safe(val);
      else if (code == 70) cur_poly.closed = (parse_int_safe(val) & 1) != 0;
      else if (code == 10) {
        lw_x = parse_double_safe(val);
        has_lw_x = true;
      } else if (code == 20 && has_lw_x) {
        cur_poly.points.push_back({lw_x, parse_double_safe(val), cur_poly.elevation});
        has_lw_x = false;
      }
    } else if (cur_entity == "LINE") {
      if (code == 8) cur_poly.layer = val;
      else if (code == 10) lx0 = parse_double_safe(val);
      else if (code == 20) ly0 = parse_double_safe(val);
      else if (code == 30) lz0 = parse_double_safe(val);
      else if (code == 11) lx1 = parse_double_safe(val);
      else if (code == 21) ly1 = parse_double_safe(val);
      else if (code == 31) lz1 = parse_double_safe(val);
    }
  }

  if (in_vertex) {
    cur_poly.points.push_back({vx, vy, vz});
    flush_poly();
  } else if (has_cur_poly) {
    flush_poly();
  }

  if (cancel && cancel->is_cancelled()) {  // files below one poll window never polled
    res = VectorLoadResult{};
    res.cancelled = true;
    res.error = "DXF load cancelled";
    return res;
  }
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

bool save_dxf_polylines(
    const std::vector<Polyline3D>& polylines,
    const std::string& path,
    std::string* err,
    const CancellationToken* cancel, ProgressReporter* progress) {
  StagedFile staged(path);
  std::ofstream ofs(staged.temp_path(), std::ios::trunc);
  if (!ofs) {
    if (err) *err = "Failed to open DXF output file: " + path;
    return false;
  }
  WriteProgress wp(cancel, progress, "Writing DXF", polylines.size());
  wp.begin();
  size_t written = 0;

  ofs << std::setprecision(12);
  ofs << "0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n0\nENDSEC\n";
  ofs << "0\nSECTION\n2\nENTITIES\n";

  for (const auto& pl : polylines) {
    if ((written++ & 1023u) == 0 && !wp.poll(written)) {
      if (err) *err = kWriteCancelled;
      return false;
    }
    if (pl.points.size() < 2) continue;
    const std::string layer = pl.layer.empty() ? "CONTOURS" : pl.layer;
    // Flag 8 = 3D polyline, Flag 1 = closed
    const int flags = 8 | (pl.closed ? 1 : 0);
    ofs << "0\nPOLYLINE\n8\n" << layer << "\n66\n1\n10\n0.0\n20\n0.0\n30\n"
        << pl.elevation << "\n70\n" << flags << "\n";
    for (const auto& pt : pl.points) {
      ofs << "0\nVERTEX\n8\n" << layer << "\n10\n" << pt[0]
          << "\n20\n" << pt[1] << "\n30\n" << pt[2] << "\n70\n32\n";
    }
    ofs << "0\nSEQEND\n8\n" << layer << "\n";
  }

  ofs << "0\nENDSEC\n0\nEOF\n";
  ofs.close();
  if (!ofs) {
    if (err) *err = "Failed while writing DXF: " + path;
    return false;
  }
  return wp.commit(staged, err);
}

// =============================================================================
// ESRI Shapefile (.shp + .shx + .dbf + .prj) PolyLine / PolyLineZ I/O
// =============================================================================

VectorLoadResult load_shapefile_polylines(const std::string& path, const CancellationToken* cancel, ProgressReporter* progress) {
  const double t0 = now_seconds();
  VectorLoadResult res;

  MappedFile mf;
  std::string err;
  if (!mf.open(path, &err)) {
    res.error = err;
    return res;
  }
  if (mf.size() < 100) {
    res.error = "Shapefile too small (< 100 bytes): " + path;
    return res;
  }
  if (read_be32(mf.data()) != 9994) {
    res.error = "Invalid ESRI Shapefile file code (expected 9994): " + path;
    return res;
  }

  // Read optional sibling .prj WKT file
  std::filesystem::path prj_path = utf8_path(path);
  prj_path.replace_extension(".prj");
  std::error_code prj_ec;
  if (std::filesystem::exists(prj_path, prj_ec)) {
    std::ifstream prj_in(prj_path);  // prj_path is built from utf8_path(path)
    std::ostringstream ss;
    ss << prj_in.rdbuf();
    res.crs_wkt = trim_str(ss.str());
  }

  size_t off = 100;
  StageProgress rec_progress(progress, "Reading Shapefile", mf.size());
  rec_progress.begin();
  size_t records = 0;
  while (off + 8 <= mf.size()) {
    if ((++records & 4095u) == 0) {
      if (cancel && cancel->is_cancelled()) {
        res = VectorLoadResult{};
        res.cancelled = true;
        res.error = "Shapefile load cancelled";
        return res;
      }
      rec_progress.set(off);
    }
    const int32_t rec_num = read_be32(mf.data() + off);
    const int32_t content_words = read_be32(mf.data() + off + 4);
    off += 8;
    const size_t content_bytes = static_cast<size_t>(content_words) * 2u;
    if (content_words <= 0 || off + content_bytes > mf.size()) break;

    const uint8_t* rec = mf.data() + off;
    off += content_bytes;

    if (content_bytes < 4) continue;
    const int32_t stype = read_le32(rec);
    // Support PolyLine (3), Polygon (5), PolyLineZ (13), PolygonZ (15)
    if (stype != 3 && stype != 5 && stype != 13 && stype != 15) continue;
    if (content_bytes < 44) continue;

    const int32_t num_parts = read_le32(rec + 36);
    const int32_t num_points = read_le32(rec + 40);
    if (num_parts <= 0 || num_points <= 0) continue;

    const size_t parts_off = 44;
    const size_t pts_off = parts_off + static_cast<size_t>(num_parts) * 4u;
    const size_t z_off = pts_off + static_cast<size_t>(num_points) * 16u;
    if (z_off > content_bytes) continue;

    const bool has_z = (stype == 13 || stype == 15) &&
                       (z_off + 16u + static_cast<size_t>(num_points) * 8u <= content_bytes);

    std::vector<int32_t> parts(static_cast<size_t>(num_parts));
    for (int32_t k = 0; k < num_parts; ++k) {
      parts[k] = read_le32(rec + parts_off + static_cast<size_t>(k) * 4u);
    }

    for (int32_t k = 0; k < num_parts; ++k) {
      const int32_t p0 = parts[k];
      const int32_t p1 = (k + 1 < num_parts) ? parts[k + 1] : num_points;
      if (p0 < 0 || p1 <= p0 || p1 > num_points) continue;

      Polyline3D pl;
      pl.name = "Feature_" + std::to_string(rec_num) + (num_parts > 1 ? ("_" + std::to_string(k)) : "");
      pl.layer = "SHP";
      pl.closed = (stype == 5 || stype == 15);
      pl.points.reserve(static_cast<size_t>(p1 - p0));

      double sum_z = 0.0;
      for (int32_t pi = p0; pi < p1; ++pi) {
        const double x = read_le64_f(rec + pts_off + static_cast<size_t>(pi) * 16u);
        const double y = read_le64_f(rec + pts_off + static_cast<size_t>(pi) * 16u + 8u);
        const double z = has_z ? read_le64_f(rec + z_off + 16u + static_cast<size_t>(pi) * 8u) : 0.0;
        sum_z += z;
        pl.points.push_back({x, y, z});
      }
      pl.elevation = sum_z / static_cast<double>(pl.points.size());
      res.polylines.push_back(std::move(pl));
    }
  }

  if (cancel && cancel->is_cancelled()) {  // files below one poll window never polled
    res = VectorLoadResult{};
    res.cancelled = true;
    res.error = "Shapefile load cancelled";
    return res;
  }
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

bool save_shapefile_polylines(
    const std::vector<Polyline3D>& polylines,
    const std::string& path,
    const std::string& crs_wkt,
    std::string* err,
    const CancellationToken* cancel, ProgressReporter* progress) {
  WriteProgress wp(cancel, progress, "Writing Shapefile", polylines.size());
  wp.begin();
  double xmin = std::numeric_limits<double>::infinity();
  double ymin = std::numeric_limits<double>::infinity();
  double zmin = std::numeric_limits<double>::infinity();
  double xmax = -std::numeric_limits<double>::infinity();
  double ymax = -std::numeric_limits<double>::infinity();
  double zmax = -std::numeric_limits<double>::infinity();

  std::vector<const Polyline3D*> valid;
  for (const auto& pl : polylines) {
    if (pl.points.size() < 2) continue;
    valid.push_back(&pl);
    for (const auto& pt : pl.points) {
      xmin = std::min(xmin, pt[0]); xmax = std::max(xmax, pt[0]);
      ymin = std::min(ymin, pt[1]); ymax = std::max(ymax, pt[1]);
      zmin = std::min(zmin, pt[2]); zmax = std::max(zmax, pt[2]);
    }
  }
  if (valid.empty()) {
    xmin = ymin = zmin = xmax = ymax = zmax = 0.0;
  }

  auto build_header = [&](int32_t file_words) {
    std::vector<uint8_t> h;
    h.reserve(100);
    write_be32(h, 9994);
    for (int i = 0; i < 5; ++i) write_be32(h, 0);
    write_be32(h, file_words);
    write_le32(h, 1000); // version
    write_le32(h, 13);   // PolyLineZ
    write_le64_f(h, xmin);
    write_le64_f(h, ymin);
    write_le64_f(h, xmax);
    write_le64_f(h, ymax);
    write_le64_f(h, zmin);
    write_le64_f(h, zmax);
    write_le64_f(h, 0.0); // mmin
    write_le64_f(h, 0.0); // mmax
    return h;
  };

  std::vector<uint8_t> shp_body;
  std::vector<uint8_t> shx_body;

  for (size_t i = 0; i < valid.size(); ++i) {
    if ((i & 1023u) == 0 && !wp.poll(i)) {
      if (err) *err = kWriteCancelled;
      return false;
    }
    const Polyline3D& pl = *valid[i];
    std::vector<std::array<double, 3>> pts = pl.points;
    if (pl.closed && pts.size() >= 2 &&
        (pts.front()[0] != pts.back()[0] || pts.front()[1] != pts.back()[1] || pts.front()[2] != pts.back()[2])) {
      pts.push_back(pts.front());
    }

    double bx0 = pts[0][0], bx1 = pts[0][0];
    double by0 = pts[0][1], by1 = pts[0][1];
    double bz0 = pts[0][2], bz1 = pts[0][2];
    for (const auto& pt : pts) {
      bx0 = std::min(bx0, pt[0]); bx1 = std::max(bx1, pt[0]);
      by0 = std::min(by0, pt[1]); by1 = std::max(by1, pt[1]);
      bz0 = std::min(bz0, pt[2]); bz1 = std::max(bz1, pt[2]);
    }

    const int32_t np = static_cast<int32_t>(pts.size());
    // Content bytes = 4(type) + 32(bbox) + 4(numParts) + 4(numPoints) + 4(parts[0]) + 16*np + 16(zrange) + 8*np
    const int32_t content_bytes = 4 + 32 + 4 + 4 + 4 + 16 * np + 16 + 8 * np;
    const int32_t content_words = content_bytes / 2;
    const int32_t rec_offset_words = static_cast<int32_t>((100 + shp_body.size()) / 2);

    write_be32(shx_body, rec_offset_words);
    write_be32(shx_body, content_words);

    write_be32(shp_body, static_cast<int32_t>(i + 1));
    write_be32(shp_body, content_words);
    write_le32(shp_body, 13); // PolyLineZ
    write_le64_f(shp_body, bx0);
    write_le64_f(shp_body, by0);
    write_le64_f(shp_body, bx1);
    write_le64_f(shp_body, by1);
    write_le32(shp_body, 1);  // numParts
    write_le32(shp_body, np); // numPoints
    write_le32(shp_body, 0);  // part 0 start
    for (const auto& pt : pts) {
      write_le64_f(shp_body, pt[0]);
      write_le64_f(shp_body, pt[1]);
    }
    write_le64_f(shp_body, bz0);
    write_le64_f(shp_body, bz1);
    for (const auto& pt : pts) {
      write_le64_f(shp_body, pt[2]);
    }
  }

  // All sidecars are staged and only committed once every one of them was written; before, a
  // failed .dbf / .prj write was silently ignored and the export still reported success.
  const auto sibling = [&](const char* ext) {
    std::filesystem::path q = utf8_path(path);
    q.replace_extension(ext);
    return path_to_utf8(q);
  };
  StagedFile shp_file(sibling(".shp"));
  StagedFile shx_file(sibling(".shx"));
  StagedFile dbf_file(sibling(".dbf"));
  StagedFile prj_file(sibling(".prj"));
  const auto write_all = [&](StagedFile& f, const uint8_t* hdr, size_t hdr_len, const uint8_t* body,
                             size_t body_len) {
    std::ofstream ofs(f.temp_path(), std::ios::binary | std::ios::trunc);
    if (hdr_len > 0) ofs.write(reinterpret_cast<const char*>(hdr), static_cast<std::streamsize>(hdr_len));
    if (body_len > 0) ofs.write(reinterpret_cast<const char*>(body), static_cast<std::streamsize>(body_len));
    ofs.close();
    if (!ofs && err) *err = "Failed to write " + f.final_utf8();
    return static_cast<bool>(ofs);
  };

  // Write .shp
  {
    auto hdr = build_header(static_cast<int32_t>((100 + shp_body.size()) / 2));
    if (!write_all(shp_file, hdr.data(), hdr.size(), shp_body.data(), shp_body.size())) return false;
  }

  // Write .shx
  {
    auto hdr = build_header(static_cast<int32_t>((100 + shx_body.size()) / 2));
    if (!write_all(shx_file, hdr.data(), hdr.size(), shx_body.data(), shx_body.size())) return false;
  }

  // Write dBASE III .dbf with ELEV (N 14.4) and LAYER (C 24)
  {
    std::vector<uint8_t> dbf;
    const uint32_t nrec = static_cast<uint32_t>(valid.size());
    const uint16_t hdr_len = 32 + 2 * 32 + 1;
    const uint16_t rec_len = 1 + 14 + 24;
    dbf.resize(hdr_len, 0u);
    dbf[0] = 0x03; // dBASE III
    dbf[1] = 126;  // 2026 - 1900
    dbf[2] = 12;
    dbf[3] = 3;
    std::memcpy(dbf.data() + 4, &nrec, 4);
    std::memcpy(dbf.data() + 8, &hdr_len, 2);
    std::memcpy(dbf.data() + 10, &rec_len, 2);

    // Field 0: ELEV
    std::memcpy(dbf.data() + 32, "ELEV", 4);
    dbf[32 + 11] = 'N';
    dbf[32 + 16] = 14;
    dbf[32 + 17] = 4;
    // Field 1: LAYER
    std::memcpy(dbf.data() + 64, "LAYER", 5);
    dbf[64 + 11] = 'C';
    dbf[64 + 16] = 24;
    dbf[96] = 0x0D; // Header terminator

    for (const Polyline3D* pl : valid) {
      dbf.push_back(0x20); // not deleted
      char elev_buf[32]{};
      std::snprintf(elev_buf, sizeof(elev_buf), "%14.4f", pl->elevation);
      dbf.insert(dbf.end(), elev_buf, elev_buf + 14);
      std::string lay = pl->layer.substr(0, 24);
      lay.resize(24, ' ');
      dbf.insert(dbf.end(), lay.begin(), lay.end());
    }
    dbf.push_back(0x1A); // EOF

    if (!write_all(dbf_file, nullptr, 0, dbf.data(), dbf.size())) return false;
  }

  // .prj only when a CRS is known; otherwise a .prj left over from an earlier export of the same
  // name would label the new geometry with the old CRS, so it is removed.
  if (!crs_wkt.empty() &&
      !write_all(prj_file, nullptr, 0, reinterpret_cast<const uint8_t*>(crs_wkt.data()), crs_wkt.size())) {
    return false;
  }
  if (wp.cancelled()) {
    if (err) *err = kWriteCancelled;
    return false;
  }

  // The four renames are sequential (BL-029): refuse before the first one if any destination is
  // held open by another program, so a locked .dbf / .prj cannot leave a mixed old/new set.
  for (const StagedFile* f : {&shp_file, &shx_file, &dbf_file, &prj_file}) {
    if (!f->destination_replaceable(err)) return false;
  }
  if (!shp_file.commit(err) || !shx_file.commit(err) || !dbf_file.commit(err)) return false;
  if (!crs_wkt.empty()) {
    if (!prj_file.commit(err)) return false;
  } else {
    std::error_code ec;
    std::filesystem::remove(prj_file.final_path(), ec);
  }
  wp.finish();
  return true;
}

bool save_polylines_csv(
    const std::vector<Polyline3D>& polylines,
    const std::string& path,
    std::string* err,
    const CancellationToken* cancel, ProgressReporter* progress) {
  StagedFile staged(path);
  std::ofstream ofs(staged.temp_path(), std::ios::trunc);
  if (!ofs) {
    if (err) *err = "Failed to open CSV contour output: " + path;
    return false;
  }
  WriteProgress wp(cancel, progress, "Writing CSV", polylines.size());
  wp.begin();
  ofs << std::setprecision(12);
  ofs << "polyline_id,layer,elevation,closed,x,y,z\n";
  for (size_t i = 0; i < polylines.size(); ++i) {
    if ((i & 1023u) == 0 && !wp.poll(i)) {
      if (err) *err = kWriteCancelled;
      return false;
    }
    const auto& pl = polylines[i];
    for (const auto& pt : pl.points) {
      ofs << i << ',' << pl.layer << ',' << pl.elevation << ',' << (pl.closed ? 1 : 0) << ','
          << pt[0] << ',' << pt[1] << ',' << pt[2] << '\n';
    }
  }
  ofs.close();
  if (!ofs) {
    if (err) *err = "Failed while writing CSV: " + path;
    return false;
  }
  return wp.commit(staged, err);
}

PolylineGpuBuffers pack_polylines_for_gpu(const std::vector<Polyline3D>& polylines, const std::array<double, 3>* shift) {
  PolylineGpuBuffers out;
  const auto finite3 = [](const std::array<double, 3>& p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
  };
  for (const auto& pl : polylines) {
    const auto it = std::find_if(pl.points.begin(), pl.points.end(), finite3);
    if (it == pl.points.end()) continue;
    const auto& p = *it;
    // The preferred shift only when the data lies near it, so local float32 keeps its precision.
    if (shift && !needs_global_shift(p[0] - (*shift)[0], p[1] - (*shift)[1], p[2] - (*shift)[2])) {
      out.global_shift = *shift;
    } else {
      out.global_shift = compute_auto_global_shift(p[0], p[1], p[2]);
    }
    break;
  }
  uint64_t total = 0;
  for (const auto& pl : polylines) total += pl.points.size();
  if (total >= std::numeric_limits<uint32_t>::max()) {
    out.error = "Too many polyline vertices for one layer (" + std::to_string(total) + ")";
    return out;
  }
  out.vertices.reserve(static_cast<size_t>(total) * 10);
  out.line_indices.reserve(static_cast<size_t>(total) * 2);
  constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();
  float mn[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
  float mx[3] = {-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()};
  for (const auto& pl : polylines) {
    if (std::find(out.layers.begin(), out.layers.end(), pl.layer) == out.layers.end()) out.layers.push_back(pl.layer);
    const float cr = pl.color[0] / 255.0f, cg = pl.color[1] / 255.0f, cb = pl.color[2] / 255.0f;
    uint32_t first = kNone, prev = kNone;
    bool broken = false;
    uint32_t emitted = 0;
    for (const auto& p : pl.points) {
      if (!finite3(p)) {
        prev = kNone;
        broken = true;
        continue;
      }
      const float l[3] = {static_cast<float>(p[0] - out.global_shift[0]), static_cast<float>(p[1] - out.global_shift[1]),
                          static_cast<float>(p[2] - out.global_shift[2])};
      const uint32_t idx = static_cast<uint32_t>(out.vertices.size() / 10);
      out.vertices.insert(out.vertices.end(), {l[0], l[1], l[2], 0.0f, 0.0f, 1.0f, cr, cg, cb, l[2]});
      for (int a = 0; a < 3; ++a) {
        mn[a] = l[a] < mn[a] ? l[a] : mn[a];
        mx[a] = l[a] > mx[a] ? l[a] : mx[a];
      }
      if (prev != kNone) {
        out.line_indices.push_back(prev);
        out.line_indices.push_back(idx);
      }
      if (first == kNone) first = idx;
      prev = idx;
      ++emitted;
    }
    if (pl.closed && !broken && emitted >= 3) {
      out.line_indices.push_back(prev);
      out.line_indices.push_back(first);
    }
    if (emitted > 0) ++out.polyline_count;
  }
  if (!out.vertices.empty()) {
    out.bounds_valid = true;
    out.bounds_min = {mn[0], mn[1], mn[2]};
    out.bounds_max = {mx[0], mx[1], mx[2]};
  }
  out.ok = true;
  return out;
}

namespace {

constexpr size_t kLineVertexFloats = 10;
constexpr size_t kLineVertexBytes = kLineVertexFloats * sizeof(float);
constexpr size_t kLineEdgeBytes = 2 * sizeof(uint32_t);

std::string line_geometry_header(uint64_t vertices, uint64_t edges) {
  return "ply\nformat binary_little_endian 1.0\ncomment ComparaNori polylines\nelement vertex " + std::to_string(vertices) +
         "\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz"
         "\nproperty float red\nproperty float green\nproperty float blue\nproperty float scalar\nelement edge " +
         std::to_string(edges) + "\nproperty uint vertex1\nproperty uint vertex2\nend_header\n";
}

/// The number after `key` in `header`, or false.
bool header_count(const std::string& header, const std::string& key, uint64_t& out) {
  const size_t at = header.find(key);
  if (at == std::string::npos) return false;
  const size_t from = at + key.size();
  const size_t end = header.find('\n', from);
  int64_t v = 0;
  if (end == std::string::npos || !parse_i64(header.substr(from, end - from), v) || v < 0) return false;
  out = static_cast<uint64_t>(v);
  return true;
}

} // namespace

bool save_line_geometry(std::span<const float> vertices, std::span<const uint32_t> line_indices, const std::string& path,
                        std::string* err, const CancellationToken* cancel, ProgressReporter* progress) {
  const auto fail = [&](const std::string& msg) {
    if (err) *err = msg;
    return false;
  };
  const uint64_t n = vertices.size() / kLineVertexFloats;
  if (vertices.size() % kLineVertexFloats != 0 || line_indices.size() % 2 != 0 || n > std::numeric_limits<uint32_t>::max()) {
    return fail("Polyline geometry has an unexpected size");
  }
  // A file that load_line_geometry would refuse must not be written.
  for (const uint32_t i : line_indices) {
    if (i >= n) return fail("Polyline geometry refers to a missing vertex");
  }
  WriteProgress wp(cancel, progress, "Writing polylines", vertices.size_bytes() + line_indices.size_bytes());
  wp.begin();
  StagedFile staged(path);
  std::ofstream ofs(staged.temp_path(), std::ios::binary);
  if (!ofs) return fail("Failed to open for writing: " + path);
  const std::string header = line_geometry_header(n, line_indices.size() / 2);
  ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
  uint64_t done = 0;
  const auto write = [&](const char* data, size_t bytes) {
    constexpr size_t kChunk = size_t{8} << 20;
    for (size_t off = 0; off < bytes && ofs; off += kChunk) {
      const size_t len = bytes - off < kChunk ? bytes - off : kChunk;
      ofs.write(data + off, static_cast<std::streamsize>(len));
      done += len;
      if (!wp.poll(done)) return false;
    }
    return true;
  };
  if (!write(reinterpret_cast<const char*>(vertices.data()), vertices.size_bytes()) ||
      !write(reinterpret_cast<const char*>(line_indices.data()), line_indices.size_bytes())) {
    return fail(kWriteCancelled);
  }
  ofs.close();
  if (!ofs) return fail("Failed while writing polylines: " + path);
  return wp.commit(staged, err);
}

LineGeometryResult load_line_geometry(const std::string& path, const CancellationToken* cancel, ProgressReporter* progress) {
  LineGeometryResult res;
  const auto fail = [&](const char* why) -> LineGeometryResult& {
    res.geometry = PolylineGpuBuffers{};
    res.error = std::string("Malformed polyline geometry: ") + why;
    return res;
  };
  std::error_code ec;
  const uint64_t file_size = std::filesystem::file_size(utf8_path(path), ec);
  std::ifstream ifs(utf8_path(path), std::ios::binary);
  if (ec || !ifs) {
    res.error = "Cannot open file: " + path;
    return res;
  }
  std::string header(static_cast<size_t>(file_size < 1024 ? file_size : 1024), '\0');
  ifs.read(header.data(), static_cast<std::streamsize>(header.size()));
  const std::string kEnd = "end_header\n";
  const size_t end = header.find(kEnd);
  uint64_t nv = 0, ne = 0;
  if (!ifs || end == std::string::npos) return fail("no PLY header");
  header.resize(end + kEnd.size());
  if (!header_count(header, "\nelement vertex ", nv) || !header_count(header, "\nelement edge ", ne) ||
      header != line_geometry_header(nv, ne)) {
    return fail("unexpected PLY header");
  }
  // Counts first bounded by the file size, so the products below cannot overflow.
  if (nv > file_size || ne > file_size || nv > std::numeric_limits<uint32_t>::max() ||
      header.size() + nv * kLineVertexBytes + ne * kLineEdgeBytes != file_size) {
    return fail("the size does not match its header");
  }
  StageProgress stage(progress, "Reading polylines", nv + ne, 0.0f, 1.0f);
  stage.begin();
  auto& g = res.geometry;
  g.vertices.resize(static_cast<size_t>(nv) * kLineVertexFloats);
  g.line_indices.resize(static_cast<size_t>(ne) * 2);
  ifs.clear();
  ifs.seekg(static_cast<std::streamoff>(header.size()));
  ifs.read(reinterpret_cast<char*>(g.vertices.data()), static_cast<std::streamsize>(nv * kLineVertexBytes));
  ifs.read(reinterpret_cast<char*>(g.line_indices.data()), static_cast<std::streamsize>(ne * kLineEdgeBytes));
  if (!ifs) return fail("truncated");

  const auto stop = [&](uint64_t i) {
    if ((i & 0xFFFFu) != 0) return false;
    stage.set(i);
    return cancel && cancel->is_cancelled();
  };
  for (uint64_t i = 0; i < nv; ++i) {
    if (stop(i)) {
      res.cancelled = true;
      return res;
    }
    const float* p = &g.vertices[static_cast<size_t>(i) * kLineVertexFloats];
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) continue;
    for (size_t a = 0; a < 3; ++a) {
      g.bounds_min[a] = !g.bounds_valid || p[a] < g.bounds_min[a] ? p[a] : g.bounds_min[a];
      g.bounds_max[a] = !g.bounds_valid || p[a] > g.bounds_max[a] ? p[a] : g.bounds_max[a];
    }
    g.bounds_valid = true;
  }
  for (uint64_t i = 0; i < ne; ++i) {
    if (stop(nv + i)) {
      res.cancelled = true;
      return res;
    }
    if (g.line_indices[static_cast<size_t>(i) * 2] >= nv || g.line_indices[static_cast<size_t>(i) * 2 + 1] >= nv) {
      return fail("a line refers to a missing vertex");
    }
  }
  g.ok = true;
  res.ok = true;
  stage.finish();
  return res;
}

VectorLoadResult load_vector_polylines(const std::string& path, const CancellationToken* cancel, ProgressReporter* progress) {
  const std::string ext = lower_ext(path);
  if (ext == ".dxf") return load_dxf_polylines(path, cancel, progress);
  if (ext == ".shp") return load_shapefile_polylines(path, cancel, progress);
  VectorLoadResult res;
  res.error = "Unsupported vector polyline format: " + path;
  return res;
}

bool save_vector_polylines(
    const std::vector<Polyline3D>& polylines,
    const std::string& path,
    const std::string& crs_wkt,
    std::string* err,
    const CancellationToken* cancel, ProgressReporter* progress) {
  const std::string ext = lower_ext(path);
  if (ext == ".dxf") return save_dxf_polylines(polylines, path, err, cancel, progress);
  if (ext == ".shp") return save_shapefile_polylines(polylines, path, crs_wkt, err, cancel, progress);
  if (ext == ".csv") return save_polylines_csv(polylines, path, err, cancel, progress);
  if (err) *err = "Unsupported vector export extension (expected .dxf, .shp, or .csv): " + path;
  return false;
}

} // namespace cnori
