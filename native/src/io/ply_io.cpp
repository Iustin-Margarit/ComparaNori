#include "cnori/checked_parse.hpp"
#include "cnori/file_io.hpp"
#include "cnori/io.hpp"
#include "cnori/line_scan.hpp"
#include "cnori/platform.hpp"
#include "cnori/point_batch_reader.hpp"
#include "batch_reader_impl.hpp"
#include "scalar_columns.hpp"

#include <fast_float/fast_float.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace cnori {



namespace {

enum class PlyEncoding { Ascii, BinaryLE, BinaryBE };

enum class PlyScalarType { Int8, UInt8, Int16, UInt16, Int32, UInt32, Float32, Float64 };

struct PlyProperty {
  std::string name;
  PlyScalarType type = PlyScalarType::Float32;
  size_t byte_offset = 0;
  size_t byte_size = 4;
};

bool parse_ply_type(const std::string& tok, PlyScalarType& out_type, size_t& out_size) noexcept {
  if (tok == "char" || tok == "int8")      { out_type = PlyScalarType::Int8;    out_size = 1; return true; }
  if (tok == "uchar" || tok == "uint8")    { out_type = PlyScalarType::UInt8;   out_size = 1; return true; }
  if (tok == "short" || tok == "int16")    { out_type = PlyScalarType::Int16;   out_size = 2; return true; }
  if (tok == "ushort" || tok == "uint16")  { out_type = PlyScalarType::UInt16;  out_size = 2; return true; }
  if (tok == "int" || tok == "int32")      { out_type = PlyScalarType::Int32;   out_size = 4; return true; }
  if (tok == "uint" || tok == "uint32")    { out_type = PlyScalarType::UInt32;  out_size = 4; return true; }
  if (tok == "float" || tok == "float32")  { out_type = PlyScalarType::Float32; out_size = 4; return true; }
  if (tok == "double" || tok == "float64") { out_type = PlyScalarType::Float64; out_size = 8; return true; }
  return false;
}

template <typename T>
inline T read_endian(const uint8_t* p, bool big_endian) noexcept {
  T val{};
  if (!big_endian) {
    std::memcpy(&val, p, sizeof(T));
    return val;
  }
  uint8_t tmp[sizeof(T)];
  for (size_t i = 0; i < sizeof(T); ++i) {
    tmp[i] = p[sizeof(T) - 1 - i];
  }
  std::memcpy(&val, tmp, sizeof(T));
  return val;
}

inline double read_ply_as_double(const uint8_t* ptr, PlyScalarType t, bool be) noexcept {
  switch (t) {
    case PlyScalarType::Int8:    return static_cast<double>(*reinterpret_cast<const int8_t*>(ptr));
    case PlyScalarType::UInt8:   return static_cast<double>(*ptr);
    case PlyScalarType::Int16:   return static_cast<double>(read_endian<int16_t>(ptr, be));
    case PlyScalarType::UInt16:  return static_cast<double>(read_endian<uint16_t>(ptr, be));
    case PlyScalarType::Int32:   return static_cast<double>(read_endian<int32_t>(ptr, be));
    case PlyScalarType::UInt32:  return static_cast<double>(read_endian<uint32_t>(ptr, be));
    case PlyScalarType::Float32: return static_cast<double>(read_endian<float>(ptr, be));
    case PlyScalarType::Float64: return read_endian<double>(ptr, be);
  }
  return 0.0;
}

/// A colour or class value clamped to a byte, truncating. NaN reads as 0: `std::clamp` passes NaN
/// through, and converting NaN to an integer is undefined behaviour (review F-02).
inline uint8_t clamp_to_u8(double v) noexcept {
  if (!(v > 0.0)) return 0;
  return static_cast<uint8_t>(v >= 255.0 ? 255.0 : v);
}

inline uint8_t read_ply_as_u8(const uint8_t* ptr, PlyScalarType t, bool be) noexcept {
  if (t == PlyScalarType::UInt8) return *ptr;
  const double v = read_ply_as_double(ptr, t, be);
  if (t == PlyScalarType::Float32 || t == PlyScalarType::Float64) {
    return clamp_to_u8((v <= 1.0 && v >= 0.0) ? (v * 255.0) : v);
  }
  if (t == PlyScalarType::UInt16 && v > 255.0) return clamp_to_u8(v / 257.0);
  return clamp_to_u8(v);
}

inline const char* skip_ws(const char* p, const char* end) noexcept {
  while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
  return p;
}

inline bool parse_double_tok(const char*& p, const char* end, double& out) noexcept {
  p = skip_ws(p, end);
  if (p >= end) return false;
  auto res = fast_float::from_chars(p, end, out);
  if (res.ec != std::errc{}) return false;
  p = res.ptr;
  return true;
}

/// BL-118: the LAS record field a property holds, if it has the name and the type our writer gives
/// it. A float called "GpsTime" stays a scalar field.
const LasColumn* ply_las_column(const PlyProperty& p) noexcept {
  const LasColumn* c = find_las_column(p.name);
  if (!c || c->kind == BuiltinScalarKind::Classification) return nullptr;
  const PlyScalarType want = c->type == LasColumnType::U8    ? PlyScalarType::UInt8
                             : c->type == LasColumnType::U16 ? PlyScalarType::UInt16
                             : c->type == LasColumnType::F32 ? PlyScalarType::Float32
                                                             : PlyScalarType::Float64;
  return p.type == want ? c : nullptr;
}

} // namespace

namespace {

/// H-27b1: what `load_ply` and `PlyBatchReader` share: the mapped file, the validated header,
/// the property layout and the cloud's metadata (a cloud with no points).
struct PlySource {
  MappedFile mf;
  PlyEncoding encoding = PlyEncoding::Ascii;
  size_t vertex_count = 0;
  std::vector<PlyProperty> props;
  size_t vertex_stride = 0;
  size_t data_begin = 0;
  int idx_x = -1, idx_y = -1, idx_z = -1;
  int idx_r = -1, idx_g = -1, idx_b = -1;
  int idx_nx = -1, idx_ny = -1, idx_nz = -1;
  int idx_intensity = -1;
  int idx_class = -1;
  std::vector<int> extra_scalar_indices;
  std::vector<int> las_indices;  // BL-118: LAS record fields, matched by name and type
  std::vector<BuiltinScalarKind> las_kinds;
  bool has_rgb = false, has_normals = false, has_intensity = false, has_class = false;
  bool fast_f32_xyz = false;  // contiguous little-endian float32 xyz with zero shift: plain copies
  PointCloud proto;

  const PlyProperty& prop(int i) const noexcept { return props[static_cast<size_t>(i)]; }
};

/// Parses and validates the header; picks the global shift from the first vertex.
bool open_ply_source(const std::string& path, const LoadOptions& opts, PlySource& s, std::string& err) {
  std::string map_err;
  if (!s.mf.open(path, &map_err)) {
    err = map_err;
    return false;
  }
  if (s.mf.size() < 12 || std::memcmp(s.mf.data(), "ply", 3) != 0) {
    err = "Invalid PLY file (missing 'ply' magic header): " + path;
    return false;
  }

  // Parse header line by line until `end_header`
  const uint8_t* base = s.mf.data();
  const size_t total_size = s.mf.size();
  size_t pos = 0;

  bool format_seen = false;
  bool in_vertex = false;
  bool header_done = false;
  bool vertex_seen = false;
  bool vertex_has_list = false;
  bool elements_before_vertex = false;

  while (pos < total_size) {
    const size_t nl = find_next_newline(base, total_size, pos);
    size_t line_end = nl;
    if (line_end > pos && base[line_end - 1] == '\r') --line_end;
    std::string line(reinterpret_cast<const char*>(base + pos), line_end - pos);
    pos = (nl < total_size) ? (nl + 1) : total_size;

    if (line.empty()) continue;
    std::istringstream iss(line);
    std::string kw;
    iss >> kw;
    if (kw == "end_header") {
      header_done = true;
      break;
    } else if (kw == "format") {
      std::string fmt;
      iss >> fmt;
      if (fmt == "ascii") s.encoding = PlyEncoding::Ascii;
      else if (fmt == "binary_little_endian") s.encoding = PlyEncoding::BinaryLE;
      else if (fmt == "binary_big_endian") s.encoding = PlyEncoding::BinaryBE;
      else {
        err = "Unsupported PLY format: " + fmt;
        return false;
      }
      format_seen = true;
    } else if (kw == "element") {
      std::string elem_name, count_tok;
      iss >> elem_name >> count_tok;
      in_vertex = (elem_name == "vertex");
      if (in_vertex) {
        // H-13: a checked, non-negative count (">>" into size_t wraps "-1" and saturates overflow).
        uint64_t c = 0;
        if (!parse_u64(count_tok, c)) {
          err = "Malformed PLY vertex count '" + count_tok + "': " + path;
          return false;
        }
        if (vertex_seen) {
          err = "PLY declares more than one vertex element: " + path;
          return false;
        }
        vertex_seen = true;
        s.vertex_count = static_cast<size_t>(c);
      } else if (!vertex_seen) {
        elements_before_vertex = true;
      }
    } else if (kw == "property" && in_vertex) {
      std::string ptype;
      iss >> ptype;
      if (ptype == "list") {  // variable-length: the fixed vertex stride below would be wrong
        vertex_has_list = true;
        continue;
      }
      std::string pname;
      iss >> pname;
      PlyScalarType st{};
      size_t sz = 0;
      if (!parse_ply_type(ptype, st, sz)) {
        err = "Unsupported PLY property type: " + ptype;
        return false;
      }
      s.props.push_back(PlyProperty{pname, st, s.vertex_stride, sz});
      s.vertex_stride += sz;
    }
  }

  if (!header_done || !format_seen) {
    err = "Malformed PLY header (missing format or end_header): " + path;
    return false;
  }

  // Locate standard property indices
  for (int i = 0; i < static_cast<int>(s.props.size()); ++i) {
    const std::string& n = s.props[static_cast<size_t>(i)].name;
    if (n == "x") s.idx_x = i;
    else if (n == "y") s.idx_y = i;
    else if (n == "z") s.idx_z = i;
    else if (n == "red" || n == "r" || n == "diffuse_red") s.idx_r = i;
    else if (n == "green" || n == "g" || n == "diffuse_green") s.idx_g = i;
    else if (n == "blue" || n == "b" || n == "diffuse_blue") s.idx_b = i;
    else if (n == "nx") s.idx_nx = i;
    else if (n == "ny") s.idx_ny = i;
    else if (n == "nz") s.idx_nz = i;
    else if (n == "intensity" || n == "scalar_Intensity") s.idx_intensity = i;
    else if (n == "classification" || n == "scalar_Classification") s.idx_class = i;
    else if (n != "alpha" && n != "a") {
      const LasColumn* las = ply_las_column(s.props[static_cast<size_t>(i)]);
      if (las && std::find(s.las_kinds.begin(), s.las_kinds.end(), las->kind) == s.las_kinds.end()) {
        s.las_indices.push_back(i);
        s.las_kinds.push_back(las->kind);
      } else {
        s.extra_scalar_indices.push_back(i);
      }
    }
  }

  if (s.idx_x < 0 || s.idx_y < 0 || s.idx_z < 0) {
    err = "PLY vertex element missing x/y/z coordinates: " + path;
    return false;
  }

  s.proto.name = utf8_stem(path);
  s.proto.source_path = path;
  s.data_begin = pos;

  // H-13: validate the declared count against the bytes actually present BEFORE allocating.
  const size_t remaining = total_size - pos;
  if (s.encoding != PlyEncoding::Ascii) {
    if (vertex_has_list || elements_before_vertex) {
      err = "Unsupported binary PLY layout (vertex list property, or another element before vertex): " + path;
      return false;
    }
    if (s.vertex_stride == 0 || s.vertex_count > remaining / s.vertex_stride) {
      err = "PLY declares " + std::to_string(s.vertex_count) + " vertices but the file holds at most " +
            std::to_string(s.vertex_stride ? remaining / s.vertex_stride : 0) + ": " + path;
      return false;
    }
  } else if (s.vertex_count > (remaining + 1) / 2) {  // every ASCII vertex needs >= 1 digit + separator
    err = "PLY declares " + std::to_string(s.vertex_count) + " vertices, more than the file can hold: " + path;
    return false;
  }

  s.has_rgb = (s.idx_r >= 0 && s.idx_g >= 0 && s.idx_b >= 0);
  s.has_normals = (s.idx_nx >= 0 && s.idx_ny >= 0 && s.idx_nz >= 0);
  s.has_intensity = (s.idx_intensity >= 0);
  s.has_class = (s.idx_class >= 0);
  if (s.vertex_count == 0) return true;

  if (s.encoding != PlyEncoding::Ascii) {
    const bool be = (s.encoding == PlyEncoding::BinaryBE);
    const uint8_t* vdata = base + pos;
    // Auto-detect double[3] Global Shift from first vertex
    if (opts.auto_global_shift) {
      const double x0 = read_ply_as_double(vdata + s.prop(s.idx_x).byte_offset, s.prop(s.idx_x).type, be);
      const double y0 = read_ply_as_double(vdata + s.prop(s.idx_y).byte_offset, s.prop(s.idx_y).type, be);
      const double z0 = read_ply_as_double(vdata + s.prop(s.idx_z).byte_offset, s.prop(s.idx_z).type, be);
      s.proto.global_shift = compute_auto_global_shift(x0, y0, z0);
    }
    s.fast_f32_xyz = !be && s.prop(s.idx_x).type == PlyScalarType::Float32 &&
                     s.prop(s.idx_y).type == PlyScalarType::Float32 &&
                     s.prop(s.idx_z).type == PlyScalarType::Float32 && s.proto.global_shift[0] == 0.0 &&
                     s.proto.global_shift[1] == 0.0 && s.proto.global_shift[2] == 0.0;
  } else if (opts.auto_global_shift && remaining > 0) {
    // Peek first vertex for auto Global Shift
    const size_t first_nl = find_next_newline(base, total_size, pos);
    const char* p = reinterpret_cast<const char*>(base + pos);
    const char* pe = reinterpret_cast<const char*>(base + first_nl);
    std::vector<double> vals(s.props.size(), 0.0);
    for (size_t k = 0; k < s.props.size(); ++k) {
      if (!parse_double_tok(p, pe, vals[k])) break;
    }
    s.proto.global_shift = compute_auto_global_shift(
        vals[static_cast<size_t>(s.idx_x)], vals[static_cast<size_t>(s.idx_y)], vals[static_cast<size_t>(s.idx_z)]);
  }
  return true;
}

/// Output columns of a decode (null for absent ones).
struct PlyOut {
  float* x = nullptr;
  float* y = nullptr;
  float* z = nullptr;
  uint8_t* r = nullptr;
  uint8_t* g = nullptr;
  uint8_t* b = nullptr;
  float* nx = nullptr;
  float* ny = nullptr;
  float* nz = nullptr;
  float* intensity = nullptr;
  uint8_t* cls = nullptr;
  LasColumnOut las;
  std::vector<float*> sf;
};

PlyOut prepare_ply_columns(const PlySource& s, size_t n, PointCloud& cloud) {
  cloud.resize_xyz_uninitialized(n);
  if (s.has_rgb) cloud.enable_rgb_uninitialized(n);
  if (s.has_normals) cloud.enable_normals_uninitialized(n);
  if (s.has_intensity) cloud.enable_intensity_uninitialized(n);
  if (s.has_class) cloud.enable_classification_uninitialized(n);
  for (int ei : s.extra_scalar_indices) cloud.add_scalar_field(s.prop(ei).name, n);
  PlyOut o;
  o.x = cloud.x.data();
  o.y = cloud.y.data();
  o.z = cloud.z.data();
  if (s.has_rgb) {
    o.r = cloud.r.data();
    o.g = cloud.g.data();
    o.b = cloud.b.data();
  }
  if (s.has_normals) {
    o.nx = cloud.nx.data();
    o.ny = cloud.ny.data();
    o.nz = cloud.nz.data();
  }
  if (s.has_intensity) o.intensity = cloud.intensity.data();
  if (s.has_class) o.cls = cloud.classification.data();
  o.las = make_las_column_out(s.las_kinds, n, cloud);
  for (auto& sf : cloud.scalar_fields) o.sf.push_back(sf.values.data());
  return o;
}

/// Binary: decodes vertices [begin, end) into `o` at index (vertex - begin), in parallel.
void decode_ply_binary(
    const PlySource& s, size_t begin, size_t end, const PlyOut& o, const CancellationToken* cancel) {
  const bool be = (s.encoding == PlyEncoding::BinaryBE);
  const uint8_t* vdata = s.mf.data() + s.data_begin + begin * s.vertex_stride;
  const double sx = s.proto.global_shift[0];
  const double sy = s.proto.global_shift[1];
  const double sz = s.proto.global_shift[2];
  const PlyProperty px_prop = s.prop(s.idx_x);
  const PlyProperty py_prop = s.prop(s.idx_y);
  const PlyProperty pz_prop = s.prop(s.idx_z);
  const size_t stride = s.vertex_stride;

  ThreadPool::global().parallel_for(
      end - begin,
      32768,
      [&](size_t b, size_t e, uint32_t /*w*/) {
        for (size_t i = b; i < e; ++i) {
          if ((i & 65535u) == 0 && cancel && cancel->is_cancelled()) return;
          const uint8_t* row = vdata + i * stride;

          if (s.fast_f32_xyz) {
            std::memcpy(&o.x[i], row + px_prop.byte_offset, 4);
            std::memcpy(&o.y[i], row + py_prop.byte_offset, 4);
            std::memcpy(&o.z[i], row + pz_prop.byte_offset, 4);
          } else {
            o.x[i] = static_cast<float>(read_ply_as_double(row + px_prop.byte_offset, px_prop.type, be) - sx);
            o.y[i] = static_cast<float>(read_ply_as_double(row + py_prop.byte_offset, py_prop.type, be) - sy);
            o.z[i] = static_cast<float>(read_ply_as_double(row + pz_prop.byte_offset, pz_prop.type, be) - sz);
          }

          if (s.has_rgb) {
            o.r[i] = read_ply_as_u8(row + s.prop(s.idx_r).byte_offset, s.prop(s.idx_r).type, be);
            o.g[i] = read_ply_as_u8(row + s.prop(s.idx_g).byte_offset, s.prop(s.idx_g).type, be);
            o.b[i] = read_ply_as_u8(row + s.prop(s.idx_b).byte_offset, s.prop(s.idx_b).type, be);
          }
          if (s.has_normals) {
            o.nx[i] = static_cast<float>(read_ply_as_double(row + s.prop(s.idx_nx).byte_offset, s.prop(s.idx_nx).type, be));
            o.ny[i] = static_cast<float>(read_ply_as_double(row + s.prop(s.idx_ny).byte_offset, s.prop(s.idx_ny).type, be));
            o.nz[i] = static_cast<float>(read_ply_as_double(row + s.prop(s.idx_nz).byte_offset, s.prop(s.idx_nz).type, be));
          }
          if (s.has_intensity) {
            o.intensity[i] = static_cast<float>(
                read_ply_as_double(row + s.prop(s.idx_intensity).byte_offset, s.prop(s.idx_intensity).type, be));
          }
          if (s.has_class) {
            o.cls[i] = read_ply_as_u8(row + s.prop(s.idx_class).byte_offset, s.prop(s.idx_class).type, be);
          }
          for (size_t f = 0; f < s.extra_scalar_indices.size(); ++f) {
            const PlyProperty& sp = s.prop(s.extra_scalar_indices[f]);
            o.sf[f][i] = static_cast<float>(read_ply_as_double(row + sp.byte_offset, sp.type, be));
          }
          for (size_t f = 0; f < s.las_indices.size(); ++f) {
            const PlyProperty& lp = s.prop(s.las_indices[f]);
            store_las_value(o.las, s.las_kinds[f], i, read_ply_as_double(row + lp.byte_offset, lp.type, be));
          }
        }
      },
      cancel);
}

/// ASCII: the starts of up to `max_lines` non-empty lines from byte `cur`, then the position
/// after the last one (`starts` ends with that sentinel). Returns the new byte cursor.
size_t scan_ply_lines(const PlySource& s, size_t cur, size_t max_lines, std::vector<size_t>& starts) {
  const uint8_t* base = s.mf.data();
  const size_t total_size = s.mf.size();
  starts.clear();
  while (cur < total_size && starts.size() < max_lines) {
    const size_t nl = find_next_newline(base, total_size, cur);
    if (nl > cur) starts.push_back(cur);
    cur = (nl < total_size) ? (nl + 1) : total_size;
  }
  starts.push_back(cur);
  return cur;
}

/// ASCII: parses the `count` lines of `starts` (see scan_ply_lines) into `o`, in parallel. A
/// property missing from a line reads as 0.
void parse_ply_ascii(
    const PlySource& s, const std::vector<size_t>& starts, size_t count, const PlyOut& o,
    const CancellationToken* cancel) {
  const uint8_t* base = s.mf.data();
  const size_t num_props = s.props.size();
  const double sx = s.proto.global_shift[0];
  const double sy = s.proto.global_shift[1];
  const double sz = s.proto.global_shift[2];
  ThreadPool::global().parallel_for(
      count,
      16384,
      [&](size_t b, size_t e, uint32_t /*w*/) {
        std::vector<double> vals(num_props, 0.0);
        for (size_t i = b; i < e; ++i) {
          if ((i & 16383u) == 0 && cancel && cancel->is_cancelled()) return;
          const char* p = reinterpret_cast<const char*>(base + starts[i]);
          const char* pe = reinterpret_cast<const char*>(base + starts[i + 1]);
          size_t k = 0;
          for (; k < num_props; ++k) {
            if (!parse_double_tok(p, pe, vals[k])) break;
          }
          // H-27b1: a short line must not keep the previous line's values (which line that was
          // depended on how the rows were split between threads).
          for (; k < num_props; ++k) vals[k] = 0.0;
          const auto v = [&](int idx) { return vals[static_cast<size_t>(idx)]; };
          o.x[i] = static_cast<float>(v(s.idx_x) - sx);
          o.y[i] = static_cast<float>(v(s.idx_y) - sy);
          o.z[i] = static_cast<float>(v(s.idx_z) - sz);
          if (s.has_rgb) {
            o.r[i] = clamp_to_u8(v(s.idx_r));
            o.g[i] = clamp_to_u8(v(s.idx_g));
            o.b[i] = clamp_to_u8(v(s.idx_b));
          }
          if (s.has_normals) {
            o.nx[i] = static_cast<float>(v(s.idx_nx));
            o.ny[i] = static_cast<float>(v(s.idx_ny));
            o.nz[i] = static_cast<float>(v(s.idx_nz));
          }
          if (s.has_intensity) o.intensity[i] = static_cast<float>(v(s.idx_intensity));
          if (s.has_class) o.cls[i] = clamp_to_u8(v(s.idx_class));
          for (size_t f = 0; f < s.extra_scalar_indices.size(); ++f) {
            o.sf[f][i] = static_cast<float>(v(s.extra_scalar_indices[f]));
          }
          for (size_t f = 0; f < s.las_indices.size(); ++f) store_las_value(o.las, s.las_kinds[f], i, v(s.las_indices[f]));
        }
      },
      cancel);
}

void shrink_ply_columns(PointCloud& cloud, size_t n) {
  cloud.x.resize_uninitialized(n);
  cloud.y.resize_uninitialized(n);
  cloud.z.resize_uninitialized(n);
  if (!cloud.r.empty()) {
    cloud.r.resize_uninitialized(n);
    cloud.g.resize_uninitialized(n);
    cloud.b.resize_uninitialized(n);
  }
  if (!cloud.nx.empty()) {
    cloud.nx.resize_uninitialized(n);
    cloud.ny.resize_uninitialized(n);
    cloud.nz.resize_uninitialized(n);
  }
  if (!cloud.intensity.empty()) cloud.intensity.resize_uninitialized(n);
  if (!cloud.classification.empty()) cloud.classification.resize_uninitialized(n);
  if (!cloud.las_info.empty()) cloud.las_info.resize_uninitialized(n);
  if (!cloud.gps_time.empty()) cloud.gps_time.resize_uninitialized(n);
  for (auto& sf : cloud.scalar_fields) sf.values.resize_uninitialized(n);
}

/// H-27b1: batches of a vertex-only PLY file (see point_batch_reader.hpp).
class PlyBatchReader final : public PointBatchReader {
public:
  explicit PlyBatchReader(std::unique_ptr<PlySource> s) : s_(std::move(s)) {
    schema_.rgb = s_->has_rgb;
    schema_.normals = s_->has_normals;
    schema_.intensity = s_->has_intensity;
    schema_.classification = s_->has_class;
    for (const BuiltinScalarKind k : s_->las_kinds) {
      (k == BuiltinScalarKind::GpsTime ? schema_.gps_time : schema_.las_info) = true;
    }
    for (int ei : s_->extra_scalar_indices) schema_.scalar_fields.push_back(s_->prop(ei).name);
    byte_cursor_ = s_->data_begin;
  }

  size_t scan_count() const override { return 1; }
  const PointCloud& prototype(size_t /*s*/) const override { return s_->proto; }
  const PointBatchSchema& schema(size_t /*s*/) const override { return schema_; }
  uint64_t record_count(size_t /*s*/) const override { return s_->vertex_count; }

  void rewind() override {
    cursor_ = 0;
    byte_cursor_ = s_->data_begin;
    error_.clear();
    cancelled_ = false;
  }

  bool next(PointBatch& out, size_t max_points, const CancellationToken* cancel) override {
    error_.clear();
    cancelled_ = false;
    const PlySource& s = *s_;
    if (cursor_ >= s.vertex_count) return false;
    if (max_points == 0) max_points = 1;
    size_t k = std::min(max_points, s.vertex_count - cursor_);
    size_t new_byte_cursor = byte_cursor_;
    if (s.encoding == PlyEncoding::Ascii) {
      new_byte_cursor = scan_ply_lines(s, byte_cursor_, k, starts_);
      const size_t got = starts_.size() - 1;
      if (got == 0) {  // the body holds fewer lines than the header declared
        cursor_ = s.vertex_count;
        return false;
      }
      k = got;
    }

    PointCloud& c = out.cloud;
    c = PointCloud{};
    c.global_shift = s.proto.global_shift;
    const PlyOut o = prepare_ply_columns(s, k, c);
    if (s.encoding == PlyEncoding::Ascii) {
      parse_ply_ascii(s, starts_, k, o, cancel);
    } else {
      decode_ply_binary(s, cursor_, cursor_ + k, o, cancel);
    }
    // BL-091: a streaming pass does not keep the vertices it has decoded resident.
    if (s.encoding == PlyEncoding::Ascii) {
      s.mf.release_pages(byte_cursor_, new_byte_cursor - byte_cursor_);
    } else {
      s.mf.release_pages(s.data_begin + cursor_ * s.vertex_stride, k * s.vertex_stride);
    }
    if (cancel && cancel->is_cancelled()) {
      cancelled_ = true;
      error_ = "PLY load cancelled";
      return false;
    }
    out.scan = 0;
    out.first_record = cursor_;
    out.record_count = k;
    cursor_ += k;
    byte_cursor_ = new_byte_cursor;
    if (s.encoding == PlyEncoding::Ascii && byte_cursor_ >= s.mf.size()) cursor_ = s.vertex_count;
    return true;
  }

private:
  std::unique_ptr<PlySource> s_;
  PointBatchSchema schema_;
  size_t cursor_ = 0;
  size_t byte_cursor_ = 0;
  std::vector<size_t> starts_;
};

} // namespace

std::unique_ptr<PointBatchReader> open_ply_batch_reader(
    const std::string& path, const LoadOptions& opts, std::string& err) {
  auto s = std::make_unique<PlySource>();
  if (!open_ply_source(path, opts, *s, err)) return nullptr;
  return std::make_unique<PlyBatchReader>(std::move(s));
}

LoadResult load_ply(
    const std::string& path,
    const LoadOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t_start = now_seconds();
  LoadResult res;

  PlySource s;
  if (!open_ply_source(path, opts, s, res.error)) return res;
  PointCloud cloud = std::move(s.proto);
  s.proto.global_shift = cloud.global_shift;  // the decoders read the shift from the source

  if (s.vertex_count == 0) {
    res.ok = true;
    res.clouds.push_back(std::move(cloud));
    res.elapsed_ms = (now_seconds() - t_start) * 1000.0;
    return res;
  }

  const PlyOut o = prepare_ply_columns(s, s.vertex_count, cloud);
  if (progress) progress->report(0.1f, "Decoding PLY vertices", true);

  if (s.encoding != PlyEncoding::Ascii) {
    decode_ply_binary(s, 0, s.vertex_count, o, cancel);
  } else {
    // Line starts of exactly vertex_count rows (ignoring trailing faces), then the parse.
    std::vector<size_t> line_starts;
    line_starts.reserve(s.vertex_count + 1);
    scan_ply_lines(s, s.data_begin, s.vertex_count, line_starts);
    const size_t actual_count = line_starts.size() - 1;
    parse_ply_ascii(s, line_starts, actual_count, o, cancel);
    if (actual_count < s.vertex_count) shrink_ply_columns(cloud, actual_count);
  }

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "PLY load cancelled";
    return res;
  }

  cloud.las_meta.gps_time_shift = compute_gps_time_display_shift(cloud);
  cloud.recompute_bounds();
  for (auto& sf : cloud.scalar_fields) sf.recompute_stats();
  if (progress) progress->report(1.0f, "PLY loaded", true);

  res.ok = true;
  res.clouds.push_back(std::move(cloud));
  res.elapsed_ms = (now_seconds() - t_start) * 1000.0;
  return res;
}

namespace {

/// BL-117: PLY property names for the cloud's scalar fields, in order. A name ends at the first
/// space, so "x offset" was read back as a second `x` (wrong coordinates) and "Dip (deg)" lost its
/// unit. Spaces become '_'; a name that readers take for a standard property gets "scalar_" in
/// front, and names that became equal are numbered.
std::vector<std::string> ply_scalar_property_names(const std::vector<const ScalarField*>& fields,
                                                   const std::vector<std::string>& taken) {
  ColumnNameRules rules;
  rules.case_sensitive_reserved = true;
  rules.reserved = {"x", "y", "z", "red", "green", "blue", "r", "g", "b", "alpha", "a", "diffuse_red", "diffuse_green",
                    "diffuse_blue", "nx", "ny", "nz", "intensity", "classification", "scalar_Intensity",
                    "scalar_Classification"};
  return scalar_column_names(fields, rules, taken);
}

const char* ply_type_name(LasColumnType t) noexcept {
  switch (t) {
    case LasColumnType::U8: return "uchar";
    case LasColumnType::U16: return "ushort";
    case LasColumnType::F32: return "float";
    case LasColumnType::F64: break;
  }
  return "double";
}

}  // namespace

bool save_ply(const PointCloud& cloud, const std::string& path, bool binary, std::string* err,
              const CancellationToken* cancel, ProgressReporter* progress) {
  StagedFile staged(path);
  std::ofstream ofs(staged.temp_path(), std::ios::binary | std::ios::trunc);
  if (!ofs) {
    if (err) *err = "Failed to open PLY for writing: " + path;
    return false;
  }

  const size_t n = cloud.size();
  const bool has_shift = (cloud.global_shift[0] != 0.0 || cloud.global_shift[1] != 0.0 || cloud.global_shift[2] != 0.0);
  const bool has_rgb = cloud.has_rgb();
  const bool has_normals = cloud.has_normals();
  const bool has_intensity = cloud.has_intensity();
  const bool has_class = cloud.has_classification();

  std::ostringstream hdr;
  hdr << "ply\n";
  hdr << (binary ? "format binary_little_endian 1.0\n" : "format ascii 1.0\n");
  hdr << "comment Generated by ComparaNori\n";
  hdr << "element vertex " << n << "\n";
  const char* coord_type = has_shift ? "double" : "float";
  hdr << "property " << coord_type << " x\n";
  hdr << "property " << coord_type << " y\n";
  hdr << "property " << coord_type << " z\n";
  if (has_rgb) {
    hdr << "property uchar red\n";
    hdr << "property uchar green\n";
    hdr << "property uchar blue\n";
  }
  if (has_normals) {
    hdr << "property float nx\n";
    hdr << "property float ny\n";
    hdr << "property float nz\n";
  }
  if (has_intensity) {
    hdr << "property float intensity\n";
  }
  if (has_class) {
    hdr << "property uchar classification\n";
  }
  // BL-118: the LAS record fields, as properties named as in the program.
  const std::vector<LasColumn> las_cols = las_columns_to_write(cloud, false);
  std::vector<std::string> taken;
  for (const LasColumn& c : las_cols) {
    hdr << "property " << ply_type_name(c.type) << " " << c.name << "\n";
    taken.emplace_back(c.name);
  }
  const std::vector<const ScalarField*> fields = scalar_fields_to_write(cloud);
  for (const std::string& name : ply_scalar_property_names(fields, taken)) {
    hdr << "property float " << name << "\n";
  }
  hdr << "end_header\n";

  const std::string hdr_str = hdr.str();
  ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));

  WriteProgress wp(cancel, progress, "Writing PLY", n);
  wp.begin();
  const double sx = cloud.global_shift[0];
  const double sy = cloud.global_shift[1];
  const double sz = cloud.global_shift[2];

  if (binary) {
    // Buffered chunk write (4 MB buffer) for high throughput
    std::vector<uint8_t> buf;
    buf.reserve(4 * 1024 * 1024);
    auto append_raw = [&](const void* src, size_t bytes) {
      const auto* b = static_cast<const uint8_t*>(src);
      buf.insert(buf.end(), b, b + bytes);
    };

    for (size_t i = 0; i < n; ++i) {
      if (!wp.keep_going(i)) {
        if (err) *err = kWriteCancelled;
        return false;
      }
      if (has_shift) {
        const double gx = static_cast<double>(cloud.x[i]) + sx;
        const double gy = static_cast<double>(cloud.y[i]) + sy;
        const double gz = static_cast<double>(cloud.z[i]) + sz;
        append_raw(&gx, 8);
        append_raw(&gy, 8);
        append_raw(&gz, 8);
      } else {
        append_raw(&cloud.x[i], 4);
        append_raw(&cloud.y[i], 4);
        append_raw(&cloud.z[i], 4);
      }
      if (has_rgb) {
        buf.push_back(cloud.r[i]);
        buf.push_back(cloud.g[i]);
        buf.push_back(cloud.b[i]);
      }
      if (has_normals) {
        append_raw(&cloud.nx[i], 4);
        append_raw(&cloud.ny[i], 4);
        append_raw(&cloud.nz[i], 4);
      }
      if (has_intensity) {
        append_raw(&cloud.intensity[i], 4);
      }
      if (has_class) {
        buf.push_back(cloud.classification[i]);
      }
      for (const LasColumn& c : las_cols) {
        uint8_t v[8];
        las_column_bytes(cloud, c, i, v);
        append_raw(v, c.size);
      }
      for (const ScalarField* sf : fields) {
        append_raw(&sf->values[i], 4);
      }
      if (buf.size() >= 4 * 1024 * 1024) {
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        buf.clear();
      }
    }
    if (!buf.empty()) {
      ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }
  } else {
    char line_buf[512];
    for (size_t i = 0; i < n; ++i) {
      if (!wp.keep_going(i)) {
        if (err) *err = kWriteCancelled;
        return false;
      }
      const double gx = static_cast<double>(cloud.x[i]) + sx;
      const double gy = static_cast<double>(cloud.y[i]) + sy;
      const double gz = static_cast<double>(cloud.z[i]) + sz;
      int len = std::snprintf(line_buf, sizeof(line_buf), "%.6f %.6f %.6f", gx, gy, gz);
      ofs.write(line_buf, len);
      if (has_rgb) {
        len = std::snprintf(line_buf, sizeof(line_buf), " %u %u %u", cloud.r[i], cloud.g[i], cloud.b[i]);
        ofs.write(line_buf, len);
      }
      if (has_normals) {
        len = std::snprintf(line_buf, sizeof(line_buf), " %.6f %.6f %.6f", cloud.nx[i], cloud.ny[i], cloud.nz[i]);
        ofs.write(line_buf, len);
      }
      if (has_intensity) {
        len = std::snprintf(line_buf, sizeof(line_buf), " %.6f", cloud.intensity[i]);
        ofs.write(line_buf, len);
      }
      if (has_class) {
        len = std::snprintf(line_buf, sizeof(line_buf), " %u", cloud.classification[i]);
        ofs.write(line_buf, len);
      }
      for (const LasColumn& c : las_cols) {
        ofs.put(' ');
        len = las_column_text(cloud, c, i, line_buf);
        ofs.write(line_buf, len);
      }
      for (const ScalarField* sf : fields) {
        ofs.put(' ');
        len = float_text(sf->values[i], line_buf, sizeof(line_buf));
        ofs.write(line_buf, len);
      }
      ofs.put('\n');
    }
  }

  ofs.close();
  if (!ofs) {
    if (err) *err = "Failed while writing PLY: " + path;
    return false;
  }
  return wp.commit(staged, err);
}

PlyProbe probe_ply(const std::string& path) {
  PlyProbe r;
  MappedFile mf;
  if (!mf.open(path, &r.error)) return r;
  const char* p = reinterpret_cast<const char*>(mf.data());
  const char* end = p + std::min<size_t>(mf.size(), kPlyMaxHeaderBytes);
  bool first = true, vertex_seen = false, face_seen = false;
  while (p < end) {
    const char* le = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
    if (!le) break;  // no complete line left inside the cap
    std::string line(p, static_cast<size_t>(le - p));
    p = le + 1;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (first) {
      if (line != "ply") {
        r.error = "Not a PLY file (missing 'ply' magic): " + path;
        return r;
      }
      first = false;
      continue;
    }
    std::istringstream iss(line);
    std::string kw;
    iss >> kw;
    if (kw == "end_header") {
      if (r.format.empty()) {
        r.error = "PLY header has no format line: " + path;
        return r;
      }
      r.ok = true;
      return r;
    }
    if (kw == "format") {
      iss >> r.format;
    } else if (kw == "element") {
      std::string name, count_tok;
      iss >> name >> count_tok;
      uint64_t count = 0;
      if (!parse_u64(count_tok, count)) {
        r.error = "Invalid PLY element count '" + count_tok + "': " + path;
        return r;
      }
      if (name == "vertex" && !vertex_seen) {
        r.vertex_count = count;
        vertex_seen = true;
      } else if (name == "face" && !face_seen) {
        r.face_count = count;
        face_seen = true;
      }
    }
  }
  r.error = first ? "Not a PLY file (empty): " + path
                  : "PLY header has no end_header within " + std::to_string(kPlyMaxHeaderBytes >> 20) + " MiB: " + path;
  return r;
}

} // namespace cnori
