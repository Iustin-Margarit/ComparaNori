#include "cnori/checked_parse.hpp"
#include "json_lite.hpp"
#include "cnori/file_io.hpp"
#include "cnori/mesh.hpp"
#include "cnori/platform.hpp"
#include "cnori/simd_kernels.hpp"
#include "cnori/system_info.hpp"

#include <fast_float/fast_float.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace fs = std::filesystem;

namespace cnori {

namespace {

std::string lower_ext(const std::string& path) {
  std::string ext = utf8_extension(path);
  for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return ext;
}

inline uint64_t edge_key(uint32_t a, uint32_t b) noexcept {
  const uint32_t lo = std::min(a, b);
  const uint32_t hi = std::max(a, b);
  return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

inline void normalize3(double& x, double& y, double& z) noexcept {
  const double len = std::sqrt(x * x + y * y + z * z);
  if (len > 1e-15) {
    const double inv = 1.0 / len;
    x *= inv; y *= inv; z *= inv;
  } else {
    x = 0.0; y = 0.0; z = 1.0;
  }
}

struct Vec3Key {
  int32_t x, y, z;
  bool operator==(const Vec3Key& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
};
struct Vec3KeyHash {
  size_t operator()(const Vec3Key& k) const noexcept {
    return static_cast<size_t>(
        static_cast<uint64_t>(k.x) * 73856093ULL ^
        static_cast<uint64_t>(k.y) * 19349663ULL ^
        static_cast<uint64_t>(k.z) * 83492791ULL);
  }
};

// Cancel + progress for the mesh parsers (H-03b): `poll(done_bytes)` is cheap, it checks the token
// and reports progress once every 65,536 calls.
struct ParsePoll {
  const CancellationToken* cancel = nullptr;
  StageProgress* stage = nullptr;
  uint64_t calls = 0;
  bool cancelled = false;

  bool operator()(uint64_t done_bytes) {
    if ((++calls & 0xFFFFu) != 0) return true;
    if (cancel && cancel->is_cancelled()) {
      cancelled = true;
      return false;
    }
    if (stage) stage->set(done_bytes);
    return true;
  }
};

constexpr const char* kMeshLoadCancelled = "Mesh load cancelled";

bool load_obj_mesh(const std::string& path, bool auto_shift, TriangleMesh& mesh, std::string& err,
                   ParsePoll& poll) {
  MappedFile mf;
  if (!mf.open(path, &err)) return false;

  std::vector<double> raw_x, raw_y, raw_z;
  std::vector<uint8_t> raw_r, raw_g, raw_b;
  bool any_rgb = false;

  const char* p = reinterpret_cast<const char*>(mf.data());
  const char* end = p + mf.size();

  auto skip_ws = [](const char*& s, const char* e) {
    while (s < e && (*s == ' ' || *s == '\t')) ++s;
  };

  while (p < end) {
    if (!poll(static_cast<uint64_t>(p - reinterpret_cast<const char*>(mf.data())))) {
      err = kMeshLoadCancelled;
      return false;
    }
    const char* line_end = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
    if (!line_end) line_end = end;
    const char* s = p;
    skip_ws(s, line_end);

    if (s + 2 <= line_end && s[0] == 'v' && (s[1] == ' ' || s[1] == '\t')) {
      s += 2;
      double vals[6] = {};
      int cnt = 0;
      while (s < line_end && cnt < 6) {
        skip_ws(s, line_end);
        if (s >= line_end || *s == '\r') break;
        const auto r = fast_float::from_chars(s, line_end, vals[cnt]);
        if (r.ec != std::errc{}) break;
        s = r.ptr;
        ++cnt;
      }
      if (cnt >= 3) {
        raw_x.push_back(vals[0]);
        raw_y.push_back(vals[1]);
        raw_z.push_back(vals[2]);
        if (cnt >= 6) {
          any_rgb = true;
          const double scale = (vals[3] <= 1.0 && vals[4] <= 1.0 && vals[5] <= 1.0) ? 255.0 : 1.0;
          raw_r.push_back(static_cast<uint8_t>(std::clamp(vals[3] * scale, 0.0, 255.0)));
          raw_g.push_back(static_cast<uint8_t>(std::clamp(vals[4] * scale, 0.0, 255.0)));
          raw_b.push_back(static_cast<uint8_t>(std::clamp(vals[5] * scale, 0.0, 255.0)));
        } else if (any_rgb) {
          raw_r.push_back(210); raw_g.push_back(210); raw_b.push_back(210);
        }
      }
    } else if (s + 2 <= line_end && s[0] == 'f' && (s[1] == ' ' || s[1] == '\t')) {
      s += 2;
      std::vector<uint32_t> face_verts;
      const int64_t n_verts = static_cast<int64_t>(raw_x.size());
      while (s < line_end) {
        skip_ws(s, line_end);
        if (s >= line_end || *s == '\r' || *s == '#') break;
        int64_t vidx = 0;
        const auto r = fast_float::from_chars(s, line_end, vidx);
        if (r.ec != std::errc{}) {
          while (s < line_end && *s != ' ' && *s != '\t') ++s;
          continue;
        }
        s = r.ptr;
        while (s < line_end && *s != ' ' && *s != '\t' && *s != '\r') ++s; // skip /vt/vn
        int64_t resolved = (vidx > 0) ? (vidx - 1) : (n_verts + vidx);
        if (resolved >= 0 && resolved < n_verts) {
          face_verts.push_back(static_cast<uint32_t>(resolved));
        }
      }
      // Fan-triangulate polygons (quads / ngons)
      for (size_t k = 1; k + 1 < face_verts.size(); ++k) {
        mesh.indices.push_back(face_verts[0]);
        mesh.indices.push_back(face_verts[k]);
        mesh.indices.push_back(face_verts[k + 1]);
      }
    }
    p = (line_end < end) ? (line_end + 1) : end;
  }

  if (raw_x.empty() || mesh.indices.size() < 3) {
    err = "OBJ file contains no valid triangles";
    return false;
  }

  if (auto_shift) {
    mesh.global_shift = compute_auto_global_shift(raw_x[0], raw_y[0], raw_z[0]);
  }
  const size_t nv = raw_x.size();
  mesh.resize_vertices(nv);
  for (size_t i = 0; i < nv; ++i) {
    mesh.vx[i] = static_cast<float>(raw_x[i] - mesh.global_shift[0]);
    mesh.vy[i] = static_cast<float>(raw_y[i] - mesh.global_shift[1]);
    mesh.vz[i] = static_cast<float>(raw_z[i] - mesh.global_shift[2]);
  }
  if (any_rgb && raw_r.size() == nv) {
    mesh.enable_rgb(nv);
    std::memcpy(mesh.vr.data(), raw_r.data(), nv);
    std::memcpy(mesh.vg.data(), raw_g.data(), nv);
    std::memcpy(mesh.vb.data(), raw_b.data(), nv);
  }
  return true;
}

bool load_stl_mesh(const std::string& path, bool auto_shift, TriangleMesh& mesh, std::string& err,
                   ParsePoll& poll) {
  MappedFile mf;
  if (!mf.open(path, &err)) return false;
  if (mf.size() < 84) {
    err = "STL file too small";
    return false;
  }

  // Detect binary vs ASCII STL robustly: binary has exact size 84 + 50 * tri_count
  uint32_t bin_tri_count = 0;
  std::memcpy(&bin_tri_count, mf.data() + 80, sizeof(uint32_t));
  const uint64_t expected_bin_size = 84ULL + static_cast<uint64_t>(bin_tri_count) * 50ULL;
  const bool is_binary = (mf.size() == expected_bin_size) && (bin_tri_count > 0);

  // Weld coincident STL vertices via quantized spatial hash (critical for smooth normals & watertight pseudonormals!)
  std::unordered_map<Vec3Key, uint32_t, Vec3KeyHash> weld;
  std::vector<double> raw_x, raw_y, raw_z;

  auto add_vertex = [&](double x, double y, double z) -> uint32_t {
    const Vec3Key k{
        static_cast<int32_t>(std::llround(x * 1e4)),
        static_cast<int32_t>(std::llround(y * 1e4)),
        static_cast<int32_t>(std::llround(z * 1e4))};
    auto [it, ins] = weld.emplace(k, static_cast<uint32_t>(raw_x.size()));
    if (ins) {
      raw_x.push_back(x);
      raw_y.push_back(y);
      raw_z.push_back(z);
    }
    return it->second;
  };

  if (is_binary) {
    weld.reserve(bin_tri_count);
    mesh.indices.reserve(static_cast<size_t>(bin_tri_count) * 3);
    const uint8_t* ptr = mf.data() + 84;
    for (uint32_t t = 0; t < bin_tri_count; ++t) {
      if (!poll(84ull + 50ull * t)) {
        err = kMeshLoadCancelled;
        return false;
      }
      float v[9];
      std::memcpy(v, ptr + 12, 9 * sizeof(float)); // skip 12B facet normal
      ptr += 50;
      const uint32_t i0 = add_vertex(v[0], v[1], v[2]);
      const uint32_t i1 = add_vertex(v[3], v[4], v[5]);
      const uint32_t i2 = add_vertex(v[6], v[7], v[8]);
      if (i0 != i1 && i1 != i2 && i2 != i0) {
        mesh.indices.push_back(i0);
        mesh.indices.push_back(i1);
        mesh.indices.push_back(i2);
      }
    }
  } else {
    // ASCII STL
    const char* p = reinterpret_cast<const char*>(mf.data());
    const char* end = p + mf.size();
    uint32_t tri_buf[3];
    int v_in_tri = 0;
    while (p < end) {
      if (!poll(static_cast<uint64_t>(p - reinterpret_cast<const char*>(mf.data())))) {
        err = kMeshLoadCancelled;
        return false;
      }
      const char* le = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
      if (!le) le = end;
      const char* s = p;
      while (s < le && (*s == ' ' || *s == '\t')) ++s;
      if (le - s >= 7 && std::strncmp(s, "vertex", 6) == 0 && (s[6] == ' ' || s[6] == '\t')) {
        s += 7;
        double xyz[3] = {};
        int c = 0;
        while (s < le && c < 3) {
          while (s < le && (*s == ' ' || *s == '\t')) ++s;
          const auto r = fast_float::from_chars(s, le, xyz[c]);
          if (r.ec != std::errc{}) break;
          s = r.ptr;
          ++c;
        }
        if (c == 3) {
          tri_buf[v_in_tri++] = add_vertex(xyz[0], xyz[1], xyz[2]);
          if (v_in_tri == 3) {
            mesh.indices.push_back(tri_buf[0]);
            mesh.indices.push_back(tri_buf[1]);
            mesh.indices.push_back(tri_buf[2]);
            v_in_tri = 0;
          }
        }
      }
      p = (le < end) ? (le + 1) : end;
    }
  }

  if (raw_x.empty() || mesh.indices.size() < 3) {
    err = "STL file contains no valid triangles";
    return false;
  }
  if (auto_shift) mesh.global_shift = compute_auto_global_shift(raw_x[0], raw_y[0], raw_z[0]);
  const size_t nv = raw_x.size();
  mesh.resize_vertices(nv);
  for (size_t i = 0; i < nv; ++i) {
    mesh.vx[i] = static_cast<float>(raw_x[i] - mesh.global_shift[0]);
    mesh.vy[i] = static_cast<float>(raw_y[i] - mesh.global_shift[1]);
    mesh.vz[i] = static_cast<float>(raw_z[i] - mesh.global_shift[2]);
  }
  return true;
}

bool load_ply_mesh(const std::string& path, bool auto_shift, TriangleMesh& mesh, std::string& err,
                   ParsePoll& poll) {
  MappedFile mf;
  if (!mf.open(path, &err)) return false;

  const char* data = reinterpret_cast<const char*>(mf.data());
  const char* end = data + mf.size();
  const char* p = data;

  bool is_binary_le = false;  // any binary encoding (name kept from the little-endian-only reader)
  bool big_endian = false;    // 11.0: binary_big_endian (e.g. Open3D / Stanford Armadillo)
  size_t vert_count = 0;
  size_t face_count = 0;
  enum class Section { None, Vertex, Face } sec = Section::None;

  struct Prop {
    std::string name;
    int bytes = 4;
    bool is_float = true;
    bool is_unsigned = false;
  };
  std::vector<Prop> vprops;
  // 11.0: every face property in order (Armadillo has `uchar intensity` before its index list).
  struct FaceProp {
    bool is_list = false;
    int bytes = 4;      // scalar size
    int cnt_bytes = 1;  // list count size
    bool idx_float = false;  // list items are float/double (fine for a texcoord list, not for indices)
    bool cnt_signed = false;  // 11.0 review F-04: char / short / int counts and indices are signed
    bool idx_signed = false;
    int idx_bytes = 4;  // list item size
    std::string name;
  };
  std::vector<FaceProp> fprops;

  auto type_info = [](const std::string& t, int& b, bool& flt, bool& uns) {
    if (t == "float" || t == "float32") { b = 4; flt = true; uns = false; }
    else if (t == "double" || t == "float64") { b = 8; flt = true; uns = false; }
    else if (t == "uchar" || t == "uint8") { b = 1; flt = false; uns = true; }
    else if (t == "char" || t == "int8") { b = 1; flt = false; uns = false; }
    else if (t == "ushort" || t == "uint16") { b = 2; flt = false; uns = true; }
    else if (t == "short" || t == "int16") { b = 2; flt = false; uns = false; }
    else if (t == "uint" || t == "uint32") { b = 4; flt = false; uns = true; }
    else { b = 4; flt = false; uns = false; }
  };

  bool header_done = false;
  bool vertex_seen = false, face_seen = false, other_elements = false;
  while (p < end) {
    const char* le = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
    if (!le) le = end;
    std::string line(p, static_cast<size_t>(le - p));
    if (!line.empty() && line.back() == '\r') line.pop_back();
    p = (le < end) ? (le + 1) : end;

    if (line == "end_header") { header_done = true; break; }
    std::istringstream iss(line);
    std::string tok;
    iss >> tok;
    if (tok == "format") {
      std::string fmt; iss >> fmt;
      if (fmt == "binary_little_endian") is_binary_le = true;
      else if (fmt == "binary_big_endian") { is_binary_le = true; big_endian = true; }
      else if (fmt != "ascii") { err = "Unsupported PLY format: " + fmt; return false; }
    } else if (tok == "element") {
      std::string ename, count_tok;
      iss >> ename >> count_tok;
      uint64_t cnt = 0;
      if (!parse_u64(count_tok, cnt) || cnt > SIZE_MAX / 64) {
        err = "Invalid PLY element count: " + count_tok;
        return false;
      }
      if (ename == "vertex" || ename == "face") {
        // H-13: one vertex element followed by one face element; anything else would be read
        // from the wrong bytes.
        if ((ename == "vertex" && (vertex_seen || face_seen)) || (ename == "face" && face_seen) ||
            (is_binary_le && other_elements)) {
          err = "Unsupported PLY element layout";
          return false;
        }
      } else {
        other_elements = true;
      }
      if (ename == "vertex") { sec = Section::Vertex; vert_count = static_cast<size_t>(cnt); vertex_seen = true; }
      else if (ename == "face") { sec = Section::Face; face_count = static_cast<size_t>(cnt); face_seen = true; }
      else sec = Section::None;
    } else if (tok == "property") {
      if (sec == Section::Vertex) {
        std::string ptype, pname; iss >> ptype >> pname;
        Prop pr{}; pr.name = pname;
        type_info(ptype, pr.bytes, pr.is_float, pr.is_unsigned);
        vprops.push_back(pr);
      } else if (sec == Section::Face) {
        std::string ltok;
        iss >> ltok;
        FaceProp fp{};
        bool flt = false, uns = false;
        if (ltok == "list") {
          std::string ctype, itype;
          iss >> ctype >> itype >> fp.name;
          fp.is_list = true;
          type_info(ctype, fp.cnt_bytes, flt, uns);
          if (flt || fp.cnt_bytes > 4) { err = "Unsupported PLY face list type"; return false; }
          fp.cnt_signed = !uns;
          type_info(itype, fp.idx_bytes, flt, uns);
          fp.idx_float = flt;
          fp.idx_signed = !flt && !uns;  // checked on the chosen index list only; other lists are skipped
          if (fp.idx_bytes > 8) { err = "Unsupported PLY face list type"; return false; }
        } else {
          iss >> fp.name;
          type_info(ltok, fp.bytes, flt, uns);
        }
        fprops.push_back(fp);
      }
    }
  }
  if (!header_done || vert_count == 0 || face_count == 0) {
    err = "PLY file is missing vertices or faces";
    return false;
  }
  // The index list: `vertex_indices` / `vertex_index` if named so, else the first list.
  int face_list = -1;
  size_t min_face_bytes = 0;
  for (size_t j = 0; j < fprops.size(); ++j) {
    const auto& fp = fprops[j];
    min_face_bytes += static_cast<size_t>(fp.is_list ? fp.cnt_bytes : fp.bytes);
    if (!fp.is_list) continue;
    const bool named = fp.name == "vertex_indices" || fp.name == "vertex_index";
    const bool chosen_named = face_list >= 0 && (fprops[static_cast<size_t>(face_list)].name == "vertex_indices" ||
                                                 fprops[static_cast<size_t>(face_list)].name == "vertex_index");
    if (face_list < 0 || (named && !chosen_named)) face_list = static_cast<int>(j);
  }
  if (min_face_bytes == 0) min_face_bytes = 1;
  if (face_list < 0) { err = "PLY face element has no index list"; return false; }
  {
    const auto& fl = fprops[static_cast<size_t>(face_list)];
    if (fl.idx_float || fl.idx_bytes > 4) { err = "Unsupported PLY face list type"; return false; }
  }

  int ix_p = -1, iy_p = -1, iz_p = -1, ir_p = -1, ig_p = -1, ib_p = -1;
  int vstride = 0;
  std::vector<int> voffs(vprops.size(), 0);
  for (size_t i = 0; i < vprops.size(); ++i) {
    voffs[i] = vstride;
    vstride += vprops[i].bytes;
    const auto& nm = vprops[i].name;
    if (nm == "x") ix_p = static_cast<int>(i);
    else if (nm == "y") iy_p = static_cast<int>(i);
    else if (nm == "z") iz_p = static_cast<int>(i);
    else if (nm == "red" || nm == "r") ir_p = static_cast<int>(i);
    else if (nm == "green" || nm == "g") ig_p = static_cast<int>(i);
    else if (nm == "blue" || nm == "b") ib_p = static_cast<int>(i);
  }
  if (ix_p < 0 || iy_p < 0 || iz_p < 0) { err = "PLY mesh missing x/y/z"; return false; }
  // H-13: validate counts against the bytes left before allocating for them.
  {
    const size_t remaining = static_cast<size_t>(end - p);
    const bool fits = is_binary_le
        ? (vert_count <= remaining / static_cast<size_t>(vstride) &&
           face_count <= (remaining - vert_count * static_cast<size_t>(vstride)) / min_face_bytes)
        : (vert_count <= (remaining + 1) / 2 && face_count <= (remaining + 1) / 2);
    if (!fits) { err = "PLY element counts exceed the file size"; return false; }
  }

  const bool has_rgb = (ir_p >= 0 && ig_p >= 0 && ib_p >= 0);
  std::vector<double> rx(vert_count), ry(vert_count), rz(vert_count);
  if (has_rgb) mesh.enable_rgb(vert_count);

  if (is_binary_le) {
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(p);
    const uint8_t* bend = mf.data() + mf.size();
    // Copies `n` bytes into `dst` in host (little-endian) order.
    auto load = [big = big_endian](void* dst, const uint8_t* src, int n) {
      uint8_t tmp[8];
      for (int k = 0; k < n; ++k) tmp[k] = big ? src[n - 1 - k] : src[k];
      std::memcpy(dst, tmp, static_cast<size_t>(n));
    };
    auto read_val = [&](const uint8_t* base, int pidx) -> double {
      const auto& pr = vprops[static_cast<size_t>(pidx)];
      const uint8_t* ptr = base + voffs[static_cast<size_t>(pidx)];
      if (pr.is_float && pr.bytes == 4) { float v; load(&v, ptr, 4); return v; }
      if (pr.is_float && pr.bytes == 8) { double v; load(&v, ptr, 8); return v; }
      if (pr.bytes == 1) return pr.is_unsigned ? static_cast<double>(*ptr) : static_cast<double>(*reinterpret_cast<const int8_t*>(ptr));
      if (pr.bytes == 2) {
        if (pr.is_unsigned) { uint16_t v; load(&v, ptr, 2); return static_cast<double>(v); }
        int16_t v; load(&v, ptr, 2); return static_cast<double>(v);
      }
      if (pr.is_unsigned) { uint32_t v; load(&v, ptr, 4); return static_cast<double>(v); }
      int32_t v; load(&v, ptr, 4); return static_cast<double>(v);
    };
    for (size_t i = 0; i < vert_count; ++i, bp += vstride) {
      if (!poll(static_cast<uint64_t>(bp - mf.data()))) {
        err = kMeshLoadCancelled;
        return false;
      }
      rx[i] = read_val(bp, ix_p);
      ry[i] = read_val(bp, iy_p);
      rz[i] = read_val(bp, iz_p);
      if (has_rgb) {
        mesh.vr[i] = static_cast<uint8_t>(std::clamp(read_val(bp, ir_p), 0.0, 255.0));
        mesh.vg[i] = static_cast<uint8_t>(std::clamp(read_val(bp, ig_p), 0.0, 255.0));
        mesh.vb[i] = static_cast<uint8_t>(std::clamp(read_val(bp, ib_p), 0.0, 255.0));
      }
    }
    mesh.indices.reserve(face_count * 3);
    for (size_t f = 0; f < face_count; ++f) {
      if (!poll(static_cast<uint64_t>(bp - mf.data()))) {
        err = kMeshLoadCancelled;
        return false;
      }
      // Reads a 1/2/4-byte integer; signed types are sign-extended (F-04), so a corrupt -1 stays
      // negative and is rejected instead of turning into vertex 255 / 65535.
      auto read_int = [&](const uint8_t* q, int n, bool is_signed) -> int64_t {
        if (n == 1) return is_signed ? static_cast<int64_t>(static_cast<int8_t>(*q)) : static_cast<int64_t>(*q);
        if (n == 2) {
          uint16_t v; load(&v, q, 2);
          return is_signed ? static_cast<int64_t>(static_cast<int16_t>(v)) : static_cast<int64_t>(v);
        }
        uint32_t v; load(&v, q, 4);
        return is_signed ? static_cast<int64_t>(static_cast<int32_t>(v)) : static_cast<int64_t>(v);
      };
      constexpr uint32_t kBadIndex = 0xFFFFFFFFu;  // never < vert_count, so the face is dropped
      std::vector<uint32_t> fv;
      bool truncated = false;
      for (size_t j = 0; j < fprops.size(); ++j) {
        const auto& fp = fprops[j];
        if (!fp.is_list) {
          if (static_cast<size_t>(bend - bp) < static_cast<size_t>(fp.bytes)) { truncated = true; break; }
          bp += fp.bytes;
          continue;
        }
        if (static_cast<size_t>(bend - bp) < static_cast<size_t>(fp.cnt_bytes)) { truncated = true; break; }
        const int64_t cnt_raw = read_int(bp, fp.cnt_bytes, fp.cnt_signed);
        if (cnt_raw < 0) { truncated = true; break; }  // a negative count: the rest is unreadable
        const auto cnt = static_cast<uint32_t>(cnt_raw);
        bp += fp.cnt_bytes;
        const size_t span = static_cast<size_t>(cnt) * static_cast<size_t>(fp.idx_bytes);
        if (span > static_cast<size_t>(bend - bp)) { truncated = true; break; }
        if (static_cast<int>(j) == face_list) {
          fv.resize(cnt);
          for (uint32_t k = 0; k < cnt; ++k) {
            const int64_t iv = read_int(bp + static_cast<size_t>(k) * static_cast<size_t>(fp.idx_bytes), fp.idx_bytes, fp.idx_signed);
            fv[k] = iv < 0 ? kBadIndex : static_cast<uint32_t>(iv);
          }
        }
        bp += span;
      }
      if (truncated) break;
      const uint32_t nfv = static_cast<uint32_t>(fv.size());
      for (uint32_t k = 1; k + 1 < nfv; ++k) {
        if (fv[0] < vert_count && fv[k] < vert_count && fv[k + 1] < vert_count) {
          mesh.indices.push_back(fv[0]);
          mesh.indices.push_back(fv[k]);
          mesh.indices.push_back(fv[k + 1]);
        }
      }
    }
  } else {
    for (size_t i = 0; i < vert_count && p < end; ++i) {
      if (!poll(static_cast<uint64_t>(p - reinterpret_cast<const char*>(mf.data())))) {
        err = kMeshLoadCancelled;
        return false;
      }
      const char* le = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
      if (!le) le = end;
      std::vector<double> vals(vprops.size(), 0.0);
      const char* s = p;
      for (size_t k = 0; k < vprops.size() && s < le; ++k) {
        while (s < le && (*s == ' ' || *s == '\t')) ++s;
        const auto r = fast_float::from_chars(s, le, vals[k]);
        if (r.ec != std::errc{}) break;
        s = r.ptr;
      }
      rx[i] = vals[static_cast<size_t>(ix_p)];
      ry[i] = vals[static_cast<size_t>(iy_p)];
      rz[i] = vals[static_cast<size_t>(iz_p)];
      if (has_rgb) {
        mesh.vr[i] = static_cast<uint8_t>(std::clamp(vals[static_cast<size_t>(ir_p)], 0.0, 255.0));
        mesh.vg[i] = static_cast<uint8_t>(std::clamp(vals[static_cast<size_t>(ig_p)], 0.0, 255.0));
        mesh.vb[i] = static_cast<uint8_t>(std::clamp(vals[static_cast<size_t>(ib_p)], 0.0, 255.0));
      }
      p = (le < end) ? (le + 1) : end;
    }
    mesh.indices.reserve(face_count * 3);
    for (size_t f = 0; f < face_count && p < end; ++f) {
      if (!poll(static_cast<uint64_t>(p - reinterpret_cast<const char*>(mf.data())))) {
        err = kMeshLoadCancelled;
        return false;
      }
      const char* le = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
      if (!le) le = end;
      const char* s = p;
      std::vector<uint32_t> fv;
      auto next_num = [&](double& out) -> bool {
        while (s < le && (*s == ' ' || *s == '\t')) ++s;
        const auto r = fast_float::from_chars(s, le, out);
        if (r.ec != std::errc{}) return false;
        s = r.ptr;
        return true;
      };
      // 11.0 review F-01 / F-03: a count is bounded by the tokens the line can still hold (each
      // takes at least one character and a separator), so a hostile `4000000000` or `nan` count
      // allocates nothing. Skipped lists (texcoords, normals) accept any number, negative too, and
      // are consumed whole so the index list after them stays in step.
      bool bad_line = false;
      for (size_t j = 0; j < fprops.size() && !bad_line; ++j) {
        double v = 0.0;
        if (!fprops[j].is_list) { if (!next_num(v)) bad_line = true; continue; }
        if (!next_num(v) || !std::isfinite(v) || v < 0.0 ||
            v > static_cast<double>(static_cast<size_t>(le - s) / 2 + 1)) {
          bad_line = true;
          break;
        }
        const auto cnt = static_cast<uint32_t>(v);
        const bool is_index = static_cast<int>(j) == face_list;
        if (is_index) fv.reserve(cnt);
        for (uint32_t k = 0; k < cnt; ++k) {
          if (!next_num(v)) { bad_line = true; break; }
          if (!is_index) continue;
          // Not an index (negative, fractional, NaN or too big): the face is dropped below.
          const bool ok = std::isfinite(v) && v >= 0.0 && v < static_cast<double>(vert_count) && v == std::floor(v);
          fv.push_back(ok ? static_cast<uint32_t>(v) : 0xFFFFFFFFu);
        }
      }
      if (bad_line) fv.clear();
      for (size_t k = 1; k + 1 < fv.size(); ++k) {
        if (fv[0] < vert_count && fv[k] < vert_count && fv[k + 1] < vert_count) {
          mesh.indices.push_back(fv[0]);
          mesh.indices.push_back(fv[k]);
          mesh.indices.push_back(fv[k + 1]);
        }
      }
      p = (le < end) ? (le + 1) : end;
    }
  }

  if (auto_shift) mesh.global_shift = compute_auto_global_shift(rx[0], ry[0], rz[0]);
  mesh.resize_vertices(vert_count);
  for (size_t i = 0; i < vert_count; ++i) {
    mesh.vx[i] = static_cast<float>(rx[i] - mesh.global_shift[0]);
    mesh.vy[i] = static_cast<float>(ry[i] - mesh.global_shift[1]);
    mesh.vz[i] = static_cast<float>(rz[i] - mesh.global_shift[2]);
  }
  return !mesh.empty();
}

// glTF external buffers name a file *inside the glTF* — attacker-controlled. Only the .gltf
// itself was granted by the user (ADR-0001 §4a), so the URI may only reach a file in the same
// directory tree: relative, no root/drive, no '..', and still inside after symlink resolution.
// Otherwise a crafted .gltf could read any file and surface its bytes as vertex data.
static bool resolve_gltf_sidecar_impl(const std::string& gltf_path, const std::string& uri, fs::path& out, std::string& err) {
  const auto reject = [&]() {
    err = "glTF external buffer URI must be a relative path inside the glTF's folder: '" + uri + "'";
    return false;
  };
  fs::path rel;
  try {
    rel = utf8_path(uri);  // throws on invalid UTF-8 (H-13 fuzz): fail closed
  } catch (const std::exception&) {
    return reject();
  }
  if (rel.empty() || rel.has_root_name() || rel.has_root_directory() || uri.find(':') != std::string::npos) {
    return reject();
  }
  for (const auto& part : rel) {
    if (part == "..") return reject();
  }
  // Fail closed on every step: a failed resolution must never fall back to the working directory.
  std::error_code ec;
  const fs::path abs_gltf = fs::absolute(utf8_path(gltf_path), ec);
  if (ec) return reject();
  const fs::path dir = fs::weakly_canonical(abs_gltf.parent_path(), ec);
  if (ec || dir.empty() || !dir.has_root_path()) return reject();
  const fs::path full = fs::weakly_canonical(dir / rel, ec);
  if (ec || full.empty()) return reject();
  auto d = dir.begin();
  auto f = full.begin();
  for (; d != dir.end(); ++d, ++f) {
    if (f == full.end() || *d != *f) return reject();
  }
  if (f == full.end()) return reject();  // must name something *below* the folder
  out = full;
  return true;
}

// ---------------------------------------------------------------------------------------------
// glTF 2.0 / GLB (H-13): parsed with a real JSON DOM; every buffer, bufferView and accessor is
// bounds-checked against its own declared length; the default scene's node hierarchy is walked
// and each node's `matrix` or TRS is applied to the mesh primitives it instances.
// ---------------------------------------------------------------------------------------------

struct GltfSpan {
  const uint8_t* data = nullptr;
  uint64_t len = 0;
};

struct GltfView {
  bool ok = false;
  GltfSpan span;
  uint64_t stride = 0;
};

struct GltfAccessor {
  const uint8_t* base = nullptr;
  uint64_t count = 0;
  uint64_t stride = 0;
  uint64_t comp_type = 0;
};

using Mat4d = std::array<double, 16>;  // column-major, as glTF stores it

constexpr Mat4d kIdentity4 = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
// Instanced output cap: a node graph may reuse one mesh many times (exponentially, via a DAG).
constexpr uint64_t kMaxGltfVertices = uint64_t{1} << 28;
constexpr uint64_t kMaxGltfIndices = uint64_t{1} << 29;  // review (H-13): 2 GiB of uint32
constexpr uint64_t kMaxGltfNodeVisits = 1'000'000;
constexpr int kMaxGltfNodeDepth = 64;

Mat4d mat4_mul(const Mat4d& a, const Mat4d& b) {
  Mat4d r{};
  for (int c = 0; c < 4; ++c) {
    for (int rr = 0; rr < 4; ++rr) {
      double s = 0.0;
      for (int k = 0; k < 4; ++k) s += a[k * 4 + rr] * b[c * 4 + k];
      r[c * 4 + rr] = s;
    }
  }
  return r;
}

bool read_numbers(const json::Value* v, size_t n, double* out) {
  if (!v || !v->is_array() || v->arr.size() != n) return false;
  for (size_t i = 0; i < n; ++i) {
    if (!v->arr[i].is_number()) return false;
    out[i] = v->arr[i].number;
  }
  return true;
}

/// A node's local transform: `matrix`, else translation * rotation * scale.
bool gltf_node_matrix(const json::Value& node, Mat4d& m) {
  if (const json::Value* mat = node.get("matrix")) return read_numbers(mat, 16, m.data());
  double t[3] = {0, 0, 0}, q[4] = {0, 0, 0, 1}, s[3] = {1, 1, 1};
  if (node.get("translation") && !read_numbers(node.get("translation"), 3, t)) return false;
  if (node.get("rotation") && !read_numbers(node.get("rotation"), 4, q)) return false;
  if (node.get("scale") && !read_numbers(node.get("scale"), 3, s)) return false;
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  const double r[9] = {1 - 2 * (y * y + z * z), 2 * (x * y + z * w),     2 * (x * z - y * w),
                       2 * (x * y - z * w),     1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
                       2 * (x * z + y * w),     2 * (y * z - x * w),     1 - 2 * (x * x + y * y)};
  m = {r[0] * s[0], r[1] * s[0], r[2] * s[0], 0, r[3] * s[1], r[4] * s[1], r[5] * s[1], 0,
       r[6] * s[2], r[7] * s[2], r[8] * s[2], 0, t[0],        t[1],        t[2],        1};
  return true;
}

bool base64_decode(std::string_view in, std::vector<uint8_t>& out) {
  auto val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
  };
  out.clear();
  out.reserve(in.size() / 4 * 3);
  uint32_t acc = 0;
  int bits = 0;
  for (const char c : in) {
    if (c == '=') break;
    const int v = val(c);
    if (v < 0) return false;
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
    }
  }
  return true;
}

bool load_gltf_glb_mesh(const std::string& path, bool auto_shift, TriangleMesh& mesh, std::string& err,
                        ParsePoll& poll, size_t& skipped_parts) {
  MappedFile mf;
  if (!mf.open(path, &err)) return false;

  std::string_view json_text;
  GltfSpan glb_bin;
  const bool is_glb = (mf.size() >= 12 && std::memcmp(mf.data(), "glTF", 4) == 0);
  if (is_glb) {
    uint64_t offset = 12;
    while (range_ok(offset, 8, mf.size())) {
      uint32_t chunk_len = 0, chunk_type = 0;
      std::memcpy(&chunk_len, mf.data() + offset, 4);
      std::memcpy(&chunk_type, mf.data() + offset + 4, 4);
      offset += 8;
      if (!range_ok(offset, chunk_len, mf.size())) break;
      if (chunk_type == 0x4E4F534Au && json_text.empty()) {  // JSON
        json_text = std::string_view(reinterpret_cast<const char*>(mf.data() + offset), chunk_len);
      } else if (chunk_type == 0x004E4942u && !glb_bin.data) {  // BIN
        glb_bin = {mf.data() + offset, chunk_len};
      }
      offset += chunk_len;
    }
  } else {
    json_text = std::string_view(reinterpret_cast<const char*>(mf.data()), mf.size());
  }
  // The GLB JSON chunk is space-padded; a UTF-8 BOM is tolerated for .gltf.
  while (!json_text.empty() && (json_text.back() == ' ' || json_text.back() == '\0')) json_text.remove_suffix(1);
  if (json_text.size() >= 3 && std::memcmp(json_text.data(), "\xEF\xBB\xBF", 3) == 0) json_text.remove_prefix(3);

  json::Value root;
  if (json_text.empty() || !json::parse(json_text, root) || !root.is_object()) {
    err = "glTF/GLB JSON is missing or malformed";
    return false;
  }
  static const json::Value kEmpty;
  auto array_of = [&](const char* key) -> const std::vector<json::Value>& {
    const json::Value* v = root.get(key);
    return (v && v->is_array()) ? v->arr : kEmpty.arr;
  };
  const auto& j_buffers = array_of("buffers");
  const auto& j_views = array_of("bufferViews");
  const auto& j_accessors = array_of("accessors");
  const auto& j_meshes = array_of("meshes");
  const auto& j_nodes = array_of("nodes");
  const auto& j_scenes = array_of("scenes");

  // Buffers: GLB BIN chunk, data: URI, or a sidecar file confined to the glTF's folder.
  std::vector<GltfSpan> buffers(j_buffers.size());
  std::vector<std::vector<uint8_t>> owned(j_buffers.size());
  for (size_t i = 0; i < j_buffers.size(); ++i) {
    const json::Value& b = j_buffers[i];
    uint64_t byte_len = 0;
    if (!json::as_index(b.get("byteLength"), byte_len)) {
      err = "glTF/GLB buffer " + std::to_string(i) + " has no valid byteLength";
      return false;
    }
    const json::Value* uri_v = b.get("uri");
    const std::string uri = (uri_v && uri_v->is_string()) ? uri_v->str : std::string();
    GltfSpan src;
    if (uri.empty()) {
      if (is_glb && i == 0) src = glb_bin;
    } else if (uri.rfind("data:", 0) == 0) {
      const size_t comma = uri.find(',');
      if (comma == std::string::npos || uri.substr(0, comma).find(";base64") == std::string::npos ||
          !base64_decode(std::string_view(uri).substr(comma + 1), owned[i])) {
        err = "glTF/GLB buffer " + std::to_string(i) + " has an unsupported data URI";
        return false;
      }
      src = {owned[i].data(), owned[i].size()};
    } else {
      fs::path bin_path;
      if (!resolve_gltf_sidecar_impl(path, uri, bin_path, err)) return false;
      std::ifstream ifs(bin_path, std::ios::binary);
      if (ifs) {
        owned[i].assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
        src = {owned[i].data(), owned[i].size()};
      }
    }
    // A buffer shorter than it declares is unusable (its views are rejected below).
    buffers[i] = (src.data && byte_len <= src.len) ? GltfSpan{src.data, byte_len} : GltfSpan{};
  }

  std::vector<GltfView> views(j_views.size());
  for (size_t i = 0; i < j_views.size(); ++i) {
    const json::Value& v = j_views[i];
    uint64_t buf = 0, off = 0, len = 0, stride = 0;
    if (!json::as_index(v.get("buffer"), buf) || !json::as_index_or(v.get("byteOffset"), 0, off) ||
        !json::as_index(v.get("byteLength"), len) || !json::as_index_or(v.get("byteStride"), 0, stride)) {
      continue;
    }
    if (buf >= buffers.size() || !buffers[buf].data || !range_ok(off, len, buffers[buf].len)) continue;
    if (stride != 0 && (stride < 4 || stride > 252)) continue;
    views[i] = {true, {buffers[buf].data + off, len}, stride};
  }

  // Resolves an accessor and checks that all `count` elements lie inside its bufferView.
  auto accessor = [&](uint64_t idx, const char* want_type, GltfAccessor& out) -> bool {
    if (idx >= j_accessors.size()) return false;
    const json::Value& a = j_accessors[idx];
    uint64_t bv = 0, off = 0, count = 0, comp = 0;
    if (!json::as_index(a.get("bufferView"), bv) || !json::as_index_or(a.get("byteOffset"), 0, off) ||
        !json::as_index(a.get("count"), count) || !json::as_index(a.get("componentType"), comp)) {
      return false;
    }
    const json::Value* type = a.get("type");
    if (!type || !type->is_string() || type->str != want_type) return false;
    const uint64_t comp_size = (comp == 5120 || comp == 5121) ? 1 : (comp == 5122 || comp == 5123) ? 2
                             : (comp == 5125 || comp == 5126) ? 4 : 0;
    if (comp_size == 0 || bv >= views.size() || !views[bv].ok) return false;
    const uint64_t ncomp = std::string_view(want_type) == "VEC3" ? 3 : 1;
    const uint64_t elem = comp_size * ncomp;
    const uint64_t stride = views[bv].stride ? views[bv].stride : elem;
    if (stride < elem) return false;
    if (count > 0) {
      uint64_t span = 0, need = 0;
      if (!checked_mul(count - 1, stride, span) || !checked_add(span, elem, need) ||
          !range_ok(off, need, views[bv].span.len)) {
        return false;
      }
    }
    out = {views[bv].span.data + off, count, stride, comp};
    return true;
  };

  // Mesh instances (mesh index, world matrix) from the default scene's node hierarchy.
  std::vector<std::pair<uint64_t, Mat4d>> instances;
  if (!j_nodes.empty()) {
    std::vector<uint64_t> roots;
    uint64_t scene = 0;
    if (!j_scenes.empty() && json::as_index_or(root.get("scene"), 0, scene) && scene < j_scenes.size()) {
      if (const json::Value* rn = j_scenes[scene].get("nodes"); rn && rn->is_array()) {
        for (const auto& n : rn->arr) {
          uint64_t k = 0;
          if (json::as_index(&n, k)) roots.push_back(k);
        }
      }
    } else {
      // No scene: every node that is nobody's child is a root.
      std::vector<char> is_child(j_nodes.size(), 0);
      for (const auto& n : j_nodes) {
        if (const json::Value* ch = n.get("children"); ch && ch->is_array()) {
          for (const auto& c : ch->arr) {
            uint64_t k = 0;
            if (json::as_index(&c, k) && k < is_child.size()) is_child[k] = 1;
          }
        }
      }
      for (size_t k = 0; k < j_nodes.size(); ++k) {
        if (!is_child[k]) roots.push_back(k);
      }
    }
    struct Item {
      uint64_t node;
      Mat4d parent;
      int depth;
    };
    std::vector<Item> stack;
    for (auto it = roots.rbegin(); it != roots.rend(); ++it) stack.push_back({*it, kIdentity4, 0});
    uint64_t visits = 0;
    while (!stack.empty()) {
      const Item item = stack.back();
      stack.pop_back();
      if (item.node >= j_nodes.size()) continue;
      if (item.depth > kMaxGltfNodeDepth || ++visits > kMaxGltfNodeVisits) {
        err = "glTF/GLB node hierarchy is cyclic or too large";
        return false;
      }
      const json::Value& node = j_nodes[item.node];
      Mat4d local;
      if (!gltf_node_matrix(node, local)) {
        err = "glTF/GLB node " + std::to_string(item.node) + " has an invalid transform";
        return false;
      }
      const Mat4d world = mat4_mul(item.parent, local);
      uint64_t mesh_idx = 0;
      if (json::as_index(node.get("mesh"), mesh_idx) && mesh_idx < j_meshes.size()) instances.emplace_back(mesh_idx, world);
      if (const json::Value* ch = node.get("children"); ch && ch->is_array()) {
        for (auto c = ch->arr.rbegin(); c != ch->arr.rend(); ++c) {
          uint64_t k = 0;
          if (json::as_index(&*c, k)) stack.push_back({k, world, item.depth + 1});
        }
      }
    }
  } else {
    // No node hierarchy: every mesh once, untransformed.
    for (size_t m = 0; m < j_meshes.size(); ++m) instances.emplace_back(m, kIdentity4);
  }

  // BL-055: what the instances add up to, counted before any of it is allocated. A node DAG can
  // instance one mesh exponentially often, so the sum is checked against the caps first: a hostile
  // file is rejected without allocating, and a valid one is reserved once. Each mesh is counted
  // once; a primitive the main pass rejects counts its accessors' declared sizes (never fewer).
  std::vector<std::pair<uint64_t, uint64_t>> per_mesh(j_meshes.size(), {0, 0});  // (vertices, indices)
  std::vector<size_t> not_triangles(j_meshes.size(), 0);  // BL-037: parts of each mesh that are skipped
  for (size_t m = 0; m < j_meshes.size(); ++m) {
    const json::Value* prims = j_meshes[m].get("primitives");
    if (!prims || !prims->is_array()) continue;
    for (const json::Value& prim : prims->arr) {
      uint64_t mode = 4;
      if (!json::as_index_or(prim.get("mode"), 4, mode) || mode != 4) {
        ++not_triangles[m];
        continue;
      }
      const json::Value* attrs = prim.get("attributes");
      uint64_t pos_idx = 0, idx_idx = 0;
      GltfAccessor pos, ia;
      if (!attrs || !json::as_index(attrs->get("POSITION"), pos_idx) || !accessor(pos_idx, "VEC3", pos)) continue;
      const uint64_t prim_indices = !json::as_index(prim.get("indices"), idx_idx) ? pos.count / 3 * 3
                                    : accessor(idx_idx, "SCALAR", ia)            ? ia.count / 3 * 3
                                                                                 : 0;
      // Accessor counts are bounded by their buffer, so these sums cannot wrap.
      per_mesh[m].first += pos.count;
      per_mesh[m].second += prim_indices;
    }
  }
  uint64_t total_vertices = 0, total_indices = 0;
  for (const auto& inst : instances) {
    skipped_parts += std::exchange(not_triangles[inst.first], 0);  // a part used many times counts once
    total_vertices += per_mesh[inst.first].first;
    total_indices += per_mesh[inst.first].second;
    if (total_vertices > kMaxGltfVertices) {
      err = "glTF/GLB instances more vertices than supported";
      return false;
    }
    if (total_indices > kMaxGltfIndices) {
      err = "glTF/GLB instances more indices than supported";
      return false;
    }
  }
  // BL-084: the fixed caps alone admit a load peaking near 40 GB; the mesh must also fit the machine.
  if (!detail::gltf_instancing_fits_ram(total_vertices, total_indices, get_system_info().total_ram_bytes)) {
    err = "glTF/GLB instances a mesh too large for this computer's memory";
    return false;
  }

  // BL-084: vertices are staged straight into the float output, relative to the global shift taken
  // from the first vertex (the same double arithmetic as before, without a double copy of the mesh).
  mesh.resize_vertices(static_cast<size_t>(total_vertices));
  size_t vi = 0;
  std::vector<uint32_t> indices;
  indices.reserve(total_indices);
  uint64_t bytes_done = 0;
  bool saw_position = false;
  for (const auto& [mesh_idx, mtx] : instances) {
    const json::Value* prims = j_meshes[mesh_idx].get("primitives");
    if (!prims || !prims->is_array()) continue;
    for (const json::Value& prim : prims->arr) {
      uint64_t mode = 4;
      if (!json::as_index_or(prim.get("mode"), 4, mode) || mode != 4) continue;  // triangles only
      const json::Value* attrs = prim.get("attributes");
      uint64_t pos_idx = 0;
      if (!attrs || !json::as_index(attrs->get("POSITION"), pos_idx)) continue;
      saw_position = true;
      GltfAccessor pos;
      if (!accessor(pos_idx, "VEC3", pos) || pos.comp_type != 5126) {
        err = "glTF/GLB POSITION accessor invalid";
        return false;
      }
      const size_t base = vi;
      if (pos.count > total_vertices - vi) {  // cannot happen: the pre-count saw this accessor
        err = "glTF/GLB POSITION accessor invalid";
        return false;
      }
      for (uint64_t i = 0; i < pos.count; ++i) {
        if (!poll(bytes_done + i * 12u)) {
          err = kMeshLoadCancelled;
          return false;
        }
        float p3[3];
        std::memcpy(p3, pos.base + i * pos.stride, 12);
        const double x = p3[0], y = p3[1], z = p3[2];
        const double wx = mtx[0] * x + mtx[4] * y + mtx[8] * z + mtx[12];
        const double wy = mtx[1] * x + mtx[5] * y + mtx[9] * z + mtx[13];
        const double wz = mtx[2] * x + mtx[6] * y + mtx[10] * z + mtx[14];
        if (vi == 0 && auto_shift) mesh.global_shift = compute_auto_global_shift(wx, wy, wz);
        mesh.vx[vi] = static_cast<float>(wx - mesh.global_shift[0]);
        mesh.vy[vi] = static_cast<float>(wy - mesh.global_shift[1]);
        mesh.vz[vi] = static_cast<float>(wz - mesh.global_shift[2]);
        ++vi;
      }
      bytes_done += pos.count * 12u;

      uint64_t idx_idx = 0;
      if (json::as_index(prim.get("indices"), idx_idx)) {
        if (idx_idx < j_accessors.size()) {
          const json::Value* ct = j_accessors[idx_idx].get("componentType");
          uint64_t c = 0;
          if (json::as_index(ct, c) && c != 5121 && c != 5123 && c != 5125) {
            err = "glTF/GLB indices accessor has an unsupported componentType";
            return false;
          }
        }
        GltfAccessor ia;
        if (!accessor(idx_idx, "SCALAR", ia)) {
          err = "glTF/GLB indices buffer truncated or invalid";
          return false;
        }
        const uint64_t tris = ia.count / 3;
        for (uint64_t t = 0; t < tris; ++t) {
          if (!poll(bytes_done + t * 12u)) {
            err = kMeshLoadCancelled;
            return false;
          }
          uint32_t tri[3];
          bool ok = true;
          for (int k = 0; k < 3; ++k) {
            const uint8_t* src = ia.base + (t * 3 + static_cast<uint64_t>(k)) * ia.stride;
            uint32_t v = 0;
            if (ia.comp_type == 5121) v = *src;
            else if (ia.comp_type == 5123) { uint16_t s = 0; std::memcpy(&s, src, 2); v = s; }
            else std::memcpy(&v, src, 4);
            ok = ok && v < pos.count;  // out-of-range triangles are dropped, never kept
            tri[k] = static_cast<uint32_t>(base + v);
          }
          if (ok) indices.insert(indices.end(), tri, tri + 3);
        }
        bytes_done += tris * 12u;
      } else {
        for (uint64_t t = 0; t + 2 < pos.count; t += 3) {
          for (uint64_t k = 0; k < 3; ++k) indices.push_back(static_cast<uint32_t>(base + t + k));
        }
      }
    }
  }

  if (!saw_position && skipped_parts > 0) {
    err = "This glTF file has only points, lines, triangle strips or fans; plain triangles are needed";
    return false;
  }
  if (!saw_position) {
    err = "glTF/GLB missing POSITION accessor";
    return false;
  }
  if (vi == 0 || indices.empty()) {
    err = "glTF/GLB contains no triangles";
    return false;
  }
  if (vi != mesh.vx.size()) mesh.resize_vertices(vi);
  mesh.indices = std::move(indices);
  return !mesh.empty();
}

} // namespace

namespace detail {
bool resolve_gltf_sidecar(const std::string& gltf_path, const std::string& uri, std::filesystem::path& out, std::string& err) {
  return resolve_gltf_sidecar_impl(gltf_path, uri, out, err);
}

std::optional<uint32_t> glb_container_length(uint64_t json_bytes, uint64_t bin_bytes) {
  const uint64_t pad4 = 3u;
  if (json_bytes > (uint64_t{1} << 40) || bin_bytes > (uint64_t{1} << 40)) return std::nullopt;
  const uint64_t total = 12u + 8u + ((json_bytes + pad4) & ~pad4) + 8u + ((bin_bytes + pad4) & ~pad4);
  if (total > std::numeric_limits<uint32_t>::max()) return std::nullopt;
  return static_cast<uint32_t>(total);
}

std::optional<uint32_t> binary_stl_triangle_count(uint64_t triangles) {
  if (triangles > std::numeric_limits<uint32_t>::max()) return std::nullopt;
  return static_cast<uint32_t>(triangles);
}
}  // namespace detail

// =============================================================================
// TriangleMesh Core Methods
// =============================================================================

void TriangleMesh::recompute_bounds() noexcept {
  bounds = compute_bounds_soa(vx.data(), vy.data(), vz.data(), vertex_count());
}

AABB3d TriangleMesh::global_bounds() const noexcept {
  AABB3d gb{};
  if (!bounds.valid) return gb;
  gb.min_x = static_cast<double>(bounds.min_x) + global_shift[0];
  gb.min_y = static_cast<double>(bounds.min_y) + global_shift[1];
  gb.min_z = static_cast<double>(bounds.min_z) + global_shift[2];
  gb.max_x = static_cast<double>(bounds.max_x) + global_shift[0];
  gb.max_y = static_cast<double>(bounds.max_y) + global_shift[1];
  gb.max_z = static_cast<double>(bounds.max_z) + global_shift[2];
  gb.valid = true;
  return gb;
}

void TriangleMesh::compute_normals_and_pseudonormals() {
  const size_t nv = vertex_count();
  const size_t nt = triangle_count();
  if (nv == 0 || nt == 0) return;

  face_normals.assign(nt * 3, 0.0f);
  std::vector<double> v_acc(nv * 3, 0.0);
  std::unordered_map<uint64_t, std::array<double, 3>> edge_acc;
  edge_acc.reserve(nt * 2);

  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = indices[t * 3 + 0];
    const uint32_t i1 = indices[t * 3 + 1];
    const uint32_t i2 = indices[t * 3 + 2];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;

    const double ax = vx[i0], ay = vy[i0], az = vz[i0];
    const double bx = vx[i1], by = vy[i1], bz = vz[i1];
    const double cx = vx[i2], cy = vy[i2], cz = vz[i2];

    const double abx = bx - ax, aby = by - ay, abz = bz - az;
    const double acx = cx - ax, acy = cy - ay, acz = cz - az;
    const double bcx = cx - bx, bcy = cy - by, bcz = cz - bz;

    double fnx = aby * acz - abz * acy;
    double fny = abz * acx - abx * acz;
    double fnz = abx * acy - aby * acx;
    const double fn_len = std::sqrt(fnx * fnx + fny * fny + fnz * fnz);
    if (fn_len > 1e-15) {
      fnx /= fn_len; fny /= fn_len; fnz /= fn_len;
    } else {
      fnx = 0.0; fny = 0.0; fnz = 1.0;
    }

    face_normals[t * 3 + 0] = static_cast<float>(fnx);
    face_normals[t * 3 + 1] = static_cast<float>(fny);
    face_normals[t * 3 + 2] = static_cast<float>(fnz);

    // Baerentzen & Aanaes (2005) angle-weighted vertex pseudonormals
    const double lab = std::sqrt(abx * abx + aby * aby + abz * abz);
    const double lac = std::sqrt(acx * acx + acy * acy + acz * acz);
    const double lbc = std::sqrt(bcx * bcx + bcy * bcy + bcz * bcz);
    if (lab > 1e-12 && lac > 1e-12 && lbc > 1e-12) {
      const double a0 = std::acos(std::clamp((abx * acx + aby * acy + abz * acz) / (lab * lac), -1.0, 1.0));
      const double a1 = std::acos(std::clamp(((-abx) * bcx + (-aby) * bcy + (-abz) * bcz) / (lab * lbc), -1.0, 1.0));
      const double a2 = std::max(0.0, 3.14159265358979323846 - a0 - a1);

      v_acc[i0 * 3 + 0] += a0 * fnx; v_acc[i0 * 3 + 1] += a0 * fny; v_acc[i0 * 3 + 2] += a0 * fnz;
      v_acc[i1 * 3 + 0] += a1 * fnx; v_acc[i1 * 3 + 1] += a1 * fny; v_acc[i1 * 3 + 2] += a1 * fnz;
      v_acc[i2 * 3 + 0] += a2 * fnx; v_acc[i2 * 3 + 1] += a2 * fny; v_acc[i2 * 3 + 2] += a2 * fnz;
    }

    // Edge pseudonormals = sum of adjacent unit face normals
    const uint64_t e0 = edge_key(i0, i1);
    const uint64_t e1 = edge_key(i1, i2);
    const uint64_t e2 = edge_key(i2, i0);
    auto& acc0 = edge_acc[e0]; acc0[0] += fnx; acc0[1] += fny; acc0[2] += fnz;
    auto& acc1 = edge_acc[e1]; acc1[0] += fnx; acc1[1] += fny; acc1[2] += fnz;
    auto& acc2 = edge_acc[e2]; acc2[0] += fnx; acc2[1] += fny; acc2[2] += fnz;
  }

  enable_normals(nv);
  for (size_t i = 0; i < nv; ++i) {
    double nx = v_acc[i * 3 + 0], ny = v_acc[i * 3 + 1], nz = v_acc[i * 3 + 2];
    normalize3(nx, ny, nz);
    vnx[i] = static_cast<float>(nx);
    vny[i] = static_cast<float>(ny);
    vnz[i] = static_cast<float>(nz);
  }

  edge_pseudonormals.assign(nt * 9, 0.0f);
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = indices[t * 3 + 0];
    const uint32_t i1 = indices[t * 3 + 1];
    const uint32_t i2 = indices[t * 3 + 2];
    const uint64_t ek[3] = {edge_key(i0, i1), edge_key(i1, i2), edge_key(i2, i0)};
    for (int e = 0; e < 3; ++e) {
      auto v = edge_acc[ek[e]];
      normalize3(v[0], v[1], v[2]);
      edge_pseudonormals[t * 9 + e * 3 + 0] = static_cast<float>(v[0]);
      edge_pseudonormals[t * 9 + e * 3 + 1] = static_cast<float>(v[1]);
      edge_pseudonormals[t * 9 + e * 3 + 2] = static_cast<float>(v[2]);
    }
  }
}

void TriangleMesh::compute_area_and_volume(double& out_area, double& out_vol) const noexcept {
  out_area = 0.0;
  out_vol = 0.0;
  const size_t nv = vertex_count();
  const size_t nt = triangle_count();
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = indices[t * 3 + 0];
    const uint32_t i1 = indices[t * 3 + 1];
    const uint32_t i2 = indices[t * 3 + 2];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;

    const double ax = vx[i0], ay = vy[i0], az = vz[i0];
    const double bx = vx[i1], by = vy[i1], bz = vz[i1];
    const double cx = vx[i2], cy = vy[i2], cz = vz[i2];

    const double abx = bx - ax, aby = by - ay, abz = bz - az;
    const double acx = cx - ax, acy = cy - ay, acz = cz - az;
    const double crx = aby * acz - abz * acy;
    const double cry = abz * acx - abx * acz;
    const double crz = abx * acy - aby * acx;
    out_area += 0.5 * std::sqrt(crx * crx + cry * cry + crz * crz);

    // Signed tetrahedron volume (1/6) * det([a, b, c])
    const double v6 = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
    out_vol += v6 * (1.0 / 6.0);
  }
}

PointCloud TriangleMesh::sample_points(size_t point_count, uint32_t seed, const CancellationToken* cancel,
                                       ProgressReporter* progress) const {
  PointCloud pc;
  pc.name = name + ".sampled";
  pc.global_shift = global_shift;
  const size_t nv = vertex_count();
  const size_t nt = triangle_count();
  if (nv == 0 || nt == 0 || point_count == 0) return pc;

  // Build cumulative area CDF for exact uniform area-weighted sampling
  std::vector<double> cdf(nt, 0.0);
  double total_area = 0.0;
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = indices[t * 3 + 0], i1 = indices[t * 3 + 1], i2 = indices[t * 3 + 2];
    const double abx = vx[i1] - vx[i0], aby = vy[i1] - vy[i0], abz = vz[i1] - vz[i0];
    const double acx = vx[i2] - vx[i0], acy = vy[i2] - vy[i0], acz = vz[i2] - vz[i0];
    const double crx = aby * acz - abz * acy;
    const double cry = abz * acx - abx * acz;
    const double crz = abx * acy - aby * acx;
    total_area += 0.5 * std::sqrt(crx * crx + cry * cry + crz * crz);
    cdf[t] = total_area;
  }
  if (total_area <= 1e-15) return pc;

  pc.resize_xyz_uninitialized(point_count);
  const bool copy_norm = has_normals();
  const bool copy_rgb = has_rgb();
  if (copy_norm) pc.enable_normals_uninitialized(point_count);
  if (copy_rgb) pc.enable_rgb_uninitialized(point_count);

  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::uniform_real_distribution<double> ua(0.0, total_area);

  StageProgress sampling(progress, "Sampling mesh", point_count);
  sampling.begin();
  for (size_t i = 0; i < point_count; ++i) {
    if ((i & 0xFFFFu) == 0) {
      if (cancel && cancel->is_cancelled()) return PointCloud{};
      sampling.set(i);
    }
    const double target = ua(rng);
    const auto it = std::lower_bound(cdf.begin(), cdf.end(), target);
    const size_t t = std::min<size_t>(nt - 1, static_cast<size_t>(it - cdf.begin()));
    const uint32_t i0 = indices[t * 3 + 0], i1 = indices[t * 3 + 1], i2 = indices[t * 3 + 2];

    const double r1 = std::sqrt(u01(rng));
    const double r2 = u01(rng);
    const double w0 = 1.0 - r1;
    const double w1 = r1 * (1.0 - r2);
    const double w2 = r1 * r2;

    pc.x[i] = static_cast<float>(w0 * vx[i0] + w1 * vx[i1] + w2 * vx[i2]);
    pc.y[i] = static_cast<float>(w0 * vy[i0] + w1 * vy[i1] + w2 * vy[i2]);
    pc.z[i] = static_cast<float>(w0 * vz[i0] + w1 * vz[i1] + w2 * vz[i2]);

    if (copy_norm) {
      double nx = w0 * vnx[i0] + w1 * vnx[i1] + w2 * vnx[i2];
      double ny = w0 * vny[i0] + w1 * vny[i1] + w2 * vny[i2];
      double nz = w0 * vnz[i0] + w1 * vnz[i1] + w2 * vnz[i2];
      normalize3(nx, ny, nz);
      pc.nx[i] = static_cast<float>(nx);
      pc.ny[i] = static_cast<float>(ny);
      pc.nz[i] = static_cast<float>(nz);
    }
    if (copy_rgb) {
      pc.r[i] = static_cast<uint8_t>(std::clamp(w0 * vr[i0] + w1 * vr[i1] + w2 * vr[i2], 0.0, 255.0));
      pc.g[i] = static_cast<uint8_t>(std::clamp(w0 * vg[i0] + w1 * vg[i1] + w2 * vg[i2], 0.0, 255.0));
      pc.b[i] = static_cast<uint8_t>(std::clamp(w0 * vb[i0] + w1 * vb[i1] + w2 * vb[i2], 0.0, 255.0));
    }
  }
  pc.recompute_bounds();
  return pc;
}

size_t TriangleMesh::memory_bytes() const noexcept {
  size_t total = vx.byte_size() + vy.byte_size() + vz.byte_size() +
                 vnx.byte_size() + vny.byte_size() + vnz.byte_size() +
                 vr.byte_size() + vg.byte_size() + vb.byte_size() +
                 indices.size() * sizeof(uint32_t) +
                 face_normals.size() * sizeof(float) +
                 edge_pseudonormals.size() * sizeof(float);
  for (const auto& sf : scalar_fields) total += sf.values.byte_size();
  return total;
}

// =============================================================================
// Multi-Format Mesh I/O Dispatch (OBJ, STL, PLY Mesh, glTF / GLB)
// =============================================================================

MeshLoadResult load_triangle_mesh(const std::string& path, bool auto_global_shift,
                                  const CancellationToken* cancel, ProgressReporter* progress) {
  const double t0 = now_seconds();
  MeshLoadResult res{};
  const std::string ext = lower_ext(path);
  bool ok = false;

  std::error_code size_ec;
  const uint64_t file_bytes = std::filesystem::file_size(utf8_path(path), size_ec);
  StageProgress parse(progress, "Reading mesh", size_ec ? 0 : file_bytes, 0.0f, 0.8f);
  parse.begin();
  ParsePoll poll{cancel, &parse};

  if (ext == ".obj") ok = load_obj_mesh(path, auto_global_shift, res.mesh, res.error, poll);
  else if (ext == ".stl") ok = load_stl_mesh(path, auto_global_shift, res.mesh, res.error, poll);
  else if (ext == ".ply") ok = load_ply_mesh(path, auto_global_shift, res.mesh, res.error, poll);
  else if (ext == ".glb" || ext == ".gltf") ok = load_gltf_glb_mesh(path, auto_global_shift, res.mesh, res.error, poll, res.skipped_parts);
  else res.error = "Unsupported mesh extension: " + ext;

  if (poll.cancelled || (cancel && cancel->is_cancelled())) {
    res = MeshLoadResult{};
    res.cancelled = true;
    res.error = kMeshLoadCancelled;
    return res;
  }
  if (ok) {
    report_progress(progress, 0.8f, "Computing mesh normals");
    const auto cancelled = [&]() {
      if (!cancel || !cancel->is_cancelled()) return false;
      res = MeshLoadResult{};
      res.cancelled = true;
      res.error = kMeshLoadCancelled;
      return true;
    };
    if (cancelled()) return res;
    res.mesh.name = utf8_filename(path);
    res.mesh.source_path = path;
    res.mesh.recompute_bounds();
    res.mesh.compute_normals_and_pseudonormals();
    if (cancelled()) return res;
    res.ok = true;
  }
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

bool save_triangle_mesh(const TriangleMesh& mesh, const std::string& path, bool binary, std::string* err,
                        const CancellationToken* cancel, ProgressReporter* progress) {
  if (mesh.empty()) {
    if (err) *err = "Cannot save empty mesh";
    return false;
  }
  const std::string ext = lower_ext(path);
  const size_t nv = mesh.vertex_count();
  const size_t nt = mesh.triangle_count();
  if (ext != ".obj" && ext != ".stl" && ext != ".ply" && ext != ".glb") {
    if (err) *err = "Unsupported mesh export format: " + ext;
    return false;
  }

  // BL-031: a georeferenced mesh keeps its absolute position in every format. Text formats write
  // shortest round-trip doubles (the stream default of 6 significant digits rounded UTM northings
  // to metres); binary PLY writes double positions when the mesh is shifted.
  const bool shifted = mesh.global_shift[0] != 0.0 || mesh.global_shift[1] != 0.0 || mesh.global_shift[2] != 0.0;
  const auto put = [](std::ostream& os, double v) {
    char buf[32];
    const auto r = std::to_chars(buf, buf + sizeof(buf), v);
    os.write(buf, r.ptr - buf);
  };

  // One staged stream for every format (text mode only where the format was written as text).
  const bool text_mode = ext == ".obj" || (ext == ".stl" && !binary);
  StagedFile staged(path);
  std::ofstream ofs(staged.temp_path(), text_mode ? (std::ios::out | std::ios::trunc)
                                                  : (std::ios::binary | std::ios::trunc));
  if (!ofs) {
    if (err) *err = "Cannot open mesh file for writing: " + path;
    return false;
  }
  WriteProgress wp(cancel, progress, "Writing mesh", static_cast<uint64_t>(nv) + nt);
  wp.begin();
  const auto finish = [&]() {
    ofs.close();
    if (!ofs) {
      if (err) *err = "Failed while writing mesh: " + path;
      return false;
    }
    return wp.commit(staged, err);
  };

  if (ext == ".obj") {
    ofs << "# ComparaNori Triangle Mesh\n";
    for (size_t i = 0; i < nv; ++i) {
      if (!wp.keep_going(i)) {
        if (err) *err = kWriteCancelled;
        return false;
      }
      ofs << "v ";
      put(ofs, double(mesh.vx[i]) + mesh.global_shift[0]);
      ofs << ' ';
      put(ofs, double(mesh.vy[i]) + mesh.global_shift[1]);
      ofs << ' ';
      put(ofs, double(mesh.vz[i]) + mesh.global_shift[2]);
      if (mesh.has_rgb()) {
        ofs << ' ';
        put(ofs, mesh.vr[i] / 255.0);
        ofs << ' ';
        put(ofs, mesh.vg[i] / 255.0);
        ofs << ' ';
        put(ofs, mesh.vb[i] / 255.0);
      }
      ofs << '\n';
    }
    for (size_t t = 0; t < nt; ++t) {
      if (!wp.keep_going(nv + t)) {
        if (err) *err = kWriteCancelled;
        return false;
      }
      ofs << "f " << (mesh.indices[t * 3 + 0] + 1) << ' '
          << (mesh.indices[t * 3 + 1] + 1) << ' '
          << (mesh.indices[t * 3 + 2] + 1) << '\n';
    }
    return finish();
  }

  if (ext == ".stl") {
    if (binary) {
      const auto tri_u32 = detail::binary_stl_triangle_count(nt);
      if (!tri_u32) {
        if (err) *err = "Binary STL is limited to 4,294,967,295 triangles by its format; save this mesh as PLY";
        return false;
      }
      char hdr[80] = "ComparaNori Binary STL Mesh";
      ofs.write(hdr, 80);
      ofs.write(reinterpret_cast<const char*>(&*tri_u32), 4);
      const uint16_t attr = 0;
      for (size_t t = 0; t < nt; ++t) {
        if (!wp.keep_going(nv + t)) {
          if (err) *err = kWriteCancelled;
          return false;
        }
        const float fn[3] = {
            t * 3 + 2 < mesh.face_normals.size() ? mesh.face_normals[t * 3 + 0] : 0.0f,
            t * 3 + 2 < mesh.face_normals.size() ? mesh.face_normals[t * 3 + 1] : 0.0f,
            t * 3 + 2 < mesh.face_normals.size() ? mesh.face_normals[t * 3 + 2] : 1.0f};
        ofs.write(reinterpret_cast<const char*>(fn), 12);
        for (int k = 0; k < 3; ++k) {
          const uint32_t vi = mesh.indices[t * 3 + k];
          const float v[3] = {
              static_cast<float>(mesh.vx[vi] + mesh.global_shift[0]),
              static_cast<float>(mesh.vy[vi] + mesh.global_shift[1]),
              static_cast<float>(mesh.vz[vi] + mesh.global_shift[2])};
          ofs.write(reinterpret_cast<const char*>(v), 12);
        }
        ofs.write(reinterpret_cast<const char*>(&attr), 2);
      }
      return finish();
    }
    ofs << "solid ComparaNori\n";
    for (size_t t = 0; t < nt; ++t) {
      if (!wp.keep_going(nv + t)) {
        if (err) *err = kWriteCancelled;
        return false;
      }
      ofs << "facet normal 0 0 1\n  outer loop\n";
      for (int k = 0; k < 3; ++k) {
        const uint32_t vi = mesh.indices[t * 3 + k];
        ofs << "    vertex ";
        put(ofs, double(mesh.vx[vi]) + mesh.global_shift[0]);
        ofs << ' ';
        put(ofs, double(mesh.vy[vi]) + mesh.global_shift[1]);
        ofs << ' ';
        put(ofs, double(mesh.vz[vi]) + mesh.global_shift[2]);
        ofs << '\n';
      }
      ofs << "  endloop\nendfacet\n";
    }
    ofs << "endsolid ComparaNori\n";
    return finish();
  }

  if (ext == ".ply") {
    ofs << "ply\nformat " << (binary ? "binary_little_endian 1.0\n" : "ascii 1.0\n")
        << "element vertex " << nv << "\n"
        << (shifted ? "property double x\nproperty double y\nproperty double z\n"
                    : "property float x\nproperty float y\nproperty float z\n");
    if (mesh.has_rgb()) ofs << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
    ofs << "element face " << nt << "\nproperty list uchar int vertex_indices\nend_header\n";

    if (binary) {
      for (size_t i = 0; i < nv; ++i) {
        if (!wp.keep_going(i)) {
          if (err) *err = kWriteCancelled;
          return false;
        }
        if (shifted) {
          const double v[3] = {double(mesh.vx[i]) + mesh.global_shift[0], double(mesh.vy[i]) + mesh.global_shift[1],
                               double(mesh.vz[i]) + mesh.global_shift[2]};
          ofs.write(reinterpret_cast<const char*>(v), 24);
        } else {
          const float v[3] = {mesh.vx[i], mesh.vy[i], mesh.vz[i]};
          ofs.write(reinterpret_cast<const char*>(v), 12);
        }
        if (mesh.has_rgb()) {
          const uint8_t c[3] = {mesh.vr[i], mesh.vg[i], mesh.vb[i]};
          ofs.write(reinterpret_cast<const char*>(c), 3);
        }
      }
      const uint8_t three = 3;
      for (size_t t = 0; t < nt; ++t) {
        if (!wp.keep_going(nv + t)) {
          if (err) *err = kWriteCancelled;
          return false;
        }
        ofs.write(reinterpret_cast<const char*>(&three), 1);
        const int32_t tri[3] = {
            static_cast<int32_t>(mesh.indices[t * 3 + 0]),
            static_cast<int32_t>(mesh.indices[t * 3 + 1]),
            static_cast<int32_t>(mesh.indices[t * 3 + 2])};
        ofs.write(reinterpret_cast<const char*>(tri), 12);
      }
    } else {
      for (size_t i = 0; i < nv; ++i) {
        if (!wp.keep_going(i)) {
          if (err) *err = kWriteCancelled;
          return false;
        }
        put(ofs, double(mesh.vx[i]) + mesh.global_shift[0]);
        ofs << ' ';
        put(ofs, double(mesh.vy[i]) + mesh.global_shift[1]);
        ofs << ' ';
        put(ofs, double(mesh.vz[i]) + mesh.global_shift[2]);
        if (mesh.has_rgb()) ofs << ' ' << int(mesh.vr[i]) << ' ' << int(mesh.vg[i]) << ' ' << int(mesh.vb[i]);
        ofs << '\n';
      }
      for (size_t t = 0; t < nt; ++t) {
        if (!wp.keep_going(nv + t)) {
          if (err) *err = kWriteCancelled;
          return false;
        }
        ofs << "3 " << mesh.indices[t * 3 + 0] << ' ' << mesh.indices[t * 3 + 1] << ' ' << mesh.indices[t * 3 + 2] << '\n';
      }
    }
    return finish();
  }

  if (ext == ".glb") {
    // Standard glTF 2.0 binary (.glb). Positions stay local float32; the double global shift is the
    // node's `translation` (BL-031), so readers place the mesh at its absolute position (ours reads
    // node transforms in double). Numbers are written in shortest round-trip form.
    const size_t pos_bytes = nv * 12;
    const size_t idx_bytes = nt * 12;
    const size_t bin_bytes = pos_bytes + idx_bytes;
    const size_t bin_padded = (bin_bytes + 3u) & ~size_t(3u);

    std::string js;
    const auto num = [&js](auto v) {
      char buf[32];
      const auto r = std::to_chars(buf, buf + sizeof(buf), v);
      js.append(buf, r.ptr);
    };
    const auto& sh = mesh.global_shift;
    if (!(std::isfinite(sh[0]) && std::isfinite(sh[1]) && std::isfinite(sh[2]))) {
      if (err) *err = "Cannot write a GLB: the mesh's global shift is not finite";
      return false;
    }
    js += R"({"asset":{"version":"2.0","generator":"ComparaNori"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0)";
    if (shifted) {
      js += R"(,"translation":[)";
      num(sh[0]);
      js += ',';
      num(sh[1]);
      js += ',';
      num(sh[2]);
      js += ']';
    }
    js += R"(}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],"buffers":[{"byteLength":)";
    num(static_cast<uint64_t>(bin_bytes));
    js += R"(}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)";
    num(static_cast<uint64_t>(pos_bytes));
    js += R"(,"target":34962},{"buffer":0,"byteOffset":)";
    num(static_cast<uint64_t>(pos_bytes));
    js += R"(,"byteLength":)";
    num(static_cast<uint64_t>(idx_bytes));
    js += R"(,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":)";
    num(static_cast<uint64_t>(nv));
    // min / max must equal the data's float32 extremes exactly (glTF 2.0, accessor bounds).
    js += R"(,"type":"VEC3","min":[)";
    num(mesh.bounds.min_x);
    js += ',';
    num(mesh.bounds.min_y);
    js += ',';
    num(mesh.bounds.min_z);
    js += R"(],"max":[)";
    num(mesh.bounds.max_x);
    js += ',';
    num(mesh.bounds.max_y);
    js += ',';
    num(mesh.bounds.max_z);
    js += R"(]},{"bufferView":1,"componentType":5125,"count":)";
    num(static_cast<uint64_t>(nt * 3));
    js += R"(,"type":"SCALAR"}]})";
    std::string json_str = std::move(js);
    while (json_str.size() % 4 != 0) json_str.push_back(' ');

    // BL-031: the container's length fields are uint32; refuse rather than write a corrupt file.
    const auto total = detail::glb_container_length(json_str.size(), bin_bytes);
    if (!total) {
      if (err) *err = "GLB is limited to 4 GiB by the glTF format; save this mesh as PLY or OBJ";
      return false;
    }
    const uint32_t total_len = *total;

    const uint32_t hdr[3] = {0x46546C67u, 2u, total_len};
    ofs.write(reinterpret_cast<const char*>(hdr), 12);
    const uint32_t jhdr[2] = {static_cast<uint32_t>(json_str.size()), 0x4E4F534Au};
    ofs.write(reinterpret_cast<const char*>(jhdr), 8);
    ofs.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));

    const uint32_t bhdr[2] = {static_cast<uint32_t>(bin_padded), 0x004E4942u};
    ofs.write(reinterpret_cast<const char*>(bhdr), 8);
    for (size_t i = 0; i < nv; ++i) {
      if (!wp.keep_going(i)) {
        if (err) *err = kWriteCancelled;
        return false;
      }
      const float v[3] = {mesh.vx[i], mesh.vy[i], mesh.vz[i]};
      ofs.write(reinterpret_cast<const char*>(v), 12);
    }
    // Indices in 65,536-triangle slices so a cancel lands here too.
    constexpr size_t kTriSlice = 65536;
    for (size_t t0 = 0; t0 < nt; t0 += kTriSlice) {
      if (!wp.poll(nv + t0)) {
        if (err) *err = kWriteCancelled;
        return false;
      }
      const size_t cnt = std::min(kTriSlice, nt - t0);
      ofs.write(reinterpret_cast<const char*>(mesh.indices.data() + t0 * 3), static_cast<std::streamsize>(cnt * 12));
    }
    for (size_t p = bin_bytes; p < bin_padded; ++p) ofs.put(0);
    return finish();
  }

  return false;  // unreachable: unsupported extensions are rejected above
}

// =============================================================================
// Analytical Synthetic Mesh Builders (Icosphere & Plane)
// =============================================================================

TriangleMesh make_icosphere_mesh(float radius, int subdivisions, std::array<double, 3> shift) {
  const double t = (1.0 + std::sqrt(5.0)) * 0.5;
  std::vector<std::array<double, 3>> verts = {
      {-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0},
      {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t},
      {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
  for (auto& v : verts) normalize3(v[0], v[1], v[2]);

  std::vector<uint32_t> tris = {
      0,11,5, 0,5,1, 0,1,7, 0,7,10, 0,10,11,
      1,5,9, 5,11,4, 11,10,2, 10,7,6, 7,1,8,
      3,9,4, 3,4,2, 3,2,6, 3,6,8, 3,8,9,
      4,9,5, 2,4,11, 6,2,10, 8,6,7, 9,8,1};

  for (int s = 0; s < subdivisions; ++s) {
    std::unordered_map<uint64_t, uint32_t> mid_cache;
    auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
      const uint64_t k = edge_key(a, b);
      auto it = mid_cache.find(k);
      if (it != mid_cache.end()) return it->second;
      std::array<double, 3> m = {
          0.5 * (verts[a][0] + verts[b][0]),
          0.5 * (verts[a][1] + verts[b][1]),
          0.5 * (verts[a][2] + verts[b][2])};
      normalize3(m[0], m[1], m[2]);
      const uint32_t id = static_cast<uint32_t>(verts.size());
      verts.push_back(m);
      mid_cache.emplace(k, id);
      return id;
    };
    std::vector<uint32_t> next;
    next.reserve(tris.size() * 4);
    for (size_t i = 0; i < tris.size(); i += 3) {
      const uint32_t a = tris[i], b = tris[i + 1], c = tris[i + 2];
      const uint32_t ab = get_mid(a, b), bc = get_mid(b, c), ca = get_mid(c, a);
      next.insert(next.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
    }
    tris.swap(next);
  }

  TriangleMesh m;
  m.name = "Icosphere_Mesh";
  m.global_shift = shift;
  m.resize_vertices(verts.size());
  for (size_t i = 0; i < verts.size(); ++i) {
    m.vx[i] = static_cast<float>(verts[i][0] * radius);
    m.vy[i] = static_cast<float>(verts[i][1] * radius);
    m.vz[i] = static_cast<float>(verts[i][2] * radius);
  }
  m.indices = std::move(tris);
  m.recompute_bounds();
  m.compute_normals_and_pseudonormals();
  return m;
}

TriangleMesh make_plane_mesh(float width, float height, int segs_x, int segs_y) {
  TriangleMesh m;
  m.name = "Plane_Mesh";
  const int nx = std::max(1, segs_x);
  const int ny = std::max(1, segs_y);
  const size_t nv = static_cast<size_t>(nx + 1) * static_cast<size_t>(ny + 1);
  m.resize_vertices(nv);
  for (int iy = 0; iy <= ny; ++iy) {
    for (int ix = 0; ix <= nx; ++ix) {
      const size_t k = static_cast<size_t>(iy) * static_cast<size_t>(nx + 1) + static_cast<size_t>(ix);
      m.vx[k] = -0.5f * width + (static_cast<float>(ix) / static_cast<float>(nx)) * width;
      m.vy[k] = -0.5f * height + (static_cast<float>(iy) / static_cast<float>(ny)) * height;
      m.vz[k] = 0.0f;
    }
  }
  m.indices.reserve(static_cast<size_t>(nx) * static_cast<size_t>(ny) * 6);
  for (int iy = 0; iy < ny; ++iy) {
    for (int ix = 0; ix < nx; ++ix) {
      const uint32_t i0 = static_cast<uint32_t>(iy * (nx + 1) + ix);
      const uint32_t i1 = i0 + 1;
      const uint32_t i2 = i0 + static_cast<uint32_t>(nx + 1);
      const uint32_t i3 = i2 + 1;
      m.indices.insert(m.indices.end(), {i0, i1, i3, i0, i3, i2});
    }
  }
  m.recompute_bounds();
  m.compute_normals_and_pseudonormals();
  return m;
}

} // namespace cnori
