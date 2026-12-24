// BL-031: the GLB writer keeps a mesh's double global shift as its node `translation` (our reader
// applies node transforms in double, so the absolute position comes back), writes the accessor
// bounds exactly, and refuses a file over the format's 4 GiB limit instead of writing a corrupt
// one. The reader half is also checked on a third-party glTF (native/tests/data/gltf_thirdparty,
// AGENTS §2a #8). The OBJ / PLY / ASCII STL writers keep absolute positions too.
#include <catch2/catch_test_macros.hpp>

#include "cnori/file_io.hpp"
#include "cnori/mesh.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

fs::path tmp_file(const std::string& name) {
  const fs::path dir = fs::temp_directory_path() / "cnori_glb_bl031";
  fs::create_directories(dir);
  return dir / name;
}

std::string third_party(const std::string& name) {
  return (fs::path(CNORI_REPO_ROOT_STR) / "native" / "tests" / "data" / "gltf_thirdparty" / name).string();
}

/// The JSON chunk of a GLB file (empty when the container is malformed).
std::string glb_json(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  const std::vector<char> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  if (bytes.size() < 20 || std::memcmp(bytes.data(), "glTF", 4) != 0) return {};
  uint32_t total = 0, json_len = 0, json_type = 0;
  std::memcpy(&total, bytes.data() + 8, 4);
  std::memcpy(&json_len, bytes.data() + 12, 4);
  std::memcpy(&json_type, bytes.data() + 16, 4);
  if (total != bytes.size() || json_type != 0x4E4F534Au || 20u + json_len > bytes.size()) return {};
  return std::string(bytes.data() + 20, json_len);
}

/// The numbers of the first `"key":[...]` array in `json`, parsed exactly.
std::vector<double> numbers_after(const std::string& json, const std::string& key) {
  std::vector<double> out;
  const std::string pat = "\"" + key + "\":[";
  const size_t at = json.find(pat);
  if (at == std::string::npos) return out;
  const char* p = json.data() + at + pat.size();
  const char* end = json.data() + json.size();
  while (p < end && *p != ']') {
    double v = 0.0;
    const auto r = std::from_chars(p, end, v);
    if (r.ec != std::errc()) return {};
    out.push_back(v);
    p = r.ptr;
    if (p < end && *p == ',') ++p;
  }
  return out;
}

bool has_vertex(const cnori::TriangleMesh& m, double x, double y, double z) {
  for (size_t i = 0; i < m.vertex_count(); ++i) {
    const double ax = m.vx[i] + m.global_shift[0], ay = m.vy[i] + m.global_shift[1], az = m.vz[i] + m.global_shift[2];
    if (std::abs(ax - x) < 1e-5 && std::abs(ay - y) < 1e-5 && std::abs(az - z) < 1e-5) return true;
  }
  return false;
}

}  // namespace

TEST_CASE("BL-031: a GLB keeps the global shift as its node translation, and reads back absolute",
          "[bl031][gltf][io]") {
  // UTM-like shift with fractional parts that float32 could not hold.
  const std::array<double, 3> shift = {512345.125, 5401234.5, 87.25};
  const cnori::TriangleMesh mesh = cnori::make_icosphere_mesh(12.5f, 2, shift);
  const fs::path path = tmp_file("georef.glb");
  std::string err;
  REQUIRE(cnori::save_triangle_mesh(mesh, cnori::path_to_utf8(path), true, &err));

  const std::string json = glb_json(path);
  REQUIRE_FALSE(json.empty());
  // The translation is the shift, exactly (shortest round-trip doubles).
  const auto t = numbers_after(json, "translation");
  REQUIRE(t.size() == 3);
  CHECK(t[0] == shift[0]);
  CHECK(t[1] == shift[1]);
  CHECK(t[2] == shift[2]);
  // Accessor bounds equal the float32 data extremes exactly.
  const auto mn = numbers_after(json, "min");
  const auto mx = numbers_after(json, "max");
  REQUIRE(mn.size() == 3);
  REQUIRE(mx.size() == 3);
  CHECK(static_cast<float>(mn[0]) == mesh.bounds.min_x);
  CHECK(static_cast<float>(mn[1]) == mesh.bounds.min_y);
  CHECK(static_cast<float>(mn[2]) == mesh.bounds.min_z);
  CHECK(static_cast<float>(mx[0]) == mesh.bounds.max_x);
  CHECK(static_cast<float>(mx[1]) == mesh.bounds.max_y);
  CHECK(static_cast<float>(mx[2]) == mesh.bounds.max_z);
  CHECK(mn[0] == static_cast<double>(mesh.bounds.min_x));

  // Read back with an auto shift: every vertex is at its absolute position (local + shift).
  const auto r = cnori::load_triangle_mesh(cnori::path_to_utf8(path), true);
  INFO(r.error);
  REQUIRE(r.ok);
  REQUIRE(r.mesh.vertex_count() == mesh.vertex_count());
  REQUIRE(r.mesh.indices == mesh.indices);
  CHECK(r.mesh.global_shift[0] != 0.0);
  double worst = 0.0;
  for (size_t i = 0; i < mesh.vertex_count(); ++i) {
    const double dx = (r.mesh.vx[i] + r.mesh.global_shift[0]) - (mesh.vx[i] + shift[0]);
    const double dy = (r.mesh.vy[i] + r.mesh.global_shift[1]) - (mesh.vy[i] + shift[1]);
    const double dz = (r.mesh.vz[i] + r.mesh.global_shift[2]) - (mesh.vz[i] + shift[2]);
    worst = std::max({worst, std::abs(dx), std::abs(dy), std::abs(dz)});
  }
  INFO("worst absolute error " << worst << " m");
  CHECK(worst < 1e-4);
}

TEST_CASE("BL-031: a GLB of an unshifted mesh has no translation and reads back unchanged", "[bl031][gltf][io]") {
  const cnori::TriangleMesh mesh = cnori::make_icosphere_mesh(3.0f, 1);
  const fs::path path = tmp_file("local.glb");
  std::string err;
  REQUIRE(cnori::save_triangle_mesh(mesh, cnori::path_to_utf8(path), true, &err));
  const std::string json = glb_json(path);
  REQUIRE_FALSE(json.empty());
  CHECK(json.find("translation") == std::string::npos);
  const auto r = cnori::load_triangle_mesh(cnori::path_to_utf8(path), true);
  REQUIRE(r.ok);
  REQUIRE(r.mesh.vertex_count() == mesh.vertex_count());
  for (size_t i = 0; i < mesh.vertex_count(); ++i) {
    REQUIRE(r.mesh.vx[i] == mesh.vx[i]);
    REQUIRE(r.mesh.vy[i] == mesh.vy[i]);
    REQUIRE(r.mesh.vz[i] == mesh.vz[i]);
  }
}

TEST_CASE("BL-031: the GLB container length must fit the format's uint32 fields", "[bl031][gltf][io]") {
  using cnori::detail::glb_container_length;
  CHECK(glb_container_length(0, 0) == 28u);
  CHECK(glb_container_length(5, 6) == 12u + 8u + 8u + 8u + 8u);  // both chunks padded to 4
  // The largest container: 0xFFFFFFFC bytes (a multiple of 4).
  const uint64_t largest_bin = 0xFFFFFFFCull - 28u - 100u;
  CHECK(glb_container_length(100, largest_bin) == 0xFFFFFFFCu);
  CHECK_FALSE(glb_container_length(100, largest_bin + 1).has_value());
  CHECK_FALSE(glb_container_length(100, 5'000'000'000ull).has_value());
  CHECK_FALSE(glb_container_length(std::numeric_limits<uint64_t>::max(), 0).has_value());
  CHECK_FALSE(glb_container_length(0, std::numeric_limits<uint64_t>::max()).has_value());
}

TEST_CASE("BL-081: a binary STL never writes a triangle count cut to 32 bits", "[bl081][io]") {
  using cnori::detail::binary_stl_triangle_count;
  CHECK(binary_stl_triangle_count(0) == 0u);
  CHECK(binary_stl_triangle_count(0xFFFFFFFFull) == 0xFFFFFFFFu);
  CHECK_FALSE(binary_stl_triangle_count(0x100000000ull).has_value());
  CHECK_FALSE(binary_stl_triangle_count(std::numeric_limits<uint64_t>::max()).has_value());
}

TEST_CASE("BL-031: a third-party glTF's node translation is applied (Khronos SimpleMeshes)", "[bl031][gltf][io]") {
  // Two root nodes instance one triangle (0,0,0) (1,0,0) (0,1,0); the second is translated by +1 x.
  const auto r = cnori::load_triangle_mesh(third_party("SimpleMeshes.gltf"), false);
  INFO(r.error);
  REQUIRE(r.ok);
  REQUIRE(r.mesh.vertex_count() == 6);
  REQUIRE(r.mesh.indices.size() == 6);
  CHECK(has_vertex(r.mesh, 0, 0, 0));
  CHECK(has_vertex(r.mesh, 0, 1, 0));
  CHECK(has_vertex(r.mesh, 2, 0, 0));
  CHECK(has_vertex(r.mesh, 1, 1, 0));

  // The same geometry, georeferenced and written as GLB by us, comes back at the same absolute place.
  cnori::TriangleMesh geo = r.mesh;
  geo.global_shift = {448000.0, 5411000.0, 250.0};
  geo.recompute_bounds();
  const fs::path path = tmp_file("simple_georef.glb");
  std::string err;
  REQUIRE(cnori::save_triangle_mesh(geo, cnori::path_to_utf8(path), true, &err));
  const auto back = cnori::load_triangle_mesh(cnori::path_to_utf8(path), true);
  INFO(back.error);
  REQUIRE(back.ok);
  CHECK(has_vertex(back.mesh, 448000.0, 5411000.0, 250.0));
  CHECK(has_vertex(back.mesh, 448002.0, 5411000.0, 250.0));
  CHECK(has_vertex(back.mesh, 448001.0, 5411001.0, 250.0));
}


TEST_CASE("BL-031: OBJ, PLY and ASCII STL keep a georeferenced mesh's absolute position", "[bl031][io]") {
  // The text writers printed absolute doubles with the stream's default 6 significant digits
  // (5401234.5 -> "5.40123e+06", 4.5 m off); binary PLY wrote absolute float32 (~0.5 m steps here).
  const std::array<double, 3> shift = {512345.125, 5401234.5, 87.25};
  const cnori::TriangleMesh mesh = cnori::make_icosphere_mesh(12.5f, 2, shift);
  struct Case {
    const char* name;
    bool binary;
  };
  for (const Case c : {Case{"georef.obj", false}, Case{"georef_ascii.ply", false},
                       Case{"georef_bin.ply", true}, Case{"georef_ascii.stl", false}}) {
    INFO(c.name);
    const fs::path path = tmp_file(c.name);
    std::string err;
    REQUIRE(cnori::save_triangle_mesh(mesh, cnori::path_to_utf8(path), c.binary, &err));
    const auto r = cnori::load_triangle_mesh(cnori::path_to_utf8(path), true);
    INFO(r.error);
    REQUIRE(r.ok);
    // STL repeats each corner per facet; check that every original vertex comes back.
    double worst = 0.0;
    for (size_t i = 0; i < mesh.vertex_count(); i += 7) {
      const double x = mesh.vx[i] + shift[0], y = mesh.vy[i] + shift[1], z = mesh.vz[i] + shift[2];
      double best = 1e30;
      for (size_t k = 0; k < r.mesh.vertex_count(); ++k) {
        const double d = std::max({std::abs(r.mesh.vx[k] + r.mesh.global_shift[0] - x),
                                   std::abs(r.mesh.vy[k] + r.mesh.global_shift[1] - y),
                                   std::abs(r.mesh.vz[k] + r.mesh.global_shift[2] - z)});
        best = std::min(best, d);
      }
      worst = std::max(worst, best);
    }
    INFO("worst absolute error " << worst << " m");
    // The loaders keep local float32 near a 100 m shift: ~4e-6 m steps.
    CHECK(worst < 1e-4);
  }
}
