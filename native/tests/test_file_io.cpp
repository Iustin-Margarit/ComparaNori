// H-35 (UTF-8 paths) + H-03b part (b) (cancellable, atomic file I/O).
//
// Every writer writes a staged temporary and replaces the destination in one rename, so:
//   - a cancelled or failed save leaves an existing destination byte-identical,
//   - no temporary is left behind,
//   - folders and names with non-ASCII characters work (MSVC narrow paths use the ANSI code page).

#include <catch2/catch_test_macros.hpp>

#include "cnori/file_io.hpp"
#include "cnori/geospatial_io.hpp"
#include "cnori/gis_lidar.hpp"
#include "cnori/io.hpp"
#include "cnori/mesh.hpp"
#include "cnori/octree.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#endif

namespace fs = std::filesystem;

namespace {

// "Măsurători ș ț é 日本" spelled as UTF-8 bytes, independent of the compiler's source charset.
const std::string kNonAscii = "M\xC4\x83sur\xC4\x83tori \xC8\x99 \xC8\x9B \xC3\xA9 \xE6\x97\xA5\xE6\x9C\xAC";

struct TempDir {
  TempDir() {
    static int counter = 0;
    path = fs::temp_directory_path() /
           cnori::utf8_path("cnori-fileio-" + kNonAscii + "-" + std::to_string(++counter));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  std::string file(const std::string& name) const { return cnori::path_to_utf8(path / cnori::utf8_path(name)); }
  /// Names of every entry, to prove no staged temporary was left behind.
  std::vector<std::string> entries() const {
    std::vector<std::string> out;
    for (const auto& e : fs::directory_iterator(path)) out.push_back(cnori::path_to_utf8(e.path().filename()));
    return out;
  }
  fs::path path;
};

std::string read_bytes(const std::string& utf8) {
  std::ifstream in(cnori::utf8_path(utf8), std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_bytes(const std::string& utf8, const std::string& bytes) {
  std::ofstream out(cnori::utf8_path(utf8), std::ios::binary | std::ios::trunc);
  out << bytes;
}

bool has_temp_leftover(const TempDir& d) {
  for (const auto& n : d.entries()) {
    if (n.find(".cnori-tmp") != std::string::npos) return true;
  }
  return false;
}

cnori::PointCloud make_cloud(size_t n, bool shifted = false) {
  cnori::PointCloud c;
  c.name = "c";
  c.resize_xyz_uninitialized(n);
  c.enable_rgb_uninitialized(n);
  c.enable_intensity_uninitialized(n);
  for (size_t i = 0; i < n; ++i) {
    const float t = static_cast<float>(i);
    c.x[i] = std::fmod(t * 0.37f, 50.0f);
    c.y[i] = std::fmod(t * 0.11f, 40.0f);
    c.z[i] = 0.01f * std::sin(t);
    c.r[i] = static_cast<uint8_t>(i);
    c.g[i] = static_cast<uint8_t>(i >> 8);
    c.b[i] = 7;
    c.intensity[i] = static_cast<float>(i % 1000);
  }
  if (shifted) c.global_shift = {500000.0, 4800000.0, 100.0};
  c.recompute_bounds();
  return c;
}

/// Cancels its token at the first report at or above `at` (> 1 = never).
struct CancelAt {
  explicit CancelAt(float at)
      : at_(at), reporter([this](float p, const std::string&) {
          max_seen = std::max(max_seen, p);
          if (p >= at_) token.cancel();
        }, 0.0) {}
  float at_;
  float max_seen = -1.0f;
  cnori::CancellationToken token;
  cnori::ProgressReporter reporter;
};

using Writer = std::function<bool(const std::string& path, std::string* err, const cnori::CancellationToken*,
                                  cnori::ProgressReporter*)>;

/// The contract every writer must meet, checked in a non-ASCII folder.
void check_writer(const std::string& file_name, const Writer& write, float cancel_at) {
  TempDir dir;
  const std::string target = dir.file(file_name);

  // 1. A fresh write succeeds, reports progress and leaves no temporary.
  {
    CancelAt never(2.0f);
    std::string err;
    INFO(file_name);
    REQUIRE(write(target, &err, &never.token, &never.reporter));
    INFO("err: " << err);
    CHECK(fs::exists(cnori::utf8_path(target)));
    CHECK(fs::file_size(cnori::utf8_path(target)) > 0);
    CHECK(never.max_seen >= 0.0f);
    CHECK_FALSE(has_temp_leftover(dir));
  }

  // 2. Cancelled mid-write (from its own progress callback): fails with kWriteCancelled and the
  //    existing destination is untouched.
  {
    const std::string sentinel = "previous export, must survive a cancelled save";
    write_bytes(target, sentinel);
    CancelAt probe(cancel_at);
    std::string err;
    INFO(file_name << " cancel at " << cancel_at);
    CHECK_FALSE(write(target, &err, &probe.token, &probe.reporter));
    CHECK(probe.token.is_cancelled());
    CHECK(err == cnori::kWriteCancelled);
    CHECK(read_bytes(target) == sentinel);
    CHECK_FALSE(has_temp_leftover(dir));
  }

  // 3. Cancelled before it starts: same guarantees.
  {
    const std::string sentinel = "still the old file";
    write_bytes(target, sentinel);
    cnori::CancellationToken token;
    token.cancel();
    std::string err;
    INFO(file_name << " pre-cancelled");
    CHECK_FALSE(write(target, &err, &token, nullptr));
    CHECK(read_bytes(target) == sentinel);
    CHECK_FALSE(has_temp_leftover(dir));
  }
}

}  // namespace

TEST_CASE("utf8_path keeps non-ASCII names intact", "[io][utf8][h35]") {
  const std::string name = kNonAscii + ".ply";
  CHECK(cnori::path_to_utf8(cnori::utf8_path(name)) == name);
  CHECK(cnori::utf8_stem("C:/a/" + name) == kNonAscii);
  CHECK(cnori::utf8_extension("C:/a/" + name) == ".ply");
  CHECK(cnori::utf8_filename("C:/a/" + name) == name);
}

TEST_CASE("Point cloud writers: cancel mid-write keeps the old file; round-trip in a non-ASCII folder",
          "[io][cancel][utf8][h03b][h35]") {
  // 200k points: several 65,536-point poll windows, so a cancel lands mid-write.
  static const cnori::PointCloud cloud = make_cloud(200'000);
  static const cnori::PointCloud utm = make_cloud(200'000, true);

  const auto cloud_writer = [](const cnori::PointCloud& c, cnori::SaveOptions o) -> Writer {
    return [&c, o](const std::string& p, std::string* e, const cnori::CancellationToken* t, cnori::ProgressReporter* r) {
      return cnori::save_point_cloud(c, p, o, e, t, r);
    };
  };
  cnori::SaveOptions bin{};
  cnori::SaveOptions ascii{};
  ascii.binary = false;

  SECTION("PLY binary") { check_writer(kNonAscii + ".ply", cloud_writer(utm, bin), 0.3f); }
  SECTION("PLY ascii") { check_writer(kNonAscii + ".ply", cloud_writer(cloud, ascii), 0.3f); }
  SECTION("XYZ") { check_writer(kNonAscii + ".xyz", cloud_writer(cloud, bin), 0.3f); }
  SECTION("PTX") { check_writer(kNonAscii + ".ptx", cloud_writer(cloud, bin), 0.3f); }
  SECTION("LAS") { check_writer(kNonAscii + ".las", cloud_writer(utm, bin), 0.3f); }
  SECTION("LAZ") { check_writer(kNonAscii + ".laz", cloud_writer(utm, bin), 0.3f); }
  SECTION("E57 (encode stage)") { check_writer(kNonAscii + ".e57", cloud_writer(utm, bin), 0.3f); }
  SECTION("E57 (page flush stage)") { check_writer(kNonAscii + ".e57", cloud_writer(utm, bin), 0.85f); }
  SECTION("PCD binary") { check_writer(kNonAscii + ".pcd", cloud_writer(utm, bin), 0.3f); }
  SECTION("PCD ascii") { check_writer(kNonAscii + ".pcd", cloud_writer(cloud, ascii), 0.3f); }
  SECTION("PCD binary_compressed: cancel while packing and inside LZF") {
    // Not reachable through save_point_cloud (it writes uncompressed PCD), but a public writer.
    // No RGB: the RGB packing loop was the only one that polled before the fix.
    static const cnori::PointCloud no_rgb = [] {
      cnori::PointCloud c = make_cloud(200'000, true);
      c.r.clear_and_free();
      c.g.clear_and_free();
      c.b.clear_and_free();
      return c;
    }();
    REQUIRE_FALSE(no_rgb.has_rgb());
    const Writer pcd_lzf = [](const std::string& p, std::string* e, const cnori::CancellationToken* t,
                              cnori::ProgressReporter* r) { return cnori::save_pcd(no_rgb, p, true, true, e, t, r); };
    check_writer(kNonAscii + ".pcd", pcd_lzf, 0.1f);  // packing: [0, 0.3]
    check_writer(kNonAscii + ".pcd", pcd_lzf, 0.6f);  // LZF: [0.3, 0.95]
    TempDir dir;
    const std::string path = dir.file("lzf.pcd");
    REQUIRE(cnori::save_pcd(no_rgb, path, true, true));
    const auto loaded = cnori::load_point_cloud(path);
    REQUIRE(loaded.ok);
    CHECK(loaded.clouds[0].size() == no_rgb.size());
  }

  SECTION("round trip: every format reloads from the non-ASCII folder with the same point count") {
    TempDir dir;
    for (const char* ext : {".ply", ".xyz", ".ptx", ".las", ".laz", ".e57", ".pcd"}) {
      const std::string path = dir.file(kNonAscii + ext);
      std::string err;
      INFO(ext << ": " << err);
      REQUIRE(cnori::save_point_cloud(utm, path, {}, &err));
      const auto loaded = cnori::load_point_cloud(path);
      INFO("load error: " << loaded.error);
      REQUIRE(loaded.ok);
      REQUIRE(loaded.clouds.size() == 1);
      CHECK(loaded.clouds[0].size() == utm.size());
      // Names derived from the path stay UTF-8 (E57 stores the scan name inside the file instead).
      CHECK(loaded.clouds[0].name == (std::string(ext) == ".e57" ? utm.name : kNonAscii));
    }
  }
}

TEST_CASE("Mesh writers and loaders: cancel + UTF-8 paths", "[io][mesh][cancel][utf8][h03b][h35]") {
  // 163,842 vertices + 327,680 triangles.
  static const cnori::TriangleMesh mesh = [] {
    cnori::TriangleMesh m = cnori::make_icosphere_mesh(10.0f, 7);
    m.compute_normals_and_pseudonormals();
    return m;
  }();
  const Writer mesh_writer = [](const std::string& p, std::string* e, const cnori::CancellationToken* t,
                                cnori::ProgressReporter* r) { return cnori::save_triangle_mesh(mesh, p, true, e, t, r); };
  for (const char* ext : {".obj", ".stl", ".ply", ".glb"}) {
    DYNAMIC_SECTION("save " << ext) { check_writer(kNonAscii + ext, mesh_writer, 0.3f); }
  }

  SECTION("load: round trip, mid-flight cancel, mesh name stays UTF-8") {
    TempDir dir;
    for (const char* ext : {".obj", ".stl", ".ply", ".glb"}) {
      const std::string path = dir.file(kNonAscii + ext);
      REQUIRE(cnori::save_triangle_mesh(mesh, path));
      const auto ok = cnori::load_triangle_mesh(path);
      INFO(ext << ": " << ok.error);
      REQUIRE(ok.ok);
      CHECK(ok.mesh.triangle_count() == mesh.triangle_count());
      CHECK(ok.mesh.name == kNonAscii + ext);

      CancelAt probe(0.2f);
      const auto cancelled = cnori::load_triangle_mesh(path, true, &probe.token, &probe.reporter);
      CHECK(probe.max_seen >= 0.2f);
      CHECK(cancelled.cancelled);
      CHECK_FALSE(cancelled.ok);
      CHECK(cancelled.mesh.empty());

      // 0.8 is reported only once parsing is done, right before the normals pass.
      CancelAt late(0.8f);
      const auto late_res = cnori::load_triangle_mesh(path, true, &late.token, &late.reporter);
      CHECK(late.token.is_cancelled());
      CHECK(late_res.cancelled);
      CHECK_FALSE(late_res.ok);
      CHECK(late_res.mesh.empty());
    }
  }

  SECTION("sample_points: cancel returns an empty cloud; same seed gives the same points") {
    CancelAt probe(0.3f);
    const auto cancelled = mesh.sample_points(1'000'000, 3u, &probe.token, &probe.reporter);
    CHECK(probe.token.is_cancelled());
    CHECK(cancelled.size() == 0);
    const auto a = mesh.sample_points(70'000, 3u);
    const auto b = mesh.sample_points(70'000, 3u, nullptr, nullptr);
    REQUIRE(a.size() == 70'000);
    CHECK(a.x[69'999] == b.x[69'999]);
  }
}

TEST_CASE(".cnori cache: staged write, cancel, re-save onto the mapped source", "[io][cnori][cancel][h03b][h35]") {
  const auto built = cnori::build_morton_octree(make_cloud(200'000));
  REQUIRE(built.ok);
  const Writer w = [&](const std::string& p, std::string* e, const cnori::CancellationToken* t, cnori::ProgressReporter* r) {
    return cnori::save_cnori_cache(*built.octree, p, e, t, r);
  };
  // The payload (4 MB) is one 64 MiB slice, so the in-flight case cancels at the first report.
  check_writer(kNonAscii + ".cnori", w, 0.0f);

  TempDir dir;
  const std::string path = dir.file(kNonAscii + ".cnori");
  REQUIRE(cnori::save_cnori_cache(*built.octree, path));
  const auto opened = cnori::open_cnori_cache(path);
  REQUIRE(opened.ok);
  CHECK(opened.octree->name == kNonAscii);
  const std::string before = read_bytes(path);
  // Re-saving onto the file the octree is mapped from used to truncate its own source mid-read.
  // The staged rename replaces the directory entry and the mapping keeps the old file: POSIX
  // rename, and on Windows (H-27c) a POSIX-semantics rename (it used to refuse with error 5).
  std::vector<cnori::GpuPoint20> tile_before(opened.octree->node_point_count(0));
  opened.octree->copy_node_points(0, tile_before.data());
  std::string err;
  const bool resaved = cnori::save_cnori_cache(*opened.octree, path, &err);
  INFO(err);
  CHECK(resaved);
  CHECK(read_bytes(path) == before);  // same octree, same bytes
  std::vector<cnori::GpuPoint20> tile_after(tile_before.size());
  opened.octree->copy_node_points(0, tile_after.data());
  CHECK(std::memcmp(tile_before.data(), tile_after.data(), tile_before.size() * sizeof(cnori::GpuPoint20)) == 0);
  CHECK_FALSE(has_temp_leftover(dir));
}

TEST_CASE("Vector writers / loaders and GeoTIFF: cancel + UTF-8 paths", "[io][vector][cancel][utf8][h03b][h35]") {
  std::vector<cnori::Polyline3D> lines(5'000);
  for (size_t i = 0; i < lines.size(); ++i) {
    lines[i].layer = "L";
    lines[i].elevation = static_cast<double>(i);
    for (int k = 0; k < 12; ++k) lines[i].points.push_back({double(i), double(k), double(i)});
  }
  const auto vec_writer = [&](const char* wkt) -> Writer {
    return [&lines, wkt](const std::string& p, std::string* e, const cnori::CancellationToken* t, cnori::ProgressReporter* r) {
      return cnori::save_vector_polylines(lines, p, wkt, e, t, r);
    };
  };
  SECTION("DXF") { check_writer(kNonAscii + ".dxf", vec_writer(""), 0.3f); }
  SECTION("CSV") { check_writer(kNonAscii + ".csv", vec_writer(""), 0.3f); }
  SECTION("SHP") { check_writer(kNonAscii + ".shp", vec_writer("GEOGCS[\"WGS 84\"]"), 0.3f); }

  SECTION("Shapefile: all sidecars committed together; a stale .prj is removed when no CRS is known") {
    TempDir dir;
    const std::string shp = dir.file(kNonAscii + ".shp");
    REQUIRE(cnori::save_vector_polylines(lines, shp, "GEOGCS[\"WGS 84\"]"));
    for (const char* ext : {".shp", ".shx", ".dbf", ".prj"}) CHECK(fs::exists(dir.path / cnori::utf8_path(kNonAscii + ext)));
    REQUIRE(cnori::save_vector_polylines(lines, shp, ""));
    CHECK_FALSE(fs::exists(dir.path / cnori::utf8_path(kNonAscii + ".prj")));
    const auto loaded = cnori::load_vector_polylines(shp);
    REQUIRE(loaded.ok);
    CHECK(loaded.polylines.size() == lines.size());
    CHECK(loaded.crs_wkt.empty());
  }

  SECTION("DXF / SHP loaders: round trip and mid-flight cancel from a non-ASCII folder") {
    TempDir dir;
    for (const char* ext : {".dxf", ".shp"}) {
      const std::string path = dir.file(kNonAscii + ext);
      REQUIRE(cnori::save_vector_polylines(lines, path));
      const auto ok = cnori::load_vector_polylines(path);
      INFO(ext << ": " << ok.error);
      REQUIRE(ok.ok);
      CHECK(ok.polylines.size() == lines.size());
      CancelAt probe(0.0f);
      const auto cancelled = cnori::load_vector_polylines(path, &probe.token, &probe.reporter);
      CHECK(cancelled.cancelled);
      CHECK_FALSE(cancelled.ok);
      CHECK(cancelled.polylines.empty());
    }
  }

  SECTION("DXF / SHP loaders: a file below one poll window still honours a cancel") {
    const std::vector<cnori::Polyline3D> few(lines.begin(), lines.begin() + 10);
    TempDir dir;
    for (const char* ext : {".dxf", ".shp"}) {
      const std::string path = dir.file(std::string("small") + ext);
      REQUIRE(cnori::save_vector_polylines(few, path));
      cnori::CancellationToken token;
      token.cancel();
      const auto res = cnori::load_vector_polylines(path, &token, nullptr);
      INFO(ext);
      CHECK(res.cancelled);
      CHECK_FALSE(res.ok);
      CHECK(res.polylines.empty());
    }
  }

  SECTION("GeoTIFF: staged write; a pre-cancelled export keeps the old file") {
    cnori::RasterizeParams rp;
    rp.grid_step = 0.5f;
    const auto rast = cnori::rasterize_cloud(make_cloud(50'000), rp);
    REQUIRE(rast.ok);
    TempDir dir;
    const std::string tif = dir.file(kNonAscii + ".tif");
    REQUIRE(cnori::save_geotiff(rast.grid, tif));
    const std::string before = read_bytes(tif);
    cnori::CancellationToken token;
    token.cancel();
    std::string err;
    CHECK_FALSE(cnori::save_geotiff(rast.grid, tif, false, &err, &token));
    CHECK(err == cnori::kWriteCancelled);
    CHECK(read_bytes(tif) == before);
    CHECK(cnori::read_geotiff_info(tif).ok);
    CHECK_FALSE(has_temp_leftover(dir));
  }

  SECTION("Contour extraction: progress per level; a mid-extraction cancel returns nothing") {
    cnori::RasterizeParams rp;
    rp.grid_step = 0.5f;
    const auto rast = cnori::rasterize_cloud(make_cloud(50'000), rp);
    REQUIRE(rast.ok);
    const float interval = (rast.grid.max_height - rast.grid.min_height) / 20.0f;
    const auto plain = cnori::extract_contours(rast.grid, interval);
    REQUIRE(plain.size() > 0);

    CancelAt full(2.0f); // never reached: progress only
    const auto reported = cnori::extract_contours(rast.grid, interval, std::numeric_limits<float>::quiet_NaN(),
                                                  &full.token, &full.reporter);
    CHECK(reported.size() == plain.size());
    CHECK_FALSE(full.token.is_cancelled());

    CancelAt mid(0.5f);
    const auto cancelled = cnori::extract_contours(rast.grid, interval, std::numeric_limits<float>::quiet_NaN(),
                                                   &mid.token, &mid.reporter);
    CHECK(mid.token.is_cancelled());
    CHECK(cancelled.empty());
    CHECK(mid.max_seen < 0.6f); // stopped at the next level, not after scanning every level
  }
}

#if defined(_WIN32)
TEST_CASE("A destination held open by another program is never half-replaced", "[io][staged][h03b]") {
  TempDir dir;
  const std::string target = dir.file(kNonAscii + ".las");
  write_bytes(target, "old contents");
  // Opened without FILE_SHARE_DELETE, like a viewer that keeps the file open.
  const std::wstring wide = cnori::utf8_path(target).wstring();
  HANDLE h = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  REQUIRE(h != INVALID_HANDLE_VALUE);
  std::string err;
  const bool saved = cnori::save_point_cloud(make_cloud(1'000), target, {}, &err);
  CloseHandle(h);
  CHECK_FALSE(saved);
  CHECK(err.find("file is open") != std::string::npos);
  CHECK(read_bytes(target) == "old contents");
  CHECK_FALSE(has_temp_leftover(dir));
}

TEST_CASE("Shapefile: a locked sidecar refuses the save before any file of the set is replaced",
          "[io][staged][vector][h03b]") {
  std::vector<cnori::Polyline3D> lines(20);
  for (size_t i = 0; i < lines.size(); ++i) {
    for (int k = 0; k < 4; ++k) lines[i].points.push_back({double(i), double(k), 1.0});
  }
  TempDir dir;
  const std::string shp = dir.file(kNonAscii + ".shp");
  REQUIRE(cnori::save_vector_polylines(lines, shp, "GEOGCS[\"WGS 84\"]"));
  const std::string shp_before = read_bytes(shp);
  lines.resize(5);  // the new export differs from the old one
  for (const char* locked_ext : {".dbf", ".prj"}) {
    INFO("locked " << locked_ext);
    const std::wstring wide = cnori::utf8_path(dir.file(kNonAscii + locked_ext)).wstring();
    HANDLE h = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    REQUIRE(h != INVALID_HANDLE_VALUE);
    std::string err;
    const bool saved = cnori::save_vector_polylines(lines, shp, "GEOGCS[\"WGS 84\"]", &err);
    CloseHandle(h);
    CHECK_FALSE(saved);
    CHECK(err.find("file is open") != std::string::npos);
    CHECK(read_bytes(shp) == shp_before);  // .shp was not replaced ahead of the locked sidecar
    CHECK_FALSE(has_temp_leftover(dir));
  }
  // A read-only sidecar (attrib +R): opening it for DELETE may succeed, but the replacing rename
  // fails — the probe must catch it too (Gemini review of d6e0a33).
  for (const char* ro_ext : {".dbf", ".prj"}) {
    INFO("read-only " << ro_ext);
    const std::wstring wide = cnori::utf8_path(dir.file(kNonAscii + ro_ext)).wstring();
    const DWORD attrs = GetFileAttributesW(wide.c_str());
    REQUIRE(attrs != INVALID_FILE_ATTRIBUTES);
    REQUIRE(SetFileAttributesW(wide.c_str(), attrs | FILE_ATTRIBUTE_READONLY));
    std::string err;
    const bool saved = cnori::save_vector_polylines(lines, shp, "GEOGCS[\"WGS 84\"]", &err);
    SetFileAttributesW(wide.c_str(), attrs);  // let TempDir clean up
    CHECK_FALSE(saved);
    CHECK(err.find("read-only") != std::string::npos);
    CHECK(read_bytes(shp) == shp_before);
    CHECK_FALSE(has_temp_leftover(dir));
  }
}
#endif

TEST_CASE("StagedFile: an uncommitted temporary is removed; commit without a write fails", "[io][staged][h03b]") {
  TempDir dir;
  const std::string target = dir.file("a.bin");
  {
    cnori::StagedFile staged(target);
    std::ofstream(staged.temp_path(), std::ios::binary) << "x";
    CHECK(has_temp_leftover(dir));
  }
  CHECK_FALSE(has_temp_leftover(dir));
  CHECK_FALSE(fs::exists(cnori::utf8_path(target)));

  cnori::StagedFile nothing(target);
  std::string err;
  CHECK_FALSE(nothing.commit(&err));
  CHECK_FALSE(err.empty());
}
