// BL-068: the ingest builds its cell histogram on the bounds the LAS / LAZ header states and checks
// them in the same pass; the separate bounds pass runs only when the header is not exact.
//
// The output must not depend on that shortcut: for every file, ingesting with and without it
// gives the same bytes (and H-27b2 already checks ingest == load -> build -> save). A header that
// is too loose or too tight must be detected and fall back, not produce a different tree.

#include <catch2/catch_test_macros.hpp>

#include "cnori/cnori_ingest.hpp"
#include "cnori/file_io.hpp"
#include "cnori/io.hpp"
#include "cnori/octree.hpp"
#include "cnori/synthetic.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

const std::string kLas = CNORI_LAZPERF_TESTDATA;

struct TempDir {
  TempDir() {
    std::random_device rd;
    path = fs::temp_directory_path() / ("cnori-bl068-" + std::to_string(rd()));
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  std::string file(const std::string& n) const { return cnori::path_to_utf8(path / n); }
  fs::path path;
};

std::vector<char> read_all(const std::string& p) {
  std::ifstream f(cnori::utf8_path(p), std::ios::binary);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

/// Ingests `in` with and without the header shortcut (small buckets, so the tree above L is
/// replayed) and checks the files are equal. Returns whether the shortcut held.
bool ingest_both_ways(const TempDir& dir, const std::string& in) {
  cnori::CnoriIngestOptions io;
  io.octree.max_node_points = 2000;
  io.bucket_points = 20'000;
  io.use_header_bounds = false;
  const auto a = cnori::ingest_file_to_cnori(in, {}, 0, dir.file("a.cnori"), io);
  INFO(a.error);
  REQUIRE(a.ok);
  CHECK_FALSE(a.stats.header_bounds_used);
  io.use_header_bounds = true;
  const auto b = cnori::ingest_file_to_cnori(in, {}, 0, dir.file("b.cnori"), io);
  INFO(b.error);
  REQUIRE(b.ok);
  const auto fa = read_all(dir.file("a.cnori"));
  const auto fb = read_all(dir.file("b.cnori"));
  REQUIRE(fa.size() == fb.size());
  CHECK(std::memcmp(fa.data(), fb.data(), fa.size()) == 0);
  return b.stats.header_bounds_used;
}

void patch_double(const std::string& p, std::streamoff at, double v) {
  std::fstream f(cnori::utf8_path(p), std::ios::binary | std::ios::in | std::ios::out);
  f.seekp(at);
  f.write(reinterpret_cast<const char*>(&v), sizeof v);
}

double read_double(const std::string& p, std::streamoff at) {
  std::ifstream f(cnori::utf8_path(p), std::ios::binary);
  f.seekg(at);
  double v = 0;
  f.read(reinterpret_cast<char*>(&v), sizeof v);
  return v;
}

constexpr std::streamoff kScaleX = 131, kMaxX = 179, kMinX = 187, kMinZ = 219;  // LAS header doubles

}  // namespace

TEST_CASE("BL-068: an exact LAS / LAZ header skips the bounds pass, with identical output", "[bl068]") {
  TempDir dir;
  cnori::SyntheticSceneOptions so;
  so.point_count = 200'000;
  so.global_origin = {512000.0, 5401000.0, 300.0};  // UTM-sized: a global shift applies
  const cnori::PointCloud c = cnori::generate_synthetic_scene(so);
  std::string err;
  for (const bool laz : {false, true}) {
    INFO(laz);
    const std::string f = dir.file(laz ? "s.laz" : "s.las");
    REQUIRE(cnori::save_las_laz(c, f, laz, &err));
    CHECK(ingest_both_ways(dir, f));
  }

  // A header off the scale grid by under half a step, inside the true box (writers that take the
  // extents before quantizing, like cnori_bench --las-gen): snapped to the grid it is exact.
  const std::string base = dir.file("s.las");
  const std::string off = dir.file("offgrid.las");
  fs::copy_file(cnori::utf8_path(base), cnori::utf8_path(off));
  const double sx = read_double(base, kScaleX);
  patch_double(off, kMinX, read_double(base, kMinX) + 0.4 * sx);
  patch_double(off, kMaxX, read_double(base, kMaxX) - 0.4 * sx);
  CHECK(ingest_both_ways(dir, off));
}

TEST_CASE("BL-068: a loose or tight header falls back to the bounds pass, with identical output", "[bl068]") {
  TempDir dir;
  cnori::SyntheticSceneOptions so;
  so.point_count = 100'000;
  const cnori::PointCloud c = cnori::generate_synthetic_scene(so);
  std::string err;
  const std::string base = dir.file("base.las");
  REQUIRE(cnori::save_las_laz(c, base, false, &err));

  const std::string loose = dir.file("loose.las");
  fs::copy_file(cnori::utf8_path(base), cnori::utf8_path(loose));
  patch_double(loose, kMinX, read_double(base, kMinX) - 25.0);
  CHECK_FALSE(ingest_both_ways(dir, loose));

  const std::string tight = dir.file("tight.las");
  fs::copy_file(cnori::utf8_path(base), cnori::utf8_path(tight));
  const double mx = read_double(base, kMaxX), mn = read_double(base, kMinX);
  patch_double(tight, kMaxX, mx - 0.25 * (mx - mn));  // points lie outside the stated box
  CHECK_FALSE(ingest_both_ways(dir, tight));

  const std::string inverted = dir.file("inverted.las");
  fs::copy_file(cnori::utf8_path(base), cnori::utf8_path(inverted));
  patch_double(inverted, kMinZ, 1e9);  // min > max: no hint at all
  CHECK_FALSE(ingest_both_ways(dir, inverted));
}

TEST_CASE("BL-068: third-party LAS / LAZ files ingest the same with and without the header", "[bl068]") {
  TempDir dir;
  int used = 0;
  for (const char* name : {"autzen_trim.las", "autzen_trim.laz", "1815.las", "1815.laz", "point-color.las",
                           "point-time-1.4.las.laz", "extrabytes.laz"}) {
    INFO(name);
    const std::string f = kLas + "/" + name;
    REQUIRE(fs::exists(cnori::utf8_path(f)));
    if (ingest_both_ways(dir, f)) ++used;  // either way is fine; the bytes must match
  }
  INFO("files whose header gave the exact frame: " << used);
  SUCCEED();
}
