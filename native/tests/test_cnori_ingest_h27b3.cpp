// H-27b3: the pieces of the app's streaming-ingest path that live in the engine.
//
//  - probe_point_file reads only headers and reports what a whole load would hold in RAM.
//  - An ingested `.cnori` opens mapped, and its name can be removed at once: the cloud stays fully
//    readable (equal to a whole-file load) and the file is gone from the folder. This is what lets
//    the app delete its cache file the moment it opens it, so releasing the entity frees the disk.

#include <catch2/catch_test_macros.hpp>

#include "cnori/cnori_ingest.hpp"
#include "cnori/cnori_store.hpp"
#include "cnori/file_io.hpp"
#include "cnori/io.hpp"
#include "cnori/synthetic.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

namespace fs = std::filesystem;

namespace {

const std::string kLas = CNORI_LAZPERF_TESTDATA;

struct TempDir {
  TempDir() {
    std::random_device rd;
    path = fs::temp_directory_path() / ("cnori-h27b3-" + std::to_string(rd()));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  std::string file(const std::string& name) const { return cnori::path_to_utf8(path / name); }
  size_t entry_count() const {
    size_t n = 0;
    for ([[maybe_unused]] const auto& e : fs::directory_iterator(path)) ++n;
    return n;
  }
  fs::path path;
};

}  // namespace

TEST_CASE("H-27b3: probe_point_file reads headers, row bytes match the .cnori columns", "[h27b3]") {
  TempDir dir;
  SECTION("LAS: records and row bytes") {
    const std::string las = kLas + "/autzen_trim.las";
    const auto p = cnori::probe_point_file(las, {});
    INFO(p.error);
    REQUIRE(p.ok);
    CHECK(p.streamable);
    REQUIRE(p.scan_records.size() == 1);
    const auto loaded = cnori::load_point_cloud(las, {});
    REQUIRE(loaded.ok);
    CHECK(p.scan_records[0] == loaded.clouds[0].size());
    CHECK(p.estimated_bytes == p.scan_records[0] * p.scan_row_bytes[0]);
    CHECK(p.scan_row_bytes[0] > 12u);  // xyz plus the LAS attributes
  }
  SECTION("multi-scan E57: one entry per scan") {
    cnori::SyntheticSceneOptions so;
    so.point_count = 1000;
    const auto a = cnori::generate_synthetic_scene(so);
    so.point_count = 2500;
    so.seed = 7;
    const auto b = cnori::generate_synthetic_scene(so);
    const std::string e57 = dir.file("two.e57");
    std::string err;
    REQUIRE(cnori::save_e57_multi({&a, &b}, e57, &err));
    const auto p = cnori::probe_point_file(e57, {});
    REQUIRE(p.ok);
    CHECK(p.streamable);
    REQUIRE(p.scan_records.size() == 2);
    CHECK(p.scan_records[0] == 1000);
    CHECK(p.scan_records[1] == 2500);
    CHECK(p.estimated_bytes == 1000ull * p.scan_row_bytes[0] + 2500ull * p.scan_row_bytes[1]);
  }
  SECTION("a format without a batch reader is not streamable; a broken file is an error") {
    const std::string xyz = dir.file("a.xyz");
    std::ofstream(cnori::utf8_path(xyz)) << "1 2 3\n4 5 6\n";
    const auto p = cnori::probe_point_file(xyz, {});
    CHECK(p.ok);
    CHECK_FALSE(p.streamable);
    CHECK(p.estimated_bytes == 0);

    const std::string bad = dir.file("bad.las");
    std::ofstream(cnori::utf8_path(bad), std::ios::binary) << "not a las file at all";
    const auto q = cnori::probe_point_file(bad, {});
    CHECK_FALSE(q.ok);
    CHECK_FALSE(q.error.empty());
  }
}

TEST_CASE("H-27b3: an ingested .cnori stays readable after its name is removed while mapped", "[h27b3]") {
  TempDir dir;
  const std::string las = kLas + "/autzen_trim.las";
  const std::string out = dir.file("ingest-1-1-abc-0.cnori");
  const auto ing = cnori::ingest_file_to_cnori(las, {}, 0, out, {});
  INFO(ing.error);
  REQUIRE(ing.ok);

  auto opened = cnori::open_cnori(out);
  REQUIRE(opened.ok);
  REQUIRE(opened.has_cloud);
  std::error_code ec;
  const bool removed = fs::remove(cnori::utf8_path(out), ec);
  INFO(ec.message());
  REQUIRE(removed);
  CHECK_FALSE(fs::exists(cnori::utf8_path(out)));
  CHECK(dir.entry_count() == 0);  // no spill or staged temp left either

  // Every point is still there and equals the whole-file load (as a set: .cnori is in node order).
  const auto loaded = cnori::load_point_cloud(las, {});
  REQUIRE(loaded.ok);
  const cnori::PointCloud& want = loaded.clouds[0];
  const cnori::PointCloud& got = opened.cloud;
  REQUIRE(got.size() == want.size());
  double sx = 0, sy = 0, sz = 0, wx = 0, wy = 0, wz = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    sx += got.x[i];
    sy += got.y[i];
    sz += got.z[i];
    wx += want.x[i];
    wy += want.y[i];
    wz += want.z[i];
  }
  CHECK(std::abs(sx - wx) <= 1e-6 * std::abs(wx) + 1e-3);  // sums in different orders
  CHECK(std::abs(sy - wy) <= 1e-6 * std::abs(wy) + 1e-3);
  CHECK(std::abs(sz - wz) <= 1e-6 * std::abs(wz) + 1e-3);
  CHECK(got.global_shift == want.global_shift);

  // Releasing the last reference unmaps; the space is freed with no name to clean up.
  opened = {};
  CHECK(dir.entry_count() == 0);
}
