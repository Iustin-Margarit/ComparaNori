// BL-056: real multi-scan terrestrial survey-scanner E57 regression tests (poses, RGB, intensity,
// multi-scan pose round-trip without double-applying poses, and batch-reader parity).
#include "cnori/cloud_ops.hpp"
#include "cnori/io.hpp"
#include "cnori/point_batch_reader.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct TempFile {
  fs::path path;
  explicit TempFile(const std::string& name) : path(fs::temp_directory_path() / name) {}
  ~TempFile() {
    std::error_code ec;
    fs::remove(path, ec);
  }
};

}  // namespace

TEST_CASE("BL-056: real multi-scan survey E57 (pump.e57) applies poses once and round-trips", "[e57][bl056]") {
  const fs::path p = fs::path(CNORI_REPO_ROOT_STR) / "data" / "realworld" / "pump.e57";
  if (!fs::exists(p)) {
    SUCCEED("Optional realworld E57 fixture absent");
    return;
  }

  const auto loaded = cnori::load_e57(p.string());
  REQUIRE(loaded.ok);
  REQUIRE(loaded.clouds.size() == 5);

  const std::array<size_t, 5> expected_pts = {174479, 155201, 161619, 118053, 604638};
  size_t posed_scans = 0;
  std::vector<std::shared_ptr<const cnori::PointCloud>> ptrs;
  std::vector<const cnori::PointCloud*> raw_ptrs;
  for (size_t i = 0; i < 5; ++i) {
    const auto& c = loaded.clouds[i];
    REQUIRE(c.size() == expected_pts[i]);
    REQUIRE(c.has_rgb());
    REQUIRE(c.has_intensity());
    if (c.sensor.has_pose) ++posed_scans;
    ptrs.push_back(std::make_shared<cnori::PointCloud>(c));
    raw_ptrs.push_back(&c);
  }
  REQUIRE(posed_scans == 4);

  // Merged world bounds match CloudCompare 2.13.2 to sub-millimeter precision (proves all 5 poses).
  const auto merged = cnori::merge_clouds(ptrs, "pump_merged");
  REQUIRE(merged.size() == 1213990);
  REQUIRE(merged.bounds.min_x == Catch::Approx(-3.034407f).margin(1e-4f));
  REQUIRE(merged.bounds.min_y == Catch::Approx(-5.826109f).margin(1e-4f));
  REQUIRE(merged.bounds.min_z == Catch::Approx(-1.982432f).margin(1e-4f));
  REQUIRE(merged.bounds.max_x == Catch::Approx(1.729958f).margin(1e-4f));
  REQUIRE(merged.bounds.max_y == Catch::Approx(-0.792648f).margin(1e-4f));
  REQUIRE(merged.bounds.max_z == Catch::Approx(1.847650f).margin(1e-4f));

  // Multi-scan export -> re-import must invert and re-apply poses cleanly (never double-apply).
  TempFile tmp("cnori_bl056_pump_roundtrip.e57");
  std::string err;
  REQUIRE(cnori::save_e57_multi(raw_ptrs, tmp.path.string(), &err));
  const auto rt = cnori::load_e57(tmp.path.string());
  REQUIRE(rt.ok);
  REQUIRE(rt.clouds.size() == 5);
  for (size_t i = 0; i < 5; ++i) {
    REQUIRE(rt.clouds[i].size() == loaded.clouds[i].size());
    REQUIRE(rt.clouds[i].bounds.min_x == Catch::Approx(loaded.clouds[i].bounds.min_x).margin(1e-4f));
    REQUIRE(rt.clouds[i].bounds.min_y == Catch::Approx(loaded.clouds[i].bounds.min_y).margin(1e-4f));
    REQUIRE(rt.clouds[i].bounds.min_z == Catch::Approx(loaded.clouds[i].bounds.min_z).margin(1e-4f));
    REQUIRE(rt.clouds[i].bounds.max_x == Catch::Approx(loaded.clouds[i].bounds.max_x).margin(1e-4f));
    REQUIRE(rt.clouds[i].bounds.max_y == Catch::Approx(loaded.clouds[i].bounds.max_y).margin(1e-4f));
    REQUIRE(rt.clouds[i].bounds.max_z == Catch::Approx(loaded.clouds[i].bounds.max_z).margin(1e-4f));
  }
}

TEST_CASE("BL-056: real 5-pose terrestrial E57 (manitou.e57) matches CloudCompare bounds and batch reader", "[e57][bl056]") {
  const fs::path p = fs::path(CNORI_REPO_ROOT_STR) / "data" / "realworld" / "manitou.e57";
  if (!fs::exists(p)) {
    SUCCEED("Optional realworld E57 fixture absent");
    return;
  }

  const auto loaded = cnori::load_e57(p.string());
  REQUIRE(loaded.ok);
  REQUIRE(loaded.clouds.size() == 5);

  const std::array<size_t, 5> expected_pts = {346444, 156408, 453627, 34178, 105045};
  std::vector<std::shared_ptr<const cnori::PointCloud>> ptrs;
  for (size_t i = 0; i < 5; ++i) {
    REQUIRE(loaded.clouds[i].size() == expected_pts[i]);
    REQUIRE(loaded.clouds[i].sensor.has_pose);
    ptrs.push_back(std::make_shared<cnori::PointCloud>(loaded.clouds[i]));
  }

  const auto merged = cnori::merge_clouds(ptrs, "manitou_merged");
  REQUIRE(merged.size() == 1095702);
  REQUIRE(merged.bounds.min_x == Catch::Approx(-21.44906f).margin(1e-3f));
  REQUIRE(merged.bounds.min_y == Catch::Approx(-37.54099f).margin(1e-3f));
  REQUIRE(merged.bounds.min_z == Catch::Approx(-4.76962f).margin(1e-3f));
  REQUIRE(merged.bounds.max_x == Catch::Approx(35.63194f).margin(1e-3f));
  REQUIRE(merged.bounds.max_y == Catch::Approx(12.08770f).margin(1e-3f));
  REQUIRE(merged.bounds.max_z == Catch::Approx(17.24875f).margin(1e-3f));

  // Streaming batch reader counts every valid point across all 5 posed scans identically.
  std::string err;
  auto reader = cnori::open_point_batch_reader(p.string(), cnori::LoadOptions{}, &err);
  REQUIRE(reader != nullptr);
  REQUIRE(reader->scan_count() == 5);
  std::array<size_t, 5> batch_pts = {0, 0, 0, 0, 0};
  cnori::PointBatch batch;
  while (reader->next(batch, 65536)) {
    REQUIRE(batch.scan < 5);
    batch_pts[batch.scan] += batch.cloud.size();
  }
  REQUIRE(reader->error().empty());
  REQUIRE(batch_pts == expected_pts);
}
