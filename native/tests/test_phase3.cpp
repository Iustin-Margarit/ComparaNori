#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "cnori/cloud_ops.hpp"
#include "cnori/io.hpp"
#include "cnori/synthetic.hpp"

#include <cmath>
#include <filesystem>

namespace fs = std::filesystem;

TEST_CASE("Scalar histogram + Otsu threshold cleanly separates bimodal intensity", "[core][histogram]") {
  // Synthetic bimodal cloud: 50k building points (~0.80 intensity) + 50k vegetation (~0.18 intensity)
  cnori::PointCloud cloud;
  cloud.name = "bimodal";
  cloud.resize_xyz_uninitialized(100'000);
  cloud.enable_intensity_uninitialized(100'000);
  for (size_t i = 0; i < 50'000; ++i) {
    cloud.x[i] = static_cast<float>(i % 100);
    cloud.y[i] = static_cast<float>(i / 100);
    cloud.z[i] = 1.0f;
    cloud.intensity[i] = 0.15f + 0.05f * static_cast<float>(i % 10) / 10.0f;
  }
  for (size_t i = 50'000; i < 100'000; ++i) {
    cloud.x[i] = static_cast<float>(i % 100);
    cloud.y[i] = static_cast<float>(i / 100);
    cloud.z[i] = 5.0f;
    cloud.intensity[i] = 0.78f + 0.05f * static_cast<float>(i % 10) / 10.0f;
  }
  cloud.recompute_bounds();

  const auto hist = cnori::compute_scalar_histogram(cloud, "Intensity", 128);
  REQUIRE(hist.valid);
  REQUIRE(hist.total_count == 100'000);
  REQUIRE(hist.bins.size() == 128);
  // Otsu threshold MUST lie right in the valley between 0.20 and 0.78!
  REQUIRE(hist.otsu_threshold > 0.22f);
  REQUIRE(hist.otsu_threshold < 0.76f);

  // Split cloud at Otsu threshold -> exact 50k inside + 50k outside!
  const auto split = cnori::filter_cloud_by_scalar(cloud, "Intensity", hist.otsu_threshold, 1.0f, true);
  REQUIRE(split.ok);
  REQUIRE(split.has_outside);
  REQUIRE(split.inside.size() == 50'000);
  REQUIRE(split.outside.size() == 50'000);
}

TEST_CASE("Scalar histogram and filter handle multi-chunk thread-pool boundary (50k points)", "[core][histogram]") {
  // Regression test for 32768 < n < 65536 where parallel_for dispatches across multiple workers
  cnori::PointCloud cloud;
  cloud.name = "boundary_50k";
  cloud.resize_xyz_uninitialized(50'000);
  cloud.enable_intensity_uninitialized(50'000);
  for (size_t i = 0; i < 50'000; ++i) {
    cloud.x[i] = static_cast<float>(i % 500);
    cloud.y[i] = static_cast<float>(i / 500);
    cloud.z[i] = 0.0f;
    cloud.intensity[i] = (i < 25'000) ? 0.2f : 0.8f;
  }
  cloud.recompute_bounds();

  const auto hist = cnori::compute_scalar_histogram(cloud, "Intensity", 64);
  REQUIRE(hist.valid);
  REQUIRE(hist.total_count == 50'000);
  REQUIRE(hist.otsu_threshold > 0.25f);
  REQUIRE(hist.otsu_threshold < 0.75f);

  const auto split = cnori::filter_cloud_by_scalar(cloud, "Intensity", hist.otsu_threshold, 1.0f, true);
  REQUIRE(split.ok);
  REQUIRE(split.has_outside);
  REQUIRE(split.inside.size() == 25'000);
  REQUIRE(split.outside.size() == 25'000);
}

TEST_CASE("Clone, Merge (with UTM Global Shift reconciliation), and 4x4 Transform work accurately", "[core][ops]") {
  cnori::PointCloud a;
  a.name = "A";
  a.global_shift = {500000.0, 4900000.0, 0.0};
  a.resize_xyz_uninitialized(100);
  a.enable_rgb_uninitialized(100);
  for (size_t i = 0; i < 100; ++i) {
    a.x[i] = 10.0f; a.y[i] = 20.0f; a.z[i] = 3.0f;
    a.r[i] = 255; a.g[i] = 0; a.b[i] = 0;
  }
  a.recompute_bounds();

  cnori::PointCloud b;
  b.name = "B";
  b.global_shift = {500100.0, 4900000.0, 0.0}; // 100m shifted east!
  b.resize_xyz_uninitialized(50);
  for (size_t i = 0; i < 50; ++i) {
    b.x[i] = 5.0f; b.y[i] = 20.0f; b.z[i] = 4.0f;
  }
  b.recompute_bounds();

  auto cloned = cnori::clone_cloud(a, "A_copy");
  REQUIRE(cloned.size() == 100);
  REQUIRE(cloned.name == "A_copy");

  auto merged = cnori::merge_clouds(
      {std::make_shared<cnori::PointCloud>(a), std::make_shared<cnori::PointCloud>(b)},
      "AB");
  REQUIRE(merged.size() == 150);
  REQUIRE(merged.has_rgb());
  REQUIRE(merged.global_shift[0] == 500000.0);
  // Point from B (global X = 500105) must land at local X = 105.0 in A's shift!
  REQUIRE_THAT(merged.x[100], Catch::Matchers::WithinAbs(105.0f, 1e-4));

  // Apply 4x4 translation (+10, -5, +2)
  const double tr[16] = {
      1, 0, 0, 10,
      0, 1, 0, -5,
      0, 0, 1, 2,
      0, 0, 0, 1};
  cnori::apply_transform_to_cloud(cloned, tr);
  REQUIRE_THAT(cloned.x[0], Catch::Matchers::WithinAbs(20.0f, 1e-4));
  REQUIRE_THAT(cloned.y[0], Catch::Matchers::WithinAbs(15.0f, 1e-4));
  REQUIRE_THAT(cloned.z[0], Catch::Matchers::WithinAbs(5.0f, 1e-4));
}

TEST_CASE("Real Lab 3 sw1.ptx Intensity histogram and scalar split work end-to-end", "[core][real-labs]") {
#ifdef CNORI_REPO_ROOT_STR
  const fs::path ptx = fs::path(CNORI_REPO_ROOT_STR) / "CloudCompare_LabsForTest" / "sw1.ptx";
#else
  const fs::path ptx = fs::path("CloudCompare_LabsForTest") / "sw1.ptx";
#endif
  if (!fs::exists(ptx)) return;

  auto loaded = cnori::load_point_cloud(ptx.string());
  REQUIRE(loaded.ok);
  const auto& cloud = loaded.clouds[0];

  const auto hist = cnori::compute_scalar_histogram(cloud, "Intensity", 128);
  REQUIRE(hist.valid);
  REQUIRE(hist.total_count == cloud.size());
  REQUIRE(hist.max_val > hist.min_val);

  const auto split = cnori::filter_cloud_by_scalar(cloud, "Intensity", hist.otsu_threshold, hist.max_val, true);
  REQUIRE(split.ok);
  REQUIRE(split.has_outside);
  REQUIRE(split.inside.size() + split.outside.size() == cloud.size());
  REQUIRE(split.inside.size() > 0);
  REQUIRE(split.outside.size() > 0);
}
