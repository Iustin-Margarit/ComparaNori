#include "e57_test_builder.hpp"

#include "cnori/cloud_ops.hpp"
#include "cnori/cloud_registry.hpp"
#include "cnori/file_io.hpp"
#include "cnori/gis_lidar.hpp"
#include "cnori/io.hpp"
#include "cnori/octree.hpp"
#include "cnori/point_batch_reader.hpp"
#include "cnori/processing.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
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

bool has_name(const std::vector<std::string>& names, const std::string& target) {
  return std::find(names.begin(), names.end(), target) != names.end();
}

}  // namespace

TEST_CASE("LAS virtual scalar fields expose only non-constant columns and invalidate cache on copy", "[las][scalars]") {
  const size_t n = 32;
  cnori::PointCloud c;
  c.name = "las_virtual";
  c.resize_xyz_uninitialized(n);
  c.enable_intensity_uninitialized(n);
  c.enable_classification_uninitialized(n);
  c.las_info.resize_uninitialized(n);
  c.gps_time.resize_uninitialized(n);

  for (size_t i = 0; i < n; ++i) {
    c.x[i] = static_cast<float>(i);
    c.y[i] = static_cast<float>(i) * 0.5f;
    c.z[i] = static_cast<float>(i) * 0.1f;
    c.intensity[i] = static_cast<float>(i * 4);
    c.classification[i] = (i % 2 == 0) ? 2 : 5;  // varies
    c.gps_time[i] = 10.0 + static_cast<double>(i) * 0.5;  // varies

    cnori::LasPointInfo info{};
    info.returns = 0x11;      // constant (1 of 1)
    info.scan_angle = 0;      // constant
    info.point_source_id = 7; // constant
    info.user_data = 0;       // constant
    c.las_info[i] = info;
  }
  c.recompute_bounds();

  const auto s1 = cnori::CloudRegistry::summarize_cloud(1, c, 1);
  REQUIRE(has_name(s1.scalar_field_names, "GpsTime"));
  REQUIRE(has_name(s1.scalar_field_names, "Classification"));
  REQUIRE_FALSE(has_name(s1.scalar_field_names, "ReturnNumber"));
  REQUIRE_FALSE(has_name(s1.scalar_field_names, "NumberOfReturns"));
  REQUIRE_FALSE(has_name(s1.scalar_field_names, "ScanAngle"));
  REQUIRE_FALSE(has_name(s1.scalar_field_names, "PointSourceID"));
  REQUIRE_FALSE(has_name(s1.scalar_field_names, "UserData"));

  // Copy invalidates the cached bitmask; mutating ScanAngle on the copy exposes it only on the copy.
  cnori::PointCloud c2 = c;
  c2.las_info[5].scan_angle = 1000;  // 6.0 degrees
  const auto s2 = cnori::CloudRegistry::summarize_cloud(2, c2, 1);
  REQUIRE(has_name(s2.scalar_field_names, "ScanAngle"));
  const auto s1_again = cnori::CloudRegistry::summarize_cloud(1, c, 1);
  REQUIRE_FALSE(has_name(s1_again.scalar_field_names, "ScanAngle"));
}

TEST_CASE("LAS large GPS time preserves double export precision and float32 histogram/filter/octree precision", "[las][scalars]") {
  const size_t n = 100;
  cnori::PointCloud src;
  src.name = "big_gps";
  src.resize_xyz_uninitialized(n);
  src.enable_intensity_uninitialized(n);
  src.enable_classification_uninitialized(n);
  src.las_info.resize_uninitialized(n);
  src.gps_time.resize_uninitialized(n);

  constexpr double kBaseGps = 450'000'000.0;
  for (size_t i = 0; i < n; ++i) {
    src.x[i] = static_cast<float>(i) * 0.25f;
    src.y[i] = static_cast<float>(i % 10) * 0.25f;
    src.z[i] = static_cast<float>(i) * 0.05f;
    src.intensity[i] = 100.0f;
    src.classification[i] = static_cast<uint8_t>((i < 50) ? 2 : 6);
    src.gps_time[i] = kBaseGps + 12.5 + static_cast<double>(i) * 0.1;  // span = 9.9 s
    cnori::LasPointInfo info{};
    info.returns = static_cast<uint8_t>((1 + (i % 3)) | (3u << 4));
    info.scan_angle = static_cast<int16_t>((static_cast<int>(i) - 50) * 100);  // -30..+29.4 deg
    info.point_source_id = static_cast<uint16_t>(1 + (i / 50));
    src.las_info[i] = info;
  }
  src.recompute_bounds();

  TempFile tmp("cnori_test_las_scalars_big_gps.las");
  std::string err;
  REQUIRE(cnori::save_las_laz(src, tmp.path.string(), false, &err));

  const auto loaded = cnori::load_las_laz(tmp.path.string());
  REQUIRE(loaded.ok);
  REQUIRE(loaded.clouds.size() == 1);
  const auto& cloud = loaded.clouds[0];

  // Exact double GPS time preserved on load
  for (size_t i = 0; i < n; ++i) {
    REQUIRE(cloud.gps_time[i] == Catch::Approx(kBaseGps + 12.5 + static_cast<double>(i) * 0.1).margin(1e-9));
  }
  REQUIRE(cloud.las_meta.gps_time_shift == Catch::Approx(450'000'000.0).margin(1e-6));

  // Histogram resolves fine 0.1 s steps cleanly (would collapse to 32 s without shift)
  const auto hist = cnori::compute_scalar_histogram(cloud, "GpsTime", 32);
  REQUIRE(hist.valid);
  REQUIRE(hist.field_name == "GpsTime");
  REQUIRE(hist.min_val == Catch::Approx(12.5f).margin(1e-3f));
  REQUIRE(hist.max_val == Catch::Approx(22.4f).margin(1e-3f));

  // Filtering by shifted GpsTime range splits accurately and preserves exact double gps_time
  const auto filt = cnori::filter_cloud_by_scalar(cloud, "GpsTime", 12.5f, 17.45f, true);
  REQUIRE(filt.ok);
  REQUIRE(filt.inside.size() == 50);
  REQUIRE(filt.outside.size() == 50);
  REQUIRE(filt.inside.las_meta.gps_time_shift == Catch::Approx(cloud.las_meta.gps_time_shift));
  REQUIRE(filt.outside.gps_time[0] == Catch::Approx(kBaseGps + 17.5).margin(1e-9));

  // Octree with virtual LAS scalar fields packs exact per-point scalars with zero extra cloud fields
  for (const std::string& field : {std::string("GpsTime"), std::string("Classification"), std::string("ScanAngle")}) {
    cnori::OctreeBuildOptions oopts;
    oopts.scalar_field = field;
    const auto ores = cnori::build_morton_octree(cloud, oopts);
    REQUIRE(ores.ok);
    REQUIRE(ores.octree->scalar_name() == field);
    if (field == "Classification") {
      REQUIRE(ores.octree->scalar_min == Catch::Approx(2.0f));
      REQUIRE(ores.octree->scalar_max == Catch::Approx(6.0f));
    } else if (field == "GpsTime") {
      REQUIRE(ores.octree->scalar_min == Catch::Approx(12.5f).margin(1e-3f));
      REQUIRE(ores.octree->scalar_max == Catch::Approx(22.4f).margin(1e-3f));
    }
    cnori::GpuPoint20 pt{};
    REQUIRE(ores.octree->node_point(0, 0, pt));
    REQUIRE(pt.scalar >= ores.octree->scalar_min - 1e-4f);
    REQUIRE(pt.scalar <= ores.octree->scalar_max + 1e-4f);
  }

  // SF Calculator accepts both camelCase and snake_case LAS field names
  cnori::PointCloud calc = cloud;
  const auto r1 = cnori::evaluate_sf_expression(calc, "GpsTime + Classification + ReturnNumber", "CamelSum");
  REQUIRE(r1.ok);
  const auto r2 = cnori::evaluate_sf_expression(calc, "gps_time + classification + return_number", "SnakeSum");
  REQUIRE(r2.ok);
  const auto* f1 = calc.find_scalar_field("CamelSum");
  const auto* f2 = calc.find_scalar_field("SnakeSum");
  REQUIRE(f1 != nullptr);
  REQUIRE(f2 != nullptr);
  for (size_t i = 0; i < n; ++i) {
    REQUIRE(f1->values[i] == Catch::Approx(f2->values[i]).margin(1e-5f));
  }

  // Rasterize can also project virtual LAS fields
  cnori::RasterizeParams rp{};
  rp.grid_step = 1.0f;
  rp.scalar_field_name = "Classification";
  const auto rres = cnori::rasterize_cloud(cloud, rp);
  REQUIRE(rres.ok);
  REQUIRE(rres.grid.scalar_values.size() == rres.grid.heights.size());
}

TEST_CASE("E57 timeStamp decodes cleanly, matches E57BatchReader bit-for-bit, and round-trips", "[e57][scalars]") {
  const uint64_t n = 40;
  e57test::BitWriter sx, sy, sz, sts, stsinv;
  for (uint64_t i = 0; i < n; ++i) {
    sx.put_f32(static_cast<float>(i) * 0.1f);
    sy.put_f32(static_cast<float>(i % 5) * 0.2f);
    sz.put_f32(static_cast<float>(i) * 0.05f);
    sts.put_f32(static_cast<float>(i) * 2.5f);
    stsinv.put(i == 7 ? 1u : 0u, 1);  // point 7 has invalid timestamp
  }
  const std::string proto =
      "<cartesianX type=\"Float\" precision=\"single\"/>"
      "<cartesianY type=\"Float\" precision=\"single\"/>"
      "<cartesianZ type=\"Float\" precision=\"single\"/>"
      "<timeStamp type=\"Float\" precision=\"single\"/>"
      "<isTimeStampInvalid type=\"Integer\" minimum=\"0\" maximum=\"1\"/>";
  const auto bytes = e57test::build_e57(proto, n, {sx.bytes, sy.bytes, sz.bytes, sts.bytes, stsinv.bytes});

  TempFile tmp_in("cnori_test_e57_timestamp_in.e57");
  {
    std::ofstream f(tmp_in.path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }

  const auto loaded = cnori::load_e57(tmp_in.path.string());
  REQUIRE(loaded.ok);
  REQUIRE(loaded.clouds.size() == 1);
  const auto& c = loaded.clouds[0];
  const auto* sf = c.find_scalar_field("TimeStamp");
  REQUIRE(sf != nullptr);
  REQUIRE(sf->values.size() == n);
  REQUIRE(std::isnan(sf->values[7]));
  REQUIRE(sf->values[0] == Catch::Approx(0.0f));
  REQUIRE(sf->values[n - 1] == Catch::Approx(static_cast<float>(n - 1) * 2.5f));

  // E57BatchReader parity (small batches of 11 records)
  std::string berr;
  auto reader = cnori::open_point_batch_reader(tmp_in.path.string(), cnori::LoadOptions{}, &berr);
  REQUIRE(reader != nullptr);
  REQUIRE(reader->schema(0).scalar_fields == std::vector<std::string>{"TimeStamp"});
  std::vector<float> batched_ts;
  cnori::PointBatch batch;
  while (reader->next(batch, 11)) {
    REQUIRE(batch.cloud.scalar_fields.size() == 1);
    REQUIRE(batch.cloud.scalar_fields[0].name == "TimeStamp");
    const auto& v = batch.cloud.scalar_fields[0].values;
    batched_ts.insert(batched_ts.end(), v.data(), v.data() + v.size());
  }
  REQUIRE(reader->error().empty());
  REQUIRE(batched_ts.size() == n);
  for (size_t i = 0; i < n; ++i) {
    uint32_t a = 0, b = 0;
    std::memcpy(&a, &sf->values[i], 4);
    std::memcpy(&b, &batched_ts[i], 4);
    REQUIRE(a == b);
  }

  // E57 exporter round-trip preserves TimeStamp
  TempFile tmp_out("cnori_test_e57_timestamp_out.e57");
  std::string serr;
  REQUIRE(cnori::save_e57_multi({&c}, tmp_out.path.string(), &serr));
  const auto rt = cnori::load_e57(tmp_out.path.string());
  REQUIRE(rt.ok);
  REQUIRE(rt.clouds.size() == 1);
  const auto* rt_sf = rt.clouds[0].find_scalar_field("TimeStamp");
  REQUIRE(rt_sf != nullptr);
  REQUIRE(rt_sf->values.size() == n);
  REQUIRE(std::isnan(rt_sf->values[7]));
  REQUIRE(rt_sf->values[0] == Catch::Approx(0.0f));
  REQUIRE(rt_sf->values[n - 1] == Catch::Approx(static_cast<float>(n - 1) * 2.5f));

  // BL-119: the missing value is marked by the standard flag, not left as a NaN in the file.
  std::string out_text;
  {
    std::ifstream f(tmp_out.path, std::ios::binary);
    out_text.assign(std::istreambuf_iterator<char>(f), {});
  }
  CHECK(out_text.find("<isTimeStampInvalid type=\"Integer\" minimum=\"0\" maximum=\"1\"/>") != std::string::npos);
}

TEST_CASE("BL-119: missing E57 time stamps are flagged across packets, whatever the packet size", "[e57][scalars][bl119]") {
  // 2505 points do not fill the last packet or its last flag byte; 2500 extra fields leave room for
  // only 6 points per packet, so flag bytes span packets.
  const auto extra = GENERATE(size_t{0}, size_t{2500});
  const size_t n = extra == 0 ? 2505 : 101;
  cnori::PointCloud c;
  c.resize_xyz_uninitialized(n);
  for (size_t i = 0; i < n; ++i) {
    c.x[i] = static_cast<float>(i);
    c.y[i] = 0.0f;
    c.z[i] = 1.0f;
  }
  const auto missing = [](size_t i) { return i % 7 == 3 || i % 64 == 0; };
  cnori::ScalarField ts;
  ts.name = "TimeStamp";
  ts.values.resize(n);
  for (size_t i = 0; i < n; ++i) ts.values[i] = missing(i) ? std::numeric_limits<float>::quiet_NaN() : 1.0f + static_cast<float>(i);
  c.scalar_fields.push_back(ts);
  for (size_t f = 0; f < extra; ++f) {
    cnori::ScalarField sf;
    sf.name = "F" + std::to_string(f);
    sf.values.resize(n);
    for (size_t i = 0; i < n; ++i) sf.values[i] = static_cast<float>(f + i);
    c.scalar_fields.push_back(std::move(sf));
  }
  c.recompute_bounds();

  TempFile out("cnori_test_bl119.e57");
  std::string err;
  REQUIRE(cnori::save_e57_multi({&c}, out.path.string(), &err));
  const auto rt = cnori::load_e57(out.path.string());
  REQUIRE(rt.ok);
  const auto* back = rt.clouds.at(0).find_scalar_field("TimeStamp");
  REQUIRE(back != nullptr);
  REQUIRE(back->values.size() == n);
  size_t wrong = 0;
  for (size_t i = 0; i < n; ++i) {
    wrong += missing(i) ? !std::isnan(back->values[i]) : back->values[i] != 1.0f + static_cast<float>(i);
  }
  CHECK(wrong == 0);
  if (extra > 0) {
    const auto* last = rt.clouds[0].find_scalar_field("F2499");  // the columns after the flags kept their place
    REQUIRE(last != nullptr);
    CHECK(last->values[n - 1] == static_cast<float>(2499 + n - 1));
  }
}

TEST_CASE("Real-world lidar_Data trajectory LAS exposes GpsTime only when other LAS fields are constant", "[las][scalars]") {
  const fs::path traj = fs::path(CNORI_REPO_ROOT_STR) / "CloudCompare_LabsForTest" / "lidar_Data" / "2026-12-17-12-47-32.trajectory.las";
  if (!fs::exists(traj)) {
    SUCCEED("Optional local fixture absent");
    return;
  }
  const auto loaded = cnori::load_las_laz(traj.string());
  REQUIRE(loaded.ok);
  REQUIRE(loaded.clouds.size() == 1);
  const auto& c = loaded.clouds[0];
  REQUIRE(c.size() == 2148);

  const auto summary = cnori::CloudRegistry::summarize_cloud(1, c, 1);
  REQUIRE(summary.scalar_field_names == std::vector<std::string>{"GpsTime"});

  const auto hist = cnori::compute_scalar_histogram(c, "GpsTime", 64);
  REQUIRE(hist.valid);
  REQUIRE(hist.field_name == "GpsTime");
  REQUIRE(hist.min_val == Catch::Approx(0.771f).margin(0.01f));
  REQUIRE(hist.max_val == Catch::Approx(216.172f).margin(0.01f));

  const auto filt = cnori::filter_cloud_by_scalar(c, "GpsTime", 50.0f, 100.0f, true);
  REQUIRE(filt.ok);
  REQUIRE(filt.inside.size() > 100);
  REQUIRE(filt.inside.size() + filt.outside.size() == c.size());
}
