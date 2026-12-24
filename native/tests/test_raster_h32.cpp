// H-32: DEM heights stay local float32 with a double height shift. Absolute values are formed in
// double: the "Elevation" field, GeoTIFF export and contour levels keep millimetre detail under
// UTM / ECEF-scale shifts, along every projection axis (AGENTS §1 global shift rule).

#include <catch2/catch_test_macros.hpp>

#include "cnori/file_io.hpp"
#include "cnori/gis_lidar.hpp"

#include <cmath>
#include <filesystem>
#include <random>
#include <string>

namespace fs = std::filesystem;

namespace {

struct TempDir {
  TempDir() {
    static int counter = 0;
    std::random_device rd;
    path = fs::temp_directory_path() / ("cnori-h32-" + std::to_string(rd()) + "-" + std::to_string(++counter));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  std::string file(const std::string& name) const { return cnori::path_to_utf8(path / name); }
  fs::path path;
};

/// Local height with millimetre detail at lattice cell (i, j).
float detail(uint32_t i, uint32_t j) { return 0.1234f + 0.0007f * static_cast<float>(i) + 0.0011f * static_cast<float>(j); }

/// An n x n lattice, 0.5 m apart, one point per 0.5 m cell. `axis` is the axis carrying the
/// height `height(i, j)`; the other two axes carry the lattice.
cnori::PointCloud lattice(uint32_t n, int axis, std::array<double, 3> shift, float (*height)(uint32_t, uint32_t)) {
  cnori::PointCloud c;
  c.resize_xyz_uninitialized(static_cast<size_t>(n) * n);
  size_t k = 0;
  for (uint32_t j = 0; j < n; ++j) {
    for (uint32_t i = 0; i < n; ++i, ++k) {
      const float a = 0.5f * static_cast<float>(i);
      const float b = 0.5f * static_cast<float>(j);
      const float hv = height(i, j);
      if (axis == 2) { c.x[k] = a; c.y[k] = b; c.z[k] = hv; }
      else if (axis == 1) { c.x[k] = a; c.y[k] = hv; c.z[k] = b; }
      else { c.x[k] = hv; c.y[k] = a; c.z[k] = b; }
    }
  }
  c.global_shift = shift;
  c.recompute_bounds();
  return c;
}

cnori::RasterizeParams params_for(int axis) {
  cnori::RasterizeParams p;
  p.grid_step = 0.5f;
  p.projection_axis = axis;
  p.empty_fill = cnori::EmptyCellFill::LeaveEmpty;
  p.generate_hillshade = false;
  p.generate_mesh = true;
  return p;
}

const cnori::ScalarField& elevation_of(const cnori::PointCloud& c) {
  for (const auto& sf : c.scalar_fields) {
    if (sf.name.rfind("Elevation", 0) == 0) return sf;
  }
  FAIL("no Elevation field");
  return c.scalar_fields.front();
}

/// Checks a DEM output: every Elevation value + `offset` equals the point's absolute height.
template <typename HeightOf>
void check_elevation(const cnori::ScalarField& sf, size_t count, double offset, HeightOf abs_height_of, double tol) {
  REQUIRE(sf.values.size() == count);
  double worst = 0.0;
  for (size_t k = 0; k < count; ++k) {
    worst = std::max(worst, std::fabs(static_cast<double>(sf.values[k]) + offset - abs_height_of(k)));
  }
  INFO("worst error " << worst << " m");
  CHECK(worst <= tol);
}

} // namespace

TEST_CASE("H-32: terrain DEM keeps an absolute Elevation field, exact to 1 mm", "[h32][raster]") {
  const auto cloud = lattice(40, 2, {512'000.0, 5'412'000.0, 312.5}, detail);
  const auto res = cnori::rasterize_cloud(cloud, params_for(2));
  REQUIRE(res.ok);
  CHECK(res.grid.height_shift == 312.5);
  REQUIRE(res.has_cloud);
  const auto& sf = elevation_of(res.raster_cloud);
  CHECK(sf.name == "Elevation");
  const auto& rc = res.raster_cloud;
  check_elevation(sf, rc.size(), 0.0, [&](size_t k) { return static_cast<double>(rc.z[k]) + rc.global_shift[2]; }, 1e-3);
  // The DEM mesh's field means the same (it used to hold local heights).
  REQUIRE(res.has_mesh);
  REQUIRE(res.raster_mesh.scalar_fields.size() == 1);
  CHECK(res.raster_mesh.scalar_fields[0].name == "Elevation");
  CHECK(std::fabs(res.raster_mesh.scalar_fields[0].min_val - sf.min_val) < 1e-3f);
}

TEST_CASE("H-32: a projection along Y with a UTM northing shift loses no millimetres", "[h32][raster]") {
  const double north = 5'412'678.25;
  const auto cloud = lattice(40, 1, {512'000.0, north, 120.0}, detail);
  const auto res = cnori::rasterize_cloud(cloud, params_for(1));
  REQUIRE(res.ok);
  CHECK(res.grid.projection_axis == 1);
  CHECK(res.grid.height_shift == north);
  const auto& rc = res.raster_cloud;
  const auto& sf = elevation_of(rc);
  // float32 at 5.4e6 has 0.5 m steps: the field stays local and its name carries the offset.
  CHECK(sf.name == "Elevation - 5412678.25 m");
  check_elevation(sf, rc.size(), north, [&](size_t k) { return static_cast<double>(rc.y[k]) + rc.global_shift[1]; }, 1e-6);

  // Contours along Y are lines of constant world Y, at round absolute northings.
  const auto contours = cnori::extract_contours(res.grid, 0.01);
  REQUIRE_FALSE(contours.empty());
  const double gx0 = cloud.global_shift[0], gz0 = cloud.global_shift[2];
  for (const auto& pl : contours) {
    INFO(pl.name);
    CHECK(std::fabs(pl.elevation * 100.0 - std::round(pl.elevation * 100.0)) < 1e-6);
    for (const auto& p : pl.points) {
      CHECK(p[1] == pl.elevation);
      CHECK(p[0] >= gx0 - 0.5);
      CHECK(p[0] <= gx0 + 20.0);
      CHECK(p[2] >= gz0 - 0.5);
      CHECK(p[2] <= gz0 + 20.0);
    }
  }
}

TEST_CASE("H-32: GeoTIFF holds absolute heights: Float32 for terrain, Float64 for ECEF-scale values", "[h32][raster]") {
  TempDir dir;
  {  // terrain
    const auto res = cnori::rasterize_cloud(lattice(30, 2, {512'000.0, 5'412'000.0, 312.5}, detail), params_for(2));
    REQUIRE(res.ok);
    const std::string tif = dir.file("terrain.tif");
    std::string err;
    REQUIRE(cnori::save_geotiff(res.grid, tif, false, &err));
    const auto info = cnori::read_geotiff_info(tif);
    REQUIRE(info.ok);
    CHECK(info.bits_per_sample == 32);
    REQUIRE(info.float_pixels.size() == size_t{res.grid.width} * res.grid.height);
    double worst = 0.0;
    for (uint32_t r = 0; r < res.grid.height; ++r) {
      for (uint32_t c = 0; c < res.grid.width; ++c) {
        const double expect = static_cast<double>(res.grid.heights[size_t{r} * res.grid.width + c]) + 312.5;
        const float got = info.float_pixels[size_t{res.grid.height - 1 - r} * res.grid.width + c];  // north up
        worst = std::max(worst, std::fabs(static_cast<double>(got) - expect));
      }
    }
    CHECK(worst <= 1e-3);
  }
  {  // an ECEF-scale Z shift
    const double ecef_z = 4'500'000.125;
    const auto res = cnori::rasterize_cloud(lattice(30, 2, {3'900'000.0, 300'000.0, ecef_z}, detail), params_for(2));
    REQUIRE(res.ok);
    CHECK(elevation_of(res.raster_cloud).name == "Elevation - 4500000.125 m");
    // Review F-05: a negative shift reads "+" (local = absolute + 4500000.125), not "- -".
    const auto neg = cnori::rasterize_cloud(lattice(30, 2, {3'900'000.0, 300'000.0, -ecef_z}, detail), params_for(2));
    REQUIRE(neg.ok);
    CHECK(elevation_of(neg.raster_cloud).name == "Elevation + 4500000.125 m");
    const std::string tif = dir.file("ecef.tif");
    REQUIRE(cnori::save_geotiff(res.grid, tif, false));
    const auto info = cnori::read_geotiff_info(tif);
    REQUIRE(info.ok);
    CHECK(info.bits_per_sample == 64);
    CHECK(info.sample_format == 3);
    REQUIRE(info.double_pixels.size() == size_t{res.grid.width} * res.grid.height);
    double worst = 0.0;
    for (uint32_t r = 0; r < res.grid.height; ++r) {
      for (uint32_t c = 0; c < res.grid.width; ++c) {
        const double expect = static_cast<double>(res.grid.heights[size_t{r} * res.grid.width + c]) + ecef_z;
        worst = std::max(worst, std::fabs(info.double_pixels[size_t{res.grid.height - 1 - r} * res.grid.width + c] - expect));
      }
    }
    CHECK(worst <= 1e-6);
  }
}

TEST_CASE("H-32: contour levels are round absolute heights, and a start elevation is absolute", "[h32][raster]") {
  // Local heights 0..~4.9 m on a slope; absolute 300.5..~305.4 m.
  const auto slope = [](uint32_t i, uint32_t) { return 0.25f * static_cast<float>(i); };
  const auto res = cnori::rasterize_cloud(lattice(20, 2, {0.0, 0.0, 300.5}, slope), params_for(2));
  REQUIRE(res.ok);
  const auto contours = cnori::extract_contours(res.grid, 1.0);
  REQUIRE_FALSE(contours.empty());
  double lowest = 1e9;
  for (const auto& pl : contours) {
    INFO(pl.name);
    CHECK(pl.elevation == std::round(pl.elevation));  // 301, 302, ... not 300.5, 301.5
    lowest = std::min(lowest, pl.elevation);
    for (const auto& p : pl.points) CHECK(p[2] == pl.elevation);
  }
  CHECK(lowest == 301.0);

  const auto from_303 = cnori::extract_contours(res.grid, 1.0, 303.0);
  REQUIRE_FALSE(from_303.empty());
  double first = 1e9;
  for (const auto& pl : from_303) first = std::min(first, pl.elevation);
  CHECK(first == 303.0);
}

TEST_CASE("BL-033: heights above the contour limit are counted, and those below the grid do not use it up", "[raster][bl033]") {
  const auto slope = [](uint32_t i, uint32_t) { return 0.25f * static_cast<float>(i); };
  const auto res = cnori::rasterize_cloud(lattice(20, 2, {0.0, 0.0, 300.5}, slope), params_for(2));
  REQUIRE(res.ok);
  const double low = static_cast<double>(res.grid.min_height) + res.grid.height_shift;
  const double high = static_cast<double>(res.grid.max_height) + res.grid.height_shift;

  uint64_t skipped = 99;
  REQUIRE_FALSE(cnori::extract_contours(res.grid, 1.0, std::nan(""), nullptr, nullptr, &skipped).empty());
  CHECK(skipped == 0);

  const double fine = 0.005;
  const auto levels = static_cast<uint64_t>(std::floor(high / fine) - std::ceil(low / fine)) + 1u;
  REQUIRE(levels > static_cast<uint64_t>(cnori::kMaxContourLevels));
  REQUIRE_FALSE(cnori::extract_contours(res.grid, fine, std::nan(""), nullptr, nullptr, &skipped).empty());
  CHECK(skipped == levels - static_cast<uint64_t>(cnori::kMaxContourLevels));

  // A start far below the ground: the 600 empty heights under it used to take the whole limit.
  const auto from_zero = cnori::extract_contours(res.grid, 0.5, 0.0, nullptr, nullptr, &skipped);
  CHECK_FALSE(from_zero.empty());
  CHECK(skipped == 0);
}

TEST_CASE("H-32: a volume difference grid exports differences, not differences plus the Z shift", "[h32][raster]") {
  TempDir dir;
  const auto flat = [](uint32_t, uint32_t) { return 2.0f; };
  const auto ceil = lattice(20, 2, {512'000.0, 5'412'000.0, 250.0}, flat);  // absolute 252 m
  cnori::Volume2d5Params vp;
  vp.grid_step = 0.5f;
  vp.use_constant_plane = true;
  vp.constant_plane_z = 250.0;
  vp.empty_fill = cnori::EmptyCellFill::LeaveEmpty;
  const auto res = cnori::compute_volume_2d5(nullptr, ceil, vp);
  REQUIRE(res.ok);
  CHECK(std::fabs(res.min_diff - 2.0) < 1e-4);
  const std::string tif = dir.file("diff.tif");
  REQUIRE(cnori::save_geotiff(res.diff_grid, tif, false));
  const auto info = cnori::read_geotiff_info(tif);
  REQUIRE(info.ok);
  REQUIRE_FALSE(info.float_pixels.empty());
  size_t valid = 0;
  for (const float v : info.float_pixels) {
    if (v == res.diff_grid.nodata_value) continue;
    ++valid;
    CHECK(std::fabs(v - 2.0f) < 1e-4f);
  }
  CHECK(valid > 0);
}
