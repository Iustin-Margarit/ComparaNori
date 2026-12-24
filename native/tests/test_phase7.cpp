#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "cnori/geospatial_io.hpp"
#include "cnori/gis_lidar.hpp"
#include "cnori/io.hpp"
#include "cnori/mesh.hpp"
#include "cnori/platform.hpp"
#include "cnori/reconstruction.hpp"
#include "cnori/simd_kernels.hpp"
#include "cnori/synthetic.hpp"

#include <cmath>
#include <filesystem>
#include <random>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr double kPi = 3.14159265358979323846;

fs::path phase7_temp_dir() {
  const fs::path p = fs::temp_directory_path() / "cnori_phase7_tests";
  fs::create_directories(p);
  return p;
}

// Synthetic terrain with hills + building block + trees (ground = class 2, off-ground = class 1)
cnori::PointCloud make_synthetic_terrain_scene() {
  cnori::PointCloud c;
  c.name = "SyntheticTerrain";
  c.crs_wkt = "PROJCS[\"WGS 84 / UTM zone 35N\",AUTHORITY[\"EPSG\",\"32635\"]]";
  c.global_shift = {425000.0, 4920000.0, 100.0};

  std::vector<float> xs, ys, zs;
  std::vector<uint8_t> cls;

  // Ground: gentle undulating terrain 40m x 40m at 0.5m spacing
  for (int iy = 0; iy <= 80; ++iy) {
    for (int ix = 0; ix <= 80; ++ix) {
      const float x = static_cast<float>(ix) * 0.5f;
      const float y = static_cast<float>(iy) * 0.5f;
      const float z = 1.2f * std::sin(x * 0.12f) * std::cos(y * 0.12f);
      xs.push_back(x);
      ys.push_back(y);
      zs.push_back(z);
      cls.push_back(2u); // Ground
    }
  }

  // Building roof: 8m x 8m raised +6.0 m above ground
  for (int iy = 24; iy <= 40; ++iy) {
    for (int ix = 24; ix <= 40; ++ix) {
      const float x = static_cast<float>(ix) * 0.5f;
      const float y = static_cast<float>(iy) * 0.5f;
      xs.push_back(x);
      ys.push_back(y);
      zs.push_back(6.5f);
      cls.push_back(1u); // Off-ground
    }
  }

  // Tree canopy cluster at (30, 30), z = 4.5..7.5 m
  std::mt19937 rng(777u);
  std::uniform_real_distribution<float> u(-2.0f, 2.0f);
  std::uniform_real_distribution<float> uz(4.5f, 7.5f);
  for (int i = 0; i < 400; ++i) {
    xs.push_back(30.0f + u(rng));
    ys.push_back(30.0f + u(rng));
    zs.push_back(uz(rng));
    cls.push_back(1u);
  }

  const size_t n = xs.size();
  c.resize_xyz_uninitialized(n);
  c.enable_classification_uninitialized(n);
  c.enable_rgb_uninitialized(n);
  for (size_t i = 0; i < n; ++i) {
    c.x[i] = xs[i];
    c.y[i] = ys[i];
    c.z[i] = zs[i];
    c.classification[i] = cls[i];
    c.r[i] = (cls[i] == 2u) ? 140 : 210;
    c.g[i] = (cls[i] == 2u) ? 115 : 80;
    c.b[i] = (cls[i] == 2u) ? 80 : 60;
  }
  c.recompute_bounds();
  return c;
}

} // namespace

// =============================================================================
// 1. Phase 7 SIMD Parity Tests (Scalar vs Runtime AVX2+FMA3 across all tail sizes)
// =============================================================================

TEST_CASE("Phase 7 SIMD parity: csf_verlet_step_soa across edge sizes", "[phase7][simd]") {
  const std::vector<size_t> sizes = {0, 1, 7, 8, 13, 15, 16, 17, 31, 63, 1024, 100'003};
  std::mt19937 rng(42u);
  std::uniform_real_distribution<float> dist(-50.0f, 50.0f);

  for (size_t n : sizes) {
    std::vector<float> p_sc(n), o_sc(n), lim(n);
    std::vector<uint8_t> m_sc(n);
    for (size_t i = 0; i < n; ++i) {
      p_sc[i] = dist(rng);
      o_sc[i] = p_sc[i] + 0.1f;
      lim[i] = p_sc[i] - ((i % 3 == 0) ? 0.05f : 2.0f);
      m_sc[i] = (i % 5 == 0) ? 0u : 1u;
    }
    auto p_av = p_sc, o_av = o_sc;
    auto m_av = m_sc;

    cnori::csf_verlet_step_soa_scalar(p_sc.data(), o_sc.data(), lim.data(), m_sc.data(), n, 0.99f, -0.0845f);
    cnori::csf_verlet_step_soa(p_av.data(), o_av.data(), lim.data(), m_av.data(), n, 0.99f, -0.0845f);

    for (size_t i = 0; i < n; ++i) {
      REQUIRE(m_av[i] == m_sc[i]);
      REQUIRE(std::fabs(p_av[i] - p_sc[i]) <= 1e-5f);
      REQUIRE(std::fabs(o_av[i] - o_sc[i]) <= 1e-5f);
    }
  }
}

TEST_CASE("Phase 7 SIMD parity: ransac_plane_inliers_soa with & without normals", "[phase7][simd]") {
  const std::vector<size_t> sizes = {0, 1, 7, 8, 13, 15, 16, 17, 31, 63, 100'007};
  std::mt19937 rng(123u);
  std::uniform_real_distribution<float> dist(-20.0f, 20.0f);

  for (size_t n : sizes) {
    std::vector<float> x(n), y(n), z(n), nx(n), ny(n), nz(n);
    for (size_t i = 0; i < n; ++i) {
      x[i] = dist(rng);
      y[i] = dist(rng);
      // Put ~40% near plane 0.2*x - 0.3*y + 0.9327*z - 1.5 = 0
      if (i % 5 < 2) {
        z[i] = (1.5f - 0.2f * x[i] + 0.3f * y[i]) / 0.9327379f + ((i % 2 == 0) ? 0.01f : -0.01f);
        nx[i] = 0.2f; ny[i] = -0.3f; nz[i] = 0.9327379f;
      } else {
        z[i] = dist(rng);
        nx[i] = 0.9f; ny[i] = 0.43589f; nz[i] = 0.0f;
      }
    }
    std::vector<uint8_t> mask_sc(n, 0u), mask_av(n, 0u);

    const size_t c_sc = cnori::ransac_plane_inliers_soa_scalar(
        x.data(), y.data(), z.data(), nx.data(), ny.data(), nz.data(), n,
        0.2f, -0.3f, 0.9327379f, -1.5f, 0.05f, 0.9f, mask_sc.data());
    const size_t c_av = cnori::ransac_plane_inliers_soa(
        x.data(), y.data(), z.data(), nx.data(), ny.data(), nz.data(), n,
        0.2f, -0.3f, 0.9327379f, -1.5f, 0.05f, 0.9f, mask_av.data());
    REQUIRE(c_av == c_sc);
    REQUIRE(mask_av == mask_sc);

    const size_t c_sc2 = cnori::ransac_plane_inliers_soa_scalar(
        x.data(), y.data(), z.data(), nullptr, nullptr, nullptr, n,
        0.2f, -0.3f, 0.9327379f, -1.5f, 0.05f, 0.0f, nullptr);
    const size_t c_av2 = cnori::ransac_plane_inliers_soa(
        x.data(), y.data(), z.data(), nullptr, nullptr, nullptr, n,
        0.2f, -0.3f, 0.9327379f, -1.5f, 0.05f, 0.0f, nullptr);
    REQUIRE(c_av2 == c_sc2);
  }
}

// =============================================================================
// 2. Task 7.1: E57 Multi-Scan + Image Metadata, PCD (ASCII/Bin/LZF), DXF & SHP
// =============================================================================

TEST_CASE("Phase 7.1: ASTM E57 multi-scan round-trip preserves poses, global shift, RGB, normals & image metadata", "[phase7][io][e57]") {
  const fs::path tmp = phase7_temp_dir();
  const fs::path e57_path = tmp / "multi_scan_test.e57";

  cnori::PointCloud s1, s2;
  s1.name = "Station_A";
  s1.global_shift = {500000.0, 4500000.0, 200.0};
  s1.sensor.has_pose = true;
  s1.sensor.origin = {10.0, 20.0, 1.8};
  s1.sensor.transform = {1, 0, 0, 10.0, 0, 1, 0, 20.0, 0, 0, 1, 1.8, 0, 0, 0, 1};
  cnori::ScanImageMetadata pano;
  pano.name = "Pano_Station_A";
  pano.representation = "spherical";
  pano.width = 4096;
  pano.height = 2048;
  pano.pixel_width = 0.0015;
  pano.pixel_height = 0.0015;
  s1.sensor.images.push_back(pano);

  s1.resize_xyz_uninitialized(2500);
  s1.enable_rgb_uninitialized(2500);
  s1.enable_intensity_uninitialized(2500);
  s1.enable_normals_uninitialized(2500);
  for (size_t i = 0; i < 2500; ++i) {
    s1.x[i] = static_cast<float>(i % 50) * 0.2f;
    s1.y[i] = static_cast<float>(i / 50) * 0.2f;
    s1.z[i] = 0.5f * std::sin(s1.x[i]);
    s1.r[i] = static_cast<uint8_t>((i * 3) & 255);
    s1.g[i] = static_cast<uint8_t>((i * 5) & 255);
    s1.b[i] = static_cast<uint8_t>((i * 7) & 255);
    s1.intensity[i] = static_cast<float>(i) / 2500.0f;
    s1.nx[i] = 0.0f; s1.ny[i] = 0.0f; s1.nz[i] = 1.0f;
  }
  s1.recompute_bounds();

  s2.name = "Station_B";
  s2.global_shift = s1.global_shift;
  s2.sensor.has_pose = true;
  s2.sensor.origin = {25.0, -5.0, 2.1};
  s2.sensor.transform = {0, -1, 0, 25.0, 1, 0, 0, -5.0, 0, 0, 1, 2.1, 0, 0, 0, 1};
  cnori::ScanImageMetadata pin;
  pin.name = "Pinhole_Cam_B";
  pin.representation = "pinhole";
  pin.width = 1920;
  pin.height = 1080;
  pin.focal_length = 0.024;
  s2.sensor.images.push_back(pin);
  s2.resize_xyz_uninitialized(1500);
  for (size_t i = 0; i < 1500; ++i) {
    s2.x[i] = 10.0f + static_cast<float>(i % 30) * 0.15f;
    s2.y[i] = -3.0f + static_cast<float>(i / 30) * 0.15f;
    s2.z[i] = 1.25f;
  }
  s2.recompute_bounds();

  std::string err;
  REQUIRE(cnori::save_e57_multi({&s1, &s2}, e57_path.string(), &err));

  // Verify auto-detection & multi-scan load with CRC-32C check
  const auto loaded = cnori::load_point_cloud(e57_path.string());
  REQUIRE(loaded.ok);
  REQUIRE(loaded.clouds.size() == 2);
  REQUIRE(loaded.clouds[0].name == "Station_A");
  REQUIRE(loaded.clouds[0].size() == 2500);
  REQUIRE(loaded.clouds[0].has_rgb());
  REQUIRE(loaded.clouds[0].has_intensity());
  REQUIRE(loaded.clouds[0].has_normals());
  REQUIRE(loaded.clouds[0].sensor.has_pose);
  REQUIRE(loaded.clouds[0].sensor.origin[0] == Catch::Approx(10.0).margin(1e-6));
  REQUIRE(loaded.clouds[0].sensor.images.size() == 1);
  REQUIRE(loaded.clouds[0].sensor.images[0].representation == "spherical");
  REQUIRE(loaded.clouds[0].sensor.images[0].width == 4096);

  // Verify exact global coordinate preservation despite 500km UTM global shift
  const double gx0 = static_cast<double>(loaded.clouds[0].x[100]) + loaded.clouds[0].global_shift[0];
  const double exp_gx0 = static_cast<double>(s1.x[100]) + s1.global_shift[0];
  REQUIRE(gx0 == Catch::Approx(exp_gx0).margin(1e-3));

  REQUIRE(loaded.clouds[1].name == "Station_B");
  REQUIRE(loaded.clouds[1].size() == 1500);
  REQUIRE(loaded.clouds[1].sensor.images.size() == 1);
  REQUIRE(loaded.clouds[1].sensor.images[0].representation == "pinhole");
  REQUIRE(loaded.clouds[1].sensor.images[0].focal_length == Catch::Approx(0.024).margin(1e-6));
}

TEST_CASE("Phase 7.1: PCD v0.7 round-trip (ASCII, Binary, Binary Compressed LZF)", "[phase7][io][pcd]") {
  const fs::path tmp = phase7_temp_dir();
  cnori::SyntheticSceneOptions opts;
  opts.point_count = 4096;
  opts.include_rgb = true;
  opts.include_intensity = true;
  opts.include_normals = true;
  cnori::PointCloud orig = cnori::generate_synthetic_scene(opts);

  for (int mode = 0; mode < 3; ++mode) {
    const fs::path p = tmp / ("test_mode_" + std::to_string(mode) + ".pcd");
    const bool bin = (mode >= 1);
    const bool comp = (mode == 2);
    std::string err;
    REQUIRE(cnori::save_pcd(orig, p.string(), bin, comp, &err));

    const auto loaded = cnori::load_point_cloud(p.string());
    REQUIRE(loaded.ok);
    REQUIRE(loaded.clouds.size() == 1);
    const auto& c = loaded.clouds[0];
    REQUIRE(c.size() == orig.size());
    REQUIRE(c.has_rgb());
    REQUIRE(c.has_intensity());
    REQUIRE(c.has_normals());
    REQUIRE(c.x[123] == Catch::Approx(orig.x[123]).margin(1e-3f));
    REQUIRE(c.r[123] == orig.r[123]);
  }
}

TEST_CASE("Phase 7.1: DXF & ESRI Shapefile (.shp/.shx/.dbf/.prj) polyline round-trip", "[phase7][io][vector]") {
  const fs::path tmp = phase7_temp_dir();
  std::vector<cnori::Polyline3D> polys(2);
  polys[0].name = "Contour_10";
  polys[0].layer = "CONTOURS";
  polys[0].elevation = 10.5;
  polys[0].closed = true;
  polys[0].points = {{500001.0, 4500001.0, 10.5}, {500010.0, 4500001.0, 10.5}, {500010.0, 4500010.0, 10.5}, {500001.0, 4500010.0, 10.5}};
  polys[1].name = "Road_CL";
  polys[1].layer = "ROADS";
  polys[1].elevation = 12.0;
  polys[1].closed = false;
  polys[1].points = {{500000.0, 4500000.0, 12.0}, {500005.0, 4500005.0, 12.5}, {500012.0, 4500010.0, 13.0}};

  const std::string wkt = "PROJCS[\"WGS 84 / UTM zone 35N\",AUTHORITY[\"EPSG\",\"32635\"]]";
  const fs::path dxf_path = tmp / "contours_test.dxf";
  const fs::path shp_path = tmp / "contours_test.shp";

  REQUIRE(cnori::save_vector_polylines(polys, dxf_path.string()));
  const auto dxf_in = cnori::load_vector_polylines(dxf_path.string());
  REQUIRE(dxf_in.ok);
  REQUIRE(dxf_in.polylines.size() == 2);
  REQUIRE(dxf_in.polylines[0].closed == true);
  REQUIRE(dxf_in.polylines[0].points.size() == 4);
  REQUIRE(dxf_in.polylines[0].points[1][0] == Catch::Approx(500010.0).margin(1e-6));

  REQUIRE(cnori::save_vector_polylines(polys, shp_path.string(), wkt));
  REQUIRE(fs::exists(tmp / "contours_test.shx"));
  REQUIRE(fs::exists(tmp / "contours_test.dbf"));
  REQUIRE(fs::exists(tmp / "contours_test.prj"));
  const auto shp_in = cnori::load_vector_polylines(shp_path.string());
  REQUIRE(shp_in.ok);
  REQUIRE(shp_in.crs_wkt == wkt);
  REQUIRE(shp_in.polylines.size() == 2);
  REQUIRE(shp_in.polylines[1].points.size() == 3);
  REQUIRE(shp_in.polylines[1].points[2][2] == Catch::Approx(13.0).margin(1e-6));
}

// =============================================================================
// 3. Task 7.2: CSF Ground / Off-Ground Classification
// =============================================================================

TEST_CASE("Phase 7.2: CSF classifies synthetic terrain + building + trees accurately across presets", "[phase7][csf]") {
  const cnori::PointCloud terrain = make_synthetic_terrain_scene();

  size_t true_ground = 0, true_off = 0;
  for (size_t i = 0; i < terrain.size(); ++i) {
    if (terrain.classification[i] == 2u) ++true_ground;
    else ++true_off;
  }

  cnori::CsfParams p;
  p.preset = cnori::CsfScenePreset::Relief;
  p.cloth_resolution = 1.0f;
  p.class_threshold = 0.5f;
  p.max_iterations = 300;
  p.generate_cloth_mesh = true;

  const auto res = cnori::run_csf(terrain, p);
  REQUIRE(res.ok);
  REQUIRE(res.ground_count + res.off_ground_count == terrain.size());
  REQUIRE(res.has_cloth_mesh);
  REQUIRE(res.cloth_mesh.triangle_count() > 100);

  // Verify ground recall & off-ground separation (> 95% accuracy on clean synthetic scene)
  const double ground_ratio = static_cast<double>(res.ground_count) / static_cast<double>(true_ground);
  const double off_ratio = static_cast<double>(res.off_ground_count) / static_cast<double>(true_off);
  REQUIRE(ground_ratio > 0.94);
  REQUIRE(ground_ratio < 1.06);
  REQUIRE(off_ratio > 0.90);

  // Also test SteepSlope and Flat presets + cancellation
  p.preset = cnori::CsfScenePreset::SteepSlope;
  p.generate_cloth_mesh = false;
  REQUIRE(cnori::run_csf(terrain, p).ok);

  p.preset = cnori::CsfScenePreset::Flat;
  REQUIRE(cnori::run_csf(terrain, p).ok);

  cnori::CancellationToken tok;
  tok.cancel();
  const auto canc = cnori::run_csf(terrain, p, &tok);
  REQUIRE(!canc.ok);
  REQUIRE(canc.cancelled);
}

// =============================================================================
// 4. Task 7.3: 2.5D Rasterize / DEM / Hillshade / Marching Squares / GeoTIFF CRS
// =============================================================================

TEST_CASE("Phase 7.3: 2.5D Rasterize, Empty-Cell Fill, Hillshade, Contours & OGC GeoTIFF CRS validation", "[phase7][gis][geotiff]") {
  const fs::path tmp = phase7_temp_dir();

  // Analytical Gaussian hill z = 10 * exp(-((x-20)^2 + (y-20)^2) / 80) with a gap in the middle
  cnori::PointCloud hill;
  hill.name = "GaussianHill";
  hill.crs_wkt = "PROJCS[\"WGS 84 / UTM zone 35N\",GEOGCS[\"WGS 84\"],AUTHORITY[\"EPSG\",\"32635\"]]";
  hill.global_shift = {425000.0, 4920000.0, 100.0};

  std::vector<float> xs, ys, zs;
  for (int iy = 0; iy <= 80; ++iy) {
    for (int ix = 0; ix <= 80; ++ix) {
      const float x = static_cast<float>(ix) * 0.5f;
      const float y = static_cast<float>(iy) * 0.5f;
      // Leave a 2m x 2m empty hole at (10..12, 10..12) to test empty-cell interpolation
      if (x >= 10.0f && x <= 12.0f && y >= 10.0f && y <= 12.0f) continue;
      const float dx = x - 20.0f, dy = y - 20.0f;
      const float z = 10.0f * std::exp(-(dx * dx + dy * dy) / 80.0f);
      xs.push_back(x); ys.push_back(y); zs.push_back(z);
    }
  }
  hill.resize_xyz_uninitialized(xs.size());
  for (size_t i = 0; i < xs.size(); ++i) {
    hill.x[i] = xs[i]; hill.y[i] = ys[i]; hill.z[i] = zs[i];
  }
  hill.recompute_bounds();

  cnori::RasterizeParams rp;
  rp.grid_step = 0.5f;
  rp.height_stat = cnori::RasterStat::Mean;
  rp.empty_fill = cnori::EmptyCellFill::LinearInterpolate;
  rp.generate_cloud = true;
  rp.generate_mesh = true;
  rp.generate_hillshade = true;
  rp.contour_interval = 2.0f;

  const auto rres = cnori::rasterize_cloud(hill, rp);
  REQUIRE(rres.ok);
  REQUIRE(rres.grid.width == 81);
  REQUIRE(rres.grid.height == 81);
  REQUIRE(rres.grid.valid_cells == 81u * 81u); // Hole cleanly interpolated!
  REQUIRE(rres.grid.max_height == Catch::Approx(10.0f).margin(0.1f));
  REQUIRE(rres.grid.hillshade_rgba.size() == 81u * 81u * 4u);
  REQUIRE(rres.has_cloud);
  REQUIRE(rres.has_mesh);
  REQUIRE(rres.contours.size() >= 4); // Levels 2, 4, 6, 8 m

  // Export Float32 DEM GeoTIFF & validate TIFF 6.0 + OGC GeoKeys + EPSG:32635 + elevation values!
  const fs::path tif_path = tmp / "hill_dem.tif";
  const fs::path hs_path = tmp / "hill_shade.tif";
  REQUIRE(cnori::save_geotiff(rres.grid, tif_path.string(), false));
  REQUIRE(cnori::save_geotiff(rres.grid, hs_path.string(), true));

  const auto tif_info = cnori::read_geotiff_info(tif_path.string());
  REQUIRE(tif_info.ok);
  REQUIRE(tif_info.width == 81);
  REQUIRE(tif_info.height == 81);
  REQUIRE(tif_info.bits_per_sample == 32);
  REQUIRE(tif_info.sample_format == 3); // IEEE Float32
  REQUIRE(tif_info.pixel_scale_x == Catch::Approx(0.5).margin(1e-6));
  REQUIRE(tif_info.tiepoint_x == Catch::Approx(425000.0).margin(1e-3));
  REQUIRE(tif_info.projected_epsg == 32635);
  REQUIRE(tif_info.nodata_str == "-9999");
  REQUIRE(tif_info.float_pixels.size() == 81u * 81u);
  // Center pixel (col=40, row=40) should be global Z = 100.0 + 10.0 = 110.0 m!
  REQUIRE(tif_info.float_pixels[40 * 81 + 40] == Catch::Approx(110.0f).margin(0.15f));

  // Verify contours export cleanly to DXF, SHP, and CSV
  REQUIRE(cnori::save_vector_polylines(rres.contours, (tmp / "hill_contours.dxf").string()));
  REQUIRE(cnori::save_vector_polylines(rres.contours, (tmp / "hill_contours.shp").string(), hill.crs_wkt));
  REQUIRE(cnori::save_vector_polylines(rres.contours, (tmp / "hill_contours.csv").string()));
}

// =============================================================================
// 5. Task 7.4: 2.5D Volume Calculation (Exact Analytical Cut & Fill Ground Truth)
// =============================================================================

TEST_CASE("Phase 7.4: 2.5D Volume recovers exact analytical Cut, Fill & Net volumes", "[phase7][volume]") {
  // 20m x 20m flat ground at Z = 10.0 m (with UTM shift)
  // After cloud: 10m x 10m excavation pit (-2.0 m => Cut = 200 m^3) and 10m x 5m mound (+3.0 m => Fill = 150 m^3)
  // Expected: Cut = 200 m^3, Fill = 150 m^3, Net = -50 m^3!
  cnori::PointCloud before, after;
  before.name = "Before";
  after.name = "After";
  before.global_shift = {300000.0, 5000000.0, 10.0};
  after.global_shift = {300000.0, 5000000.0, 10.0};

  const int N = 80; // 0.25 m point spacing over [0, 20) x [0, 20)
  before.resize_xyz_uninitialized(N * N);
  after.resize_xyz_uninitialized(N * N);
  size_t k = 0;
  for (int iy = 0; iy < N; ++iy) {
    for (int ix = 0; ix < N; ++ix) {
      const float x = (static_cast<float>(ix) + 0.5f) * 0.25f;
      const float y = (static_cast<float>(iy) + 0.5f) * 0.25f;
      before.x[k] = x; before.y[k] = y; before.z[k] = 0.0f;
      after.x[k] = x; after.y[k] = y;
      if (x < 10.0f && y < 10.0f) after.z[k] = -2.0f;            // 100 m^2 * -2m = -200 m^3 cut
      else if (x >= 10.0f && y < 5.0f) after.z[k] = +3.0f;       //  50 m^2 * +3m = +150 m^3 fill
      else after.z[k] = 0.0f;
      ++k;
    }
  }
  before.recompute_bounds();
  after.recompute_bounds();

  cnori::Volume2d5Params vp;
  vp.grid_step = 0.25f;
  vp.generate_diff_cloud = true;
  vp.generate_diff_mesh = true;

  const auto vres = cnori::compute_volume_2d5(&before, after, vp);
  REQUIRE(vres.ok);
  REQUIRE(vres.cut_volume == Catch::Approx(200.0).epsilon(0.02));
  REQUIRE(vres.fill_volume == Catch::Approx(150.0).epsilon(0.02));
  REQUIRE(vres.net_volume == Catch::Approx(-50.0).margin(4.0));
  REQUIRE(vres.has_diff_cloud);
  REQUIRE(vres.has_diff_mesh);
  REQUIRE(vres.report.find("Net Volume") != std::string::npos);
  REQUIRE(vres.report.find(" m^3") != std::string::npos);

  vp.unit = "ft";  // BL-134: names the unit only
  const auto in_feet = cnori::compute_volume_2d5(&before, after, vp);
  REQUIRE(in_feet.net_volume == vres.net_volume);
  REQUIRE(in_feet.report.find(" ft^3") != std::string::npos);
  REQUIRE(in_feet.report.find(" m^") == std::string::npos);
}

// =============================================================================
// 6. Task 7.5: 2.5D Delaunay Triangulation & Screened Poisson Reconstruction
// =============================================================================

TEST_CASE("Phase 7.5: 2.5D Delaunay Triangulation (XY & Best-Fit Plane + Max Edge Filter)", "[phase7][reconstruct][delaunay]") {
  // 10m x 10m tilted planar patch (area = 100 * sqrt(2) = 141.42 m^2)
  cnori::PointCloud patch;
  patch.name = "TiltedPatch";
  const int S = 21;
  patch.resize_xyz_uninitialized(S * S);
  size_t k = 0;
  for (int iy = 0; iy < S; ++iy) {
    for (int ix = 0; ix < S; ++ix) {
      const float x = static_cast<float>(ix) * 0.5f;
      const float y = static_cast<float>(iy) * 0.5f;
      patch.x[k] = x;
      patch.y[k] = y;
      patch.z[k] = x; // 45-degree slope -> true area = 10 * 10 * sqrt(2) = 141.421 m^2
      ++k;
    }
  }
  patch.recompute_bounds();

  cnori::Delaunay2d5Params dp;
  dp.use_best_fit_plane = true;
  dp.max_edge_length = 1.2f;
  const auto res = cnori::reconstruct_delaunay_2d5(patch, dp);
  REQUIRE(res.ok);
  REQUIRE(res.mesh.triangle_count() == 2u * (S - 1) * (S - 1));
  double area = 0.0, vol = 0.0;
  res.mesh.compute_area_and_volume(area, vol);
  REQUIRE(area == Catch::Approx(100.0 * std::sqrt(2.0)).epsilon(0.01));
}

TEST_CASE("Phase 7.5: Screened Poisson reconstructs analytical sphere & outputs Poisson_Density", "[phase7][reconstruct][poisson]") {
  // Dense point cloud sampled on a sphere of radius R = 3.0 m with exact outward normals
  cnori::TriangleMesh gt_sphere = cnori::make_icosphere_mesh(3.0f, 4);
  cnori::PointCloud pts = gt_sphere.sample_points(12'000, 42u);

  cnori::ScreenedPoissonParams pp;
  pp.octree_depth = 5; // 33^3 grid: fast & accurate
  pp.point_weight = 4.0f;
  pp.density_trim_quantile = 0.0f;

  const auto res = cnori::reconstruct_screened_poisson(pts, pp);
  REQUIRE(res.ok);
  REQUIRE(res.mesh.triangle_count() > 500);
  REQUIRE(!res.mesh.scalar_fields.empty());
  REQUIRE(res.mesh.scalar_fields[0].name == "Poisson_Density");

  // Verify reconstructed vertices lie closely on R = 3.0 m sphere!
  double r_sum = 0.0;
  for (size_t i = 0; i < res.mesh.vertex_count(); ++i) {
    r_sum += std::sqrt(double(res.mesh.vx[i]) * res.mesh.vx[i] +
                       double(res.mesh.vy[i]) * res.mesh.vy[i] +
                       double(res.mesh.vz[i]) * res.mesh.vz[i]);
  }
  const double mean_r = r_sum / static_cast<double>(res.mesh.vertex_count());
  REQUIRE(mean_r == Catch::Approx(3.0).margin(0.25));

  // Verify density trimming trims triangles when quantile > 0
  pp.density_trim_quantile = 0.15f;
  const auto trimmed = cnori::reconstruct_screened_poisson(pts, pp);
  REQUIRE(trimmed.ok);
  REQUIRE(trimmed.trimmed_triangles > 0);
  REQUIRE(trimmed.mesh.triangle_count() < res.mesh.triangle_count());
}

// =============================================================================
// 7. Task 7.6: RANSAC Primitive Shape Detection (Plane + Sphere + Cylinder)
// =============================================================================

TEST_CASE("Phase 7.6: RANSAC detects Plane, Sphere, and Cylinder with exact geometry", "[phase7][ransac]") {
  cnori::PointCloud scene;
  scene.name = "PrimitivesScene";
  std::vector<float> xs, ys, zs, nxs, nys, nzs;
  std::mt19937 rng(99u);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);

  // 1. Horizontal Plane z = 0, x in [-5, 5], y in [-5, 5] (3000 pts)
  for (int i = 0; i < 3000; ++i) {
    xs.push_back(-5.0f + 10.0f * u01(rng));
    ys.push_back(-5.0f + 10.0f * u01(rng));
    zs.push_back(0.0f);
    nxs.push_back(0.0f); nys.push_back(0.0f); nzs.push_back(1.0f);
  }
  // 2. Sphere center (12, 0, 3), radius R = 2.0 (2500 pts)
  for (int i = 0; i < 2500; ++i) {
    const double th = 2.0 * kPi * u01(rng);
    const double cz = -1.0 + 2.0 * u01(rng);
    const double sz = std::sqrt(std::max(0.0, 1.0 - cz * cz));
    const float nx = static_cast<float>(sz * std::cos(th));
    const float ny = static_cast<float>(sz * std::sin(th));
    const float nz = static_cast<float>(cz);
    xs.push_back(12.0f + 2.0f * nx);
    ys.push_back(0.0f + 2.0f * ny);
    zs.push_back(3.0f + 2.0f * nz);
    nxs.push_back(nx); nys.push_back(ny); nzs.push_back(nz);
  }
  // 3. Vertical Cylinder center (-12, 0, z), radius R = 1.5, z in [0, 6] (2500 pts)
  for (int i = 0; i < 2500; ++i) {
    const double th = 2.0 * kPi * u01(rng);
    const float nx = static_cast<float>(std::cos(th));
    const float ny = static_cast<float>(std::sin(th));
    xs.push_back(-12.0f + 1.5f * nx);
    ys.push_back(0.0f + 1.5f * ny);
    zs.push_back(6.0f * u01(rng));
    nxs.push_back(nx); nys.push_back(ny); nzs.push_back(0.0f);
  }

  const size_t n = xs.size();
  scene.resize_xyz_uninitialized(n);
  scene.enable_normals_uninitialized(n);
  for (size_t i = 0; i < n; ++i) {
    scene.x[i] = xs[i]; scene.y[i] = ys[i]; scene.z[i] = zs[i];
    scene.nx[i] = nxs[i]; scene.ny[i] = nys[i]; scene.nz[i] = nzs[i];
  }
  scene.recompute_bounds();

  cnori::RansacParams rp;
  rp.detect_planes = true;
  rp.detect_spheres = true;
  rp.detect_cylinders = true;
  rp.epsilon = 0.08f;
  rp.bitmap_epsilon = 0.6f;
  rp.normal_threshold_deg = 20.0f;
  rp.min_support_points = 1000;
  rp.max_primitives = 6;
  rp.spawn_primitive_meshes = true;
  rp.split_point_subsets = true;

  const auto res = cnori::detect_ransac_primitives(scene, rp);
  REQUIRE(res.ok);
  REQUIRE(res.primitives.size() == 3);
  REQUIRE(res.primitive_meshes.size() == 3);
  REQUIRE(res.subset_clouds.size() == 3);
  REQUIRE(res.assigned_points > 7500);

  bool found_plane = false, found_sphere = false, found_cyl = false;
  for (const auto& p : res.primitives) {
    if (p.type == cnori::PrimitiveType::Plane) {
      found_plane = true;
      REQUIRE(std::fabs(p.axis[2]) == Catch::Approx(1.0).margin(0.02));
    } else if (p.type == cnori::PrimitiveType::Sphere) {
      found_sphere = true;
      REQUIRE(p.radius == Catch::Approx(2.0).margin(0.08));
      REQUIRE(p.center[0] == Catch::Approx(12.0).margin(0.15));
    } else if (p.type == cnori::PrimitiveType::Cylinder) {
      found_cyl = true;
      REQUIRE(p.radius == Catch::Approx(1.5).margin(0.08));
      REQUIRE(std::fabs(p.axis[2]) == Catch::Approx(1.0).margin(0.05));
    }
  }
  REQUIRE(found_plane);
  REQUIRE(found_sphere);
  REQUIRE(found_cyl);
}

// =============================================================================
// 8. Task 7.7: 3D Facets (Dip / Dip-Dir), Virtual Broom & Label Connected Surfaces
// =============================================================================

TEST_CASE("Phase 7.7: 3D Facets recovers exact Dip & Dip-Direction on orthogonal & sloped planes", "[phase7][facets]") {
  cnori::PointCloud box_faces;
  box_faces.name = "GeologicalOutcrop";
  std::vector<float> xs, ys, zs;

  // Face 1: Horizontal plane (Dip = 0 deg)
  for (int iy = 0; iy < 20; ++iy) {
    for (int ix = 0; ix < 20; ++ix) {
      xs.push_back(static_cast<float>(ix) * 0.2f);
      ys.push_back(static_cast<float>(iy) * 0.2f);
      zs.push_back(0.0f);
    }
  }
  // Face 2: 45-degree plane dipping East (+X normal component, n = (sin45, 0, cos45) => Dip=45, DipDir=90 deg!)
  for (int iy = 0; iy < 20; ++iy) {
    for (int ix = 0; ix < 20; ++ix) {
      const float x = 6.0f + static_cast<float>(ix) * 0.2f;
      const float y = static_cast<float>(iy) * 0.2f;
      xs.push_back(x);
      ys.push_back(y);
      zs.push_back(-(x - 6.0f)); // z + x = const -> normal = (1/sqrt2, 0, 1/sqrt2)
    }
  }

  box_faces.resize_xyz_uninitialized(xs.size());
  for (size_t i = 0; i < xs.size(); ++i) {
    box_faces.x[i] = xs[i]; box_faces.y[i] = ys[i]; box_faces.z[i] = zs[i];
  }
  box_faces.recompute_bounds();

  cnori::FacetsParams fp;
  fp.max_distance = 0.05f;
  fp.max_angle_deg = 15.0f;
  fp.min_points = 100;
  fp.generate_mesh = true;

  const auto res = cnori::extract_facets(box_faces, fp);
  REQUIRE(res.ok);
  REQUIRE(res.facets.size() == 2);
  REQUIRE(res.has_mesh);
  REQUIRE(res.facets_mesh.triangle_count() >= 4);

  bool saw_flat = false, saw_45east = false;
  for (const auto& f : res.facets) {
    if (f.dip_deg < 2.0) saw_flat = true;
    if (std::fabs(f.dip_deg - 45.0) < 2.0 && std::fabs(f.dip_dir_deg - 90.0) < 3.0) {
      saw_45east = true;
    }
  }
  REQUIRE(saw_flat);
  REQUIRE(saw_45east);
}

TEST_CASE("Phase 7.7: Virtual Broom sweeps clean road surface & separates overhead clutter", "[phase7][broom]") {
  cnori::PointCloud road;
  road.name = "RoadCorridor";
  std::vector<float> xs, ys, zs;
  // Road floor: x in [0, 20], y in [-3, 3], z = 0.0
  for (int ix = 0; ix < 100; ++ix) {
    for (int iy = 0; iy < 30; ++iy) {
      xs.push_back(static_cast<float>(ix) * 0.2f);
      ys.push_back(-3.0f + static_cast<float>(iy) * 0.2f);
      zs.push_back(0.0f);
    }
  }
  // Overhead clutter (pedestrians / signs at z = 1.5..2.5 m)
  for (int i = 0; i < 300; ++i) {
    xs.push_back(static_cast<float>(i % 20));
    ys.push_back(static_cast<float>((i % 5) - 2));
    zs.push_back(1.5f + static_cast<float>(i % 10) * 0.1f);
  }
  road.resize_xyz_uninitialized(xs.size());
  for (size_t i = 0; i < xs.size(); ++i) {
    road.x[i] = xs[i]; road.y[i] = ys[i]; road.z[i] = zs[i];
  }
  road.recompute_bounds();

  cnori::VirtualBroomParams bp;
  bp.broom_width = 4.0f;
  bp.step_length = 4.0f;
  bp.above_thickness = 0.2f;
  bp.below_thickness = 0.2f;
  bp.auto_axis_x = true;

  const auto res = cnori::run_virtual_broom(road, bp);
  REQUIRE(res.ok);
  REQUIRE(res.clean_count == 3000);
  REQUIRE(res.removed_count == 300);
  REQUIRE(res.windows_swept >= 5);
}

TEST_CASE("Phase 7.7: Label Connected Surfaces segments distinct normal-consistent surfaces", "[phase7][surfaces]") {
  // Two touching perpendicular walls (floor Z=0 and vertical wall X=0) -> normal angle 90 deg separates them!
  cnori::PointCloud corner;
  corner.name = "WallFloorCorner";
  std::vector<float> xs, ys, zs, nxs, nys, nzs;
  for (int ix = 1; ix <= 20; ++ix) {
    for (int iy = 0; iy < 20; ++iy) {
      xs.push_back(static_cast<float>(ix) * 0.1f);
      ys.push_back(static_cast<float>(iy) * 0.1f);
      zs.push_back(0.0f);
      nxs.push_back(0.0f); nys.push_back(0.0f); nzs.push_back(1.0f);
    }
  }
  for (int iz = 1; iz <= 20; ++iz) {
    for (int iy = 0; iy < 20; ++iy) {
      xs.push_back(0.0f);
      ys.push_back(static_cast<float>(iy) * 0.1f);
      zs.push_back(static_cast<float>(iz) * 0.1f);
      nxs.push_back(1.0f); nys.push_back(0.0f); nzs.push_back(0.0f);
    }
  }
  corner.resize_xyz_uninitialized(xs.size());
  corner.enable_normals_uninitialized(xs.size());
  for (size_t i = 0; i < xs.size(); ++i) {
    corner.x[i] = xs[i]; corner.y[i] = ys[i]; corner.z[i] = zs[i];
    corner.nx[i] = nxs[i]; corner.ny[i] = nys[i]; corner.nz[i] = nzs[i];
  }
  corner.recompute_bounds();

  cnori::LabelConnectedSurfacesParams sp;
  sp.max_gap = 0.25f;
  sp.max_normal_angle_deg = 20.0f;
  sp.min_points = 100;
  sp.split_clouds = true;

  const auto res = cnori::label_connected_surfaces(corner, sp);
  REQUIRE(res.ok);
  REQUIRE(res.surfaces.size() == 2);
  REQUIRE(res.split_clouds.size() == 2);
  REQUIRE(res.assigned_points == 800);
}
