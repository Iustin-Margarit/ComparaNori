// 11.0 hands-on review (Gemini): U-04 a text column of point names is the label, U-08 a subset
// is no longer the scanner's row x column grid.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "cnori/cloud_ops.hpp"
#include "cnori/gis_lidar.hpp"
#include "cnori/io.hpp"
#include "cnori/kdtree.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/processing.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
fs::path write_temp(const std::string& name, const std::string& text) {
  const fs::path p = fs::temp_directory_path() / ("cnori_u04_" + name);
  std::ofstream(p, std::ios::binary | std::ios::trunc) << text;
  return p;
}

const float* field(const cnori::PointCloud& c, const std::string& name) {
  for (const auto& sf : c.scalar_fields)
    if (sf.name == name) return sf.values.data();
  return nullptr;
}
}  // namespace

TEST_CASE("11.0 U-04: a PointID text column in a semicolon CSV becomes the point labels", "[ascii][u04]") {
  const auto p = write_temp("semi.csv",
                            "# survey export\n"
                            "PointID;X;Y;Z;Intensity;R;G;B\n"
                            "P1;500001.250;4900010.500;120.100;0.85;200;180;150\n"
                            "P2;500002.250;4900011.500;121.000;0.75;10;20;30\n"
                            "P3;500001.750;4900011.000;120.500;0.95;0;0;255\n");
  const auto r = cnori::load_ascii(p.string());
  fs::remove(p);
  REQUIRE(r.ok);
  REQUIRE(r.clouds.size() == 1);
  const auto& c = r.clouds[0];
  REQUIRE(c.size() == 3);
  REQUIRE(c.has_labels());
  CHECK(c.point_labels[0] == "P1");
  CHECK(c.point_labels[2] == "P3");
  CHECK(field(c, "PointID") == nullptr);
  REQUIRE(c.has_intensity());
  CHECK(std::abs(c.intensity[1] - 0.75f) < 1e-6f);
  REQUIRE(c.has_rgb());
  CHECK(c.b[2] == 255);
  CHECK(std::abs((static_cast<double>(c.x[0]) + c.global_shift[0]) - 500001.25) < 1e-3);
}

TEST_CASE("11.0 U-04: any header name with text values is the label; a second text column is ignored", "[ascii][u04]") {
  const auto p = write_temp("two_text.txt",
                            "Code X Y Z Note Dist\n"
                            "A7 1 2 3 wall 0.5\n"
                            "B8 4 5 6 roof 0.25\n");
  const auto r = cnori::load_ascii(p.string());
  fs::remove(p);
  REQUIRE(r.ok);
  const auto& c = r.clouds[0];
  REQUIRE(c.size() == 2);
  REQUIRE(c.has_labels());
  CHECK(c.point_labels[1] == "B8");
  CHECK(field(c, "Note") == nullptr);
  const float* d = field(c, "Dist");
  REQUIRE(d != nullptr);
  CHECK(d[1] == 0.25f);
}

TEST_CASE("11.0 U-08: a subset clears the scan grid; a full copy keeps it", "[cloud_ops][u08]") {
  cnori::PointCloud src;
  src.resize_xyz_uninitialized(12);
  for (size_t i = 0; i < 12; ++i) {
    src.x.data()[i] = static_cast<float>(i);
    src.y.data()[i] = 0.f;
    src.z.data()[i] = 0.f;
  }
  src.sensor.grid_cols = 4;
  src.sensor.grid_rows = 3;
  src.sensor.has_pose = true;

  cnori::PointCloud half;
  cnori::copy_cloud_subset(src, {0, 2, 4, 6, 8, 10}, half);
  CHECK(half.sensor.grid_cols == 0);
  CHECK(half.sensor.grid_rows == 0);
  CHECK(half.sensor.has_pose);  // the pose still describes the scan

  std::vector<uint32_t> all(12);
  for (uint32_t i = 0; i < 12; ++i) all[i] = i;
  cnori::PointCloud full;
  cnori::copy_cloud_subset(src, all, full);
  CHECK(full.sensor.grid_cols == 4);
  CHECK(full.sensor.grid_rows == 3);

  const auto sub = cnori::subsample_spatial(src, 2.5f);
  REQUIRE(sub.ok);
  REQUIRE(sub.cloud.size() < src.size());
  CHECK(sub.cloud.sensor.grid_cols == 0);
}

TEST_CASE("Lab 2: noise filter remove_isolated toggles keeping isolated points", "[processing][lab2]") {
  // 5x5 flat plane at z = 0 (spacing 0.02 m) + 1 far isolated point at (10, 10, 10).
  cnori::PointCloud src;
  src.resize_xyz_uninitialized(26);
  for (size_t r = 0; r < 5; ++r) {
    for (size_t c = 0; c < 5; ++c) {
      const size_t idx = r * 5 + c;
      src.x.data()[idx] = static_cast<float>(c) * 0.02f;
      src.y.data()[idx] = static_cast<float>(r) * 0.02f;
      src.z.data()[idx] = 0.0f;
    }
  }
  src.x.data()[25] = 10.0f;
  src.y.data()[25] = 10.0f;
  src.z.data()[25] = 10.0f;
  src.recompute_bounds();

  cnori::NoiseFilterOptions opts;
  opts.use_knn = false;
  opts.radius = 0.05f;
  opts.relative_error = false;
  opts.max_error = 0.005;

  opts.remove_isolated = true;
  const auto rm = cnori::filter_noise_plane(src, opts);
  REQUIRE(rm.ok);
  CHECK(rm.inliers.size() == 25);
  CHECK(rm.removed_count == 1);

  opts.remove_isolated = false;
  const auto keep = cnori::filter_noise_plane(src, opts);
  REQUIRE(keep.ok);
  CHECK(keep.inliers.size() == 26);
  CHECK(keep.removed_count == 0);
}

TEST_CASE("11.0d: KdTree3f cylinder_projection_stats and radius_covariance match brute force", "[kdtree][m3c2][parity11_0d]") {
  std::mt19937 rng(20261215u);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  const size_t N = 2500;
  cnori::PointCloud c;
  c.resize_xyz_uninitialized(N);
  for (size_t i = 0; i < N; ++i) {
    c.x.data()[i] = dist(rng);
    c.y.data()[i] = dist(rng);
    c.z.data()[i] = dist(rng);
  }
  c.recompute_bounds();

  cnori::KdTree3f kd;
  kd.build(c);

  const double normals[4][3] = {
      {0.0, 0.0, 1.0},
      {1.0, 0.0, 0.0},
      {0.5773502691896257, 0.5773502691896257, 0.5773502691896257},
      {-0.3713906763541037, 0.7427813527082074, -0.5570860145311556},
  };
  const double queries[3][3] = {{0.0, 0.0, 0.0}, {1.25, -0.75, 0.4}, {50.0, 50.0, 50.0}};

  for (const auto& q : queries) {
    for (const auto& nrm : normals) {
      const double r_proj = 0.45;
      const double max_depth = 1.8;
      const auto got = kd.cylinder_projection_stats(q[0], q[1], q[2], nrm[0], nrm[1], nrm[2], r_proj, max_depth);

      // Brute-force reference
      uint32_t ref_n = 0;
      double ref_mean = 0.0, ref_m2 = 0.0;
      for (size_t i = 0; i < N; ++i) {
        const double rx = static_cast<double>(c.x[i]) - q[0];
        const double ry = static_cast<double>(c.y[i]) - q[1];
        const double rz = static_cast<double>(c.z[i]) - q[2];
        const double t = rx * nrm[0] + ry * nrm[1] + rz * nrm[2];
        if (std::abs(t) > max_depth) continue;
        const double px = rx - t * nrm[0];
        const double py = ry - t * nrm[1];
        const double pz = rz - t * nrm[2];
        if (px * px + py * py + pz * pz > r_proj * r_proj) continue;
        ++ref_n;
        const double d = t - ref_mean;
        ref_mean += d / static_cast<double>(ref_n);
        ref_m2 += d * (t - ref_mean);
      }
      CHECK(got.count == ref_n);
      if (ref_n > 0) {
        CHECK(got.mean == Catch::Approx(ref_mean).margin(1e-9));
        CHECK(got.m2 == Catch::Approx(ref_m2).margin(1e-7));
      }
    }

    // Also verify radius_covariance against two-pass brute force
    const float r2 = 0.75f * 0.75f;
    double got_cov[3][3];
    const uint32_t got_cnt = kd.radius_covariance(
        static_cast<float>(q[0]), static_cast<float>(q[1]), static_cast<float>(q[2]), r2, got_cov);

    std::vector<size_t> in_r;
    double mx = 0.0, my = 0.0, mz = 0.0;
    for (size_t i = 0; i < N; ++i) {
      const float dx = c.x[i] - static_cast<float>(q[0]);
      const float dy = c.y[i] - static_cast<float>(q[1]);
      const float dz = c.z[i] - static_cast<float>(q[2]);
      if (dx * dx + dy * dy + dz * dz <= r2) {
        in_r.push_back(i);
        mx += c.x[i]; my += c.y[i]; mz += c.z[i];
      }
    }
    CHECK(got_cnt == in_r.size());
    if (in_r.size() >= 3) {
      mx /= static_cast<double>(in_r.size());
      my /= static_cast<double>(in_r.size());
      mz /= static_cast<double>(in_r.size());
      double ref_cov[3][3] = {{0}};
      for (size_t idx : in_r) {
        const double dx = c.x[idx] - mx, dy = c.y[idx] - my, dz = c.z[idx] - mz;
        ref_cov[0][0] += dx * dx; ref_cov[0][1] += dx * dy; ref_cov[0][2] += dx * dz;
        ref_cov[1][1] += dy * dy; ref_cov[1][2] += dy * dz;
        ref_cov[2][2] += dz * dz;
      }
      ref_cov[1][0] = ref_cov[0][1]; ref_cov[2][0] = ref_cov[0][2]; ref_cov[2][1] = ref_cov[1][2];
      for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) {
          CHECK(got_cov[r][col] == Catch::Approx(ref_cov[r][col]).margin(1e-7));
        }
      }
    }
  }
}

TEST_CASE("11.0d: Raster interpolation stays inside 2D convex hull and Volume defaults to LeaveEmpty", "[gis][volume][parity11_0d]") {
  // Diamond footprint |x - 10| + |y - 10| <= 8 at Z = 5.0 m, with an interior 2m x 2m hole at (9..11, 9..11).
  // Exterior corners of the 20x20 bounding box (e.g. (0,0), (19,19)) are OUTSIDE the convex hull.
  cnori::PointCloud diamond;
  std::vector<float> xs, ys, zs;
  for (int iy = 0; iy <= 20; ++iy) {
    for (int ix = 0; ix <= 20; ++ix) {
      if (std::abs(ix - 10) + std::abs(iy - 10) > 8) continue;
      if (ix >= 9 && ix <= 11 && iy >= 9 && iy <= 11) continue; // interior hole
      xs.push_back(static_cast<float>(ix));
      ys.push_back(static_cast<float>(iy));
      zs.push_back(5.0f);
    }
  }
  diamond.resize_xyz_uninitialized(xs.size());
  for (size_t i = 0; i < xs.size(); ++i) {
    diamond.x.data()[i] = xs[i];
    diamond.y.data()[i] = ys[i];
    diamond.z.data()[i] = zs[i];
  }
  diamond.recompute_bounds();

  // 1. Rasterize with LinearInterpolate: interior hole MUST be filled, exterior corners MUST remain NoData!
  cnori::RasterizeParams rp;
  rp.grid_step = 1.0f;
  rp.empty_fill = cnori::EmptyCellFill::LinearInterpolate;
  rp.generate_cloud = false;
  rp.generate_mesh = false;
  rp.generate_hillshade = false;
  const auto rres = cnori::rasterize_cloud(diamond, rp);
  REQUIRE(rres.ok);
  const auto& g = rres.grid;
  REQUIRE(g.width == 17);
  REQUIRE(g.height == 17);
  // Center cell (8, 8) corresponds to world (10, 10) — inside the hole, inside convex hull -> filled to ~5.0
  CHECK(g.heights[8u * g.width + 8u] == Catch::Approx(5.0f).margin(0.05f));
  // Corner cell (0, 0) corresponds to world (2, 2) — outside diamond convex hull -> MUST stay NoData (-9999)
  CHECK(g.heights[0] == Catch::Approx(g.nodata_value).margin(1e-3f));
  CHECK(g.heights[(g.height - 1u) * g.width + (g.width - 1u)] == Catch::Approx(g.nodata_value).margin(1e-3f));
  CHECK(g.valid_cells < static_cast<size_t>(g.width) * g.height);

  // 2. Volume default (LeaveEmpty): vs constant plane Z = 10.0 m -> cut volume ONLY on occupied cells!
  cnori::Volume2d5Params vp;
  CHECK(vp.empty_fill == cnori::EmptyCellFill::LeaveEmpty);
  vp.grid_step = 1.0f;
  vp.use_constant_plane = true;
  vp.constant_plane_z = 10.0;
  vp.generate_diff_cloud = false;
  const auto vres = cnori::compute_volume_2d5(nullptr, diamond, vp);
  REQUIRE(vres.ok);
  // Every occupied cell has 1 point at Z=5 -> dh = -5 -> cut = 5 * occupied_cells; no phantom corner or hole cells
  CHECK(vres.valid_cells == xs.size());
  CHECK(vres.cut_volume == Catch::Approx(static_cast<double>(xs.size()) * 5.0).margin(1e-3));
  CHECK(vres.fill_volume == Catch::Approx(0.0).margin(1e-3));
}
