#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "cnori/interactive_tools.hpp"
#include "cnori/octree.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/simd_kernels.hpp"
#include "cnori/system_info.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

constexpr std::array<double, 16> kIdentityMat = {
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0};

cnori::PointCloud make_grid_cloud(int nx, int ny, int nz, bool with_utm_shift = false) {
  cnori::PointCloud c;
  c.name = "GridCloud";
  if (with_utm_shift) {
    c.global_shift = {500000.0, 4500000.0, 120.0};
  }
  const size_t total = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
  c.resize_xyz_uninitialized(total);
  c.enable_rgb_uninitialized(total);
  c.enable_normals_uninitialized(total);
  c.enable_intensity_uninitialized(total);
  c.enable_classification_uninitialized(total);
  c.point_labels.resize(total);
  auto& sf = c.add_scalar_field("Roughness", total);

  size_t k = 0;
  for (int iz = 0; iz < nz; ++iz) {
    for (int iy = 0; iy < ny; ++iy) {
      for (int ix = 0; ix < nx; ++ix) {
        c.x[k] = static_cast<float>(ix);
        c.y[k] = static_cast<float>(iy);
        c.z[k] = static_cast<float>(iz);
        c.r[k] = static_cast<uint8_t>((ix * 23) & 255);
        c.g[k] = static_cast<uint8_t>((iy * 37) & 255);
        c.b[k] = static_cast<uint8_t>((iz * 51) & 255);
        c.nx[k] = 0.0f;
        c.ny[k] = 0.0f;
        c.nz[k] = 1.0f;
        c.intensity[k] = static_cast<float>(k % 100) * 0.01f;
        c.classification[k] = static_cast<uint8_t>(2 + (iz % 4));
        c.point_labels[k] = "P_" + std::to_string(k);
        sf.values[k] = static_cast<float>(iz) * 0.25f;
        ++k;
      }
    }
  }
  c.recompute_bounds();
  sf.recompute_stats();
  return c;
}

} // namespace

TEST_CASE("Phase 4 SIMD Parity: classify_clip_box_soa AVX2 vs Scalar across edge sizes", "[phase4][simd]") {
  const std::vector<size_t> sizes = {0, 1, 7, 8, 13, 15, 16, 17, 31, 63, 100003};
  // Rotated 30 deg around Z + shifted center (1.5, -2.0, 0.5)
  const float ang = 0.5235987756f;
  const float ca = std::cos(ang), sa = std::sin(ang);
  const float inv_box[16] = {
       ca, sa, 0.0f, -(ca * 1.5f + sa * (-2.0f)),
      -sa, ca, 0.0f, -(-sa * 1.5f + ca * (-2.0f)),
     0.0f, 0.0f, 1.0f, -0.5f,
     0.0f, 0.0f, 0.0f, 1.0f};
  const float half_ext[3] = {3.25f, 2.5f, 4.0f};

  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

  for (size_t n : sizes) {
    std::vector<float> x(n), y(n), z(n);
    for (size_t i = 0; i < n; ++i) {
      x[i] = dist(rng);
      y[i] = dist(rng);
      z[i] = dist(rng);
    }

    std::vector<uint8_t> m_scalar(n, 77u);
    std::vector<uint8_t> m_dispatch(n, 88u);
    cnori::classify_clip_box_soa_scalar(x.data(), y.data(), z.data(), n, inv_box, half_ext, m_scalar.data());
    cnori::classify_clip_box_soa(x.data(), y.data(), z.data(), n, inv_box, half_ext, m_dispatch.data());
    REQUIRE(m_dispatch == m_scalar);

#if defined(_M_X64) || defined(__x86_64__)
    if (cnori::can_run_avx2_tus(cnori::get_system_info().isa)) {
      std::vector<uint8_t> m_avx2(n, 99u);
      cnori::classify_clip_box_soa_avx2(x.data(), y.data(), z.data(), n, inv_box, half_ext, m_avx2.data());
      REQUIRE(m_avx2 == m_scalar);
    }
#endif
  }
}

TEST_CASE("Phase 4 SIMD Parity: classify_screen_polygon_soa AVX2 vs Scalar (concave polygon)", "[phase4][simd]") {
  const std::vector<size_t> sizes = {0, 1, 7, 8, 13, 15, 16, 17, 31, 63, 100007};
  // Simple orthographic-like column-major MVP mapping [-10,10]^3 -> [-1,1]^2 x [0,1]
  const float mvp_col[16] = {
      0.1f, 0.0f, 0.0f, 0.0f,
      0.0f, 0.1f, 0.0f, 0.0f,
      0.0f, 0.0f, 0.05f, 0.0f,
      0.0f, 0.0f, 0.5f, 1.0f};
  // Non-convex L-shaped polygon in NDC
  const float poly_x[6] = {-0.6f, 0.6f, 0.6f, 0.0f, 0.0f, -0.6f};
  const float poly_y[6] = {-0.6f, -0.6f, 0.0f, 0.0f, 0.6f, 0.6f};

  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-12.0f, 12.0f);

  for (bool depth_z01 : {true, false}) {
    for (size_t n : sizes) {
      std::vector<float> x(n), y(n), z(n);
      for (size_t i = 0; i < n; ++i) {
        x[i] = dist(rng);
        y[i] = dist(rng);
        z[i] = dist(rng);
      }

      std::vector<uint8_t> m_scalar(n, 77u);
      std::vector<uint8_t> m_dispatch(n, 88u);
      cnori::classify_screen_polygon_soa_scalar(
          x.data(), y.data(), z.data(), n, mvp_col, poly_x, poly_y, 6, depth_z01, m_scalar.data());
      cnori::classify_screen_polygon_soa(
          x.data(), y.data(), z.data(), n, mvp_col, poly_x, poly_y, 6, depth_z01, m_dispatch.data());
      REQUIRE(m_dispatch == m_scalar);

#if defined(_M_X64) || defined(__x86_64__)
      if (cnori::can_run_avx2_tus(cnori::get_system_info().isa)) {
        std::vector<uint8_t> m_avx2(n, 99u);
        cnori::classify_screen_polygon_soa_avx2(
            x.data(), y.data(), z.data(), n, mvp_col, poly_x, poly_y, 6, depth_z01, m_avx2.data());
        REQUIRE(m_avx2 == m_scalar);
      }
#endif
    }
  }
}

TEST_CASE("Phase 4 SIMD Parity: classify_sphere_brush_soa AVX2 vs Scalar", "[phase4][simd]") {
  const std::vector<size_t> sizes = {0, 1, 7, 8, 13, 15, 16, 17, 31, 63, 100005};
  const float center[3] = {1.25f, -2.5f, 3.75f};
  const float radius = 4.2f;

  std::mt19937 rng(999);
  std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

  for (size_t n : sizes) {
    std::vector<float> x(n), y(n), z(n);
    for (size_t i = 0; i < n; ++i) {
      x[i] = dist(rng);
      y[i] = dist(rng);
      z[i] = dist(rng);
    }

    std::vector<uint8_t> m_scalar(n, 77u);
    std::vector<uint8_t> m_dispatch(n, 88u);
    cnori::classify_sphere_brush_soa_scalar(x.data(), y.data(), z.data(), n, center, radius, m_scalar.data());
    cnori::classify_sphere_brush_soa(x.data(), y.data(), z.data(), n, center, radius, m_dispatch.data());
    REQUIRE(m_dispatch == m_scalar);

#if defined(_M_X64) || defined(__x86_64__)
    if (cnori::can_run_avx2_tus(cnori::get_system_info().isa)) {
      std::vector<uint8_t> m_avx2(n, 99u);
      cnori::classify_sphere_brush_soa_avx2(x.data(), y.data(), z.data(), n, center, radius, m_avx2.data());
      REQUIRE(m_avx2 == m_scalar);
    }
#endif
  }
}

TEST_CASE("Phase 4 Octree Ray-Cone Picking with Global Shift, Clip Box & Attribute Enrichment", "[phase4][pick]") {
  auto cloud = make_grid_cloud(10, 10, 5, true); // x:0..9, y:0..9, z:0..4, UTM shift
  auto oct_res = cnori::build_morton_octree(cloud, {64, 32, 8});
  REQUIRE(oct_res.ok);

  // Cast vertical ray straight down at (3, 4, 20) -> should hit top point (3, 4, 4)
  cnori::RayPickRequest req{};
  req.ray_origin = {3.0, 4.0, 20.0};
  req.ray_dir = {0.0, 0.0, -1.0};
  req.cone_tan_half_angle = 0.015;
  req.model_matrix_row_major = kIdentityMat;

  const auto hit = cnori::pick_point_octree(*oct_res.octree, &cloud, req);
  REQUIRE(hit.hit);
  REQUIRE(hit.has_cloud_attributes);
  REQUIRE(hit.local_xyz[0] == Catch::Approx(3.0f).margin(1e-4f));
  REQUIRE(hit.local_xyz[1] == Catch::Approx(4.0f).margin(1e-4f));
  REQUIRE(hit.local_xyz[2] == Catch::Approx(4.0f).margin(1e-4f));
  REQUIRE(hit.global_xyz[0] == Catch::Approx(500003.0).margin(1e-6));
  REQUIRE(hit.global_xyz[1] == Catch::Approx(4500004.0).margin(1e-6));
  REQUIRE(hit.global_xyz[2] == Catch::Approx(124.0).margin(1e-6));
  REQUIRE(hit.has_normal);
  REQUIRE(hit.normal[2] == Catch::Approx(1.0f));
  REQUIRE(hit.has_classification);
  REQUIRE(hit.scalar_fields.size() == 1);
  REQUIRE(hit.scalar_fields[0].first == "Roughness");
  REQUIRE(hit.scalar_fields[0].second == Catch::Approx(1.0f));

  // Respect active clipping box: clip to z <= 2.5 -> top hit at (3, 4) must now be z = 2!
  req.use_clip_box = true;
  req.clip_box.inv_matrix_row_major = {
      1.0, 0.0, 0.0, -4.5,
      0.0, 1.0, 0.0, -4.5,
      0.0, 0.0, 1.0, -1.0,
      0.0, 0.0, 0.0, 1.0};
  req.clip_box.half_extents = {5.0, 5.0, 1.5}; // z in [-0.5, 2.5]
  const auto clipped_hit = cnori::pick_point_octree(*oct_res.octree, &cloud, req);
  REQUIRE(clipped_hit.hit);
  REQUIRE(clipped_hit.local_xyz[2] == Catch::Approx(2.0f).margin(1e-4f));

  // Off-target ray misses cleanly
  req.use_clip_box = false;
  req.ray_origin = {50.0, 50.0, 20.0};
  const auto miss = cnori::pick_point_octree(*oct_res.octree, &cloud, req);
  REQUIRE_FALSE(miss.hit);
}

TEST_CASE("Phase 4 2D Elevation Profile Sampling along sloped plane", "[phase4][profile]") {
  cnori::PointCloud cloud;
  cloud.name = "Slope";
  cloud.global_shift = {1000.0, 2000.0, 500.0};
  const size_t n = 100 * 10;
  cloud.resize_xyz_uninitialized(n);
  size_t k = 0;
  for (int ix = 0; ix < 100; ++ix) {
    for (int iy = 0; iy < 10; ++iy) {
      cloud.x[k] = static_cast<float>(ix) * 0.2f;       // 0 .. 19.8
      cloud.y[k] = static_cast<float>(iy - 5) * 0.1f;   // -0.5 .. 0.4
      cloud.z[k] = 2.0f + 0.5f * cloud.x[k];            // linear slope 0.5
      ++k;
    }
  }
  cloud.recompute_bounds();
  auto oct = cnori::build_morton_octree(cloud);
  REQUIRE(oct.ok);

  const std::vector<std::array<double, 3>> poly = {{0.0, 0.0, 2.0}, {20.0, 0.0, 12.0}};
  const auto prof = cnori::sample_elevation_profile(*oct.octree, kIdentityMat, poly, 0.6, 20);
  REQUIRE(prof.ok);
  REQUIRE(prof.total_samples > 400);
  REQUIRE(prof.global_z_shift == Catch::Approx(500.0));
  REQUIRE(prof.min_z == Catch::Approx(2.0).margin(0.2));
  REQUIRE(prof.max_z == Catch::Approx(11.9).margin(0.3));
}

TEST_CASE("BL-074: pick and profile in a shared scene frame report absolute coordinates", "[phase4][bl074]") {
  // Cloud shift (500000, 4500000, 120); the scene origin is another entity's shift, so the model
  // matrix is T(shift - origin): t = (100, -50, 20).
  auto cloud = make_grid_cloud(10, 10, 5, true);
  auto oct_res = cnori::build_morton_octree(cloud, {64, 32, 8});
  REQUIRE(oct_res.ok);
  const std::array<double, 3> origin = {499900.0, 4500050.0, 100.0};
  const std::array<double, 16> display = {
      1.0, 0.0, 0.0, 100.0,
      0.0, 1.0, 0.0, -50.0,
      0.0, 0.0, 1.0, 20.0,
      0.0, 0.0, 0.0, 1.0};

  // The top point (3, 4, 4) is drawn at (103, -46, 24) in the scene frame.
  cnori::RayPickRequest req{};
  req.ray_origin = {103.0, -46.0, 40.0};
  req.ray_dir = {0.0, 0.0, -1.0};
  req.cone_tan_half_angle = 0.015;
  req.model_matrix_row_major = display;
  req.world_origin = origin;
  const auto hit = cnori::pick_point_octree(*oct_res.octree, &cloud, req);
  REQUIRE(hit.hit);
  REQUIRE(hit.local_xyz[0] == Catch::Approx(3.0f).margin(1e-4f));
  REQUIRE(hit.local_xyz[1] == Catch::Approx(4.0f).margin(1e-4f));
  REQUIRE(hit.local_xyz[2] == Catch::Approx(4.0f).margin(1e-4f));
  REQUIRE(hit.world_xyz[0] == Catch::Approx(103.0).margin(1e-9));
  REQUIRE(hit.world_xyz[1] == Catch::Approx(-46.0).margin(1e-9));
  REQUIRE(hit.world_xyz[2] == Catch::Approx(24.0).margin(1e-9));
  // Same absolute point as with the cloud's own frame (the Phase 4 pick test): world + origin.
  REQUIRE(hit.global_xyz[0] == Catch::Approx(500003.0).margin(1e-6));
  REQUIRE(hit.global_xyz[1] == Catch::Approx(4500004.0).margin(1e-6));
  REQUIRE(hit.global_xyz[2] == Catch::Approx(124.0).margin(1e-6));

  // Without a world origin the old contract holds: world + the octree's own shift.
  req.world_origin.reset();
  req.model_matrix_row_major = kIdentityMat;
  req.ray_origin = {3.0, 4.0, 20.0};
  const auto own = cnori::pick_point_octree(*oct_res.octree, &cloud, req);
  REQUIRE(own.hit);
  REQUIRE(own.global_xyz[0] == Catch::Approx(500003.0).margin(1e-6));
  REQUIRE(own.global_xyz[2] == Catch::Approx(124.0).margin(1e-6));

  // Profile through the same column of points, in the scene frame: z values are scene z, and the
  // absolute z is scene z + origin z (absolute 120..124 -> scene 20..24).
  const std::vector<std::array<double, 3>> poly = {{100.0, -46.0, 22.0}, {109.0, -46.0, 22.0}};
  const auto prof = cnori::sample_elevation_profile(*oct_res.octree, display, poly, 0.5, 16, origin);
  REQUIRE(prof.ok);
  REQUIRE(prof.total_samples > 0);
  REQUIRE(prof.global_z_shift == Catch::Approx(100.0));
  REQUIRE(prof.min_z + prof.global_z_shift == Catch::Approx(120.0).margin(1e-6));
  REQUIRE(prof.max_z + prof.global_z_shift == Catch::Approx(124.0).margin(1e-6));
  const auto prof_own = cnori::sample_elevation_profile(*oct_res.octree, display, poly, 0.5, 16);
  REQUIRE(prof_own.global_z_shift == Catch::Approx(120.0));
}

TEST_CASE("Phase 4 Clipping Box Split, Repeat-Slice Batch Extractor & Contours", "[phase4][clip]") {
  auto cloud = make_grid_cloud(10, 10, 10, true); // 1,000 points in [0..9]^3
  cnori::OrientedClipBox box{};
  box.inv_matrix_row_major = {
      1.0, 0.0, 0.0, -4.5,
      0.0, 1.0, 0.0, -4.5,
      0.0, 0.0, 1.0, -4.5,
      0.0, 0.0, 0.0, 1.0};
  box.half_extents = {2.1, 2.1, 2.1}; // x,y,z in [2.4, 6.6] -> {3,4,5,6}^3 = 64 pts

  const auto split = cnori::clip_cloud_by_box(cloud, box, kIdentityMat, true);
  REQUIRE(split.ok);
  REQUIRE(split.has_outside);
  REQUIRE(split.inside.size() == 64);
  REQUIRE(split.outside.size() == 936);
  REQUIRE(split.inside.global_shift[0] == Catch::Approx(500000.0));
  REQUIRE(split.inside.has_normals());
  REQUIRE(split.inside.scalar_fields.size() == 1);

  // Repeat-Slice along Z: slices at z = 1, 3, 5, 7, 9 (step = 2.0, thickness = 0.5)
  cnori::RepeatSliceOptions sopts{};
  sopts.origin = {0.0, 0.0, 0.0};
  sopts.axis = {0.0, 0.0, 1.0};
  sopts.start_offset = 1.0;
  sopts.end_offset = 9.0;
  sopts.step = 2.0;
  sopts.thickness = 0.5;
  sopts.extract_contours = true;

  const auto rslice = cnori::repeat_slice_cloud(cloud, sopts, kIdentityMat);
  REQUIRE(rslice.ok);
  REQUIRE(rslice.slices.size() == 5);
  REQUIRE(rslice.contours.size() == 5);
  for (size_t i = 0; i < 5; ++i) {
    REQUIRE(rslice.slices[i].size() == 100);
    // 10x10 square convex hull has 4 corner vertices
    REQUIRE(rslice.contours[i].world_points.size() == 4);
  }
}

TEST_CASE("Phase 4 SIMD Polygon & 3D Sphere Brush Segmentation (Add + Erase + Conservation)", "[phase4][segment]") {
  auto cloud = make_grid_cloud(10, 10, 4, true); // 400 pts in x:0..9, y:0..9, z:0..3

  // Orthographic VP mapping x:[0,10]->[-1,1], y:[0,10]->[-1,1], z:[0,10]->[0,1]
  const std::array<double, 16> vp_col = {
       0.2,  0.0, 0.0, 0.0,
       0.0,  0.2, 0.0, 0.0,
       0.0,  0.0, 0.1, 0.0,
      -1.0, -1.0, 0.0, 1.0};

  // Select upper-right quadrant x in (5, 10), y in (5, 10) -> NDC (0.05..1.05, 0.05..1.05)
  // Grid points strictly inside: x in {6,7,8,9}, y in {6,7,8,9}, z in {0,1,2,3} => 4*4*4 = 64 pts
  const std::vector<float> px = {0.05f, 1.05f, 1.05f, 0.05f};
  const std::vector<float> py = {0.05f, 0.05f, 1.05f, 1.05f};

  const auto seg = cnori::segment_cloud_polygon(
      cloud, vp_col, kIdentityMat, px, py, true, cnori::SegmentMode::SplitBoth);
  REQUIRE(seg.ok);
  REQUIRE(seg.selected_count == 64);
  REQUIRE(seg.inside.size() == 64);
  REQUIRE(seg.outside.size() == 336);
  REQUIRE(seg.packed_bitmask.size() == (400 + 7) / 8);

  // 3D Sphere Brush: add radius 1.1 around (5,5,1) then erase radius 0.1 around (5,5,1)
  std::vector<cnori::SphereBrushStroke> strokes = {
      {{5.0, 5.0, 1.0}, 1.05, false}, // center + 6 axis neighbors = 7 points
      {{5.0, 5.0, 1.0}, 0.25, true},  // erase center point -> 6 points left!
  };
  const auto bseg = cnori::segment_cloud_brush(cloud, strokes, kIdentityMat, cnori::SegmentMode::SplitBoth);
  REQUIRE(bseg.ok);
  REQUIRE(bseg.selected_count == 6);
  REQUIRE(bseg.inside.size() == 6);
  REQUIRE(bseg.outside.size() == 394);
}
