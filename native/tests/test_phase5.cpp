#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "cnori/io.hpp"
#include "cnori/kdtree.hpp"
#include "cnori/octree.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/processing.hpp"
#include "cnori/simd_kernels.hpp"
#include "cnori/system_info.hpp"

#include <cmath>
#include <filesystem>
#include <random>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr double kPi = 3.14159265358979323846;

cnori::PointCloud make_analytical_plane(int nx, int ny, float spacing, bool with_outliers = false) {
  cnori::PointCloud c;
  c.name = "AnalyticalPlane";
  c.global_shift = {400000.0, 5000000.0, 250.0};
  const size_t base = static_cast<size_t>(nx) * static_cast<size_t>(ny);
  const size_t extra = with_outliers ? 10 : 0;
  c.resize_xyz_uninitialized(base + extra);
  c.enable_intensity_uninitialized(base + extra);

  // Tilted plane z = 0.3 * x - 0.4 * y + 1.0 -> exact normal proportional to (-0.3, 0.4, 1.0)
  size_t k = 0;
  for (int iy = 0; iy < ny; ++iy) {
    for (int ix = 0; ix < nx; ++ix) {
      const float x = static_cast<float>(ix) * spacing;
      const float y = static_cast<float>(iy) * spacing;
      const float z = 0.3f * x - 0.4f * y + 1.0f;
      c.x[k] = x; c.y[k] = y; c.z[k] = z;
      c.intensity[k] = (ix < nx / 2) ? 0.2f : 0.85f;
      ++k;
    }
  }
  if (with_outliers) {
    for (size_t i = 0; i < extra; ++i) {
      c.x[k] = 2.0f + static_cast<float>(i) * 0.5f;
      c.y[k] = 2.0f;
      c.z[k] = 15.0f + static_cast<float>(i) * 3.0f; // far off-plane spike!
      c.intensity[k] = 0.5f;
      ++k;
    }
  }
  c.recompute_bounds();
  return c;
}

cnori::PointCloud make_analytical_sphere(float radius, int num_pts) {
  cnori::PointCloud c;
  c.name = "AnalyticalSphere";
  c.resize_xyz_uninitialized(static_cast<size_t>(num_pts));
  // Fibonacci sphere uniform sampling
  const double golden = kPi * (3.0 - std::sqrt(5.0));
  for (int i = 0; i < num_pts; ++i) {
    const double y = 1.0 - (static_cast<double>(i) / static_cast<double>(num_pts - 1)) * 2.0;
    const double r_xz = std::sqrt(std::max(0.0, 1.0 - y * y));
    const double theta = golden * static_cast<double>(i);
    c.x[static_cast<size_t>(i)] = static_cast<float>(std::cos(theta) * r_xz * radius);
    c.y[static_cast<size_t>(i)] = static_cast<float>(y * radius);
    c.z[static_cast<size_t>(i)] = static_cast<float>(std::sin(theta) * r_xz * radius);
  }
  c.recompute_bounds();
  return c;
}

} // namespace

TEST_CASE("Phase 5 SIMD Parity: solve_sym3x3_eigen_batch_soa AVX2 vs Scalar across edge sizes", "[phase5][simd]") {
  const std::vector<size_t> sizes = {0, 1, 7, 8, 13, 15, 16, 17, 31, 63, 100003};
  std::mt19937 rng(5050);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  for (size_t n : sizes) {
    std::vector<float> c00(n), c01(n), c02(n), c11(n), c12(n), c22(n);
    for (size_t i = 0; i < n; ++i) {
      if (i % 19 == 0) {
        // Pure diagonal matrix edge case
        c00[i] = 0.2f + std::fabs(dist(rng));
        c11[i] = 1.5f + std::fabs(dist(rng));
        c22[i] = 3.0f + std::fabs(dist(rng));
        c01[i] = c02[i] = c12[i] = 0.0f;
      } else {
        // Random SPD covariance A^T * A + 0.05*I so eigenvalues are well-separated and realistic
        const float a0 = dist(rng), a1 = dist(rng), a2 = dist(rng);
        const float b0 = dist(rng), b1 = dist(rng), b2 = dist(rng);
        c00[i] = a0 * a0 + b0 * b0 + 0.05f;
        c01[i] = a0 * a1 + b0 * b1;
        c02[i] = a0 * a2 + b0 * b2;
        c11[i] = a1 * a1 + b1 * b1 + 0.12f;
        c12[i] = a1 * a2 + b1 * b2;
        c22[i] = a2 * a2 + b2 * b2 + 0.25f;
      }
    }

    std::vector<float> sl0(n), sl1(n), sl2(n), snx(n), sny(n), snz(n);
    std::vector<float> dl0(n), dl1(n), dl2(n), dnx(n), dny(n), dnz(n);

    cnori::solve_sym3x3_eigen_batch_soa_scalar(
        c00.data(), c01.data(), c02.data(), c11.data(), c12.data(), c22.data(), n,
        sl0.data(), sl1.data(), sl2.data(), snx.data(), sny.data(), snz.data());
    cnori::solve_sym3x3_eigen_batch_soa(
        c00.data(), c01.data(), c02.data(), c11.data(), c12.data(), c22.data(), n,
        dl0.data(), dl1.data(), dl2.data(), dnx.data(), dny.data(), dnz.data());

    for (size_t i = 0; i < n; ++i) {
      REQUIRE(dl0[i] == Catch::Approx(sl0[i]).margin(1e-5f).epsilon(1e-5f));
      REQUIRE(dl1[i] == Catch::Approx(sl1[i]).margin(1e-5f).epsilon(1e-5f));
      REQUIRE(dl2[i] == Catch::Approx(sl2[i]).margin(1e-5f).epsilon(1e-5f));
      // Eigenvector sign is +/- invariant: verify |dot(n_simd, n_scalar)| ~= 1 when distinct l0 < l1
      if (sl1[i] - sl0[i] > 1e-3f) {
        const float dot = std::fabs(dnx[i] * snx[i] + dny[i] * sny[i] + dnz[i] * snz[i]);
        REQUIRE(dot > 0.9999f);
      }
    }
  }
}

TEST_CASE("Phase 5 Subsampling Suite: Random, Exact Spatial Min-Distance & Octree Level", "[phase5][subsample]") {
  auto plane = make_analytical_plane(50, 50, 0.1f); // 2,500 points on 5x5 m grid

  // 1. Random subsampling exact count & Global Shift conservation
  const auto rsub = cnori::subsample_random(plane, 500, 123);
  REQUIRE(rsub.ok);
  REQUIRE(rsub.cloud.size() == 500);
  REQUIRE(rsub.cloud.global_shift[0] == Catch::Approx(400000.0));

  // 2. Spatial min-distance subsampling: verify NO two kept points are closer than min_dist!
  const float min_d = 0.45f;
  const auto ssub = cnori::subsample_spatial(plane, min_d);
  REQUIRE(ssub.ok);
  REQUIRE(ssub.cloud.size() > 50);
  REQUIRE(ssub.cloud.size() < plane.size());
  cnori::KdTree3f kd;
  kd.build(ssub.cloud);
  uint32_t idx[2];
  float d2[2];
  for (size_t i = 0; i < ssub.cloud.size(); ++i) {
    const uint32_t found = kd.knn_search(ssub.cloud.x[i], ssub.cloud.y[i], ssub.cloud.z[i], 2, idx, d2);
    REQUIRE(found == 2);
    REQUIRE(std::sqrt(d2[1]) >= min_d - 1e-4f);
  }

  // 3. Octree-level subsampling (instant)
  const auto oct = cnori::build_morton_octree(plane, {256, 128, 6});
  REQUIRE(oct.ok);
  const auto osub = cnori::subsample_octree_level(*oct.octree, 0);
  REQUIRE(osub.ok);
  REQUIRE(osub.cloud.size() == oct.octree->nodes[0].point_count);
}

TEST_CASE("Phase 5 Outlier & Noise Filters: SOR, ROR, Plane Noise & Duplicate Removal", "[phase5][filter]") {
  auto noisy = make_analytical_plane(30, 30, 0.2f, true); // 900 plane pts + 10 far outliers = 910 pts

  const auto sor = cnori::filter_sor(noisy, 6, 1.5, true);
  REQUIRE(sor.ok);
  REQUIRE(sor.removed_count >= 10);
  REQUIRE(sor.inliers.size() + sor.outliers.size() == noisy.size());
  REQUIRE(sor.inliers.bounds.max_z < 5.0f); // All z>=15 spike outliers eliminated!

  const auto ror = cnori::filter_ror(noisy, 0.45f, 3, true);
  REQUIRE(ror.ok);
  REQUIRE(ror.removed_count == 10); // Exact 10 isolated spikes removed!
  REQUIRE(ror.inliers.size() == 900);

  cnori::NoiseFilterOptions nopts{};
  nopts.use_knn = false;
  nopts.radius = 0.8f;
  nopts.relative_error = false;
  nopts.max_error = 0.05;
  nopts.split_outliers = true;
  const auto nf = cnori::filter_noise_plane(noisy, nopts);
  REQUIRE(nf.ok);
  REQUIRE(nf.removed_count >= 10);
  REQUIRE(nf.inliers.bounds.max_z < 5.0f);

  // Duplicate point removal
  cnori::PointCloud dup = cnori::merge_clouds({std::make_shared<cnori::PointCloud>(make_analytical_plane(10, 10, 0.2f)),
                                               std::make_shared<cnori::PointCloud>(make_analytical_plane(10, 10, 0.2f))});
  REQUIRE(dup.size() == 200);
  const auto dedup = cnori::remove_duplicate_points(dup, 1e-4f);
  REQUIRE(dedup.ok);
  REQUIRE(dedup.inliers.size() == 100);
  REQUIRE(dedup.removed_count == 100);
}

TEST_CASE("Phase 5 Analytical Normals & Geometric Features on Plane and Sphere", "[phase5][geometry]") {
  // 1. Tilted Plane: normal must match (-0.3, 0.4, 1.0) normalized, Planarity high, Roughness ~ 0
  auto plane = make_analytical_plane(25, 25, 0.2f);
  cnori::NormalEstimationOptions nopts{};
  nopts.model = cnori::NormalModel::Plane;
  nopts.use_knn = true;
  nopts.k_neighbors = 12;
  nopts.orient = cnori::NormalOrientMode::PlusZ;
  nopts.convert_to_dip_hsv = true;
  const auto nr = cnori::estimate_normals(plane, nopts);
  REQUIRE(nr.ok);
  REQUIRE(plane.has_normals());
  REQUIRE(plane.has_rgb());
  REQUIRE(plane.find_scalar_field("Dip (deg)") != nullptr);

  const float elen = std::sqrt(0.3f * 0.3f + 0.4f * 0.4f + 1.0f);
  const float enx = -0.3f / elen, eny = 0.4f / elen, enz = 1.0f / elen;
  // Interior point at (12, 12)
  const size_t mid = 12 * 25 + 12;
  const float dot_p = plane.nx[mid] * enx + plane.ny[mid] * eny + plane.nz[mid] * enz;
  REQUIRE(dot_p > 0.9995f);

  const auto gf = cnori::compute_geometric_features(plane, 0.65f, cnori::GF_All);
  REQUIRE(gf.ok);
  REQUIRE(gf.created_fields.size() == 17);
  const auto* rough = plane.find_scalar_field("Roughness");
  const auto* planarity = plane.find_scalar_field("Planarity");
  REQUIRE(rough != nullptr);
  REQUIRE(planarity != nullptr);
  REQUIRE(rough->values[mid] < 1e-3f);
  REQUIRE(planarity->values[mid] > 0.75f);

  // 2. Analytical Sphere (R = 5.0 m): Quadric normals align radially, |MeanCurvature| ~= 1/R = 0.2
  auto sphere = make_analytical_sphere(5.0f, 2000);
  cnori::NormalEstimationOptions snopts{};
  snopts.model = cnori::NormalModel::Quadric;
  snopts.use_knn = true;
  snopts.k_neighbors = 18;
  snopts.orient = cnori::NormalOrientMode::SensorOrigin;
  snopts.use_custom_viewpoint = true;
  snopts.custom_viewpoint = {0.0, 0.0, 0.0}; // inward toward center
  const auto snr = cnori::estimate_normals(sphere, snopts);
  REQUIRE(snr.ok);

  double mean_align = 0.0;
  for (size_t i = 0; i < sphere.size(); ++i) {
    const double rx = -sphere.x[i] / 5.0;
    const double ry = -sphere.y[i] / 5.0;
    const double rz = -sphere.z[i] / 5.0;
    mean_align += sphere.nx[i] * rx + sphere.ny[i] * ry + sphere.nz[i] * rz;
  }
  mean_align /= static_cast<double>(sphere.size());
  REQUIRE(mean_align > 0.995);

  const auto sgf = cnori::compute_geometric_features(
      sphere, 1.4f, cnori::GF_MeanCurvature | cnori::GF_GaussianCurv);
  REQUIRE(sgf.ok);
  const auto* mc = sphere.find_scalar_field("MeanCurvature");
  const auto* gc = sphere.find_scalar_field("GaussianCurvature");
  REQUIRE(mc != nullptr);
  REQUIRE(gc != nullptr);
  REQUIRE(std::fabs(mc->values[500]) == Catch::Approx(0.2f).margin(0.03f));
  REQUIRE(gc->values[500] == Catch::Approx(0.04f).margin(0.015f));
}

TEST_CASE("Phase 5 Connected Components, Smooth Surface Region Growing & SF Calculator", "[phase5][segment]") {
  // Build two perpendicular planar walls separated by a gap (floor + vertical wall)
  cnori::PointCloud c;
  c.name = "TwoWalls";
  const size_t n1 = 20 * 20; // floor at z=0, x in [0..3.8], y in [0..3.8]
  const size_t n2 = 20 * 20; // wall at x=10, y in [0..3.8], z in [0..3.8]
  c.resize_xyz_uninitialized(n1 + n2);
  size_t k = 0;
  for (int iy = 0; iy < 20; ++iy) {
    for (int ix = 0; ix < 20; ++ix) {
      c.x[k] = ix * 0.2f; c.y[k] = iy * 0.2f; c.z[k] = 0.0f; ++k;
    }
  }
  for (int iz = 0; iz < 20; ++iz) {
    for (int iy = 0; iy < 20; ++iy) {
      c.x[k] = 10.0f; c.y[k] = iy * 0.2f; c.z[k] = iz * 0.2f; ++k;
    }
  }
  c.recompute_bounds();

  // Connected Components must discover exactly 2 components of 400 pts each
  cnori::ConnectedComponentsOptions ccopts{};
  ccopts.voxel_size = 0.5f;
  ccopts.min_points = 50;
  ccopts.split_clouds = true;
  const auto cc = cnori::extract_connected_components(c, ccopts);
  REQUIRE(cc.ok);
  REQUIRE(cc.region_count == 2);
  REQUIRE(cc.split_clouds.size() == 2);
  REQUIRE(cc.split_clouds[0].size() == 400);
  REQUIRE(cc.split_clouds[1].size() == 400);

  // Smooth Surface Region Growing must also extract both planar facades cleanly
  cnori::RegionGrowOptions rgopts{};
  rgopts.search_radius = 0.45f;
  rgopts.max_plane_dist = 0.05f;
  rgopts.normal_angle_deg = 12.0f;
  rgopts.min_points = 50;
  rgopts.split_clouds = true;
  const auto rg = cnori::region_grow_smooth_surfaces(c, rgopts);
  REQUIRE(rg.ok);
  REQUIRE(rg.region_count == 2);

  // Scalar Field Calculator (algebraic + spatial gaussian_smooth + gradient)
  const auto sf1 = cnori::evaluate_sf_expression(c, "sqrt(X^2 + Y^2) + clamp(Z, 0, 2)", "Expr1");
  REQUIRE(sf1.ok);
  const auto* f1 = c.find_scalar_field("Expr1");
  REQUIRE(f1 != nullptr);
  REQUIRE(f1->values[0] == Catch::Approx(0.0f).margin(1e-4f));

  const auto sf2 = cnori::evaluate_sf_expression(c, "gaussian_smooth(Expr1, 0.4)", "Smooth1");
  REQUIRE(sf2.ok);
  REQUIRE(c.find_scalar_field("Smooth1") != nullptr);

  const auto sf3 = cnori::evaluate_sf_expression(c, "gradient(X, 0.5)", "GradX");
  REQUIRE(sf3.ok);
  const auto* gx = c.find_scalar_field("GradX");
  REQUIRE(gx != nullptr);
  REQUIRE(gx->values[210] == Catch::Approx(1.0f).margin(0.35f));
}

TEST_CASE("Phase 5 Real Lab 3 Integration: Cloud DNA, SOR & Noise Filter on sw1.ptx", "[phase5][lab3]") {
#ifdef CNORI_REPO_ROOT_STR
  const fs::path sw1 = fs::path(CNORI_REPO_ROOT_STR) / "CloudCompare_LabsForTest" / "sw1.ptx";
  if (!fs::exists(sw1)) return;

  const auto loaded = cnori::load_point_cloud(sw1.string());
  REQUIRE(loaded.ok);
  REQUIRE(loaded.clouds.size() == 1);
  const auto& scan = loaded.clouds[0];

  // Cloud DNA Auto-Tuner should run fast and produce sensible TLS parameters
  const auto dna = cnori::compute_cloud_dna(scan);
  REQUIRE(dna.ok);
  REQUIRE(dna.spacing_p50 > 0.0);
  REQUIRE(dna.rec_sor_k >= 6);
  REQUIRE(dna.rec_normal_radius > dna.spacing_p50);

  // Run SOR on a 25k random subsample of sw1.ptx to keep test suite sub-second while testing real TLS geometry
  const auto sub = cnori::subsample_random(scan, 25'000, 77);
  REQUIRE(sub.ok);
  const auto sor = cnori::filter_sor(sub.cloud, dna.rec_sor_k, dna.rec_sor_sigma, false);
  REQUIRE(sor.ok);
  REQUIRE(sor.inliers.size() > 20'000);
  REQUIRE(sor.removed_count > 0);
#endif
}
