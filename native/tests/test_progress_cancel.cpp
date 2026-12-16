// H-03b: progress + cancellation coverage for the Phase 1-6 algorithms.
//
// Every algorithm runs with a probe reporter that cancels the token *synchronously on the
// reporting thread* the first time progress reaches a chosen fraction. The cancel therefore
// lands mid-flight deterministically (no timing), and the test proves three things at once:
// the algorithm reports progress inside its heavy stage, it polls the token after that point,
// and it returns `cancelled` instead of a partial `ok` result.
#include <catch2/catch_test_macros.hpp>

#include "cnori/bvh.hpp"
#include "cnori/cloud_ops.hpp"
#include "cnori/cloud_registry.hpp"
#include "cnori/gis_lidar.hpp"
#include "cnori/comparison.hpp"
#include "cnori/interactive_tools.hpp"
#include "cnori/kdtree.hpp"
#include "cnori/mesh.hpp"
#include "cnori/processing.hpp"
#include "cnori/reconstruction.hpp"
#include "cnori/registration.hpp"
#include "cnori/thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <string>
#include <vector>

namespace {

// 448 x 448 = 200,704 points: above the 65,536-point parallel_for grain, so the parallel paths run.
constexpr size_t kGrid = 448;

/// Gently waved plane over [-1, 1]^2 at z ~ 0.5 (inside the NDC depth range for polygon tests),
/// with intensity, a scalar field and per-point labels.
cnori::PointCloud make_wave_cloud(float x_offset = 0.0f) {
  cnori::PointCloud c;
  c.name = "wave";
  const size_t n = kGrid * kGrid;
  c.resize_xyz_uninitialized(n);
  c.enable_intensity_uninitialized(n);
  auto& sf = c.add_scalar_field("Height", n);
  float* px = c.x.data();
  float* py = c.y.data();
  float* pz = c.z.data();
  float* pi = c.intensity.data();
  float* ps = sf.values.data();
  for (size_t j = 0; j < kGrid; ++j) {
    for (size_t i = 0; i < kGrid; ++i) {
      const size_t k = j * kGrid + i;
      const float x = -1.0f + 2.0f * static_cast<float>(i) / static_cast<float>(kGrid - 1);
      const float y = -1.0f + 2.0f * static_cast<float>(j) / static_cast<float>(kGrid - 1);
      px[k] = x + x_offset;
      py[k] = y;
      pz[k] = 0.5f + 0.02f * std::sin(3.0f * x) * std::cos(2.0f * y);
      pi[k] = static_cast<float>(k % 1000);
      ps[k] = pz[k];
    }
  }
  sf.recompute_stats();
  c.recompute_bounds();
  return c;
}

const cnori::PointCloud& wave() {
  static const cnori::PointCloud c = make_wave_cloud();
  return c;
}

/// Records every report; cancels `token` once progress reaches `cancel_at` (> 1 = never).
struct Probe {
  explicit Probe(float cancel_at)
      : cancel_at_(cancel_at),
        reporter([this](float p, const std::string&) { on_report(p); }, 0.0) {}

  void on_report(float p) {
    {
      std::lock_guard<std::mutex> lock(mtx);
      seen.push_back(p);
    }
    if (p >= cancel_at_) token.cancel();
  }

  float max_seen() {
    std::lock_guard<std::mutex> lock(mtx);
    return seen.empty() ? -1.0f : *std::max_element(seen.begin(), seen.end());
  }
  bool all_in_unit_range() {
    std::lock_guard<std::mutex> lock(mtx);
    return std::all_of(seen.begin(), seen.end(), [](float p) { return p >= 0.0f && p <= 1.0f; });
  }

  float cancel_at_;
  cnori::CancellationToken token;
  std::mutex mtx;
  std::vector<float> seen;
  cnori::ProgressReporter reporter;
};

/// Runs `run(token, reporter)` with a cancel at `at`, and once without cancelling.
template <typename Run>
void check_progress_and_cancel(float at, Run run) {
  {
    Probe probe(at);
    const auto res = run(&probe.token, &probe.reporter);
    INFO("max progress seen " << probe.max_seen());
    REQUIRE(probe.max_seen() >= at);  // progress was reported inside the work, up to the cancel point
    CHECK(res.cancelled);
    CHECK_FALSE(res.ok);
    CHECK(probe.all_in_unit_range());
  }
  {
    Probe probe(2.0f);  // never cancels
    const auto res = run(&probe.token, &probe.reporter);
    INFO("error: " << res.error);
    CHECK(res.ok);
    CHECK_FALSE(res.cancelled);
    CHECK(probe.max_seen() >= 0.8f);
    CHECK(probe.all_in_unit_range());
  }
}

}  // namespace

TEST_CASE("StageProgress maps work onto its slice of the bar and is thread-safe", "[progress][h03b]") {
  std::mutex mtx;
  std::vector<float> seen;
  cnori::ProgressReporter rep(
      [&](float p, const std::string&) {
        std::lock_guard<std::mutex> lock(mtx);
        seen.push_back(p);
      },
      0.0);
  cnori::StageProgress stage(&rep, "stage", 1000, 0.25f, 0.75f);
  stage.begin();
  cnori::ThreadPool::global().parallel_for(1000, 10, [&](size_t b, size_t e, uint32_t) {
    for (size_t i = b; i < e; ++i) stage.add(1);
  });
  stage.add(500);  // over-reporting clamps to `to`
  stage.finish();
  REQUIRE(seen.front() == 0.25f);
  REQUIRE(*std::max_element(seen.begin(), seen.end()) == 0.75f);
  REQUIRE(*std::min_element(seen.begin(), seen.end()) == 0.25f);

  // Without a reporter everything is a no-op; sub_progress of null is inert.
  cnori::StageProgress none(nullptr, "none", 10);
  none.begin();
  none.add(5);
  none.finish();
  cnori::ProgressReporter inert = cnori::sub_progress(nullptr, 0.0f, 1.0f);
  inert.report(0.5f, "x");

  // sub_progress maps a child's 0..1 onto the parent's [from, to].
  seen.clear();
  cnori::ProgressReporter child = cnori::sub_progress(&rep, 0.2f, 0.4f);
  child.report(0.5f, "child");
  REQUIRE(seen.size() == 1);
  REQUIRE(std::abs(seen[0] - 0.3f) < 1e-6f);
}

TEST_CASE("parallel_for_steps polls the token between sub-ranges and counts every item", "[progress][h03b]") {
  for (const size_t n : {size_t{0}, size_t{1}, size_t{13}, size_t{65536}, size_t{300'001}}) {
    std::vector<uint8_t> hit(n, 0u);
    std::atomic<uint64_t> units{0};
    cnori::ProgressReporter rep([&](float, const std::string&) {}, 0.0);
    cnori::StageProgress stage(&rep, "s", n);
    cnori::ThreadPool::global().parallel_for_steps(
        n, 1024, 4096,
        [&](size_t b, size_t e, uint32_t) {
          for (size_t i = b; i < e; ++i) hit[i] = static_cast<uint8_t>(hit[i] + 1u);
          units.fetch_add(e - b);
        },
        nullptr, &stage);
    REQUIRE(units.load() == n);
    REQUIRE(std::all_of(hit.begin(), hit.end(), [](uint8_t h) { return h == 1u; }));
  }

  // Cancelled from inside the first sub-range: the remaining sub-ranges of *every* block are skipped.
  const size_t n = 1'000'000;
  cnori::CancellationToken token;
  std::atomic<uint64_t> done{0};
  cnori::ThreadPool::global().parallel_for_steps(
      n, 1024, 4096,
      [&](size_t b, size_t e, uint32_t) {
        token.cancel();
        done.fetch_add(e - b);
      },
      &token, nullptr);
  REQUIRE(done.load() < n / 4);
}

TEST_CASE("KD-tree build is cancellable mid-build and reports progress", "[progress][kdtree][h03b]") {
  Probe probe(0.3f);
  cnori::StageProgress stage(&probe.reporter, "kd", wave().size());
  cnori::KdTree3f tree;
  tree.build(wave(), &probe.token, &stage);
  REQUIRE(probe.max_seen() >= 0.3f);
  REQUIRE(tree.empty());  // a cancelled build is never half-usable

  Probe full(2.0f);
  cnori::StageProgress full_stage(&full.reporter, "kd", wave().size());
  tree.build(wave(), &full.token, &full_stage);
  REQUIRE(tree.size() == wave().size());
  REQUIRE(full.max_seen() == 1.0f);
}

TEST_CASE("copy_cloud_subset keeps every attribute incl. labels (the segmentation copy dropped them)", "[progress][h03b]") {
  cnori::PointCloud src = make_wave_cloud();
  src.point_labels.assign(src.size(), std::string());
  src.point_labels[7] = "seven";
  std::vector<uint32_t> idx = {7, 3, static_cast<uint32_t>(src.size() - 1)};
  cnori::PointCloud dst;
  cnori::copy_cloud_subset(src, idx, dst);
  REQUIRE(dst.size() == 3);
  REQUIRE(dst.point_labels.size() == 3);
  REQUIRE(dst.point_labels[0] == "seven");
  REQUIRE(dst.x[2] == src.x[src.size() - 1]);
  REQUIRE(dst.intensity[1] == src.intensity[3]);
  REQUIRE(dst.scalar_fields.size() == 1);
  REQUIRE(dst.scalar_fields[0].values[0] == src.scalar_fields[0].values[7]);

  // Empty selection is valid.
  cnori::PointCloud empty;
  cnori::copy_cloud_subset(src, {}, empty);
  REQUIRE(empty.empty());
}

TEST_CASE("H-03b scalar filter / clip / slice / polygon / brush: progress + cancel mid-flight", "[progress][cancel][h03b]") {
  const auto& c = wave();
  SECTION("filter by scalar") {
    check_progress_and_cancel(0.2f, [&](auto* t, auto* r) {
      return cnori::filter_cloud_by_scalar(c, "Elevation (Z)", 0.49f, 0.51f, true, t, r);
    });
  }
  SECTION("filter by scalar, cancelled while copying the result") {
    check_progress_and_cancel(0.7f, [&](auto* t, auto* r) {
      return cnori::filter_cloud_by_scalar(c, "Elevation (Z)", 0.0f, 1.0f, true, t, r);
    });
  }
  SECTION("clip box") {
    cnori::OrientedClipBox box;
    box.half_extents = {0.5, 0.5, 1.0};
    const std::array<double, 16> id = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    check_progress_and_cancel(0.2f, [&](auto* t, auto* r) { return cnori::clip_cloud_by_box(c, box, id, true, t, r); });
  }
  SECTION("repeat slice") {
    cnori::RepeatSliceOptions o;
    o.axis = {1.0, 0.0, 0.0};
    o.start_offset = -1.0;
    o.end_offset = 1.0;
    o.step = 0.1;
    o.thickness = 0.02;
    const std::array<double, 16> id = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    check_progress_and_cancel(0.3f, [&](auto* t, auto* r) { return cnori::repeat_slice_cloud(c, o, id, t, r); });
  }
  SECTION("polygon segmentation") {
    const std::array<double, 16> id = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    const std::vector<float> px = {-0.5f, 0.5f, 0.5f, -0.5f};
    const std::vector<float> py = {-0.5f, -0.5f, 0.5f, 0.5f};
    check_progress_and_cancel(0.2f, [&](auto* t, auto* r) {
      return cnori::segment_cloud_polygon(c, id, id, px, py, true, cnori::SegmentMode::SplitBoth, nullptr, t, r);
    });
  }
  SECTION("brush segmentation") {
    const std::array<double, 16> id = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::vector<cnori::SphereBrushStroke> strokes(1);
    strokes[0].center_world = {0.0, 0.0, 0.5};
    strokes[0].radius = 0.5;
    check_progress_and_cancel(0.2f, [&](auto* t, auto* r) {
      return cnori::segment_cloud_brush(c, strokes, id, cnori::SegmentMode::SplitBoth, nullptr, t, r);
    });
  }
}

TEST_CASE("H-03b subsampling and outlier filters: progress + cancel mid-flight", "[progress][cancel][h03b]") {
  const auto& c = wave();
  SECTION("random") {
    check_progress_and_cancel(0.2f, [&](auto* t, auto* r) { return cnori::subsample_random(c, 150'000, 7u, t, r); });
  }
  SECTION("spatial") {
    check_progress_and_cancel(0.3f, [&](auto* t, auto* r) { return cnori::subsample_spatial(c, 0.01f, t, r); });
  }
  SECTION("SOR") {
    check_progress_and_cancel(0.5f, [&](auto* t, auto* r) { return cnori::filter_sor(c, 6, 1.0, true, t, r); });
  }
  SECTION("ROR") {
    check_progress_and_cancel(0.5f, [&](auto* t, auto* r) { return cnori::filter_ror(c, 0.01f, 4, true, t, r); });
  }
  SECTION("noise (plane)") {
    cnori::NoiseFilterOptions o;
    o.radius = 0.015f;
    check_progress_and_cancel(0.6f, [&](auto* t, auto* r) { return cnori::filter_noise_plane(c, o, t, r); });
  }
  SECTION("duplicates") {
    check_progress_and_cancel(0.3f, [&](auto* t, auto* r) { return cnori::remove_duplicate_points(c, 1e-5f, t, r); });
  }
}

TEST_CASE("H-03b normals: cancel during fitting, quadric refinement and MST orientation", "[progress][cancel][normals][h03b]") {
  cnori::NormalEstimationOptions mst;
  mst.use_knn = true;
  mst.k_neighbors = 12;
  mst.orient = cnori::NormalOrientMode::MinimumSpanningTree;
  SECTION("fitting stage") {
    check_progress_and_cancel(0.3f, [&](auto* t, auto* r) {
      cnori::PointCloud next = wave();
      return cnori::estimate_normals(next, mst, t, r);
    });
  }
  SECTION("MST orientation: used to finish the whole component and return ok") {
    check_progress_and_cancel(0.8f, [&](auto* t, auto* r) {
      cnori::PointCloud next = wave();
      return cnori::estimate_normals(next, mst, t, r);
    });
  }
  SECTION("quadric refinement: used to fall through to ok") {
    cnori::NormalEstimationOptions q = mst;
    q.model = cnori::NormalModel::Quadric;
    q.orient = cnori::NormalOrientMode::PlusZ;
    check_progress_and_cancel(0.6f, [&](auto* t, auto* r) {
      cnori::PointCloud next = wave();
      return cnori::estimate_normals(next, q, t, r);
    });
  }
}

TEST_CASE("H-03b features / segmentation / SF calc / Cloud DNA: progress + cancel mid-flight", "[progress][cancel][h03b]") {
  const auto& c = wave();
  SECTION("geometric features, cancelled in the eigen pass (used to return ok)") {
    check_progress_and_cancel(0.7f, [&](auto* t, auto* r) {
      cnori::PointCloud next = c;
      return cnori::compute_geometric_features(next, 0.015f, cnori::GF_All, t, r);
    });
  }
  SECTION("connected components") {
    cnori::ConnectedComponentsOptions o;
    o.voxel_size = 0.01f;
    check_progress_and_cancel(0.3f, [&](auto* t, auto* r) { return cnori::extract_connected_components(c, o, t, r); });
  }
  SECTION("region growing from one seed: polled inside the single region") {
    cnori::RegionGrowOptions o;
    o.search_radius = 0.012f;
    o.max_plane_dist = 0.05f;
    o.normal_angle_deg = 25.0f;
    o.seed_point_index = static_cast<int64_t>(kGrid * kGrid / 2);
    o.min_points = 10;
    check_progress_and_cancel(0.6f, [&](auto* t, auto* r) { return cnori::region_grow_smooth_surfaces(c, o, t, r); });
  }
  SECTION("SF calculator with a spatial operator") {
    check_progress_and_cancel(0.4f, [&](auto* t, auto* r) {
      cnori::PointCloud next = c;
      return cnori::evaluate_sf_expression(next, "gaussian_smooth(Z, 0.004) + X * 2", "out", t, r);
    });
  }
  SECTION("Cloud DNA") {
    Probe probe(0.5f);
    const auto rep = cnori::compute_cloud_dna(c, &probe.token, &probe.reporter);
    REQUIRE(probe.max_seen() >= 0.5f);
    CHECK(rep.cancelled);
    CHECK_FALSE(rep.ok);
    Probe full(2.0f);
    const auto ok = cnori::compute_cloud_dna(c, &full.token, &full.reporter);
    CHECK(ok.ok);
    CHECK(full.max_seen() >= 0.9f);
  }
}

TEST_CASE("H-03b ICP / C2C / C2M / M3C2: progress + cancel mid-flight", "[progress][cancel][h03b]") {
  const auto& ref = wave();
  static const cnori::PointCloud moved = make_wave_cloud(0.003f);
  SECTION("ICP") {
    cnori::IcpOptions o;
    o.max_iterations = 60;
    o.rms_diff_threshold = 0.0;  // never converges early: the cancel must interrupt the iterations
    check_progress_and_cancel(0.5f, [&](auto* t, auto* r) { return cnori::run_icp(ref, moved, o, t, r); });
  }
  SECTION("C2C") {
    check_progress_and_cancel(0.5f, [&](auto* t, auto* r) {
      cnori::PointCloud next = moved;
      return cnori::compute_c2c_distance(ref, next, {}, t, r);
    });
  }
  SECTION("C2M") {
    const cnori::TriangleMesh mesh = cnori::make_icosphere_mesh(1.0f, 4);
    cnori::MeshBvh bvh;
    bvh.build(mesh);
    check_progress_and_cancel(0.5f, [&](auto* t, auto* r) {
      cnori::PointCloud next = moved;
      return cnori::compute_c2m_distance(mesh, bvh, next, {}, t, r);
    });
  }
  SECTION("M3C2") {
    cnori::M3C2Options o;
    o.normal_scale = 0.03f;
    o.proj_scale = 0.03f;
    o.max_depth = 0.1f;
    check_progress_and_cancel(0.5f, [&](auto* t, auto* r) {
      cnori::PointCloud next = ref;
      return cnori::compute_m3c2_distance(next, moved, o, t, r);
    });
  }
}

TEST_CASE("H-03b Phase 7 surfaces / facets / RANSAC / Delaunay: cancel reaches the long passes", "[progress][cancel][phase7][h03b]") {
  const auto& c = wave();  // grid spacing ~0.0045
  SECTION("label connected surfaces: one surface spans the cloud, so the BFS itself must poll") {
    cnori::LabelConnectedSurfacesParams o;
    o.max_gap = 0.01f;
    o.max_normal_angle_deg = 25.0f;
    o.min_points = 50;
    check_progress_and_cancel(0.2f, [&](auto* t, auto* r) { return cnori::label_connected_surfaces(c, o, t, r); });
    check_progress_and_cancel(0.6f, [&](auto* t, auto* r) { return cnori::label_connected_surfaces(c, o, t, r); });
  }
  SECTION("3D facets: cancel during the quadratic patch merge") {
    cnori::FacetsParams o;
    o.max_distance = 0.005f;
    o.max_edge_length = 0.1f;
    o.min_points = 40;
    check_progress_and_cancel(0.6f, [&](auto* t, auto* r) { return cnori::extract_facets(c, o, t, r); });
  }
  SECTION("RANSAC: cancel during normals and inside a primitive iteration") {
    cnori::RansacParams o;
    o.detect_spheres = false;
    o.detect_cylinders = false;
    o.epsilon = 0.005f;
    o.max_primitives = 4;
    check_progress_and_cancel(0.05f, [&](auto* t, auto* r) { return cnori::detect_ransac_primitives(c, o, t, r); });
    check_progress_and_cancel(0.1f, [&](auto* t, auto* r) { return cnori::detect_ransac_primitives(c, o, t, r); });
  }
  SECTION("Delaunay 2.5D: cancel inside the sweep-hull triangulation") {
    check_progress_and_cancel(0.5f, [&](auto* t, auto* r) { return cnori::reconstruct_delaunay_2d5(c, {}, t, r); });
  }
}

TEST_CASE("H-03b review: a cancel in a late stage returns cancelled, never ok", "[progress][cancel][phase7][h03b]") {
  // Each threshold sits in a stage that used to run to `ok` without checking the token (Gemini's
  // 2026-12-05 review). The worker's own check would mask these in vitest, so test the algorithms.
  const auto& c = wave();  // [-1, 1]^2, spacing ~0.0045
  SECTION("rasterize: median binning, empty-cell fill, contours, DEM cloud and mesh") {
    cnori::RasterizeParams o;
    o.grid_step = 0.004f;  // finer than the spacing: many empty cells to fill
    o.height_stat = cnori::RasterStat::Median;
    o.contour_interval = 0.002f;
    o.generate_mesh = true;
    for (float at : {0.45f, 0.75f, 0.8f, 0.9f}) {
      INFO("cancel at " << at);
      check_progress_and_cancel(at, [&](auto* t, auto* r) { return cnori::rasterize_cloud(c, o, t, r); });
    }
    o.empty_fill = cnori::EmptyCellFill::KrigingIDW;
    check_progress_and_cancel(0.45f, [&](auto* t, auto* r) { return cnori::rasterize_cloud(c, o, t, r); });
  }
  SECTION("2.5D volume: integration and difference outputs") {
    cnori::Volume2d5Params o;
    o.grid_step = 0.01f;
    o.use_constant_plane = true;
    o.generate_diff_mesh = true;
    for (float at : {0.75f, 0.9f}) {
      INFO("cancel at " << at);
      check_progress_and_cancel(at, [&](auto* t, auto* r) { return cnori::compute_volume_2d5(nullptr, c, o, t, r); });
    }
  }
  SECTION("virtual broom: per-window progress and the subset copies") {
    cnori::VirtualBroomParams o;
    o.broom_width = 1.5f;
    o.step_length = 0.2f;
    for (float at : {0.3f, 0.75f, 0.87f}) {
      INFO("cancel at " << at);
      check_progress_and_cancel(at, [&](auto* t, auto* r) { return cnori::run_virtual_broom(c, o, t, r); });
    }
  }
  SECTION("CSF: classification and subset copies") {
    cnori::CsfParams o;
    o.cloth_resolution = 0.05f;
    o.class_threshold = 0.05f;
    o.max_iterations = 60;
    o.generate_cloth_mesh = true;
    check_progress_and_cancel(0.85f, [&](auto* t, auto* r) { return cnori::run_csf(c, o, t, r); });
  }
  SECTION("Poisson: cancel inside normal estimation and inside marching cubes") {
    cnori::ScreenedPoissonParams o;
    o.octree_depth = 6;
    for (float at : {0.1f, 0.8f}) {
      INFO("cancel at " << at);
      check_progress_and_cancel(at, [&](auto* t, auto* r) { return cnori::reconstruct_screened_poisson(c, o, t, r); });
    }
  }
  SECTION("Delaunay 2.5D: cancel while building the mesh and during its normals pass") {
    check_progress_and_cancel(0.8f, [&](auto* t, auto* r) { return cnori::reconstruct_delaunay_2d5(c, {}, t, r); });
    check_progress_and_cancel(0.95f, [&](auto* t, auto* r) { return cnori::reconstruct_delaunay_2d5(c, {}, t, r); });
  }
  SECTION("Poisson: cancel during the mesh normals pass") {
    cnori::ScreenedPoissonParams o;
    o.octree_depth = 6;
    check_progress_and_cancel(0.95f, [&](auto* t, auto* r) { return cnori::reconstruct_screened_poisson(c, o, t, r); });
  }
  SECTION("normals: cancel in the dip / dip-direction pass") {
    cnori::NormalEstimationOptions o;
    o.convert_to_dip_hsv = true;
    o.orient = cnori::NormalOrientMode::PlusZ;  // MST would itself report 0.95 and be caught there
    check_progress_and_cancel(0.95f, [&](auto* t, auto* r) {
      cnori::PointCloud w = c;
      return cnori::estimate_normals(w, o, t, r);
    });
  }
}

TEST_CASE("A cancelled mesh BVH build is neither returned nor cached", "[cancel][bvh][h03b]") {
  auto& reg = cnori::CloudRegistry::global();
  const uint32_t id = reg.add_mesh(cnori::make_icosphere_mesh(1.0f, 3));
  cnori::CancellationToken cancelled;
  cancelled.cancel();
  const auto stopped = reg.get_mesh_with_bvh(id, &cancelled);
  REQUIRE(stopped.mesh);
  REQUIRE_FALSE(stopped.bvh);
  const auto built = reg.get_mesh_with_bvh(id);
  REQUIRE(built.bvh);
  REQUIRE_FALSE(built.bvh->empty());
  REQUIRE(reg.remove_mesh(id));
}

TEST_CASE("Derived-result algorithms keep x/y/z shared with the snapshot (ADR-0002)", "[versioning][h03b]") {
  // Found with H-03b: reading positions through a non-const PointCloud& cloned the shared x/y/z
  // columns (12 B/pt) in normals, features, C2C, C2M, M3C2, region growing, RANSAC and connected surfaces.
  cnori::PointCloud base = make_wave_cloud();
  base.freeze();
  auto shares_xyz = [&](const cnori::PointCloud& next) {
    return next.x.shares_storage_with(base.x) && next.y.shares_storage_with(base.y) &&
           next.z.shares_storage_with(base.z);
  };

  // Root cause for several of them: recompute_bounds() and ScalarField::recompute_stats() read
  // through non-const data().
  cnori::PointCloud f = base;
  f.recompute_bounds();
  f.scalar_fields[0].recompute_stats();
  CHECK(shares_xyz(f));
  CHECK(f.scalar_fields[0].values.shares_storage_with(base.scalar_fields[0].values));

  cnori::PointCloud a = base;
  cnori::NormalEstimationOptions n;
  n.use_knn = true;
  n.orient = cnori::NormalOrientMode::MinimumSpanningTree;
  n.convert_to_dip_hsv = true;
  REQUIRE(cnori::estimate_normals(a, n).ok);
  CHECK(shares_xyz(a));

  cnori::PointCloud b = base;
  REQUIRE(cnori::compute_geometric_features(b, 0.015f, cnori::GF_All).ok);
  CHECK(shares_xyz(b));

  cnori::PointCloud c = base;
  REQUIRE(cnori::compute_c2c_distance(base, c).ok);
  CHECK(shares_xyz(c));

  cnori::PointCloud d = base;
  cnori::M3C2Options o;
  o.normal_scale = 0.03f;
  o.proj_scale = 0.03f;
  o.max_depth = 0.1f;
  REQUIRE(cnori::compute_m3c2_distance(d, base, o).ok);
  CHECK(shares_xyz(d));

  const cnori::TriangleMesh mesh = cnori::make_icosphere_mesh(1.0f, 3);
  cnori::MeshBvh bvh;
  bvh.build(mesh);
  cnori::PointCloud e = base;
  REQUIRE(cnori::compute_c2m_distance(mesh, bvh, e).ok);
  CHECK(shares_xyz(e));

  cnori::RegionGrowOptions rg;
  rg.search_radius = 0.012f;
  rg.seed_point_index = 0;
  rg.min_points = 10;
  const auto grown = cnori::region_grow_smooth_surfaces(base, rg);
  REQUIRE(grown.ok);
  CHECK(shares_xyz(grown.labeled_cloud));

  cnori::LabelConnectedSurfacesParams ls;
  ls.max_gap = 0.01f;
  const auto surfaces = cnori::label_connected_surfaces(base, ls);
  REQUIRE(surfaces.ok);
  CHECK(shares_xyz(surfaces.labeled_cloud));

  cnori::RansacParams rp;
  rp.detect_spheres = false;
  rp.detect_cylinders = false;
  rp.epsilon = 0.005f;
  rp.max_primitives = 2;
  const auto ransac = cnori::detect_ransac_primitives(base, rp);
  REQUIRE(ransac.ok);
  CHECK(shares_xyz(ransac.labeled_cloud));
}
