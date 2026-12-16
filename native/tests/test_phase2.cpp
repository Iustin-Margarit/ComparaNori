#include <catch2/catch_test_macros.hpp>

#include "cnori/io.hpp"
#include "cnori/octree.hpp"
#include "cnori/synthetic.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

namespace {

fs::path temp_p2_dir() {
  fs::path p = fs::temp_directory_path() / "cnori_phase2_tests";
  fs::create_directories(p);
  return p;
}

fs::path labs_p2_dir() {
#ifdef CNORI_REPO_ROOT_STR
  return fs::path(CNORI_REPO_ROOT_STR) / "CloudCompare_LabsForTest";
#else
  return fs::path("CloudCompare_LabsForTest");
#endif
}

} // namespace

TEST_CASE("Morton additive octree handles edge cases (0 and 1 point) and cancellation", "[spatial][octree]") {
  SECTION("empty cloud") {
    cnori::PointCloud empty;
    auto res = cnori::build_morton_octree(empty);
    REQUIRE(res.ok);
    REQUIRE(res.octree != nullptr);
    REQUIRE(res.octree->total_points == 0);
    REQUIRE(res.octree->nodes.empty());
  }

  SECTION("single point cloud") {
    cnori::PointCloud one;
    one.resize_xyz_uninitialized(1);
    one.x[0] = 1.5f;
    one.y[0] = -2.25f;
    one.z[0] = 3.75f;
    one.recompute_bounds();

    auto res = cnori::build_morton_octree(one);
    REQUIRE(res.ok);
    REQUIRE(res.octree->total_points == 1);
    REQUIRE(res.octree->nodes.size() == 1);
    REQUIRE(res.octree->nodes[0].point_count == 1);
    uint32_t cnt = 0;
    std::vector<cnori::GpuPoint20> scratch;
    const auto* pts = res.octree->node_points(0, cnt, scratch);
    REQUIRE(pts != nullptr);
    REQUIRE(cnt == 1);
    REQUIRE(pts[0].x == 1.5f);
    REQUIRE(pts[0].y == -2.25f);
    REQUIRE(pts[0].z == 3.75f);
  }

  SECTION("mid-flight cancellation aborts cleanly") {
    cnori::SyntheticSceneOptions opts;
    opts.point_count = 50'000;
    auto cloud = cnori::generate_synthetic_scene(opts);
    cnori::CancellationToken cancel;
    cancel.cancel();
    auto res = cnori::build_morton_octree(cloud, {}, &cancel);
    REQUIRE_FALSE(res.ok);
    REQUIRE(res.cancelled);
  }
}

TEST_CASE("Morton additive octree conserves 100% of points with zero duplication and valid hierarchy", "[spatial][octree]") {
  cnori::SyntheticSceneOptions sopt;
  sopt.point_count = 250'000;
  sopt.include_rgb = true;
  sopt.include_intensity = true;
  sopt.global_origin = {543210.0, 4923456.0, 100.0};
  auto cloud = cnori::generate_synthetic_scene(sopt);

  cnori::OctreeBuildOptions oopt;
  oopt.max_node_points = 16'384;
  oopt.internal_lod_points = 8'192;
  oopt.max_depth = 10;

  auto res = cnori::build_morton_octree(cloud, oopt);
  REQUIRE(res.ok);
  REQUIRE(res.octree != nullptr);
  const auto& tree = *res.octree;

  REQUIRE(tree.total_points == 250'000);
  REQUIRE(tree.nodes.size() > 1);
  REQUIRE(tree.max_depth >= 1);
  REQUIRE(tree.has_rgb);
  REQUIRE(tree.has_intensity);
  REQUIRE(tree.global_shift[0] == 543200.0);

  // Exact additive invariant: sum of point_count across every node == total_points (zero duplicates, zero drops!)
  uint64_t sum_pts = 0;
  for (size_t i = 0; i < tree.nodes.size(); ++i) {
    const auto& n = tree.nodes[i];
    REQUIRE(n.node_id == static_cast<uint32_t>(i));
    REQUIRE(n.radius > 0.0f);
    sum_pts += n.point_count;

    // Verify contiguous children indices
    if (n.child_count > 0) {
      REQUIRE(n.first_child_index + n.child_count <= tree.nodes.size());
      for (uint8_t c = 0; c < n.child_count; ++c) {
        const auto& ch = tree.nodes[n.first_child_index + c];
        REQUIRE(ch.parent_id == static_cast<int32_t>(n.node_id));
        REQUIRE(ch.level == n.level + 1);
      }
    }
  }
  REQUIRE(sum_pts == 250'000);

  // Verify .cnori binary cache save + instant mmap cold open bit-exact round-trip
  const fs::path cache_path = temp_p2_dir() / "test_250k.cnori";
  std::string err;
  REQUIRE(cnori::save_cnori_cache(tree, cache_path.string(), &err));

  auto opened = cnori::open_cnori_cache(cache_path.string());
  REQUIRE(opened.ok);
  REQUIRE(opened.octree != nullptr);
  const auto& mt = *opened.octree;
  REQUIRE(mt.is_mmap_backed);
  REQUIRE(mt.total_points == tree.total_points);
  REQUIRE(mt.nodes.size() == tree.nodes.size());
  REQUIRE(mt.global_shift == tree.global_shift);
  REQUIRE(mt.scalar_min == tree.scalar_min);
  REQUIRE(mt.scalar_max == tree.scalar_max);

  // Bit-exact verification of every tile payload from mmap vs original in-memory octree
  for (uint32_t nid = 0; nid < static_cast<uint32_t>(tree.nodes.size()); ++nid) {
    uint32_t c0 = 0, c1 = 0;
    std::vector<cnori::GpuPoint20> s0, s1;
    const auto* p0 = tree.node_points(nid, c0, s0);
    const auto* p1 = mt.node_points(nid, c1, s1);
    REQUIRE(c0 == c1);
    if (c0 > 0) {
      REQUIRE(std::memcmp(p0, p1, static_cast<size_t>(c0) * sizeof(cnori::GpuPoint20)) == 0);
    }
  }

  // Malformed .cnori file rejected cleanly
  const fs::path bad_path = temp_p2_dir() / "bad.cnori";
  { std::ofstream ofs(bad_path, std::ios::binary); ofs << "NOT_CNORI_DATA"; }
  auto bad = cnori::open_cnori_cache(bad_path.string());
  REQUIRE_FALSE(bad.ok);
}

TEST_CASE("Real Lab 3 sw1.ptx builds Morton octree and streams via .cnori mmap cache", "[spatial][real-labs]") {
  const fs::path ptx = labs_p2_dir() / "sw1.ptx";
  if (!fs::exists(ptx)) return;

  auto loaded = cnori::load_point_cloud(ptx.string());
  REQUIRE(loaded.ok);

  auto built = cnori::build_morton_octree(loaded.clouds[0]);
  REQUIRE(built.ok);
  REQUIRE(built.octree->total_points == loaded.clouds[0].size());
  REQUIRE(built.octree->nodes.size() >= 8);
  REQUIRE(built.octree->has_rgb);
  REQUIRE(built.octree->has_intensity);

  const fs::path cache = temp_p2_dir() / "sw1_test.cnori";
  REQUIRE(cnori::save_cnori_cache(*built.octree, cache.string()));

  auto reopened = cnori::open_cnori_cache(cache.string());
  REQUIRE(reopened.ok);
  REQUIRE(reopened.octree->total_points == loaded.clouds[0].size());
  REQUIRE(reopened.elapsed_ms < 50.0); // Cold mmap open should be sub-millisecond!
}
