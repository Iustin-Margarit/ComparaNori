// H-08: the in-memory octree keeps no second copy of the points. Tiles are packed on demand from an
// immutable snapshot of the cloud's columns, so they are complete and exact, unaffected by later
// edits of the cloud, and the octree retains ~4 B/pt instead of 20.
#include <catch2/catch_test_macros.hpp>

#include "cnori/octree.hpp"
#include "cnori/synthetic.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <tuple>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

namespace {

cnori::PointCloud make_cloud(size_t n, bool rgb, bool intensity) {
  cnori::SyntheticSceneOptions o;
  o.point_count = n;
  o.include_rgb = rgb;
  o.include_intensity = intensity;
  o.seed = 11;
  return cnori::generate_synthetic_scene(o);
}

using Key = std::tuple<float, float, float, uint32_t, float>;

std::vector<Key> all_tiles(const cnori::OctreeIndex& t) {
  std::vector<Key> out;
  std::vector<cnori::GpuPoint20> scratch;
  for (uint32_t n = 0; n < t.nodes.size(); ++n) {
    uint32_t cnt = 0;
    const auto* p = t.node_points(n, cnt, scratch);
    for (uint32_t i = 0; i < cnt; ++i) out.emplace_back(p[i].x, p[i].y, p[i].z, p[i].rgba_u32, p[i].scalar);
  }
  return out;
}

double private_mb() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS_EX pmc{};
  GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
  return static_cast<double>(pmc.PrivateUsage) / (1024.0 * 1024.0);
#else
  return 0.0;
#endif
}

}  // namespace

TEST_CASE("H-08: packed tiles hold every point exactly once, as the old payload did", "[h08][octree]") {
  for (const bool rgb : {true, false}) {
    for (const bool inten : {true, false}) {
      const auto cloud = make_cloud(300'000, rgb, inten);
      const auto built = cnori::build_morton_octree(cloud, {4096, 1024, 10});
      REQUIRE(built.ok);
      const auto& t = *built.octree;
      // Reference: what the pre-H-08 builder packed for each point.
      std::vector<Key> ref;
      for (size_t i = 0; i < cloud.size(); ++i) {
        uint32_t rgba = 0x00FFFFFFu;
        if (rgb) rgba = 0xFF000000u | cloud.r[i] | (uint32_t{cloud.g[i]} << 8) | (uint32_t{cloud.b[i]} << 16);
        ref.emplace_back(cloud.x[i], cloud.y[i], cloud.z[i], rgba, inten ? cloud.intensity[i] : cloud.z[i]);
      }
      auto got = all_tiles(t);
      std::sort(ref.begin(), ref.end());
      std::sort(got.begin(), got.end());
      REQUIRE(got == ref);
      // copy_node_points and node_points agree, and every point lies in its node's cell.
      std::vector<cnori::GpuPoint20> scratch, direct;
      for (uint32_t n = 0; n < t.nodes.size(); ++n) {
        uint32_t cnt = 0;
        const auto* p = t.node_points(n, cnt, scratch);
        REQUIRE(cnt == t.nodes[n].point_count);
        direct.resize(cnt);
        REQUIRE(t.copy_node_points(n, direct.data()) == cnt);
        if (cnt) REQUIRE(std::memcmp(p, direct.data(), cnt * sizeof(cnori::GpuPoint20)) == 0);
        const float half = t.nodes[n].radius / 1.7320508f;
        for (uint32_t i = 0; i < cnt; ++i) {
          REQUIRE(std::abs(p[i].x - t.nodes[n].center[0]) <= half * 1.001f + 1e-4f);
          REQUIRE(std::abs(p[i].y - t.nodes[n].center[1]) <= half * 1.001f + 1e-4f);
          REQUIRE(std::abs(p[i].z - t.nodes[n].center[2]) <= half * 1.001f + 1e-4f);
        }
      }
      // Unknown nodes read as empty.
      uint32_t cnt = 99;
      REQUIRE(t.node_points(static_cast<uint32_t>(t.nodes.size()), cnt, scratch) == nullptr);
      REQUIRE(cnt == 0);
      REQUIRE(t.node_point_count(static_cast<uint32_t>(t.nodes.size()) + 5) == 0);
    }
  }
}

TEST_CASE("H-08: tiles come from an immutable snapshot of the cloud", "[h08][octree]") {
  std::shared_ptr<cnori::OctreeIndex> tree;
  std::vector<Key> before;
  {
    auto cloud = make_cloud(200'000, true, true);
    tree = cnori::build_morton_octree(cloud).octree;
    before = all_tiles(*tree);
    // Edit the cloud in place after the build: copy-on-write must keep the octree's view intact.
    for (size_t i = 0; i < cloud.size(); ++i) {
      cloud.x[i] += 1000.0f;
      cloud.r[i] = 7;
      cloud.intensity[i] = -1.0f;
    }
  }  // ...and destroy it
  REQUIRE(all_tiles(*tree) == before);
}

TEST_CASE("H-08: the octree retains ~4 B/pt beyond its cloud, not a second copy", "[h08][octree]") {
  const size_t n = 5'000'000;
  const auto cloud = make_cloud(n, true, true);
  // The first build also grows the heaps of the worker threads, which stay with the process. How much
  // depends on the tests that ran before, so what an octree keeps is measured on a second one.
  const auto first = cnori::build_morton_octree(cloud);
  REQUIRE(first.ok);
  const double base = private_mb();
  const auto built = cnori::build_morton_octree(cloud);
  REQUIRE(built.ok);
  const auto& t = *built.octree;
  REQUIRE(t.resident_bytes() == t.nodes.size() * sizeof(cnori::OctreeNodeRecord) + n * sizeof(uint32_t));
#ifdef _WIN32
  const double retained_bpp = (private_mb() - base) * 1024.0 * 1024.0 / static_cast<double>(n);
  INFO("retained " << retained_bpp << " B/pt");
  REQUIRE(retained_bpp < 6.0);  // the old payload copy alone was 20 B/pt
#else
  (void)base;
#endif
}
