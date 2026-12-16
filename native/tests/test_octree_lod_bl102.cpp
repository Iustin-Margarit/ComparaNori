// BL-102: an octree node's LOD sample is spread evenly in space, not in proportion to density.
// A terrestrial scan is far denser next to the scanner than on far walls; a rank-stride sample put
// almost every coarse-level point next to the scanner, so the zoomed-out view showed a dense blob
// and empty walls (Station018, garage.e57). Checked on a synthetic scan of that shape.

#include <catch2/catch_test_macros.hpp>

#include "cnori/octree.hpp"
#include "cnori/point_cloud.hpp"
#include "../src/spatial/octree_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <random>
#include <vector>

namespace {

// 400k points in a 2 m ball around the scanner, 20k on a 100 x 100 m far wall at x = 100 m.
cnori::PointCloud scanner_like_cloud() {
  cnori::PointCloud c;
  const size_t near_n = 400'000, wall_n = 20'000;
  c.resize_xyz_uninitialized(near_n + wall_n);
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> u(-1.f, 1.f), w(0.f, 100.f);
  for (size_t i = 0; i < near_n; ++i) {
    c.x.data()[i] = u(rng);
    c.y.data()[i] = u(rng);
    c.z.data()[i] = u(rng);
  }
  for (size_t i = near_n; i < near_n + wall_n; ++i) {
    c.x.data()[i] = 100.f;
    c.y.data()[i] = w(rng) - 50.f;
    c.z.data()[i] = w(rng) - 50.f;
  }
  c.recompute_bounds();
  return c;
}

/// Share of node `id`'s points on the far wall (x > 50).
double wall_share(const cnori::OctreeIndex& t, uint32_t id) {
  uint64_t wall = 0, all = 0;
  t.for_each_node_xyz(id, [&](float x, float, float) {
    ++all;
    if (x > 50.f) ++wall;
  });
  return all ? static_cast<double>(wall) / static_cast<double>(all) : 0.0;
}

}  // namespace

// 11.0 review F-02 (Gemini): a count sum cannot see a duplicated index that replaced a dropped
// one, so check the partition itself: the node order is a permutation of 0..n-1, and the nodes'
// slot ranges are disjoint and cover it exactly.
static void check_partition(const cnori::OctreeIndex& t, size_t n) {
  REQUIRE(t.order_size() == n);
  std::vector<uint8_t> seen(n, 0);
  for (uint64_t k = 0; k < n; ++k) {
    const uint32_t id = t.order_at(k);
    REQUIRE(id < n);
    REQUIRE(seen[id] == 0);
    seen[id] = 1;
  }
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  for (const auto& nd : t.nodes) {
    if (nd.point_count == 0) continue;
    REQUIRE(nd.payload_byte_offset % sizeof(cnori::GpuPoint20) == 0);
    ranges.emplace_back(nd.payload_byte_offset / sizeof(cnori::GpuPoint20), nd.point_count);
  }
  std::sort(ranges.begin(), ranges.end());
  uint64_t next = 0;
  for (const auto& [start, count] : ranges) {
    REQUIRE(start == next);
    next = start + count;
  }
  CHECK(next == n);
}

TEST_CASE("BL-102: the root's LOD sample covers the far wall, not only the dense scanner area", "[octree][bl102]") {
  const auto cloud = scanner_like_cloud();
  const auto even = cnori::build_morton_octree(cloud);
  REQUIRE(even.ok);
  const auto& t = *even.octree;
  REQUIRE(t.nodes.size() > 1);
  const uint32_t root_n = t.node_point_count(0);
  REQUIRE(root_n == cnori::kDefaultInternalLodPoints);
  // The wall is ~5% of the points but about half of the occupied space: an even sample gives it
  // a large share; the rank stride gave it ~5%.
  CHECK(wall_share(t, 0) > 0.3);

  cnori::OctreeBuildOptions rank;
  rank.rank_lod_levels = 99;  // the old rule everywhere
  const auto old = cnori::build_morton_octree(cloud, rank);
  REQUIRE(old.ok);
  CHECK(wall_share(*old.octree, 0) < 0.08);

  // Every point is still in exactly one node, and node counts add up.
  uint64_t total = 0;
  for (uint32_t i = 0; i < t.nodes.size(); ++i) total += t.node_point_count(i);
  CHECK(total == cloud.size());
  CHECK(t.nodes[0].subtree_points == cloud.size());
  check_partition(t, cloud.size());
}

TEST_CASE("BL-102: even sampling keeps exact counts on small, duplicate and tail-sized inputs", "[octree][bl102]") {
  for (const size_t n : {1u, 7u, 300u, 40'000u, 70'001u}) {
    cnori::PointCloud c;
    c.resize_xyz_uninitialized(n);
    std::mt19937 rng(static_cast<uint32_t>(n));
    std::uniform_real_distribution<float> u(0.f, 10.f);
    for (size_t i = 0; i < n; ++i) {
      // Half the points on one spot (identical Morton codes), half spread out.
      const bool dup = (i % 2) == 0;
      c.x.data()[i] = dup ? 1.f : u(rng);
      c.y.data()[i] = dup ? 1.f : u(rng);
      c.z.data()[i] = dup ? 1.f : u(rng);
    }
    c.recompute_bounds();
    cnori::OctreeBuildOptions o;
    o.max_node_points = 256;
    o.internal_lod_points = 128;
    const auto r = cnori::build_morton_octree(c, o);
    REQUIRE(r.ok);
    uint64_t total = 0;
    for (uint32_t i = 0; i < r.octree->nodes.size(); ++i) {
      const auto& nd = r.octree->nodes[i];
      total += nd.point_count;
      // A split node holds exactly min(lod, subtree) points.
      if (nd.child_count > 0) CHECK(nd.point_count == std::min<uint32_t>(128, nd.subtree_points));
    }
    CHECK(total == n);
    check_partition(*r.octree, n);
  }
}

TEST_CASE("BL-102: spread_picks shares exactly `keep` picks and never more than a sub-cell holds", "[octree][bl102]") {
  using cnori::octree_detail::spread_picks;
  std::vector<uint32_t> out;
  const auto check = [&](const std::vector<uint32_t>& counts, uint32_t keep) {
    spread_picks(counts, keep, out);
    REQUIRE(out.size() == counts.size());
    uint64_t total = 0, sum_counts = 0;
    for (size_t i = 0; i < counts.size(); ++i) {
      CHECK(out[i] <= counts[i]);
      total += out[i];
      sum_counts += counts[i];
    }
    CHECK(total == std::min<uint64_t>(keep, sum_counts));
  };
  check({5, 1, 9, 2}, 100);                      // total <= keep: everything kept
  check({5, 1, 9, 2}, 17);                       // exactly the total
  check({5, 1, 9, 2}, 6);                        // water-fill with a remainder
  check(std::vector<uint32_t>(1000, 3), 128);    // more sub-cells than picks
  check({1000000, 1, 1, 1}, 64);                 // one huge sub-cell
  check({7}, 0);                                 // nothing to keep
  spread_picks({4, 4, 4, 4}, 8, out);            // even counts: an even share
  CHECK(out == std::vector<uint32_t>{2, 2, 2, 2});
}
