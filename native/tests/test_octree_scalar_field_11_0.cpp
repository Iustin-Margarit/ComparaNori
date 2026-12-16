// 11.0 review U-01: the octree tiles can carry a named scalar field (a distance just computed)
// instead of intensity / Z, so the GPU colours the cloud by what the user computed.
#include <catch2/catch_test_macros.hpp>

#include "cnori/octree.hpp"
#include "cnori/point_cloud.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

cnori::PointCloud make_cloud(size_t n, bool with_intensity) {
  cnori::PointCloud c;
  c.resize_xyz_uninitialized(n);
  if (with_intensity) c.enable_intensity_uninitialized(n);
  auto& d = c.add_scalar_field("C2C_Distance", n);
  for (size_t i = 0; i < n; ++i) {
    c.x.data()[i] = static_cast<float>(i % 17);
    c.y.data()[i] = static_cast<float>((i / 17) % 13);
    c.z.data()[i] = static_cast<float>(i % 5) * 0.5f;
    if (with_intensity) c.intensity.data()[i] = 1000.0f + static_cast<float>(i);
    // Distance = 0.001 * point id, with one NaN (unassigned) the range must ignore.
    d.values.data()[i] = (i == 3) ? std::numeric_limits<float>::quiet_NaN() : 0.001f * static_cast<float>(i);
  }
  c.recompute_bounds();
  return c;
}

// Every point's tile scalar, keyed by the point id the octree stored it for.
std::vector<float> tile_scalars(const cnori::OctreeIndex& t, size_t n) {
  std::vector<float> out(n, -1.0f);
  std::vector<cnori::GpuPoint20> scratch;
  for (uint32_t i = 0; i < t.nodes.size(); ++i) {
    uint32_t cnt = 0;
    const cnori::GpuPoint20* p = t.node_points(i, cnt, scratch);
    const uint64_t s0 = t.nodes[i].payload_byte_offset / sizeof(cnori::GpuPoint20);
    for (uint32_t k = 0; k < cnt; ++k) {
      out[t.order_at(s0 + k)] = p[k].scalar;
      cnori::GpuPoint20 one{};
      REQUIRE(t.node_point(i, k, one));
      CHECK((std::isnan(one.scalar) ? std::isnan(p[k].scalar) : one.scalar == p[k].scalar));
    }
  }
  return out;
}

}  // namespace

TEST_CASE("11.0 U-01: tiles carry the chosen scalar field, its range and its name", "[octree][u01]") {
  const size_t n = 5000;
  const auto cloud = make_cloud(n, true);
  cnori::OctreeBuildOptions o;
  o.max_node_points = 256;
  o.internal_lod_points = 128;
  o.scalar_field = "C2C_Distance";
  const auto r = cnori::build_morton_octree(cloud, o);
  REQUIRE(r.ok);
  const auto& t = *r.octree;
  CHECK(t.scalar_name() == "C2C_Distance");
  CHECK(t.has_intensity);  // the cloud still has intensity; only the carried scalar changed
  CHECK(t.scalar_min == 0.0f);
  CHECK(std::abs(t.scalar_max - 0.001f * static_cast<float>(n - 1)) < 1e-6f);
  const auto s = tile_scalars(t, n);
  for (size_t i = 0; i < n; ++i) {
    if (i == 3) {
      CHECK(std::isnan(s[i]));
    } else {
      CHECK(s[i] == 0.001f * static_cast<float>(i));
    }
  }
}

TEST_CASE("11.0 U-01: no field, an unknown field, or the default keep intensity, else Z", "[octree][u01]") {
  const size_t n = 300;
  for (const char* name : {"", "NoSuchField"}) {
    const auto cloud = make_cloud(n, true);
    cnori::OctreeBuildOptions o;
    o.scalar_field = name;
    const auto r = cnori::build_morton_octree(cloud, o);
    REQUIRE(r.ok);
    CHECK(r.octree->scalar_name() == "Intensity");
    const auto s = tile_scalars(*r.octree, n);
    for (size_t i = 0; i < n; ++i) CHECK(s[i] == 1000.0f + static_cast<float>(i));
  }
  const auto no_int = make_cloud(n, false);
  const auto r = cnori::build_morton_octree(no_int, cnori::OctreeBuildOptions{});
  REQUIRE(r.ok);
  CHECK(r.octree->scalar_name() == "Z");
  const auto s = tile_scalars(*r.octree, n);
  for (size_t i = 0; i < n; ++i) CHECK(s[i] == no_int.z[i]);
}
