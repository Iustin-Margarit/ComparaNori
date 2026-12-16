// H-22 / ADR-0003: the quantized 16 B/pt GPU tile decodes to within half a quantization step of
// the source (21 bits per axis over the node's own point bounds), with rgba and scalar exact.
#include <catch2/catch_test_macros.hpp>

#include "cnori/gpu_tile.hpp"
#include "cnori/octree.hpp"
#include "cnori/synthetic.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

void check_roundtrip(const std::vector<cnori::GpuPoint20>& pts) {
  const uint32_t n = static_cast<uint32_t>(pts.size());
  std::vector<uint8_t> tile(size_t{cnori::kGpuTileBytesPerPoint} * n + 4);
  float q[cnori::kGpuTileQuantFloats];
  cnori::pack_gpu_tile(pts.data(), n, tile.data(), q);
  for (int a = 0; a < 3; ++a) REQUIRE(q[3 + a] >= 0.0f);
  for (uint32_t i = 0; i < n; ++i) {
    const auto d = cnori::unpack_gpu_tile_point(tile.data(), n, i, q);
    const float src[3] = {pts[i].x, pts[i].y, pts[i].z};
    const float got[3] = {d.x, d.y, d.z};
    for (int a = 0; a < 3; ++a) {
      if (!std::isfinite(src[0]) || !std::isfinite(src[1]) || !std::isfinite(src[2])) continue;
      // Half a step, plus the two f32 roundings of the decode min + q * step (each at most half
      // an ulp of |q * step| and of the result). The GPU decodes the same way, in f32.
      const float qs = std::abs(got[a] - q[a]);
      const float tol = q[3 + a] * 0.5f + (qs + std::abs(got[a])) * 6.0e-8f + 1e-7f;
      INFO("axis " << a << " point " << i << " src " << src[a] << " got " << got[a] << " step " << q[3 + a]);
      REQUIRE(std::abs(got[a] - src[a]) <= tol);
    }
    REQUIRE(d.rgba_u32 == pts[i].rgba_u32);
    REQUIRE(std::memcmp(&d.scalar, &pts[i].scalar, 4) == 0);
  }
}

}  // namespace

TEST_CASE("H-22: quantized GPU tile round trip", "[h22][gpu_tile]") {
  std::mt19937 rng(5);
  SECTION("empty, single point and a flat (zero-extent) axis") {
    check_roundtrip({});
    check_roundtrip({{1.5f, -2.0f, 3.25f, 0xFF112233u, 0.5f}});
    std::vector<cnori::GpuPoint20> flat;
    for (int i = 0; i < 100; ++i) flat.push_back({static_cast<float>(i), 7.0f, 0.0f, static_cast<uint32_t>(i), -1.0f});
    check_roundtrip(flat);
  }
  SECTION("tail sizes and random clouds") {
    for (const uint32_t n : {7u, 8u, 15u, 16u, 17u, 1000u, 100'000u}) {
      std::uniform_real_distribution<float> u(-50.0f, 50.0f);
      std::vector<cnori::GpuPoint20> p(n);
      for (auto& x : p) x = {u(rng), u(rng), u(rng) * 0.1f, static_cast<uint32_t>(rng()), u(rng)};
      check_roundtrip(p);
    }
  }
  SECTION("a 10 km root node keeps ~5 mm (u16 would be ~15 cm)") {
    std::uniform_real_distribution<float> u(0.0f, 10'000.0f);
    std::vector<cnori::GpuPoint20> p(50'000);
    for (auto& x : p) x = {u(rng), u(rng), u(rng) * 0.01f, 0, 0};
    p[0].x = 0.0f;
    p[1].x = 10'000.0f;
    const uint32_t n = static_cast<uint32_t>(p.size());
    std::vector<uint8_t> tile(size_t{16} * n);
    float q[6];
    cnori::pack_gpu_tile(p.data(), n, tile.data(), q);
    REQUIRE(q[3] < 0.0049f);  // 10 km / (2^21 - 1)
    float worst = 0.0f;
    for (uint32_t i = 0; i < n; ++i) worst = std::max(worst, std::abs(cnori::unpack_gpu_tile_point(tile.data(), n, i, q).x - p[i].x));
    REQUIRE(worst <= 0.0035f);  // half a step (2.4 mm) + float rounding at 10 km (~0.5 mm)
    check_roundtrip(p);
  }
  SECTION("bit packing: extreme quantized values do not bleed between axes") {
    std::vector<cnori::GpuPoint20> p = {{0, 0, 0, 1, 0}, {1, 1, 1, 2, 0}, {1, 0, 1, 3, 0}, {0, 1, 0, 4, 0}};
    std::vector<uint8_t> tile(16 * 4);
    float q[6];
    cnori::pack_gpu_tile(p.data(), 4, tile.data(), q);
    for (uint32_t i = 0; i < 4; ++i) {
      const auto d = cnori::unpack_gpu_tile_point(tile.data(), 4, i, q);
      REQUIRE(d.x == p[i].x);
      REQUIRE(d.y == p[i].y);
      REQUIRE(d.z == p[i].z);
    }
  }
  SECTION("NaN / Inf coordinates do not poison the bounds") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<cnori::GpuPoint20> p = {{1, 2, 3, 0, 0}, {nan, 0, 0, 0, 0}, {inf, -inf, 0, 0, 0}, {4, 5, 6, 0, 0}};
    std::vector<uint8_t> tile(16 * 4);
    float q[6];
    cnori::pack_gpu_tile(p.data(), 4, tile.data(), q);
    REQUIRE(q[0] == 1.0f);
    REQUIRE(q[1] == 2.0f);
    REQUIRE(std::isfinite(q[3]));
    check_roundtrip(p);
  }
}

TEST_CASE("H-22: every node of a real octree packs within tolerance", "[h22][gpu_tile]") {
  cnori::SyntheticSceneOptions o;
  o.point_count = 200'000;
  o.seed = 4;
  const auto built = cnori::build_morton_octree(cnori::generate_synthetic_scene(o), {4096, 1024, 10});
  REQUIRE(built.ok);
  std::vector<cnori::GpuPoint20> scratch;
  for (uint32_t nid = 0; nid < built.octree->nodes.size(); ++nid) {
    uint32_t cnt = 0;
    const auto* pts = built.octree->node_points(nid, cnt, scratch);
    check_roundtrip(std::vector<cnori::GpuPoint20>(pts, pts + cnt));
  }
}
