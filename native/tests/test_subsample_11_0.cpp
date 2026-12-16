// 11.0: spatial subsampling on a DENSE output (most points kept), the case real LiDAR hits and the
// existing test / benchmark (sparse output) did not: Autzen 10.6M -> 9.6M at 0.5 m took 22.7 s.
// Checks the two properties that define the result: no two kept points closer than min_d, and
// every dropped point within min_d of a kept one (greedy maximality).

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "cnori/kdtree.hpp"
#include "cnori/processing.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

cnori::PointCloud random_cloud(size_t n, float extent, uint32_t seed) {
  cnori::PointCloud c;
  c.resize_xyz_uninitialized(n);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(0.f, extent);
  for (size_t i = 0; i < n; ++i) {
    c.x.data()[i] = u(rng);
    c.y.data()[i] = u(rng);
    c.z.data()[i] = u(rng) * 0.1f;  // a thick slab, like terrain
  }
  c.recompute_bounds();
  return c;
}

void check_subsample(const cnori::PointCloud& src, float min_d) {
  const auto sub = cnori::subsample_spatial(src, min_d);
  REQUIRE(sub.ok);
  const auto& k = sub.cloud;
  REQUIRE(k.size() > 0);
  cnori::KdTree3f kd;
  kd.build(k);
  uint32_t idx[2];
  float d2[2];
  // 1. No two kept points closer than min_d.
  for (size_t i = 0; i < k.size(); ++i) {
    const uint32_t f = kd.knn_search(k.x[i], k.y[i], k.z[i], 2, idx, d2);
    if (f == 2) REQUIRE(std::sqrt(d2[1]) >= min_d - 1e-5f);
  }
  // 2. Every source point is within min_d of a kept point.
  for (size_t i = 0; i < src.size(); ++i) {
    const uint32_t f = kd.knn_search(src.x[i], src.y[i], src.z[i], 1, idx, d2);
    REQUIRE(f == 1);
    REQUIRE(std::sqrt(d2[0]) < min_d + 1e-5f);
  }
}

}  // namespace

TEST_CASE("11.0: spatial subsampling is exact on dense and sparse outputs", "[subsample][11.0]") {
  const auto c = random_cloud(60'000, 20.f, 7);
  check_subsample(c, 0.02f);  // dense: almost every point survives
  check_subsample(c, 0.3f);   // medium
  check_subsample(c, 2.5f);   // sparse
}

TEST_CASE("11.0: spatial subsampling edge sizes", "[subsample][11.0]") {
  for (size_t n : {1u, 2u, 7u, 8u, 17u, 100u}) {
    const auto c = random_cloud(n, 1.f, static_cast<uint32_t>(n));
    check_subsample(c, 0.25f);
  }
  // Duplicates collapse to one point.
  cnori::PointCloud d;
  d.resize_xyz_uninitialized(5);
  for (size_t i = 0; i < 5; ++i) { d.x.data()[i] = 1.f; d.y.data()[i] = 2.f; d.z.data()[i] = 3.f; }
  d.recompute_bounds();
  const auto sub = cnori::subsample_spatial(d, 0.1f);
  REQUIRE(sub.ok);
  CHECK(sub.cloud.size() == 1);
}
