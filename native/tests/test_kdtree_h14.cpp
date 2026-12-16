// H-14: KD-tree — non-finite points are left out (nth_element with NaN is UB), the parallel build
// answers exactly like the sequential one, a cancelled parallel build is empty, and trees are
// shared per immutable coordinate storage (never stale, released with their cloud).
#include <catch2/catch_test_macros.hpp>

#include "cnori/cloud_registry.hpp"
#include "cnori/kdtree.hpp"
#include "cnori/point_cloud.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

cnori::PointCloud random_cloud(size_t n, uint32_t seed, double nonfinite_fraction = 0.0) {
  cnori::PointCloud c;
  c.resize_xyz_uninitialized(n);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(0.0f, 10.0f);
  std::uniform_real_distribution<double> pick(0.0, 1.0);
  const float bad[3] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()};
  for (size_t i = 0; i < n; ++i) {
    c.x[i] = u(rng);
    c.y[i] = u(rng);
    c.z[i] = u(rng) * 0.2f;
    if (pick(rng) < nonfinite_fraction) {
      const int which = static_cast<int>(i % 3);
      float* col = (i % 2 == 0) ? &c.x[i] : (i % 5 == 0 ? &c.z[i] : &c.y[i]);
      *col = bad[which];
    }
  }
  return c;
}

bool finite_point(const cnori::PointCloud& c, size_t i) {
  return std::isfinite(c.x[i]) && std::isfinite(c.y[i]) && std::isfinite(c.z[i]);
}

std::vector<uint32_t> sorted_radius(const cnori::KdTree3f& t, float qx, float qy, float qz, float r2) {
  std::vector<uint32_t> out;
  t.radius_search(qx, qy, qz, r2, out);
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace

TEST_CASE("H-14: NaN / Inf points are not indexed and never returned", "[h14][kdtree]") {
  for (const size_t n : {size_t{0}, size_t{1}, size_t{33}, size_t{20'000}, size_t{400'000}}) {
    auto c = random_cloud(n, 3, 0.1);
    size_t finite = 0;
    for (size_t i = 0; i < n; ++i) finite += finite_point(c, i) ? 1 : 0;
    for (const bool seq : {true, false}) {
      cnori::KdTree3f t;
      t.force_sequential_build = seq;
      t.build(c);
      REQUIRE(t.size() == finite);
      REQUIRE(t.skipped_nonfinite() == n - finite);
      if (finite == 0) continue;
      std::mt19937 rng(9);
      for (int q = 0; q < 40; ++q) {
        const size_t i = rng() % n;
        if (!finite_point(c, i)) continue;
        const float r2 = 0.09f;
        std::vector<uint32_t> ref;
        for (size_t j = 0; j < n; ++j) {
          if (!finite_point(c, j)) continue;
          const float dx = c.x[j] - c.x[i], dy = c.y[j] - c.y[i], dz = c.z[j] - c.z[i];
          if (dx * dx + dy * dy + dz * dz <= r2) ref.push_back(static_cast<uint32_t>(j));
        }
        REQUIRE(sorted_radius(t, c.x[i], c.y[i], c.z[i], r2) == ref);
        uint32_t idx[8];
        float d2[8];
        const uint32_t k = t.knn_search(c.x[i], c.y[i], c.z[i], 8, idx, d2);
        REQUIRE(k == std::min<size_t>(8, finite));
        for (uint32_t j = 0; j < k; ++j) REQUIRE(finite_point(c, idx[j]));
      }
      // A NaN query finds nothing (and does not crash).
      std::vector<uint32_t> none;
      REQUIRE(t.radius_search(std::numeric_limits<float>::quiet_NaN(), 1.0f, 1.0f, 1.0f, none) == 0);
    }
  }
  // All points non-finite: an empty tree.
  auto all_bad = random_cloud(1000, 4, 2.0);
  cnori::KdTree3f t;
  t.build(all_bad);
  REQUIRE(t.size() == 0);
  REQUIRE(t.skipped_nonfinite() == 1000);
  uint32_t idx[4];
  float d2[4];
  REQUIRE(t.knn_search(1.0f, 1.0f, 1.0f, 4, idx, d2) == 0);
}

TEST_CASE("H-14: the parallel build answers exactly like the sequential one", "[h14][kdtree]") {
  // Includes duplicate points (degenerate ranges) and a large flat cluster.
  auto c = random_cloud(1'200'000, 5, 0.001);
  for (size_t i = 0; i < 70'000; ++i) {
    c.x[i] = 5.0f;
    c.y[i] = 5.0f;
    c.z[i] = 1.0f;
  }
  cnori::KdTree3f seq, par;
  seq.force_sequential_build = true;
  seq.build(c);
  par.build(c);
  REQUIRE(par.size() == seq.size());
  REQUIRE(par.node_count() == seq.node_count());
  std::mt19937 rng(17);
  for (int q = 0; q < 400; ++q) {
    const size_t i = rng() % c.size();
    if (!finite_point(c, i)) continue;
    uint32_t ia[16], ib[16];
    float da[16], db[16];
    const uint32_t ka = seq.knn_search(c.x[i], c.y[i], c.z[i], 16, ia, da);
    const uint32_t kb = par.knn_search(c.x[i], c.y[i], c.z[i], 16, ib, db);
    REQUIRE(ka == kb);
    for (uint32_t j = 0; j < ka; ++j) REQUIRE(da[j] == db[j]);
    REQUIRE(sorted_radius(seq, c.x[i], c.y[i], c.z[i], 0.04f) == sorted_radius(par, c.x[i], c.y[i], c.z[i], 0.04f));
  }
  // The coincident cluster is complete in both.
  REQUIRE(sorted_radius(par, 5.0f, 5.0f, 1.0f, 0.0f).size() >= 70'000);
}

TEST_CASE("H-14: a cancelled parallel build leaves the tree empty", "[h14][kdtree]") {
  const auto c = random_cloud(1'000'000, 6);
  cnori::CancellationToken tok;
  tok.cancel();
  cnori::KdTree3f t;
  t.build(c, &tok);
  REQUIRE(t.size() == 0);
  REQUIRE(t.node_count() == 0);
}

TEST_CASE("H-14 review: a cancel during the parallel build leaves the tree empty", "[h14][kdtree]") {
  // Gemini: the pre-cancelled case above returns before build_parallel(). Here the cancel comes
  // from the build's own progress, so the parallel build is running when it is cancelled.
  const auto c = random_cloud(2'000'000, 7);
  for (const float at : {0.05f, 0.3f, 0.7f, 0.999f}) {
    cnori::CancellationToken tok;
    float seen_before_cancel = -1.0f;
    cnori::ProgressReporter rep(
        [&](float p, const std::string&) {
          if (!tok.is_cancelled() && p > 0.0f && p < 1.0f) seen_before_cancel = p;
          if (p >= at) tok.cancel();
        },
        0.0);
    cnori::StageProgress stage(&rep, "kd", c.size());
    cnori::KdTree3f t;
    t.build(c, &tok, &stage);
    INFO("cancel at " << at);
    REQUIRE(tok.is_cancelled());
    REQUIRE(seen_before_cancel > 0.0f);  // the build was in flight
    REQUIRE(t.size() == 0);
    REQUIRE(t.node_count() == 0);
    std::vector<uint32_t> hit;
    REQUIRE(t.radius_search(c.x[0], c.y[0], c.z[0], 1.0f, hit) == 0);
  }
}

TEST_CASE("H-14: shared KD-trees per immutable coordinates", "[h14][kdtree]") {
  cnori::clear_kdtree_cache();
  cnori::CloudRegistry reg;
  const uint32_t id = reg.add(random_cloud(300'000, 8));
  auto v1 = reg.get(id);

  auto t1 = cnori::shared_kdtree(*v1);
  auto t1b = cnori::shared_kdtree(*v1);
  REQUIRE(t1 == t1b);
  REQUIRE(cnori::kdtree_cache_stats().entries == 1);
  REQUIRE(cnori::kdtree_cache_stats().hits >= 1);

  SECTION("a version that only adds a scalar field reuses the tree") {
    cnori::PointCloud next = *v1;
    next.add_scalar_field("s", next.size());
    REQUIRE(reg.commit(id, v1, std::move(next)) == cnori::CommitStatus::Committed);
    REQUIRE(cnori::shared_kdtree(*reg.get(id)) == t1);
  }

  SECTION("a version with moved points gets a new tree; the old one is released with its version") {
    std::weak_ptr<const cnori::KdTree3f> old = t1;
    cnori::PointCloud next = *v1;
    next.x[0] = 123.0f;  // detaches x
    REQUIRE(reg.commit(id, v1, std::move(next)) == cnori::CommitStatus::Committed);
    const auto t2 = cnori::shared_kdtree(*reg.get(id));
    REQUIRE(t2 != t1);
    std::vector<uint32_t> hit;
    REQUIRE(t2->radius_search(123.0f, reg.get(id)->y[0], reg.get(id)->z[0], 1e-6f, hit) == 1);
    // H-28: the registry retains the replaced version for undo, so its tree lives on until that
    // version is released; then nothing holds it and the cache purges the entry.
    t1.reset();
    t1b.reset();
    v1.reset();
    cnori::purge_kdtree_cache();
    REQUIRE_FALSE(old.expired());
    REQUIRE(reg.release_versions(id, {1}) == 1);
    cnori::purge_kdtree_cache();
    REQUIRE(old.expired());
    REQUIRE(cnori::kdtree_cache_stats().entries == 1);
  }

  SECTION("a sole owner cannot rewrite cached coordinates in place") {
    // The registry and the version drop out; `work` is the only cloud left on this storage.
    cnori::PointCloud work = *v1;
    REQUIRE(reg.remove(id));
    v1.reset();
    work.x[0] = 456.0f;  // must clone (the cache holds the storage), not write in place
    work.freeze();
    const auto t3 = cnori::shared_kdtree(work);
    REQUIRE(t3 != t1);
    std::vector<uint32_t> hit;
    REQUIRE(t3->radius_search(456.0f, work.y[0], work.z[0], 1e-6f, hit) == 1);
  }

  SECTION("removing the cloud releases its tree") {
    std::weak_ptr<const cnori::KdTree3f> old = t1;
    t1.reset();
    t1b.reset();
    v1.reset();
    REQUIRE(reg.remove(id));
    REQUIRE(old.expired());
    REQUIRE(cnori::kdtree_cache_stats().entries == 0);
  }

  SECTION("writable (work-in-progress) clouds are never cached") {
    auto wip = random_cloud(50'000, 10);
    const auto before = cnori::kdtree_cache_stats().entries;
    const auto a = cnori::shared_kdtree(wip);
    const auto b = cnori::shared_kdtree(wip);
    REQUIRE(a != b);
    REQUIRE(cnori::kdtree_cache_stats().entries == before);
  }
  cnori::clear_kdtree_cache();
}
