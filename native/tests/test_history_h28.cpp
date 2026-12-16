// H-28 / ADR-0002 §4: undo / redo moves a cloud's head between retained versions; retention is
// bounded by the global RAM budget and charged only for columns no head shares.

#include <catch2/catch_test_macros.hpp>

#include "cnori/cache_budget.hpp"
#include "cnori/cloud_registry.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <memory>
#include <string>
#include <random>
#include <thread>
#include <vector>

namespace {

cnori::PointCloud line_cloud(size_t n) {
  cnori::PointCloud c;
  c.resize_xyz_uninitialized(n);
  for (size_t i = 0; i < n; ++i) {
    c.x[i] = static_cast<float>(i);
    c.y[i] = 0.5f * static_cast<float>(i);
    c.z[i] = 1.0f;
  }
  c.recompute_bounds();
  return c;
}

/// A new version of `base` with every x moved by `dx` (detaches x: `n * 4` new bytes).
cnori::PointCloud moved(const cnori::CloudVersionPtr& base, float dx) {
  cnori::PointCloud next = *base;
  float* x = next.x.data();
  for (size_t i = 0; i < next.size(); ++i) x[i] += dx;
  return next;
}

/// Restores the global budget limit when a test changes it.
struct BudgetLimitGuard {
  size_t saved = cnori::CacheBudget::global().limit();
  ~BudgetLimitGuard() { cnori::CacheBudget::global().set_limit(saved); }
};

} // namespace

TEST_CASE("H-28: undo / redo move the head between retained versions without copying", "[h28]") {
  cnori::CloudRegistry reg;
  const uint32_t id = reg.add(line_cloud(1000));
  uint64_t v = 0;
  const auto v1 = reg.get(id, v);
  REQUIRE(v == 1);

  uint64_t v2n = 0;
  REQUIRE(reg.commit(id, v1, moved(v1, 10.0f), &v2n) == cnori::CommitStatus::Committed);
  REQUIRE(v2n == 2);
  const auto v2 = reg.get(id);
  CHECK(reg.retained_versions(id) == std::vector<uint64_t>{1});

  // Undo: the head is the very same snapshot as before the commit.
  uint64_t now = 0;
  REQUIRE(reg.restore_version(id, 1, &now) == cnori::RestoreStatus::Restored);
  CHECK(now == 1);
  CHECK(reg.get(id, v) == v1);
  CHECK(v == 1);
  CHECK(reg.retained_versions(id) == std::vector<uint64_t>{2});
  CHECK(reg.summarize(id).version == 1);

  // Redo.
  REQUIRE(reg.restore_version(id, 2) == cnori::RestoreStatus::Restored);
  CHECK(reg.get(id) == v2);
  // Restoring the head is a no-op.
  REQUIRE(reg.restore_version(id, 2) == cnori::RestoreStatus::Restored);
  CHECK(reg.get(id) == v2);

  // Version numbers never repeat: undo to 1, then commit -> 3 (not 2, which is still retained).
  REQUIRE(reg.restore_version(id, 1) == cnori::RestoreStatus::Restored);
  uint64_t v3n = 0;
  REQUIRE(reg.commit(id, v1, moved(v1, -5.0f), &v3n) == cnori::CommitStatus::Committed);
  CHECK(v3n == 3);
  CHECK(reg.retained_versions(id) == std::vector<uint64_t>{1, 2});

  CHECK(reg.restore_version(id, 99) == cnori::RestoreStatus::NotRetained);
  CHECK(reg.restore_version(777, 1) == cnori::RestoreStatus::NotFound);
}

TEST_CASE("H-28: a job based on a version that was undone cannot commit over the undo", "[h28]") {
  cnori::CloudRegistry reg;
  const uint32_t id = reg.add(line_cloud(500));
  const auto v1 = reg.get(id);
  REQUIRE(reg.commit(id, v1, moved(v1, 1.0f)) == cnori::CommitStatus::Committed);
  const auto job_base = reg.get(id);  // a job starts from version 2
  REQUIRE(reg.restore_version(id, 1) == cnori::RestoreStatus::Restored);
  CHECK(reg.commit(id, job_base, moved(job_base, 1.0f)) == cnori::CommitStatus::Conflict);
  CHECK(reg.get(id) == v1);
}

TEST_CASE("H-28: retained versions are charged only for columns no head shares, and freed on release", "[h28]") {
  cnori::CloudRegistry reg;
  const size_t n = 100'000;
  const uint32_t id = reg.add(line_cloud(n));
  auto v1 = reg.get(id);
  std::weak_ptr<const cnori::PointCloud> weak_v1 = v1;

  // Adding a scalar field shares x / y / z with v1: v1 holds no bytes of its own.
  cnori::PointCloud next = *v1;
  next.add_scalar_field("s", n);
  REQUIRE(reg.commit(id, v1, std::move(next)) == cnori::CommitStatus::Committed);
  CHECK(reg.history_stats().versions == 1);
  CHECK(reg.history_stats().bytes == 0);

  // Moving the points: version 2 keeps its own x (n * 4 bytes); y, z and s are shared.
  auto v2 = reg.get(id);
  REQUIRE(reg.commit(id, v2, moved(v2, 3.0f)) == cnori::CommitStatus::Committed);
  CHECK(reg.history_stats().versions == 2);
  CHECK(reg.history_stats().bytes == n * sizeof(float));

  // Released versions are freed once nothing else holds them.
  REQUIRE(reg.release_versions(id, {1, 42}) == 1);
  CHECK(reg.retained_versions(id) == std::vector<uint64_t>{2});
  CHECK_FALSE(weak_v1.expired());  // this test still holds v1
  v1.reset();
  CHECK(weak_v1.expired());

  // Removing the cloud frees its retained versions too.
  std::weak_ptr<const cnori::PointCloud> weak_v2 = v2;
  v2.reset();
  CHECK_FALSE(weak_v2.expired());  // retained by the registry
  REQUIRE(reg.remove(id));
  CHECK(weak_v2.expired());
  CHECK(reg.history_stats().versions == 0);
}

TEST_CASE("H-28: retention stays within the RAM budget, oldest versions first", "[h28]") {
  BudgetLimitGuard guard;
  cnori::CloudRegistry reg;
  const size_t n = 50'000;  // 200 KB of x per version
  const uint32_t id = reg.add(line_cloud(n));
  const size_t per_version = n * sizeof(float);
  cnori::CacheBudget::global().set_limit(per_version * 5 + per_version / 2);  // room for 5

  for (int i = 0; i < 12; ++i) {
    const auto head = reg.get(id);
    REQUIRE(reg.commit(id, head, moved(head, 1.0f)) == cnori::CommitStatus::Committed);
  }
  const auto st = reg.history_stats();
  CHECK(st.bytes <= cnori::CacheBudget::global().limit());
  CHECK(st.evictions >= 6);
  // The newest versions survive; the oldest went first.
  const auto kept = reg.retained_versions(id);
  REQUIRE_FALSE(kept.empty());
  CHECK(kept.back() == 12);
  CHECK(kept.front() > 1);
  CHECK(reg.restore_version(id, 1) == cnori::RestoreStatus::NotRetained);
  // Every kept version still restores.
  for (uint64_t v : kept) CHECK(reg.restore_version(id, v) == cnori::RestoreStatus::Restored);
}

TEST_CASE("H-28: concurrent commits, undo / redo and releases keep the registry consistent", "[h28][stress]") {
  cnori::CloudRegistry reg;
  const uint32_t id = reg.add(line_cloud(20'000));
  std::atomic<bool> stop{false};
  std::atomic<int> commits{0}, restores{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 3; ++t) {
    threads.emplace_back([&] {
      while (!stop.load()) {
        const auto head = reg.get(id);
        if (reg.commit(id, head, moved(head, 0.5f)) == cnori::CommitStatus::Committed) commits.fetch_add(1);
      }
    });
  }
  threads.emplace_back([&] {
    std::mt19937 rng(99);
    while (!stop.load()) {
      const auto kept = reg.retained_versions(id);
      if (kept.empty()) continue;
      const uint64_t v = kept[rng() % kept.size()];
      const auto st = reg.restore_version(id, v);
      if (st == cnori::RestoreStatus::Restored) restores.fetch_add(1);
      if (kept.size() > 8) reg.release_versions(id, {kept.front()});
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  stop = true;
  for (auto& th : threads) th.join();
  CHECK(commits.load() > 0);
  CHECK(restores.load() > 0);
  // Every number appears once: the head is never also listed as retained.
  uint64_t head_version = 0;
  REQUIRE(reg.get(id, head_version));
  const auto kept = reg.retained_versions(id);
  CHECK(std::find(kept.begin(), kept.end(), head_version) == kept.end());
  // And every retained version still restores to a full cloud.
  for (uint64_t v : kept) {
    REQUIRE(reg.restore_version(id, v) == cnori::RestoreStatus::Restored);
    CHECK(reg.get(id)->size() == 20'000);
  }
}

namespace {

/// A budgeted cache holding `bytes` under one stamp, freed in one eviction.
struct FakeCache final : cnori::BudgetedCache {
  size_t bytes = 0;
  uint64_t stamp = 0;
  size_t cached_bytes() const override { return bytes; }
  uint64_t oldest_use() const override { return bytes ? stamp : std::numeric_limits<uint64_t>::max(); }
  size_t evict_oldest() override {
    const size_t b = bytes;
    bytes = 0;
    return b;
  }
};

/// Registers a cache with the global budget for one scope.
struct CacheRegistration {
  cnori::BudgetedCache* cache;
  explicit CacheRegistration(cnori::BudgetedCache* c) : cache(c) { cnori::CacheBudget::global().add(c); }
  ~CacheRegistration() { cnori::CacheBudget::global().remove(cache); }
};

/// A new version of `base` with one more scalar field (shares every existing column).
cnori::PointCloud with_field(const cnori::CloudVersionPtr& base, const std::string& name) {
  cnori::PointCloud next = *base;
  next.add_scalar_field(name, next.size());
  return next;
}

} // namespace

TEST_CASE("H-28 review: undo steps that free nothing are not evicted for another cache's bytes", "[h28]") {
  BudgetLimitGuard guard;
  cnori::CloudRegistry reg;
  const size_t n = 50'000;
  const size_t per_version = n * sizeof(float);

  // Cloud A: three scalar-field steps. Every retained version shares all its columns with the head.
  const uint32_t a = reg.add(line_cloud(n));
  for (int i = 0; i < 3; ++i) {
    const auto head = reg.get(a);
    REQUIRE(reg.commit(a, head, with_field(head, "f" + std::to_string(i))) == cnori::CommitStatus::Committed);
  }
  REQUIRE(reg.retained_versions(a).size() == 3);
  REQUIRE(reg.history_stats().bytes == 0);

  // Another cache, newer than A's steps, goes over the budget: it is the one evicted.
  FakeCache big;
  big.bytes = 8 * per_version;
  big.stamp = cnori::CacheBudget::global().tick();
  CacheRegistration reg_big(&big);
  cnori::CacheBudget::global().set_limit(per_version);
  CHECK(big.bytes == 0);
  CHECK(reg.retained_versions(a).size() == 3);

  // Inside the history itself: cloud B's transform step is newer than A's free steps, and only it
  // holds bytes. Going over the budget evicts B's step and keeps A's.
  cnori::CacheBudget::global().set_limit(per_version * 100);
  const uint32_t b = reg.add(line_cloud(n));
  const auto b1 = reg.get(b);
  REQUIRE(reg.commit(b, b1, moved(b1, 1.0f)) == cnori::CommitStatus::Committed);
  REQUIRE(reg.history_stats().bytes == per_version);
  cnori::CacheBudget::global().set_limit(per_version / 2);
  CHECK(reg.retained_versions(b).empty());
  CHECK(reg.retained_versions(a).size() == 3);
}

TEST_CASE("H-28 review: history bytes count each buffer once across clouds, and never one a head holds", "[h28]") {
  cnori::CloudRegistry reg;
  const size_t n = 40'000;
  const uint32_t a = reg.add(line_cloud(n));
  const auto a1 = reg.get(a);
  REQUIRE(reg.commit(a, a1, moved(a1, 2.0f)) == cnori::CommitStatus::Committed);
  CHECK(reg.history_stats().bytes == n * sizeof(float));  // A's old x

  // B is a copy-on-write clone of A's retained version: its head now holds that old x.
  cnori::PointCloud clone = *a1;
  const uint32_t b = reg.add(std::move(clone));
  CHECK(reg.history_stats().bytes == 0);

  // B moves its points too: A's and B's retained versions share the same old x, counted once.
  const auto b1 = reg.get(b);
  REQUIRE(reg.commit(b, b1, moved(b1, 3.0f)) == cnori::CommitStatus::Committed);
  CHECK(reg.history_stats().bytes == n * sizeof(float));
}
