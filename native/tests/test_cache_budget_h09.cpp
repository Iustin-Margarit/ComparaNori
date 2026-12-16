// H-09: one RAM budget for the engine's derived-data caches (shared KD-trees, packed octree tiles),
// evicting the least recently used entry across all of them.
#include <catch2/catch_test_macros.hpp>

#include "cnori/cache_budget.hpp"
#include "cnori/kdtree.hpp"
#include "cnori/octree.hpp"
#include "cnori/synthetic.hpp"

#include <atomic>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace {

/// A test cache of fixed-size entries stamped with the global clock.
class FakeCache final : public cnori::BudgetedCache {
public:
  explicit FakeCache(size_t entry_bytes) : entry_bytes_(entry_bytes) { cnori::CacheBudget::global().add(this); }
  ~FakeCache() override { cnori::CacheBudget::global().remove(this); }
  void put(int id) {
    {
      std::lock_guard<std::mutex> l(m_);
      entries_.push_back({id, cnori::CacheBudget::global().tick()});
    }
    cnori::CacheBudget::global().enforce();
  }
  std::vector<int> ids() const {
    std::lock_guard<std::mutex> l(m_);
    std::vector<int> out;
    for (const auto& e : entries_) out.push_back(e.id);
    return out;
  }
  size_t cached_bytes() const override {
    std::lock_guard<std::mutex> l(m_);
    return entries_.size() * entry_bytes_;
  }
  uint64_t oldest_use() const override {
    std::lock_guard<std::mutex> l(m_);
    return entries_.empty() ? UINT64_MAX : entries_.front().use;
  }
  size_t evict_oldest() override {
    std::lock_guard<std::mutex> l(m_);
    if (entries_.empty()) return 0;
    entries_.pop_front();
    return entry_bytes_;
  }

private:
  struct E {
    int id;
    uint64_t use;
  };
  size_t entry_bytes_;
  mutable std::mutex m_;
  std::deque<E> entries_;  // oldest first
};

/// Restores the default limit and leaves no KD-tree bytes behind.
struct BudgetScope {
  BudgetScope() { cnori::clear_kdtree_cache(); }
  ~BudgetScope() { cnori::CacheBudget::global().set_limit(cnori::CacheBudget::kDefaultLimit); }
};

cnori::PointCloud make_cloud(size_t n) {
  cnori::SyntheticSceneOptions o;
  o.point_count = n;
  o.seed = 5;
  return cnori::generate_synthetic_scene(o);
}

}  // namespace

TEST_CASE("H-09: the budget evicts the least recently used entry across caches", "[h09][cache]") {
  BudgetScope scope;
  auto& b = cnori::CacheBudget::global();
  b.set_limit(500);
  FakeCache a(100), c(100);
  a.put(1);
  c.put(2);
  a.put(3);
  c.put(4);
  a.put(5);  // 500: fits
  REQUIRE(a.ids() == std::vector<int>{1, 3, 5});
  REQUIRE(c.ids() == std::vector<int>{2, 4});
  const uint64_t ev0 = b.stats().evictions;
  c.put(6);  // 600: the globally oldest (a:1) goes, not c's own oldest
  REQUIRE(a.ids() == std::vector<int>{3, 5});
  REQUIRE(c.ids() == std::vector<int>{2, 4, 6});
  c.put(7);  // next oldest is c:2
  REQUIRE(c.ids() == std::vector<int>{4, 6, 7});
  REQUIRE(b.stats().evictions == ev0 + 2);
  REQUIRE(b.stats().used_bytes >= 500);  // (other caches may hold a few bytes of their own)

  // Lowering the limit evicts at once, oldest first.
  b.set_limit(200);
  REQUIRE(a.ids().empty());
  REQUIRE(c.ids() == std::vector<int>{6, 7});
  // Raising it evicts nothing.
  b.set_limit(10'000);
  REQUIRE(c.ids() == std::vector<int>{6, 7});
  // Limit 0 empties every cache.
  b.set_limit(0);
  REQUIRE(c.ids().empty());
  REQUIRE(b.stats().used_bytes == 0);
}

TEST_CASE("H-09: caches register for their lifetime", "[h09][cache]") {
  BudgetScope scope;
  const size_t before = cnori::CacheBudget::global().stats().caches;
  {
    FakeCache a(1);
    const auto built = cnori::build_morton_octree(make_cloud(10'000));
    REQUIRE(built.ok);
    REQUIRE(cnori::CacheBudget::global().stats().caches == before + 2);
  }
  REQUIRE(cnori::CacheBudget::global().stats().caches == before);
}

TEST_CASE("H-09: cached tile fetches are exact, counted and evictable", "[h09][cache][octree]") {
  BudgetScope scope;
  auto& b = cnori::CacheBudget::global();
  const auto built = cnori::build_morton_octree(make_cloud(300'000), {4096, 1024, 10});
  REQUIRE(built.ok);
  const auto& t = *built.octree;
  const size_t base = b.stats().used_bytes;

  std::vector<cnori::GpuPoint20> ref, got;
  size_t tile_bytes = 0;
  for (int pass = 0; pass < 2; ++pass) {  // pass 0 fills the cache, pass 1 is served from it
    for (uint32_t n = 0; n < t.nodes.size(); ++n) {
      const uint32_t cnt = t.node_point_count(n);
      ref.resize(cnt);
      got.assign(cnt, cnori::GpuPoint20{-1, -1, -1, 0, -1});
      REQUIRE(t.copy_node_points(n, ref.data()) == cnt);
      REQUIRE(t.copy_node_points(n, got.data(), true) == cnt);
      if (cnt) REQUIRE(std::memcmp(ref.data(), got.data(), cnt * sizeof(cnori::GpuPoint20)) == 0);
      if (pass == 0) tile_bytes += size_t{cnt} * sizeof(cnori::GpuPoint20);
    }
    REQUIRE(b.stats().used_bytes == base + tile_bytes);
  }
  REQUIRE(tile_bytes == 300'000 * sizeof(cnori::GpuPoint20));

  // Squeeze the budget: tiles are evicted, and fetches stay exact (re-packed on a miss).
  b.set_limit(tile_bytes / 4);
  REQUIRE(b.stats().used_bytes <= tile_bytes / 4);
  for (uint32_t n = 0; n < t.nodes.size(); ++n) {
    const uint32_t cnt = t.node_point_count(n);
    ref.resize(cnt);
    got.resize(cnt);
    t.copy_node_points(n, ref.data());
    t.copy_node_points(n, got.data(), true);
    b.enforce();
    if (cnt) REQUIRE(std::memcmp(ref.data(), got.data(), cnt * sizeof(cnori::GpuPoint20)) == 0);
    REQUIRE(b.stats().used_bytes <= tile_bytes / 4);
  }
}

TEST_CASE("H-09: shared KD-trees count against the budget and outlive their eviction", "[h09][cache][kdtree]") {
  BudgetScope scope;
  auto& b = cnori::CacheBudget::global();
  auto cloud = make_cloud(50'000);
  cloud.freeze();
  auto t1 = cnori::shared_kdtree(cloud);
  REQUIRE(cnori::kdtree_cache_stats().entries == 1);
  const size_t kd_bytes = cnori::kdtree_cache_stats().bytes;
  REQUIRE(kd_bytes > 0);
  REQUIRE(b.stats().used_bytes >= kd_bytes);
  b.set_limit(kd_bytes - 1);
  REQUIRE(cnori::kdtree_cache_stats().entries == 0);
  // The caller's tree is still alive and usable; the next request rebuilds.
  uint32_t idx[4];
  float d2[4];
  const auto& cc = cloud;  // const access: a mutable operator[] would un-freeze the column
  REQUIRE(t1->knn_search(cc.x[0], cc.y[0], cc.z[0], 4, idx, d2) == 4);
  b.set_limit(cnori::CacheBudget::kDefaultLimit);
  auto t2 = cnori::shared_kdtree(cloud);
  REQUIRE(t2 != t1);
  REQUIRE(cnori::kdtree_cache_stats().entries == 1);
}

TEST_CASE("H-09: concurrent cached fetches, evictions, limit changes and octree teardown", "[h09][cache][stress]") {
  BudgetScope scope;
  auto& b = cnori::CacheBudget::global();
  const auto cloud = make_cloud(200'000);
  auto t1 = cnori::build_morton_octree(cloud, {2048, 512, 10}).octree;
  REQUIRE(t1);
  // Reference tiles.
  std::vector<std::vector<cnori::GpuPoint20>> ref(t1->nodes.size());
  for (uint32_t n = 0; n < t1->nodes.size(); ++n) {
    ref[n].resize(t1->node_point_count(n));
    t1->copy_node_points(n, ref[n].data());
  }
  b.set_limit(200'000 * sizeof(cnori::GpuPoint20) / 3);

  std::atomic<int> mismatches{0};
  std::vector<std::thread> threads;
  for (int w = 0; w < 4; ++w) {
    threads.emplace_back([&, w] {
      std::vector<cnori::GpuPoint20> buf;
      for (int round = 0; round < 6; ++round) {
        for (uint32_t k = 0; k < t1->nodes.size(); ++k) {
          const uint32_t n = static_cast<uint32_t>((k * 7 + static_cast<uint32_t>(w) * 13) % t1->nodes.size());
          const uint32_t cnt = t1->node_point_count(n);
          buf.resize(cnt);
          if (t1->copy_node_points(n, buf.data(), true) != cnt ||
              (cnt && std::memcmp(buf.data(), ref[n].data(), cnt * sizeof(cnori::GpuPoint20)) != 0)) {
            mismatches.fetch_add(1);
          }
          if (k % 8 == 0) b.enforce();
        }
      }
    });
  }
  // Octrees that come and go while the others fetch (register / unregister under load).
  threads.emplace_back([&] {
    for (int i = 0; i < 6; ++i) {
      auto t2 = cnori::build_morton_octree(make_cloud(20'000)).octree;
      std::vector<cnori::GpuPoint20> buf;
      for (uint32_t n = 0; n < t2->nodes.size(); ++n) {
        buf.resize(t2->node_point_count(n));
        t2->copy_node_points(n, buf.data(), true);
      }
      b.enforce();
    }
  });
  threads.emplace_back([&] {
    for (int i = 0; i < 40; ++i) b.set_limit((i % 2) ? 1'000'000 : 50'000);
  });
  for (auto& th : threads) th.join();
  REQUIRE(mismatches.load() == 0);
  b.set_limit(50'000);
  REQUIRE(b.stats().used_bytes <= 50'000);
}
