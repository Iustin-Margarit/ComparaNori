#pragma once
// H-09: one RAM budget for every derived-data cache in the engine (shared KD-trees, packed octree
// tiles). Caches register themselves; when their combined size exceeds the budget, the least
// recently used entry across all of them is evicted until the total fits. Evicting only drops the
// cache's reference: a tree or tile still in use by a running operation stays alive until that
// operation lets go, and is rebuilt on its next miss.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace cnori {

/// A cache under the global budget. All methods are called WITHOUT the budget's lock held, and
/// each must take the cache's own lock.
class BudgetedCache {
public:
  virtual ~BudgetedCache() = default;
  /// Bytes the cache holds right now.
  virtual size_t cached_bytes() const = 0;
  /// The budget clock value of the least recently used entry, or UINT64_MAX when empty.
  virtual uint64_t oldest_use() const = 0;
  /// Drops the least recently used entry; returns the bytes released (0 if nothing was dropped).
  virtual size_t evict_oldest() = 0;
};

struct CacheBudgetStats {
  size_t limit_bytes = 0;
  size_t used_bytes = 0;
  uint64_t evictions = 0;
  size_t caches = 0;
};

class CacheBudget {
public:
  /// 1 GiB until the host sets one (the old fixed KD-tree cache cap).
  static constexpr size_t kDefaultLimit = size_t{1} << 30;

  static CacheBudget& global();

  /// Sets the limit and evicts down to it.
  void set_limit(size_t bytes);
  size_t limit() const noexcept { return limit_.load(std::memory_order_relaxed); }

  /// A monotonically increasing "last used" stamp for cache entries.
  uint64_t tick() noexcept { return clock_.fetch_add(1, std::memory_order_relaxed) + 1; }

  void add(BudgetedCache* cache);
  void remove(BudgetedCache* cache);

  /// Evicts least-recently-used entries across all caches until the total fits the limit.
  /// Call after inserting into a cache, without holding that cache's lock.
  void enforce();

  CacheBudgetStats stats() const;

private:
  CacheBudget() = default;

  std::atomic<size_t> limit_{kDefaultLimit};
  std::atomic<uint64_t> clock_{0};
  std::atomic<uint64_t> evictions_{0};
  mutable std::mutex mtx_;      // guards caches_
  mutable std::mutex enforce_mtx_;  // one eviction pass at a time; held while calling into caches
  std::vector<BudgetedCache*> caches_;
};

}  // namespace cnori
