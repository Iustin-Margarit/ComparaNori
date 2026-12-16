#include "cnori/cache_budget.hpp"

#include <algorithm>
#include <limits>

namespace cnori {

CacheBudget& CacheBudget::global() {
  // Never destroyed: caches owned by other statics (the cloud registry's octrees) unregister
  // during exit, whatever the static destruction order.
  static CacheBudget* const b = new CacheBudget();
  return *b;
}

void CacheBudget::set_limit(size_t bytes) {
  limit_.store(bytes, std::memory_order_relaxed);
  enforce();
}

void CacheBudget::add(BudgetedCache* cache) {
  std::lock_guard<std::mutex> lock(mtx_);
  caches_.push_back(cache);
}

void CacheBudget::remove(BudgetedCache* cache) {
  // Waits for a running eviction pass, which may be calling into `cache`.
  std::lock_guard<std::mutex> pass(enforce_mtx_);
  std::lock_guard<std::mutex> lock(mtx_);
  caches_.erase(std::remove(caches_.begin(), caches_.end(), cache), caches_.end());
}

void CacheBudget::enforce() {
  std::lock_guard<std::mutex> pass(enforce_mtx_);
  std::vector<BudgetedCache*> caches;
  {
    std::lock_guard<std::mutex> lock(mtx_);
    caches = caches_;
  }
  const size_t limit = limit_.load(std::memory_order_relaxed);
  std::vector<size_t> bytes(caches.size());
  for (;;) {
    size_t total = 0;
    for (size_t i = 0; i < caches.size(); ++i) total += (bytes[i] = caches[i]->cached_bytes());
    if (total <= limit) return;  // the common case: no stamps needed
    BudgetedCache* victim = nullptr;
    uint64_t victim_use = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < caches.size(); ++i) {
      // A cache holding nothing cannot free anything: never let its old stamp pick it (review F-04).
      if (bytes[i] == 0) continue;
      const uint64_t u = caches[i]->oldest_use();
      if (u < victim_use) {
        victim_use = u;
        victim = caches[i];
      }
    }
    if (!victim) return;
    if (victim->evict_oldest() == 0) return;  // nothing evictable: give up rather than spin
    evictions_.fetch_add(1, std::memory_order_relaxed);
  }
}

CacheBudgetStats CacheBudget::stats() const {
  CacheBudgetStats s;
  s.limit_bytes = limit_.load(std::memory_order_relaxed);
  s.evictions = evictions_.load(std::memory_order_relaxed);
  // The pass lock first: a cache cannot unregister (and be destroyed) while we read it.
  std::lock_guard<std::mutex> pass(enforce_mtx_);
  std::lock_guard<std::mutex> lock(mtx_);
  s.caches = caches_.size();
  for (BudgetedCache* c : caches_) s.used_bytes += c->cached_bytes();
  return s;
}

}  // namespace cnori
