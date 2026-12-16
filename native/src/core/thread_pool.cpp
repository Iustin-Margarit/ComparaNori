#include "cnori/thread_pool.hpp"
#include "cnori/platform.hpp"

#include <algorithm>
#include <exception>
#include <memory>

namespace cnori {

void ProgressReporter::report(float progress01, const std::string& stage, bool force) {
  if (!cb_) return;
  const float clamped = std::clamp(progress01, 0.0f, 1.0f);
  const double now = now_seconds();
  std::lock_guard<std::mutex> lock(mtx_);
  if (!force && last_emit_sec_ >= 0.0 && (now - last_emit_sec_) < min_interval_sec_ && clamped < 1.0f) {
    return;
  }
  last_emit_sec_ = now;
  cb_(clamped, stage);
}

void report_progress(ProgressReporter* reporter, float progress01, const std::string& stage) {
  if (reporter) reporter->report(progress01, stage);
}

ProgressReporter sub_progress(ProgressReporter* parent, float from, float to) {
  if (!parent) return ProgressReporter(nullptr);
  return ProgressReporter(
      [parent, from, to](float p, const std::string& stage) { parent->report(from + p * (to - from), stage); },
      0.0);
}

StageProgress::StageProgress(ProgressReporter* reporter, std::string stage, uint64_t total, float from, float to)
    : reporter_(reporter), stage_(std::move(stage)), total_(total), from_(from), to_(to) {}

void StageProgress::begin() {
  if (reporter_) reporter_->report(from_, stage_);
}

void StageProgress::add(uint64_t units) {
  if (!reporter_) return;
  emit(done_.fetch_add(units, std::memory_order_relaxed) + units);
}

void StageProgress::set(uint64_t done) {
  if (!reporter_) return;
  done_.store(done, std::memory_order_relaxed);
  emit(done);
}

void StageProgress::finish() {
  if (reporter_) reporter_->report(to_, stage_);
}

void StageProgress::emit(uint64_t done) {
  const double frac = total_ == 0 ? 1.0 : std::min(1.0, static_cast<double>(done) / static_cast<double>(total_));
  reporter_->report(from_ + static_cast<float>(frac) * (to_ - from_), stage_);
}

ThreadPool::ThreadPool(uint32_t thread_count) {
  uint32_t n = thread_count;
  if (n == 0) {
    n = std::thread::hardware_concurrency();
    if (n == 0) n = 2;
  }
  workers_.reserve(n);
  for (uint32_t i = 0; i < n; ++i) {
    workers_.emplace_back([this, i]() { worker_loop(i); });
  }
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mtx_);
    stopping_ = true;
  }
  cv_.notify_all();
  for (auto& t : workers_) {
    if (t.joinable()) t.join();
  }
}

ThreadPool& ThreadPool::global() {
  static ThreadPool pool(0);
  return pool;
}

void ThreadPool::worker_loop(uint32_t /*worker_idx*/) {
  while (true) {
    std::function<void()> job;
    {
      std::unique_lock<std::mutex> lock(mtx_);
      cv_.wait(lock, [this]() { return stopping_ || !queue_.empty(); });
      if (stopping_ && queue_.empty()) return;
      job = std::move(queue_.front());
      queue_.pop_front();
    }
    job();
  }
}

namespace {

/// Shared state of one parallel_for call. Blocks are claimed through `next`; whoever claims a
/// block runs it. The caller claims blocks too, so the call finishes even if no worker is free
/// (H-26: nested parallel_for from a worker used to block on futures that only other, equally
/// blocked, workers could run). A helper task that starts after every block was claimed only
/// touches this state, never `body`, so the caller may return as soon as `done == blocks`.
struct ForState {
  std::atomic<size_t> next{0};
  size_t blocks = 0;
  size_t chunk = 0;
  size_t count = 0;
  const std::function<void(size_t, size_t, uint32_t)>* body = nullptr;
  const CancellationToken* cancel = nullptr;
  std::mutex mtx;
  std::condition_variable cv;
  size_t done = 0;
  std::exception_ptr error;
};

void run_blocks(ForState& st) {
  for (;;) {
    const size_t blk = st.next.fetch_add(1, std::memory_order_relaxed);
    if (blk >= st.blocks) return;
    if (!st.cancel || !st.cancel->is_cancelled()) {
      try {
        const size_t begin = blk * st.chunk;
        (*st.body)(begin, std::min(begin + st.chunk, st.count), static_cast<uint32_t>(blk));
      } catch (...) {
        std::lock_guard<std::mutex> lock(st.mtx);
        if (!st.error) st.error = std::current_exception();
      }
    }
    std::lock_guard<std::mutex> lock(st.mtx);
    if (++st.done == st.blocks) st.cv.notify_all();
  }
}

struct BlockPlan {
  size_t blocks = 0;
  size_t chunk = 0;
};

/// One block when the range is at most one grain or the pool has one thread; otherwise up to
/// kBlocksPerThread blocks per thread, each a whole number of grains (grain-aligned starts).
BlockPlan plan_blocks(size_t count, size_t min_grain, size_t threads) noexcept {
  if (count == 0) return {0, 0};
  const size_t grain = std::max<size_t>(1, min_grain);
  if (count <= grain || threads <= 1) return {1, count};
  const size_t grains = (count + grain - 1) / grain;
  const size_t want = std::min(grains, threads * ThreadPool::kBlocksPerThread);
  if (want <= 1) return {1, count};
  const size_t grains_per_block = (grains + want - 1) / want;
  const size_t chunk = grains_per_block * grain;
  return {(count + chunk - 1) / chunk, chunk};
}

}  // namespace

size_t ThreadPool::block_count(size_t count, size_t min_grain) const noexcept {
  return plan_blocks(count, min_grain, thread_count()).blocks;
}

void ThreadPool::parallel_for(
    size_t count,
    size_t min_grain,
    const std::function<void(size_t begin, size_t end, uint32_t worker_idx)>& body,
    const CancellationToken* cancel) {
  if (count == 0) return;
  if (cancel && cancel->is_cancelled()) return;

  const BlockPlan plan = plan_blocks(count, min_grain, thread_count());
  if (plan.blocks <= 1) {
    body(0, count, 0);
    return;
  }

  // `worker_idx` is the block index: block b covers [b * chunk, ...) and runs exactly once, so
  // callers may keep per-block scratch indexed by it (< block_count()) and merge in order.
  auto st = std::make_shared<ForState>();
  st->chunk = plan.chunk;
  st->blocks = plan.blocks;
  st->count = count;
  st->body = &body;
  st->cancel = cancel;

  // One helper per thread at most (each loops claiming blocks); more would only be no-ops.
  const size_t helpers = std::min<size_t>(st->blocks - 1, thread_count());
  {
    std::lock_guard<std::mutex> lock(mtx_);
    for (size_t t = 0; t < helpers; ++t) queue_.emplace_back([st]() { run_blocks(*st); });
  }
  if (helpers > 1) cv_.notify_all();
  else cv_.notify_one();

  run_blocks(*st);  // the caller works too, and finishes alone if every worker is busy
  std::unique_lock<std::mutex> lock(st->mtx);
  st->cv.wait(lock, [&] { return st->done == st->blocks; });
  if (st->error) std::rethrow_exception(st->error);
}

void ThreadPool::parallel_for_steps(
    size_t count,
    size_t min_grain,
    size_t step,
    const std::function<void(size_t begin, size_t end, uint32_t worker_idx)>& body,
    const CancellationToken* cancel,
    StageProgress* progress) {
  const size_t s = std::max<size_t>(1, step);
  parallel_for(
      count,
      min_grain,
      [&](size_t b, size_t e, uint32_t w) {
        for (size_t sb = b; sb < e; sb += s) {
          if (cancel && cancel->is_cancelled()) return;
          const size_t se = std::min(e, sb + s);
          body(sb, se, w);
          if (progress) progress->add(se - sb);
        }
      },
      cancel);
}

} // namespace cnori
