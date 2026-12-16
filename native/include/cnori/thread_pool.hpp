#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace cnori {

/// Lock-free cooperative cancellation token shared across worker threads.
class CancellationToken {
public:
  CancellationToken() noexcept = default;

  void cancel() noexcept { cancelled_.store(true, std::memory_order_release); }
  bool is_cancelled() const noexcept { return cancelled_.load(std::memory_order_acquire); }
  void reset() noexcept { cancelled_.store(false, std::memory_order_release); }

private:
  std::atomic<bool> cancelled_{false};
};

using ProgressCallback = std::function<void(float progress01, const std::string& stage)>;

/// Thread-safe throttled progress emitter (limits callback frequency so UI stays at 60+ FPS).
class ProgressReporter {
public:
  explicit ProgressReporter(ProgressCallback cb = nullptr, double min_interval_sec = 0.03) noexcept
      : cb_(std::move(cb)), min_interval_sec_(min_interval_sec) {}

  void report(float progress01, const std::string& stage, bool force = false);

private:
  ProgressCallback cb_;
  double min_interval_sec_ = 0.03;
  std::mutex mtx_;
  double last_emit_sec_ = -1.0;
};

/// Reports `progress01` if a reporter is present (H-03b: every algorithm takes an optional one).
void report_progress(ProgressReporter* reporter, float progress01, const std::string& stage);

/// A reporter for a nested call (e.g. normals inside region growing): its 0..1 maps onto
/// [from, to] of `parent`. Unthrottled itself; the parent throttles. Inert when `parent` is null.
ProgressReporter sub_progress(ProgressReporter* parent, float from, float to);

/// One stage of a job's progress bar: `total` work units mapped onto [from, to] of the bar.
/// `add()` is thread-safe and cheap enough to call from `parallel_for` bodies at the same cadence
/// as cancellation polls (every few thousand points). Without a reporter it does nothing.
class StageProgress {
public:
  StageProgress(ProgressReporter* reporter, std::string stage, uint64_t total, float from = 0.0f, float to = 1.0f);

  StageProgress(const StageProgress&) = delete;
  StageProgress& operator=(const StageProgress&) = delete;

  /// Reports the start of the stage (`from`).
  void begin();
  /// Adds `units` of finished work (clamped to `total`) and reports the mapped fraction.
  void add(uint64_t units);
  /// Sets the finished work to `done` (single producer only, e.g. a sequential loop).
  void set(uint64_t done);
  /// Reports the end of the stage (`to`).
  void finish();

private:
  void emit(uint64_t done);

  ProgressReporter* reporter_;
  std::string stage_;
  uint64_t total_;
  float from_;
  float to_;
  std::atomic<uint64_t> done_{0};
};

/// Lightweight multi-threaded worker pool with parallel_for range chunking.
class ThreadPool {
public:
  explicit ThreadPool(uint32_t thread_count = 0);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  uint32_t thread_count() const noexcept { return static_cast<uint32_t>(workers_.size()); }

  /// Global shared compute pool (sized to hardware_concurrency).
  static ThreadPool& global();

  /// Submits a single task and returns a future.
  template <typename Fn>
  auto submit(Fn&& fn) -> std::future<decltype(fn())> {
    using Ret = decltype(fn());
    auto task = std::make_shared<std::packaged_task<Ret()>>(std::forward<Fn>(fn));
    std::future<Ret> fut = task->get_future();
    {
      std::lock_guard<std::mutex> lock(mtx_);
      queue_.emplace_back([task]() { (*task)(); });
    }
    cv_.notify_one();
    return fut;
  }

  /// H-26b: blocks per thread. More blocks than threads lets idle threads take over the rest of an
  /// uneven range (dynamic chunking) instead of waiting for the slowest fixed share.
  static constexpr size_t kBlocksPerThread = 8;

  /// The number of blocks `parallel_for(count, min_grain, ...)` splits into on this pool: block
  /// indices passed to its body are `< block_count(count, min_grain)`. Size per-block scratch
  /// with it (NOT with thread_count(): there are up to kBlocksPerThread blocks per thread).
  size_t block_count(size_t count, size_t min_grain) const noexcept;

  /// Splits [0, count) into `block_count(count, min_grain)` blocks of a whole multiple of
  /// `min_grain` items (the last may be shorter) and runs `body(begin, end, block_idx)` on them
  /// in parallel. `block_idx` (named worker_idx for history) is the block number, NOT a thread:
  /// block b covers the b-th range and runs exactly once, so per-block scratch indexed by it can
  /// be merged in order. Idle workers and the caller claim blocks one at a time (dynamic
  /// chunking); the caller never just waits, so a nested call from inside a worker cannot
  /// deadlock (H-26). If `cancel` is triggered mid-flight, unclaimed blocks are skipped. The
  /// first exception is rethrown.
  void parallel_for(
      size_t count,
      size_t min_grain,
      const std::function<void(size_t begin, size_t end, uint32_t worker_idx)>& body,
      const CancellationToken* cancel = nullptr);

  /// Like `parallel_for`, but every block is walked in sub-ranges of `step` items: before each
  /// sub-range the token is polled, after it `progress` advances. Use it for bodies that process a
  /// whole range at once (SIMD classify kernels), which otherwise could only be cancelled between
  /// blocks. `body` may run several times per `worker_idx`, so it must be a pure per-index
  /// function (no once-per-worker initialisation or overwrite of per-worker totals).
  void parallel_for_steps(
      size_t count,
      size_t min_grain,
      size_t step,
      const std::function<void(size_t begin, size_t end, uint32_t worker_idx)>& body,
      const CancellationToken* cancel,
      StageProgress* progress);

private:
  void worker_loop(uint32_t worker_idx);

  std::vector<std::thread> workers_;
  std::deque<std::function<void()>> queue_;
  std::mutex mtx_;
  std::condition_variable cv_;
  bool stopping_ = false;
};

} // namespace cnori
