// H-26: parallel_for from inside a worker (nested, up to three levels, with every worker busy)
// completes; block indices keep their contract; exceptions and cancellation still work.
#include <catch2/catch_test_macros.hpp>

#include "cnori/synthetic.hpp"
#include "cnori/thread_pool.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <map>
#include <mutex>
#include <thread>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

/// Fails loudly instead of hanging the test run when `fut` deadlocks.
template <typename T>
void require_ready(std::future<T>& fut, int seconds) {
  if (fut.wait_for(std::chrono::seconds(seconds)) != std::future_status::ready) {
    std::fprintf(stderr, "H-26: parallel_for deadlocked (no progress in %d s)\n", seconds);
    std::fflush(stderr);
    std::_Exit(3);  // the deadlocked threads cannot be joined
  }
}

}  // namespace

TEST_CASE("H-26: nested parallel_for from busy workers completes", "[h26][threadpool]") {
  cnori::ThreadPool pool(4);
  std::atomic<uint64_t> sum{0};
  // The outer call itself runs on a worker, and each of its blocks nests two more levels, so at
  // some point every worker is inside a parallel_for waiting for its blocks.
  for (int round = 0; round < 20; ++round) {
    auto fut = pool.submit([&] {
      pool.parallel_for(4, 1, [&](size_t b0, size_t e0, uint32_t) {
        for (size_t i = b0; i < e0; ++i) {
          pool.parallel_for(8, 1, [&](size_t b1, size_t e1, uint32_t) {
            for (size_t j = b1; j < e1; ++j) {
              pool.parallel_for(100, 1, [&](size_t b2, size_t e2, uint32_t) {
                uint64_t local = 0;
                for (size_t k = b2; k < e2; ++k) local += k;
                sum.fetch_add(local, std::memory_order_relaxed);
              });
            }
          });
        }
      });
    });
    require_ready(fut, 30);
    fut.get();
  }
  REQUIRE(sum.load() == 20ull * 4 * 8 * (99 * 100 / 2));
}

TEST_CASE("H-26: concurrent outer calls from several threads with nesting complete", "[h26][threadpool]") {
  cnori::ThreadPool pool(3);
  std::atomic<uint64_t> hits{0};
  std::vector<std::future<void>> outer;
  for (int t = 0; t < 6; ++t) {
    outer.push_back(std::async(std::launch::async, [&] {
      pool.parallel_for(64, 1, [&](size_t b, size_t e, uint32_t) {
        for (size_t i = b; i < e; ++i) {
          pool.parallel_for(16, 1, [&](size_t b2, size_t e2, uint32_t) { hits.fetch_add(e2 - b2); });
        }
      });
    }));
  }
  for (auto& f : outer) {
    require_ready(f, 30);
    f.get();
  }
  REQUIRE(hits.load() == 6ull * 64 * 16);
}

TEST_CASE("H-26: block indices are unique, ordered and below block_count", "[h26][threadpool]") {
  cnori::ThreadPool pool(6);
  for (const size_t grain : {size_t{1}, size_t{7}, size_t{4096}}) {
    for (const size_t n : {size_t{1}, size_t{5}, size_t{6}, size_t{7}, size_t{13}, size_t{1000}, size_t{100'003}}) {
      const size_t blocks = pool.block_count(n, grain);
      std::vector<std::atomic<int>> calls(blocks);
      std::vector<size_t> begins(blocks, SIZE_MAX), ends(blocks, 0);
      std::vector<int> covered(n, 0);
      std::atomic<bool> idx_ok{true};
      pool.parallel_for(n, grain, [&](size_t b, size_t e, uint32_t w) {
        if (w >= blocks) {  // no Catch2 assertions off the test thread
          idx_ok = false;
          return;
        }
        calls[w].fetch_add(1);
        begins[w] = b;
        ends[w] = e;
        for (size_t i = b; i < e; ++i) covered[i] += 1;
      });
      INFO("n=" << n << " grain=" << grain << " blocks=" << blocks);
      REQUIRE(idx_ok.load());
      REQUIRE(blocks >= 1);
      REQUIRE(blocks <= std::max<size_t>(1, pool.thread_count() * cnori::ThreadPool::kBlocksPerThread));
      for (size_t i = 0; i < n; ++i) REQUIRE(covered[i] == 1);
      // Every block runs once; block w covers the w-th range; ranges tile [0, n); every block but
      // the last is a whole number of grains.
      size_t expect = 0;
      for (size_t w = 0; w < blocks; ++w) {
        REQUIRE(calls[w].load() == 1);
        REQUIRE(begins[w] == expect);
        if (w + 1 < blocks) REQUIRE((ends[w] - begins[w]) % grain == 0);
        expect = ends[w];
      }
      REQUIRE(expect == n);
    }
  }
  // H-26b: ranges of many grains get more blocks than threads (dynamic chunking).
  REQUIRE(pool.block_count(100'003, 1) == 6 * cnori::ThreadPool::kBlocksPerThread);
  REQUIRE(pool.block_count(10 * 4096, 4096) == 10);
  REQUIRE(pool.block_count(4096, 4096) == 1);
  REQUIRE(pool.block_count(0, 1) == 0);
  cnori::ThreadPool single(1);
  REQUIRE(single.block_count(100'003, 1) == 1);
}

TEST_CASE("H-26b: a slow block does not hold back the rest of the range", "[h26][threadpool]") {
  // 4 workers + the caller over 64 items. Item 0 is slow: it waits until every item outside its
  // own block is done (a condition, not a fixed sleep: under Intel SDE helper threads can take
  // longer than any fixed delay to start). Block 0 is the first block claimed, so the thread that
  // runs item 0 has run nothing before it. With one fixed block per thread (the old split: 16
  // items each) that thread then also runs its other 15 items; with dynamic chunking its block is
  // small and the other threads take the rest.
  cnori::ThreadPool pool(4);
  std::mutex mtx;
  std::map<std::thread::id, size_t> items;
  std::thread::id slow;
  std::atomic<size_t> done{0};
  pool.parallel_for(64, 1, [&](size_t b, size_t e, uint32_t) {
    for (size_t i = b; i < e; ++i) {
      if (i == 0) {
        const size_t others = 64 - (e - b);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (done.load() < others && std::chrono::steady_clock::now() < deadline) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      {
        std::lock_guard<std::mutex> lock(mtx);
        ++items[std::this_thread::get_id()];
        if (i == 0) slow = std::this_thread::get_id();
      }
      if (i != 0) done.fetch_add(1);
    }
  });
  size_t total = 0;
  for (const auto& [id, cnt] : items) total += cnt;
  REQUIRE(total == 64);
  INFO("items run by the thread that ran the slow item: " << items[slow]);
  REQUIRE(items[slow] <= 8);
}

TEST_CASE("H-26: exceptions propagate and cancellation skips unclaimed blocks", "[h26][threadpool]") {
  cnori::ThreadPool pool(4);
  REQUIRE_THROWS_AS(pool.parallel_for(400, 1,
                                      [&](size_t b, size_t, uint32_t) {
                                        if (b >= 200) throw std::runtime_error("boom");
                                      }),
                    std::runtime_error);

  cnori::CancellationToken tok;
  std::atomic<int> ran{0};
  pool.parallel_for(
      4000, 1,
      [&](size_t, size_t, uint32_t) {
        ran.fetch_add(1);
        tok.cancel();
      },
      &tok);
  REQUIRE(ran.load() >= 1);
  // At most one block per participant (workers + caller) starts before the cancel is seen.
  REQUIRE(ran.load() <= static_cast<int>(pool.thread_count()) + 1);
  REQUIRE(static_cast<size_t>(ran.load()) < pool.block_count(4000, 1));
  // The pool is still usable afterwards.
  std::atomic<uint64_t> s{0};
  pool.parallel_for(1000, 1, [&](size_t b, size_t e, uint32_t) { s.fetch_add(e - b); });
  REQUIRE(s.load() == 1000);
}

TEST_CASE("H-26b: the synthetic scene does not depend on how parallel_for splits it", "[h26][synthetic]") {
  // Different n -> different block layouts (on 12 threads: 4 one-grain blocks for 200k, 96 blocks
  // of two 65,536-point grains for 8M); the shared prefix must be identical. The old generator
  // seeded each block by its start and block index, so this failed.
  cnori::SyntheticSceneOptions a;
  a.point_count = 200'000;
  a.include_rgb = true;
  cnori::SyntheticSceneOptions b = a;
  b.point_count = 8'000'000;
  REQUIRE((cnori::ThreadPool::global().thread_count() == 1 ||
           cnori::ThreadPool::global().block_count(b.point_count, 65536) <
               (b.point_count + 65535) / 65536));  // really a different split
  const auto ca = cnori::generate_synthetic_scene(a);
  const auto cb = cnori::generate_synthetic_scene(b);
  REQUIRE(ca.size() == a.point_count);
  size_t diff = 0;
  for (size_t i = 0; i < a.point_count; ++i) {
    diff += ca.x[i] != cb.x[i] || ca.y[i] != cb.y[i] || ca.z[i] != cb.z[i] || ca.r[i] != cb.r[i];
  }
  REQUIRE(diff == 0);
}
