// BL-067: LAZ batches decode in whole waves of chunks.
//
// The batch reader decodes one LAZ chunk per task. A 1M-point batch of 50k-point chunks is 20
// chunks; on 12 threads that is a full wave and a second one with 4 threads idle, at every batch.
// The reader now takes a whole multiple of the pool's thread count when more than one wave fits.

#include <catch2/catch_test_macros.hpp>

#include "cnori/io.hpp"
#include "cnori/point_batch_reader.hpp"
#include "cnori/synthetic.hpp"
#include "cnori/thread_pool.hpp"

#include <filesystem>
#include <random>
#include <string>

namespace fs = std::filesystem;

TEST_CASE("BL-067: laz_batch_chunks rounds down to whole waves", "[bl067]") {
  CHECK(cnori::laz_batch_chunks(20, 12) == 12);
  CHECK(cnori::laz_batch_chunks(24, 12) == 24);
  CHECK(cnori::laz_batch_chunks(25, 12) == 24);
  CHECK(cnori::laz_batch_chunks(12, 12) == 12);
  CHECK(cnori::laz_batch_chunks(7, 12) == 7);    // less than one wave: take what fits
  CHECK(cnori::laz_batch_chunks(1, 12) == 1);
  CHECK(cnori::laz_batch_chunks(20, 1) == 20);   // one thread: no rounding
  CHECK(cnori::laz_batch_chunks(20, 0) == 20);
  CHECK(cnori::laz_batch_chunks(0, 12) == 0);
}

TEST_CASE("BL-067: a LAZ batch pass takes whole waves and still reads every point", "[bl067]") {
  std::random_device rd;
  const fs::path dir = fs::temp_directory_path() / ("cnori-bl067-" + std::to_string(rd()));
  fs::create_directories(dir);
  const std::string laz = (dir / "s.laz").string();
  cnori::SyntheticSceneOptions so;
  so.point_count = 2'000'000;  // 40 chunks of 50k
  const cnori::PointCloud c = cnori::generate_synthetic_scene(so);
  std::string err;
  REQUIRE(cnori::save_las_laz(c, laz, true, &err));

  const size_t threads = cnori::ThreadPool::global().thread_count();
  const size_t chunk = 50'000;
  const size_t max_points = 1'000'000;  // 20 chunks fit
  const size_t want_first = cnori::laz_batch_chunks(max_points / chunk, threads) * chunk;

  auto rdr = cnori::open_point_batch_reader(laz, {}, &err);
  REQUIRE(rdr);
  if (rdr->rgb_pending()) REQUIRE(rdr->resolve_rgb_depth(nullptr));
  rdr->rewind();
  cnori::PointBatch b;
  uint64_t total = 0;
  size_t batches = 0;
  while (rdr->next(b, max_points, nullptr)) {
    if (batches == 0) CHECK(b.record_count == want_first);
    CHECK(b.record_count <= max_points);
    CHECK(b.first_record == total);
    total += b.record_count;
    ++batches;
  }
  CHECK(rdr->error().empty());
  CHECK(total == c.size());
  std::error_code ec;
  fs::remove_all(dir, ec);
}
