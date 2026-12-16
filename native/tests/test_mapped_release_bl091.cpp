// BL-091: streaming passes over a mapped file do not keep the pages they have read resident.
//
// The 9.2 stress runs (500M / 1B points) kept the engine's commit inside its RAM budget, but its
// working set grew to 9-11 GB: the LAS batch reader maps the whole source and every pass (bounds,
// histogram, spill) touched every page, as did the ingest's CRC pass and the deferred `.cnori`
// verification. Available system RAM fell to 20 MB. Each streaming reader now hands the pages it
// has decoded back (`MappedFile::release_pages`: Windows moves them to the standby list, POSIX
// drops them), and the bulk CRC / verify passes do the same per block.
//
// The checks compare the process working set before and after a full pass with a bound well
// under the file's size; without the release each pass grows it by about the whole file.

#include <catch2/catch_test_macros.hpp>

#include "cnori/cnori_store.hpp"
#include "cnori/file_io.hpp"
#include "cnori/io.hpp"
#include "cnori/platform.hpp"
#include "cnori/point_batch_reader.hpp"
#include "cnori/synthetic.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr uint64_t kMiB = uint64_t{1} << 20;

struct TempDir {
  TempDir() {
    std::random_device rd;
    path = fs::temp_directory_path() / ("cnori-bl091-" + std::to_string(rd()));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  std::string file(const std::string& name) const { return cnori::path_to_utf8(path / name); }
  fs::path path;
};

uint64_t file_size(const std::string& p) { return static_cast<uint64_t>(fs::file_size(cnori::utf8_path(p))); }

uint64_t checksum(const uint8_t* p, size_t n) {
  uint64_t s = 0;
  for (size_t i = 0; i < n; i += 64) s = s * 31 + p[i];
  return s;
}

/// Working-set growth over a full batch pass, measured from after the first batch (so the batch
/// buffers the heap keeps are already counted), sampled after every batch.
uint64_t batch_pass_growth(const std::string& path, size_t batch_points) {
  std::string err;
  auto rd = cnori::open_point_batch_reader(path, {}, &err);
  INFO(err);
  REQUIRE(rd);
  if (rd->rgb_pending()) REQUIRE(rd->resolve_rgb_depth(nullptr));
  rd->rewind();
  cnori::PointBatch b;
  REQUIRE(rd->next(b, batch_points, nullptr));
  const uint64_t base = cnori::get_process_rss_bytes();
  uint64_t peak = base;
  uint64_t points = b.record_count;
  while (rd->next(b, batch_points, nullptr)) {
    points += b.record_count;
    peak = std::max(peak, cnori::get_process_rss_bytes());
  }
  INFO(rd->error());
  REQUIRE(rd->error().empty());
  CHECK(points == rd->record_count(0));
  return peak - base;
}

cnori::PointCloud scene(size_t n) {
  cnori::SyntheticSceneOptions o;
  o.point_count = n;
  o.seed = 91;
  return cnori::generate_synthetic_scene(o);
}

}  // namespace

TEST_CASE("BL-091: release_pages takes a mapped range out of the working set, and it stays readable", "[bl091]") {
  TempDir dir;
  const std::string p = dir.file("blob.bin");
  const size_t n = 64 * kMiB;
  {
    std::vector<uint8_t> buf(n);
    for (size_t i = 0; i < n; ++i) buf[i] = static_cast<uint8_t>((i * 2654435761u) >> 13);
    std::ofstream f(cnori::utf8_path(p), std::ios::binary);
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n));
  }
  cnori::MappedFile mf;
  REQUIRE(mf.open(p));
  const uint64_t before = cnori::get_process_rss_bytes();
  const uint64_t sum = checksum(mf.data(), mf.size());  // touch every page
  const uint64_t touched = cnori::get_process_rss_bytes();
  REQUIRE(touched >= before + 48 * kMiB);
  mf.release_pages(0, mf.size());
  const uint64_t released = cnori::get_process_rss_bytes();
  INFO("touched " << touched / kMiB << " MiB, released " << released / kMiB << " MiB");
  CHECK(touched - released >= 48 * kMiB);
  CHECK(checksum(mf.data(), mf.size()) == sum);

  // Out-of-range and empty requests are no-ops; partial ends are clamped.
  mf.release_pages(mf.size(), 4096);
  mf.release_pages(0, 0);
  mf.release_pages(mf.size() - 10, 4096);
  cnori::release_mapped_pages(nullptr, 4096);
  CHECK(checksum(mf.data(), mf.size()) == sum);
}

TEST_CASE("BL-091: a LAS / LAZ / PLY batch pass does not keep the file resident", "[bl091]") {
  TempDir dir;
  const cnori::PointCloud c = scene(3'000'000);
  std::string err;
  const std::string las = dir.file("s.las");
  const std::string laz = dir.file("s.laz");
  const std::string ply = dir.file("s.ply");
  REQUIRE(cnori::save_las_laz(c, las, false, &err));
  REQUIRE(cnori::save_las_laz(c, laz, true, &err));
  REQUIRE(cnori::save_ply(c, ply, true, &err));

  for (const std::string& f : {las, laz, ply}) {
    INFO(f << ": " << file_size(f) / kMiB << " MiB");
    REQUIRE(file_size(f) >= 20 * kMiB);
    const uint64_t growth = batch_pass_growth(f, size_t{1} << 18);
    INFO("working set grew " << growth / kMiB << " MiB over the pass");
    CHECK(growth < file_size(f) / 4);
  }
}

TEST_CASE("BL-091: verifying a deferred .cnori open does not keep the file resident", "[bl091]") {
  TempDir dir;
  const cnori::PointCloud c = scene(3'000'000);
  const std::string out = dir.file("s.cnori");
  std::string err;
  REQUIRE(cnori::save_cnori(c, nullptr, out, &err));
  const uint64_t size = file_size(out);
  REQUIRE(size >= 40 * kMiB);

  cnori::CnoriOpenOptions oo;
  oo.defer_node_checks = true;
  auto opened = cnori::open_cnori(out, nullptr, nullptr, oo);
  REQUIRE(opened.ok);
  REQUIRE(opened.verifier);
  const uint64_t before = cnori::get_process_rss_bytes();
  auto done = cnori::finish_cnori_open(std::move(opened));
  REQUIRE(done.ok);
  const uint64_t after = cnori::get_process_rss_bytes();
  INFO("file " << size / kMiB << " MiB, working set " << before / kMiB << " -> " << after / kMiB << " MiB");
  CHECK(after < before + size / 4);
  REQUIRE(done.cloud.size() == c.size());
}
