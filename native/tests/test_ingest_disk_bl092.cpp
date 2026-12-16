// BL-092: streaming ingest checks the output drive's free space before it writes anything.
//
// The 9.2 stress runs showed the spill file and the output exist together while the columns are
// written (~2 x row bytes per point: 53,413 MiB for 1B points). Without the check a full drive was
// found only by a failing write, minutes in. These tests pretend a given amount is free
// (`CnoriIngestOptions::free_disk_bytes`) and check the refusal, its message and the boundary.

#include <catch2/catch_test_macros.hpp>

#include "cnori/cnori_ingest.hpp"
#include "cnori/file_io.hpp"
#include "cnori/io.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

const std::string kLas = CNORI_LAZPERF_TESTDATA;

struct TempDir {
  TempDir() {
    std::random_device rd;
    path = fs::temp_directory_path() / ("cnori-bl092-" + std::to_string(rd()));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  std::string file(const std::string& name) const { return cnori::path_to_utf8(path / name); }
  size_t entry_count() const {
    size_t n = 0;
    for ([[maybe_unused]] const auto& e : fs::directory_iterator(path)) ++n;
    return n;
  }
  fs::path path;
};

}  // namespace

TEST_CASE("BL-092: the ingest disk estimate covers the spill and the output together", "[bl092]") {
  constexpr uint64_t kMiB = uint64_t{1} << 20;
  CHECK(cnori::ingest_disk_bytes(0, 28) == 64 * kMiB);
  // The 9.2 stress files (LAS PDRF 2) ingest at 28 B per row: 1B points need 56 GB for spill +
  // output, 1/32 of a copy for tables, and 64 MiB of slack.
  CHECK(cnori::ingest_disk_bytes(1'000'000'000, 28) == 56'000'000'000ull + 875'000'000ull + 64 * kMiB);
  // Above the 53,413 MiB the 1B run's cache folder held at its peak (two 26,710 MiB files).
  CHECK(cnori::ingest_disk_bytes(1'000'000'000, 28) > 53'413ull * kMiB);
}

TEST_CASE("BL-092: an ingest refuses to start without room for its files, and leaves none", "[bl092]") {
  TempDir dir;
  const std::string las = kLas + "/autzen_trim.las";
  const auto probe = cnori::probe_point_file(las, {});
  REQUIRE(probe.ok);
  REQUIRE(probe.scan_records.size() == 1);
  const uint64_t need = cnori::ingest_disk_bytes(probe.scan_records[0], probe.scan_row_bytes[0]);

  const std::string out = dir.file("out.cnori");
  {
    std::ofstream f(cnori::utf8_path(out), std::ios::binary);
    f << "previous contents";
  }

  cnori::CnoriIngestOptions io;
  io.free_disk_bytes = need - 1;
  const auto refused = cnori::ingest_file_to_cnori(las, {}, 0, out, io);
  CHECK_FALSE(refused.ok);
  CHECK_FALSE(refused.cancelled);
  CHECK(refused.error.find("Not enough free disk space") != std::string::npos);
  CHECK(refused.error.find(cnori::path_to_utf8(dir.path)) != std::string::npos);
  CHECK(dir.entry_count() == 1);  // no spill, no staged temp
  {
    std::ifstream f(cnori::utf8_path(out), std::ios::binary);
    const std::string kept((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    CHECK(kept == "previous contents");
  }

  io.free_disk_bytes = need;
  const auto ok = cnori::ingest_file_to_cnori(las, {}, 0, out, io);
  INFO(ok.error);
  CHECK(ok.ok);
  CHECK(ok.stats.points == probe.scan_records[0]);
  CHECK(dir.entry_count() == 1);
}
