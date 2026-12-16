// BL-095: LAS / LAZ headers are read through MappedStreambuf, not lazperf's mem_file.
//
// MSVC's std::streambuf stores the get area's length in an int: lazperf's charbuf, which made the
// whole mapped file its get area, broke on files whose size modulo 4 GiB is 2-4 GiB (a 2.6 GB
// LAS failed with "Incorrect magic number"). MappedStreambuf shows the range through a window of
// at most 1 GiB. These tests drive the window logic with a tiny window, then read past 2 GiB.

#include <catch2/catch_test_macros.hpp>

#include "cnori/io.hpp"
#include "cnori/mapped_streambuf.hpp"
#include "cnori/point_batch_reader.hpp"
#include "cnori/synthetic.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <istream>
#include <memory>
#include <new>
#include <numeric>
#include <random>
#include <string>
#include <vector>

TEST_CASE("BL-095: MappedStreambuf reads, seeks and stops at the end across small windows", "[bl095]") {
  std::vector<char> data(10'000);
  std::iota(data.begin(), data.end(), static_cast<char>(0));  // wraps mod 256: position-dependent
  cnori::MappedStreambuf sb(data.data(), data.size(), 1000);
  std::istream in(&sb);

  std::vector<char> got(data.size());
  in.read(got.data(), static_cast<std::streamsize>(got.size()));
  CHECK(in.gcount() == static_cast<std::streamsize>(data.size()));
  CHECK(std::equal(got.begin(), got.end(), data.begin()));
  CHECK(in.get() == std::char_traits<char>::eof());

  in.clear();
  in.seekg(2'995);  // straddles a window edge
  char buf[10];
  in.read(buf, 10);
  CHECK(std::memcmp(buf, data.data() + 2'995, 10) == 0);
  CHECK(static_cast<long long>(in.tellg()) == 3'005);

  in.seekg(-8, std::ios_base::end);
  in.read(buf, 8);
  CHECK(std::memcmp(buf, data.data() + data.size() - 8, 8) == 0);

  in.seekg(-100, std::ios_base::cur);
  CHECK(static_cast<long long>(in.tellg()) == 9'900);
  CHECK(sb.position() == 9'900);

  in.seekg(10'001);  // past the end fails
  CHECK(in.fail());
  in.clear();
  in.seekg(10'000);  // the end itself is a valid position; reading there gives eof
  CHECK(static_cast<long long>(in.tellg()) == 10'000);
  CHECK(in.get() == std::char_traits<char>::eof());

  cnori::MappedStreambuf empty(nullptr, 0);
  std::istream ein(&empty);
  CHECK(ein.get() == std::char_traits<char>::eof());
}

TEST_CASE("BL-095: MappedStreambuf addresses a range over 2 GiB with 64-bit positions", "[bl095]") {
  // Untouched pages of a fresh allocation are demand-zero: only the pages written or read below
  // become resident.
  const uint64_t n = (uint64_t{1} << 31) + (uint64_t{1} << 16);
  std::unique_ptr<char[]> mem(new (std::nothrow) char[static_cast<size_t>(n)]);
  if (!mem) SKIP("cannot reserve 2 GiB of address space here");
  const uint64_t far = (uint64_t{1} << 31) + 100;  // past INT_MAX
  std::memcpy(mem.get(), "LASF", 4);
  std::memcpy(mem.get() + far, "FARMARK!", 8);
  std::memcpy(mem.get() + n - 8, "ENDMARK!", 8);

  cnori::MappedStreambuf sb(mem.get(), n);
  std::istream in(&sb);
  char buf[8];
  in.read(buf, 4);
  CHECK(std::memcmp(buf, "LASF", 4) == 0);
  in.seekg(static_cast<std::streamoff>(far));
  REQUIRE(in.good());
  CHECK(static_cast<uint64_t>(in.tellg()) == far);
  in.read(buf, 8);
  CHECK(std::memcmp(buf, "FARMARK!", 8) == 0);
  in.seekg(-8, std::ios_base::end);
  in.read(buf, 8);
  CHECK(std::memcmp(buf, "ENDMARK!", 8) == 0);
  CHECK(sb.position() == n);
}

TEST_CASE("BL-095: a LAS file of 2.5 GB opens and reads its first batch", "[bl095]") {
  // A small LAS whose header then declares ~96M records, with the file extended to match: the
  // extension is never written, so it reads as zeros (points at the offset). lazperf's mem_file
  // rejected this file with "Incorrect magic number" (2.5 GB modulo 4 GiB is over 2 GiB).
  std::random_device rd;
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("cnori-bl095-" + std::to_string(rd()));
  std::filesystem::create_directories(dir);
  const std::string las = (dir / "big.las").string();
  cnori::SyntheticSceneOptions so;
  so.point_count = 1000;
  std::string err;
  REQUIRE(cnori::save_las_laz(cnori::generate_synthetic_scene(so), las, false, &err));

  uint8_t h[375] = {};
  {
    std::ifstream f(las, std::ios::binary);
    f.read(reinterpret_cast<char*>(h), sizeof h);
  }
  uint32_t data_at = 0;
  uint16_t rec = 0;
  std::memcpy(&data_at, h + 96, 4);
  std::memcpy(&rec, h + 105, 2);
  REQUIRE(rec > 0);
  const uint64_t target = uint64_t{2'500'000'000};
  const uint32_t count = static_cast<uint32_t>((target - data_at) / rec);
  {
    std::fstream f(las, std::ios::binary | std::ios::in | std::ios::out);
    f.seekp(107);
    f.write(reinterpret_cast<const char*>(&count), 4);
    if (h[25] >= 4) {  // LAS 1.4: the 64-bit count is the one readers use
      const uint64_t c64 = count;
      f.seekp(247);
      f.write(reinterpret_cast<const char*>(&c64), 8);
    }
  }
  const uint64_t size = uint64_t{data_at} + uint64_t{count} * rec;
  std::error_code ec;
  std::filesystem::resize_file(dir / "big.las", size, ec);
  if (ec) {
    std::filesystem::remove_all(dir, ec);
    SKIP("cannot extend a file to 2.5 GB here");
  }

  {
    auto rdr = cnori::open_point_batch_reader(las, {}, &err);
    INFO(err);
    REQUIRE(rdr);
    CHECK(rdr->record_count(0) == count);
    cnori::PointBatch b;
    REQUIRE(rdr->next(b, 4096, nullptr));
    CHECK(b.record_count == 4096);
    CHECK(b.cloud.size() == 4096);
  }
  std::filesystem::remove_all(dir, ec);
}
