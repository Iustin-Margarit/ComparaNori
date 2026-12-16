// BL-077: lazperf's InCbStream reads a LAZ chunk from memory instead of calling a std::function
// per byte (native/patches/lazperf-direct-input.patch). These tests pin the patched stream's
// contract. That decoding through it is exact is covered by the LAZ tests that compare every
// third-party LAZ file with its LAS twin ([h12], [h27b1]): the chunk decoder's callback throws,
// so any LAZ read that bypassed the direct source would fail them.
#include <catch2/catch_test_macros.hpp>

#include "cnori/io.hpp"

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4267 4244 4100 4127)
#endif
#include <lazperf/streams.hpp>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {

const std::string kData = CNORI_LAZPERF_TESTDATA;

/// Sets the thread's direct source for the streams constructed in its lifetime.
struct DirectScope {
  explicit DirectScope(lazperf::InCbDirectSource& s) : prev(lazperf::inCbDirectSource()) {
    lazperf::inCbDirectSource() = &s;
  }
  ~DirectScope() { lazperf::inCbDirectSource() = prev; }
  lazperf::InCbDirectSource* prev;
};

}  // namespace

TEST_CASE("BL-077: a stream built with a direct source reads memory, never its callback", "[bl077][las]") {
  const std::array<unsigned char, 6> bytes = {1, 2, 3, 4, 5, 6};
  lazperf::InCbDirectSource src{bytes.data(), bytes.size(), 0};
  size_t calls = 0;
  const lazperf::InputCb cb = [&calls](unsigned char* dst, size_t len) {
    ++calls;
    for (size_t i = 0; i < len; ++i) dst[i] = 0xEE;
  };

  std::unique_ptr<lazperf::InCbStream> made;
  {
    DirectScope scope(src);
    made = std::make_unique<lazperf::InCbStream>(cb);
  }
  // The scope is gone, but a stream built inside it keeps reading the source.
  REQUIRE(lazperf::inCbDirectSource() == nullptr);
  lazperf::InCbStream& s = *made;
  CHECK(s.getByte() == 1);

  // A copy shares the cursor (Point14Decompressor keeps a copy, the other fields a reference).
  lazperf::InCbStream copy = s;
  CHECK(copy.getByte() == 2);
  CHECK(s.getByte() == 3);

  // getBytes past the end: the available bytes, then zeros; the cursor stops at the end.
  std::array<unsigned char, 5> out{};
  s.getBytes(out.data(), out.size());
  CHECK(out == std::array<unsigned char, 5>{4, 5, 6, 0, 0});
  CHECK(src.pos == bytes.size());
  CHECK(copy.getByte() == 0);
  CHECK(src.pos == bytes.size());
  CHECK(calls == 0);
}

TEST_CASE("BL-077: without a direct source the stream uses its callback", "[bl077][las]") {
  REQUIRE(lazperf::inCbDirectSource() == nullptr);
  size_t calls = 0;
  const lazperf::InputCb cb = [&calls](unsigned char* dst, size_t len) {
    ++calls;
    for (size_t i = 0; i < len; ++i) dst[i] = static_cast<unsigned char>(7 + i);
  };
  lazperf::InCbStream s(cb);
  CHECK(s.getByte() == 7);
  std::array<unsigned char, 3> out{};
  s.getBytes(out.data(), out.size());
  CHECK(out == std::array<unsigned char, 3>{7, 8, 9});
  CHECK(calls == 2);
}

TEST_CASE("BL-077: LAZ loads leave no direct source behind on the calling thread", "[bl077][las]") {
  // PDRF 0-3 (one byte at a time through the arithmetic decoder), with extra bytes, and LAS 1.4.
  for (const char* name : {"point10.las.laz", "point-time.las.laz", "point-color.las.laz", "point-color-time.las.laz",
                           "extrabytes.laz", "point-time-1.4.las.laz", "autzen_trim.laz"}) {
    INFO(name);
    const auto res = cnori::load_point_cloud(kData + "/" + name);
    REQUIRE(res.ok);
    REQUIRE(res.error.empty());
    CHECK(lazperf::inCbDirectSource() == nullptr);
  }
}
