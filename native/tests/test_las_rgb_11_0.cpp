// 11.0: LAS colour fidelity. Files store 8-bit colour three ways (0..255 raw, value << 8, value * 257);
// the cloud keeps 8 bits, so the exporter must write back the convention it read, or every colour
// number in the file changes (found on PDAL's stadium-utm.laz, raw 0..255, which we wrote as * 257).
// Inputs are written by laspy (third-party, AGENTS §2a #8).

#include <catch2/catch_test_macros.hpp>

#include "cnori/io.hpp"
#include "cnori/point_cloud.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string las_file(const std::string& name) {
  return (fs::path(CNORI_REPO_ROOT_STR) / "native" / "tests" / "data" / "las_thirdparty" / name).string();
}

/// Raw 16-bit red/green/blue of every point of an uncompressed LAS 1.2 PDRF 2/3 file.
std::vector<uint16_t> raw_rgb(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<uint8_t> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  REQUIRE(b.size() > 227);
  uint32_t off = 0, n = 0;
  uint16_t rl = 0;
  std::memcpy(&off, b.data() + 96, 4);
  std::memcpy(&rl, b.data() + 105, 2);
  std::memcpy(&n, b.data() + 107, 4);
  const int pdrf = b[104] & 0x3f;
  REQUIRE((pdrf == 2 || pdrf == 3));
  const size_t rgb = pdrf == 3 ? 28 : 20;
  std::vector<uint16_t> out;
  for (uint32_t i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) {
      uint16_t v = 0;
      std::memcpy(&v, b.data() + off + static_cast<size_t>(i) * rl + rgb + 2 * static_cast<size_t>(k), 2);
      out.push_back(v);
    }
  }
  return out;
}

}  // namespace

TEST_CASE("11.0: LAS export writes colour back in the convention the file used", "[las][rgb][11.0]") {
  struct Case {
    const char* file;
    cnori::LasMetadata::RgbEncoding enc;
  };
  const Case cases[] = {
      {"rgb_raw8.las", cnori::LasMetadata::RgbEncoding::Raw8},
      {"rgb_shift8.las", cnori::LasMetadata::RgbEncoding::Shift8},
      {"rgb_spec257.las", cnori::LasMetadata::RgbEncoding::Spec257},
  };
  std::random_device rd;
  const fs::path dir = fs::temp_directory_path() / ("cnori-las-rgb-" + std::to_string(rd()));
  fs::create_directories(dir);
  for (const Case& c : cases) {
    INFO(c.file);
    const auto r = cnori::load_las_laz(las_file(c.file));
    INFO(r.error);
    REQUIRE(r.ok);
    REQUIRE(r.clouds.size() == 1);
    CHECK(r.clouds[0].las_meta.rgb_encoding == c.enc);
    const std::string out = (dir / (std::string("out_") + c.file)).string();
    std::string err;
    REQUIRE(cnori::save_las_laz(r.clouds[0], out, /*compressed_laz=*/false, &err));
    CHECK(raw_rgb(out) == raw_rgb(las_file(c.file)));
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
}

TEST_CASE("11.0: a cloud that did not come from LAS exports colour * 257 (LAS convention)", "[las][rgb][11.0]") {
  cnori::PointCloud pc;
  pc.resize_xyz_uninitialized(2);
  pc.x.data()[0] = 0.f; pc.y.data()[0] = 0.f; pc.z.data()[0] = 0.f;
  pc.x.data()[1] = 1.f; pc.y.data()[1] = 1.f; pc.z.data()[1] = 1.f;
  pc.enable_rgb_uninitialized(2);
  pc.r.data()[0] = 255; pc.g.data()[0] = 1; pc.b.data()[0] = 0;
  pc.r.data()[1] = 128; pc.g.data()[1] = 64; pc.b.data()[1] = 2;
  pc.recompute_bounds();
  std::random_device rd;
  const fs::path out = fs::temp_directory_path() / ("cnori-las-rgb-def-" + std::to_string(rd()) + ".las");
  std::string err;
  REQUIRE(cnori::save_las_laz(pc, out.string(), false, &err));
  const auto rgb = raw_rgb(out.string());
  CHECK(rgb == std::vector<uint16_t>{65535, 257, 0, 32896, 16448, 514});
  std::error_code ec;
  fs::remove(out, ec);
}
