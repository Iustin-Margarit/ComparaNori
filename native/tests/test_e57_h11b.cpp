// H-11b: E57 reader against files we did not write, and the codec paths of ASTM E2807 that our
// own writer never produces.
//
//   * Third-party files: the libE57Format test set (native/tests/data/e57_thirdparty, CC0; the
//     "reference" bunnies come from libe57.org's reference implementation, ColourRepresentation
//     from LAStools' las2e57). They are checked against each other (same scan, different
//     encodings) and against the cartesianBounds their writers recorded.
//   * Hand-built files (written here from the spec, independent of our writer): nested prototype
//     structures, a String stream to skip, a constant (0-bit) field, odd bit widths whose records
//     straddle data packets, spec defaults (Float = double, Integer = full int64), 16-bit colours,
//     spherical coordinates with an invalid state, truncated data and hostile record counts.

#include <catch2/catch_test_macros.hpp>

#include "cnori/io.hpp"
#include "e57_test_builder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace e57test;

namespace {

std::string third_party(const std::string& rel) {
  return (fs::path(CNORI_REPO_ROOT_STR) / "native" / "tests" / "data" / "e57_thirdparty" / rel).string();
}

std::array<double, 3> world(const cnori::PointCloud& c, size_t i) {
  return {c.x[i] + c.global_shift[0], c.y[i] + c.global_shift[1], c.z[i] + c.global_shift[2]};
}

struct TmpFile {
  std::string path;
  explicit TmpFile(const std::string& name) : path((fs::temp_directory_path() / name).string()) {}
  ~TmpFile() {
    std::error_code ec;
    fs::remove(path, ec);
  }
  void write(const std::vector<uint8_t>& b) const {
    std::ofstream o(path, std::ios::binary | std::ios::trunc);
    o.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
  }
};

}  // namespace

TEST_CASE("H-11b: reference-implementation bunny reads the same as double and as scaled int32", "[h11b][e57]") {
  const auto d = cnori::load_point_cloud(third_party("reference/bunnyDouble.e57"));
  const auto s = cnori::load_point_cloud(third_party("reference/bunnyInt32.e57"));
  REQUIRE(d.ok);
  REQUIRE(s.ok);
  REQUIRE(d.clouds.size() == 1);
  REQUIRE(s.clouds.size() == 1);
  const auto& a = d.clouds[0];
  const auto& b = s.clouds[0];
  REQUIRE(a.size() == 30571);  // recordCount; no record is flagged invalid
  REQUIRE(b.size() == a.size());
  // <prototype> Float without a precision attribute is double (ASTM E2807); reading it as single
  // used to turn this file into garbage.
  double mn[3] = {1e9, 1e9, 1e9}, mx[3] = {-1e9, -1e9, -1e9};
  for (size_t i = 0; i < a.size(); ++i) {
    const auto pa = world(a, i), pb = world(b, i);
    for (size_t k = 0; k < 3; ++k) {
      REQUIRE(std::abs(pa[k] - pb[k]) < 2e-6);  // int32 grid of 1e-6, float32 storage
      mn[k] = std::min(mn[k], pa[k]);
      mx[k] = std::max(mx[k], pa[k]);
    }
  }
  // cartesianBounds recorded by the writer
  const double bmin[3] = {-9.4688999999999995e-002, 4.0010999999999998e-002, -6.1872999999999997e-002};
  const double bmax[3] = {6.1008999999999994e-002, 1.8732099999999999e-001, 5.8798999999999997e-002};
  for (size_t k = 0; k < 3; ++k) {
    REQUIRE(std::abs(mn[k] - bmin[k]) < 1e-6);
    REQUIRE(std::abs(mx[k] - bmax[k]) < 1e-6);
  }
}

TEST_CASE("H-11b: libE57Format coloured cube reads the same from doubles and floats", "[h11b][e57]") {
  const auto d = cnori::load_point_cloud(third_party("self/ColouredCubeDouble.e57"));
  const auto f = cnori::load_point_cloud(third_party("self/ColouredCubeFloat.e57"));
  REQUIRE(d.ok);
  REQUIRE(f.ok);
  const auto& a = d.clouds[0];
  const auto& b = f.clouds[0];
  REQUIRE(a.size() == 7680);
  REQUIRE(b.size() == 7680);
  REQUIRE(a.has_rgb());
  REQUIRE(b.has_rgb());
  bool colour_varies = false;
  for (size_t i = 0; i < a.size(); ++i) {
    const auto pa = world(a, i), pb = world(b, i);
    for (size_t k = 0; k < 3; ++k) {
      REQUIRE(std::abs(pa[k] - pb[k]) < 1e-6);
      REQUIRE(pa[k] >= -0.5 - 1e-6);
      REQUIRE(pa[k] <= 0.5 + 1e-6);
    }
    REQUIRE(a.r[i] == b.r[i]);
    REQUIRE(a.g[i] == b.g[i]);
    REQUIRE(a.b[i] == b.b[i]);
    colour_varies = colour_varies || a.r[i] != a.r[0] || a.g[i] != a.g[0] || a.b[i] != a.b[0];
  }
  REQUIRE(colour_varies);
}

TEST_CASE("H-11b: LAStools las2e57 file (scaled integers, 16-bit colour, extra LAS fields)", "[h11b][e57]") {
  const auto r = cnori::load_point_cloud(third_party("3rdParty/las2e57/ColourRepresentation.e57"));
  REQUIRE(r.ok);
  REQUIRE(r.clouds.size() == 1);
  const auto& c = r.clouds[0];
  REQUIRE(c.size() == 153);
  REQUIRE(c.has_rgb());
  double mn[3] = {1e9, 1e9, 1e9}, mx[3] = {-1e9, -1e9, -1e9};
  int max_channel = 0;
  for (size_t i = 0; i < c.size(); ++i) {
    const auto p = world(c, i);
    for (size_t k = 0; k < 3; ++k) {
      REQUIRE(std::abs(p[k] * 1000.0 - std::round(p[k] * 1000.0)) < 1e-3);  // scale 0.001 grid
      mn[k] = std::min(mn[k], p[k]);
      mx[k] = std::max(mx[k], p[k]);
    }
    max_channel = std::max({max_channel, int{c.r[i]}, int{c.g[i]}, int{c.b[i]}});
  }
  for (size_t k = 0; k < 3; ++k) {  // cartesianBounds: -0.5 .. 0.5 on every axis
    REQUIRE(std::abs(mn[k] + 0.5) < 1e-6);
    REQUIRE(std::abs(mx[k] - 0.5) < 1e-6);
  }
  REQUIRE(max_channel > 200);  // 0..65535 colours scaled to 8 bits, not clamped or divided twice
}

TEST_CASE("H-11b: malformed libE57Format files fail cleanly; empty scans load empty", "[h11b][e57]") {
  for (const char* bad : {"self/bad-crc.e57", "self/empty.e57", "self/InvalidCVHeader.e57", "self/InvalidFileLength.e57",
                          "self/NoPrototype.e57", "self/ZeroPointsInvalid.e57"}) {
    CAPTURE(bad);
    const auto r = cnori::load_point_cloud(third_party(bad));
    REQUIRE_FALSE(r.ok);
    REQUIRE_FALSE(r.error.empty());
  }
  const auto z = cnori::load_point_cloud(third_party("self/ZeroPoints.e57"));
  REQUIRE(z.ok);
  REQUIRE(z.clouds.size() == 1);
  REQUIRE(z.clouds[0].size() == 0);
}

TEST_CASE("H-11b: codecs our writer never uses (nesting, constants, straddling bit fields, defaults)", "[h11b][e57]") {
  const size_t n = 5000;
  BitWriter label, xs, ys, invs, ints, rs, gs, bs;
  std::vector<int64_t> kx(n);
  for (size_t i = 0; i < n; ++i) {
    label.put(0xA5, 8);                                    // String stream: skipped, never decoded
    kx[i] = static_cast<int64_t>((i * 37) % 10001) - 5000;  // ScaledInteger -5000..5000 -> 14 bits
    xs.put(static_cast<uint64_t>(kx[i] + 5000), 14);
    ys.put_f64(static_cast<double>(i) * 0.25 + 0.125);     // Float, no precision: double
    invs.put(i % 7 == 3 ? 1u : (i % 11 == 5 ? 2u : 0u), 2);  // 0..2 -> 2 bits
    const int64_t inten = static_cast<int64_t>(i) * 1000 - 7;  // Integer, no limits: 64 bits
    ints.put(static_cast<uint64_t>(inten) - static_cast<uint64_t>(INT64_MIN), 64);
    rs.put((i * 131) % 65536, 16);
    gs.put(65535, 16);
    bs.put(0, 16);
  }
  const std::string proto =
      "<label type=\"String\"/>"
      "<cartesianX type=\"ScaledInteger\" minimum=\"-5000\" maximum=\"5000\" scale=\"0.001\"/>"
      "<cartesianY type=\"Float\"/>"
      "<group type=\"Structure\">"
      "<cartesianZ type=\"ScaledInteger\" minimum=\"100\" maximum=\"100\" scale=\"0.5\" offset=\"1\"/>"
      "<cartesianInvalidState type=\"Integer\" minimum=\"0\" maximum=\"2\"/>"
      "</group>"
      "<intensity type=\"Integer\"/>"
      "<colorRed type=\"Integer\" minimum=\"0\" maximum=\"65535\"/>"
      "<colorGreen type=\"Integer\" minimum=\"0\" maximum=\"65535\"/>"
      "<colorBlue type=\"Integer\" minimum=\"0\" maximum=\"65535\"/>";
  // cartesianZ is constant: it has a bytestream slot with no bytes.
  const std::vector<std::vector<uint8_t>> streams = {label.bytes, xs.bytes, ys.bytes, {}, invs.bytes, ints.bytes,
                                                     rs.bytes, gs.bytes, bs.bytes};
  TmpFile f("cnori_h11b_codecs.e57");
  f.write(build_e57(proto, n, streams));
  const auto r = cnori::load_point_cloud(f.path);
  REQUIRE(r.ok);
  REQUIRE(r.clouds.size() == 1);
  const auto& c = r.clouds[0];
  REQUIRE(c.has_intensity());
  REQUIRE(c.has_rgb());
  size_t j = 0;
  for (size_t i = 0; i < n; ++i) {
    if (i % 7 == 3 || i % 11 == 5) continue;  // invalid states 1 and 2 are dropped
    REQUIRE(j < c.size());
    const auto p = world(c, j);
    CAPTURE(i, j);
    REQUIRE(std::abs(p[0] - static_cast<double>(kx[i]) * 0.001) < 1e-4);
    REQUIRE(std::abs(p[1] - (static_cast<double>(i) * 0.25 + 0.125)) < 1e-3);
    REQUIRE(std::abs(p[2] - 51.0) < 1e-6);  // 100 * 0.5 + 1
    REQUIRE(c.intensity[j] == static_cast<float>(static_cast<int64_t>(i) * 1000 - 7));
    REQUIRE(int{c.r[j]} == static_cast<int>(std::lround(static_cast<double>((i * 131) % 65536) / 65535.0 * 255.0)));
    REQUIRE(c.g[j] == 255);
    REQUIRE(c.b[j] == 0);
    ++j;
  }
  REQUIRE(c.size() == j);
}

TEST_CASE("H-11b: spherical coordinates with an invalid state and colour limits", "[h11b][e57]") {
  const size_t n = 1200;
  BitWriter rg, az, el, inv, cr, cg, cb;
  for (size_t i = 0; i < n; ++i) {
    rg.put_f32(1.0f + static_cast<float>(i % 50) * 0.5f);
    az.put_f64(static_cast<double>(i) * 0.005);
    el.put_f64(-0.5 + static_cast<double>(i % 100) * 0.01);
    inv.put(i % 13 == 0 ? 1u : 0u, 1);
    cr.put(i % 4, 2);  // colorLimits say 0..3
    cg.put(3, 2);
    cb.put(0, 2);
  }
  const std::string proto =
      "<sphericalRange type=\"Float\" precision=\"single\"/>"
      "<sphericalAzimuth type=\"Float\" precision=\"double\"/>"
      "<sphericalElevation type=\"Float\"/>"
      "<sphericalInvalidState type=\"Integer\" minimum=\"0\" maximum=\"1\"/>"
      "<colorRed type=\"Integer\" minimum=\"0\" maximum=\"3\"/>"
      "<colorGreen type=\"Integer\" minimum=\"0\" maximum=\"3\"/>"
      "<colorBlue type=\"Integer\" minimum=\"0\" maximum=\"3\"/>";
  const std::string limits =
      "<colorLimits type=\"Structure\"><colorRedMinimum type=\"Integer\">0</colorRedMinimum>"
      "<colorRedMaximum type=\"Integer\">3</colorRedMaximum><colorGreenMinimum type=\"Integer\">0</colorGreenMinimum>"
      "<colorGreenMaximum type=\"Integer\">3</colorGreenMaximum><colorBlueMinimum type=\"Integer\">0</colorBlueMinimum>"
      "<colorBlueMaximum type=\"Integer\">3</colorBlueMaximum></colorLimits>";
  TmpFile f("cnori_h11b_spherical.e57");
  f.write(build_e57(proto, n, {rg.bytes, az.bytes, el.bytes, inv.bytes, cr.bytes, cg.bytes, cb.bytes}, limits));
  const auto r = cnori::load_point_cloud(f.path);
  REQUIRE(r.ok);
  const auto& c = r.clouds[0];
  size_t j = 0;
  for (size_t i = 0; i < n; ++i) {
    if (i % 13 == 0) continue;
    const double range = 1.0 + static_cast<double>(i % 50) * 0.5, a = static_cast<double>(i) * 0.005;
    const double e = -0.5 + static_cast<double>(i % 100) * 0.01;
    const double ex[3] = {range * std::cos(e) * std::cos(a), range * std::cos(e) * std::sin(a), range * std::sin(e)};
    const auto p = world(c, j);
    for (size_t k = 0; k < 3; ++k) REQUIRE(std::abs(p[k] - ex[k]) < 1e-5);
    REQUIRE(int{c.r[j]} == static_cast<int>(std::lround(static_cast<double>(i % 4) * 85.0)));
    REQUIRE(c.g[j] == 255);
    ++j;
  }
  REQUIRE(c.size() == j);
}

TEST_CASE("H-11b: truncated data and impossible record counts are rejected, not sized", "[h11b][e57]") {
  const size_t n = 3000;
  BitWriter xs, ys, zs;
  for (size_t i = 0; i < n; ++i) {
    xs.put_f64(static_cast<double>(i));
    ys.put_f64(1.0);
    zs.put_f64(2.0);
  }
  const std::string proto = "<cartesianX type=\"Float\"/><cartesianY type=\"Float\"/><cartesianZ type=\"Float\"/>";
  SECTION("recordCount larger than the streams hold") {
    TmpFile f("cnori_h11b_trunc.e57");
    f.write(build_e57(proto, n + 40, {xs.bytes, ys.bytes, zs.bytes}));
    const auto r = cnori::load_point_cloud(f.path);
    REQUIRE_FALSE(r.ok);
    REQUIRE(r.error.find("recordCount") != std::string::npos);
  }
  SECTION("a huge recordCount is rejected before anything is allocated for it") {
    TmpFile f("cnori_h11b_huge.e57");
    f.write(build_e57(proto, uint64_t{1} << 40, {xs.bytes, ys.bytes, zs.bytes}));
    const auto r = cnori::load_point_cloud(f.path);
    REQUIRE_FALSE(r.ok);
  }
  SECTION("coordinates that are all constant store nothing: a large count is rejected") {
    const std::string cproto =
        "<cartesianX type=\"Integer\" minimum=\"1\" maximum=\"1\"/><cartesianY type=\"Integer\" minimum=\"2\" maximum=\"2\"/>"
        "<cartesianZ type=\"Integer\" minimum=\"3\" maximum=\"3\"/>";
    TmpFile f("cnori_h11b_const.e57");
    f.write(build_e57(cproto, uint64_t{1} << 40, {{}, {}, {}}));
    const auto r = cnori::load_point_cloud(f.path);
    REQUIRE_FALSE(r.ok);
  }
}

TEST_CASE("H-11b review: 4-byte EmptyPackets between data packets", "[h11b][e57][review]") {
  const size_t n = 2000;
  BitWriter xs, ys, zs;
  for (size_t i = 0; i < n; ++i) {
    xs.put_f64(static_cast<double>(i));
    ys.put_f64(0.5);
    zs.put_f64(-1.0);
  }
  const std::string proto = "<cartesianX type=\"Float\"/><cartesianY type=\"Float\"/><cartesianZ type=\"Float\"/>";
  TmpFile f("cnori_h11b_empty_packets.e57");
  f.write(build_e57(proto, n, {xs.bytes, ys.bytes, zs.bytes}, "", true));
  const auto r = cnori::load_point_cloud(f.path);
  REQUIRE(r.ok);
  REQUIRE(r.clouds[0].size() == n);
  for (size_t i = 0; i < n; i += 97) REQUIRE(world(r.clouds[0], i)[0] == static_cast<double>(i));
}

TEST_CASE("H-11b review: colour limits apply one bound at a time; NaN colours are black", "[h11b][e57][review]") {
  const size_t n = 4;
  BitWriter xs, ys, zs, cr, cg, cb;
  const uint64_t red[n] = {0, 55, 155, 205};    // prototype 50..300 -> stored minus 50
  const double green[n] = {100.0, 177.5, 255.0, 300.0};
  const double blue[n] = {0.25, std::nan(""), 1.0, 0.0};
  for (size_t i = 0; i < n; ++i) {
    xs.put_f64(static_cast<double>(i));
    ys.put_f64(0.0);
    zs.put_f64(0.0);
    cr.put(red[i], 8);  // 50..300: range 250 -> 8 bits
    cg.put_f64(green[i]);
    cb.put_f32(static_cast<float>(blue[i]));
  }
  const std::string proto =
      "<cartesianX type=\"Float\"/><cartesianY type=\"Float\"/><cartesianZ type=\"Float\"/>"
      "<colorRed type=\"Integer\" minimum=\"50\" maximum=\"300\"/>"
      "<colorGreen type=\"Float\" minimum=\"0\" maximum=\"255\"/>"
      "<colorBlue type=\"Float\" precision=\"single\"/>";
  // Red: only a maximum (250) -> the prototype minimum (50) stays. Green: only a minimum (100) ->
  // the prototype maximum (255) stays. Blue: no limits, Float -> 0..1.
  const std::string limits =
      "<colorLimits type=\"Structure\"><colorRedMaximum type=\"Integer\">250</colorRedMaximum>"
      "<colorRedMinimum type=\"Integer\"/><colorGreenMinimum type=\"Float\">100</colorGreenMinimum></colorLimits>";
  TmpFile f("cnori_h11b_limits.e57");
  f.write(build_e57(proto, n, {xs.bytes, ys.bytes, zs.bytes, cr.bytes, cg.bytes, cb.bytes}, limits));
  const auto r = cnori::load_point_cloud(f.path);
  REQUIRE(r.ok);
  const auto& c = r.clouds[0];
  REQUIRE(c.size() == n);
  // red values 50, 105, 205, 255 over 50..250
  REQUIRE(int{c.r[0]} == 0);
  REQUIRE(int{c.r[1]} == static_cast<int>(std::lround(55.0 / 200.0 * 255.0)));
  REQUIRE(int{c.r[2]} == static_cast<int>(std::lround(155.0 / 200.0 * 255.0)));
  REQUIRE(int{c.r[3]} == 255);
  // green over 100..255
  REQUIRE(int{c.g[0]} == 0);
  REQUIRE(int{c.g[1]} == static_cast<int>(std::lround(77.5 / 155.0 * 255.0)));
  REQUIRE(int{c.g[2]} == 255);
  REQUIRE(int{c.g[3]} == 255);
  // blue over 0..1; NaN -> 0
  REQUIRE(int{c.b[0]} == static_cast<int>(std::lround(0.25 * 255.0)));
  REQUIRE(int{c.b[1]} == 0);
  REQUIRE(int{c.b[2]} == 255);
}

TEST_CASE("H-11b review: record count bounded by the sum of the used streams", "[h11b][e57][review]") {
  // Three 64-bit streams: the section holds n records. 2n fits under a widest-stream bound (64
  // bits each) but not under the sum (192 bits each), so it is rejected before allocation.
  const size_t n = 3000;
  BitWriter xs, ys, zs;
  for (size_t i = 0; i < n; ++i) {
    xs.put_f64(1.0);
    ys.put_f64(2.0);
    zs.put_f64(3.0);
  }
  const std::string proto = "<cartesianX type=\"Float\"/><cartesianY type=\"Float\"/><cartesianZ type=\"Float\"/>";
  TmpFile f("cnori_h11b_sum_bound.e57");
  f.write(build_e57(proto, 2 * n, {xs.bytes, ys.bytes, zs.bytes}));
  const auto r = cnori::load_point_cloud(f.path);
  REQUIRE_FALSE(r.ok);
  REQUIRE(r.error.find("exceeds") != std::string::npos);
}
