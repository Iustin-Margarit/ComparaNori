// H-34: DXF / SHP polylines are packed by the engine as GPU line geometry (local float32 + double
// shift, a line list), so the viewport draws them without per-vertex JS objects.

#include <catch2/catch_test_macros.hpp>

#include "cnori/file_io.hpp"
#include "cnori/geospatial_io.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>

namespace {

cnori::Polyline3D line(std::initializer_list<std::array<double, 3>> pts, bool closed = false, const char* layer = "A",
                       std::array<uint8_t, 3> color = {255, 0, 0}) {
  cnori::Polyline3D p;
  p.layer = layer;
  p.closed = closed;
  p.color = color;
  p.points = pts;
  return p;
}

}  // namespace

TEST_CASE("H-34: polylines pack into a line list with closing segments", "[h34]") {
  const std::vector<cnori::Polyline3D> pls = {
      line({{0, 0, 1}, {1, 0, 1}, {1, 1, 1}}),                     // open: 2 segments
      line({{0, 0, 2}, {2, 0, 2}, {2, 2, 2}, {0, 2, 2}}, true, "B"),  // closed: 4 segments
      line({{5, 5, 5}}, false, "A"),                                // a single vertex: no segment
  };
  const auto g = cnori::pack_polylines_for_gpu(pls);
  REQUIRE(g.ok);
  CHECK(g.global_shift == std::array<double, 3>{0.0, 0.0, 0.0});  // small coordinates: no shift
  CHECK(g.polyline_count == 3);
  REQUIRE(g.vertices.size() == 8 * 10);
  const std::vector<uint32_t> want = {0, 1, 1, 2, 3, 4, 4, 5, 5, 6, 6, 3};
  CHECK(g.line_indices == want);
  CHECK(g.layers == std::vector<std::string>{"A", "B"});
  // Vertex 3 (first of the closed polyline): position, normal, colour 0..1, scalar = local z.
  const float* v = &g.vertices[3 * 10];
  CHECK(v[0] == 0.0f);
  CHECK(v[2] == 2.0f);
  CHECK(v[5] == 1.0f);
  CHECK(v[6] == 1.0f);
  CHECK(v[7] == 0.0f);
  CHECK(v[9] == 2.0f);
  REQUIRE(g.bounds_valid);
  CHECK(g.bounds_min == std::array<float, 3>{0, 0, 1});
  CHECK(g.bounds_max == std::array<float, 3>{5, 5, 5});
}

TEST_CASE("H-34: a non-finite vertex is dropped and breaks its polyline (no closing segment)", "[h34]") {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto g = cnori::pack_polylines_for_gpu({line({{0, 0, 0}, {1, 0, 0}, {nan, 0, 0}, {2, 0, 0}, {3, 0, 0}}, true)});
  REQUIRE(g.ok);
  REQUIRE(g.vertices.size() == 4 * 10);
  CHECK(g.line_indices == std::vector<uint32_t>{0, 1, 2, 3});  // no 1-2 bridge across the NaN, no closing 3-0
  for (const float f : g.vertices) CHECK(std::isfinite(f));

  const auto empty = cnori::pack_polylines_for_gpu({line({{nan, nan, nan}})});
  REQUIRE(empty.ok);
  CHECK(empty.vertices.empty());
  CHECK(empty.polyline_count == 0);
  CHECK_FALSE(empty.bounds_valid);
}

TEST_CASE("H-34: UTM coordinates get a shift; a preferred shift is used only when the data is near it", "[h34]") {
  const std::vector<cnori::Polyline3D> pls = {line({{512'345.678, 5'412'987.125, 312.5}, {512'346.678, 5'412'988.125, 313.5}})};
  SECTION("auto") {
    const auto g = cnori::pack_polylines_for_gpu(pls);
    REQUIRE(g.ok);
    CHECK(g.global_shift == std::array<double, 3>{512'300.0, 5'412'900.0, 300.0});
    // Millimetre detail survives: local values are small.
    CHECK(std::fabs(g.vertices[0] + g.global_shift[0] - 512'345.678) < 1e-3);
    CHECK(std::fabs(g.vertices[1] + g.global_shift[1] - 5'412'987.125) < 1e-3);
  }
  SECTION("preferred and near: the scene's shift, so the lines overlay its cloud") {
    const std::array<double, 3> scene = {512'000.0, 5'412'000.0, 0.0};
    const auto g = cnori::pack_polylines_for_gpu(pls, &scene);
    CHECK(g.global_shift == scene);
    CHECK(std::fabs(g.vertices[0] - 345.678f) < 1e-3f);
  }
  SECTION("preferred but far: float32 precision wins, auto shift") {
    const std::array<double, 3> origin = {0.0, 0.0, 0.0};
    const auto g = cnori::pack_polylines_for_gpu(pls, &origin);
    CHECK(g.global_shift == std::array<double, 3>{512'300.0, 5'412'900.0, 300.0});
  }
}

namespace {

struct TempFile {
  std::string path;
  explicit TempFile(const std::string& name)
      : path(cnori::path_to_utf8(std::filesystem::temp_directory_path() / ("cnori-bl121-" + name))) {}
  ~TempFile() {
    std::error_code ec;
    std::filesystem::remove(cnori::utf8_path(path), ec);
  }
  std::string read() const {
    std::ifstream f(cnori::utf8_path(path), std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
  }
  void write(const std::string& bytes) const {
    std::ofstream f(cnori::utf8_path(path), std::ios::binary);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }
};

}  // namespace

TEST_CASE("BL-121: line geometry survives its project asset bit for bit", "[bl121]") {
  auto g = cnori::pack_polylines_for_gpu({line({{0.1, -2, 1}, {1, 0, 1}, {1, 1, 7}}, true), line({{5, 5, 5}, {6, 6, 6}}, false, "B", {1, 2, 3})});
  g.vertices[9] = -0.0f;
  g.vertices[19] = std::numeric_limits<float>::quiet_NaN();  // a scalar without a value
  const TempFile f("round.ply");
  std::string err;
  REQUIRE(cnori::save_line_geometry(g.vertices, g.line_indices, f.path, &err));
  const auto back = cnori::load_line_geometry(f.path);
  REQUIRE(back.ok);
  REQUIRE(back.geometry.vertices.size() == g.vertices.size());
  CHECK(std::memcmp(back.geometry.vertices.data(), g.vertices.data(), g.vertices.size() * sizeof(float)) == 0);
  CHECK(back.geometry.line_indices == g.line_indices);
  CHECK(back.geometry.bounds_valid);
  CHECK(back.geometry.bounds_min == g.bounds_min);
  CHECK(back.geometry.bounds_max == g.bounds_max);

  REQUIRE(cnori::save_line_geometry({}, {}, f.path, &err));  // an empty set
  const auto none = cnori::load_line_geometry(f.path);
  CHECK(none.ok);
  CHECK(none.geometry.vertices.empty());
  CHECK_FALSE(none.geometry.bounds_valid);

  CHECK_FALSE(cnori::save_line_geometry(g.vertices, std::vector<uint32_t>{0, 5}, f.path, &err));  // 5 vertices: 0..4
  CHECK_FALSE(cnori::save_line_geometry(std::vector<float>(11), {}, f.path, &err));
  CHECK(cnori::load_line_geometry(f.path).ok);  // a refused save leaves the file as it was
}

TEST_CASE("BL-121: a damaged polyline asset is refused", "[bl121]") {
  const auto g = cnori::pack_polylines_for_gpu({line({{0, 0, 1}, {1, 0, 1}, {1, 1, 1}}, true)});
  const TempFile f("damaged.ply");
  REQUIRE(cnori::save_line_geometry(g.vertices, g.line_indices, f.path));
  const std::string good = f.read();
  const auto refused = [&](const std::function<void(std::string&)>& damage) {
    std::string b = good;
    damage(b);
    f.write(b);
    const auto r = cnori::load_line_geometry(f.path);
    return !r.ok && !r.cancelled && r.error.starts_with("Malformed polyline geometry") && r.geometry.vertices.empty();
  };
  const auto swap = [](std::string& b, const std::string& from, const std::string& to) { b.replace(b.find(from), from.size(), to); };
  CHECK(refused([](std::string& b) { b.pop_back(); }));
  CHECK(refused([](std::string& b) { b += 'x'; }));
  CHECK(refused([](std::string& b) { b.clear(); }));
  CHECK(refused([](std::string& b) { b[b.size() - 1] = 1; }));  // index 16,777,216 of 3 vertices
  CHECK(refused([&](std::string& b) { swap(b, "vertex 3", "vertex 4"); }));
  CHECK(refused([&](std::string& b) { swap(b, "vertex 3", "vertex 461168601842738791"); }));  // n * 40 overflows
  CHECK(refused([&](std::string& b) { swap(b, "vertex 3", "vertex -3"); }));
  CHECK(refused([&](std::string& b) { swap(b, "float ny", "double y"); }));
  CHECK(refused([&](std::string& b) { swap(b, "end_header", "xxx_header"); }));

  f.write(good);
  cnori::CancellationToken token;
  token.cancel();
  CHECK(cnori::load_line_geometry(f.path, &token).cancelled);
  const TempFile out("cancelled.ply");
  std::string err;
  CHECK_FALSE(cnori::save_line_geometry(g.vertices, g.line_indices, out.path, &err, &token));
  CHECK(err == cnori::kWriteCancelled);
  CHECK_FALSE(std::filesystem::exists(cnori::utf8_path(out.path)));
}
