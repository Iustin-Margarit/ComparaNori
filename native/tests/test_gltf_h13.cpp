// H-13: glTF / GLB parsed with a JSON DOM (not string scraping), node transforms applied, and each
// accessor bounds-checked against its own bufferView.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "cnori/file_io.hpp"
#include "cnori/mesh.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;
using Catch::Approx;

namespace {

fs::path tmp_file(const std::string& name) {
  const fs::path dir = fs::temp_directory_path() / "cnori_gltf_h13";
  fs::create_directories(dir);
  return dir / name;
}

cnori::MeshLoadResult load_text(const std::string& name, const std::string& json) {
  const fs::path p = tmp_file(name);
  std::ofstream(p, std::ios::binary | std::ios::trunc) << json;
  return cnori::load_triangle_mesh(cnori::path_to_utf8(p), false);
}

// The "minimal glTF file" of the Khronos glTF tutorials (third-party sample, embedded buffer):
// one triangle (0,0,0) (1,0,0) (0,1,0) with UNSIGNED_SHORT indices.
const char* kKhronosMinimal = R"({
  "scene" : 0,
  "scenes" : [ { "nodes" : [ 0 ] } ],
  "nodes" : [ { "mesh" : 0 } ],
  "meshes" : [ { "primitives" : [ { "attributes" : { "POSITION" : 1 }, "indices" : 0 } ] } ],
  "buffers" : [ {
      "uri" : "data:application/octet-stream;base64,AAABAAIAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAACAPwAAAAA=",
      "byteLength" : 44 } ],
  "bufferViews" : [
    { "buffer" : 0, "byteOffset" : 0, "byteLength" : 6, "target" : 34963 },
    { "buffer" : 0, "byteOffset" : 8, "byteLength" : 36, "target" : 34962 } ],
  "accessors" : [
    { "bufferView" : 0, "byteOffset" : 0, "componentType" : 5123, "count" : 3, "type" : "SCALAR", "max" : [ 2 ], "min" : [ 0 ] },
    { "bufferView" : 1, "byteOffset" : 0, "componentType" : 5126, "count" : 3, "type" : "VEC3",
      "max" : [ 1.0, 1.0, 0.0 ], "min" : [ 0.0, 0.0, 0.0 ] } ],
  "asset" : { "version" : "2.0" }
})";

/// The minimal triangle with `nodes` / `scenes` replaced (JSON fragments, may be empty).
std::string with_nodes(const std::string& nodes_and_scenes) {
  std::string j = kKhronosMinimal;
  const size_t a = j.find("\"scene\"");
  const size_t b = j.find("\"meshes\"");
  return j.substr(0, a) + nodes_and_scenes + j.substr(b);
}

bool has_vertex(const cnori::TriangleMesh& m, double x, double y, double z) {
  for (size_t i = 0; i < m.vertex_count(); ++i) {
    if (std::abs(m.vx[i] - x) < 1e-5 && std::abs(m.vy[i] - y) < 1e-5 && std::abs(m.vz[i] - z) < 1e-5) return true;
  }
  return false;
}

}  // namespace

TEST_CASE("H-13: the Khronos minimal glTF (embedded base64 buffer) loads", "[h13][gltf]") {
  const auto r = load_text("minimal.gltf", kKhronosMinimal);
  INFO(r.error);
  REQUIRE(r.ok);
  REQUIRE(r.mesh.vertex_count() == 3);
  REQUIRE(r.mesh.indices.size() == 3);
  REQUIRE(has_vertex(r.mesh, 1, 0, 0));
  REQUIRE(has_vertex(r.mesh, 0, 1, 0));
}

TEST_CASE("H-13: glTF node transforms are applied", "[h13][gltf]") {
  SECTION("translation / rotation / scale") {
    // Scale 2, rotate 90 degrees about +Z, then translate (10, 0, 5): (1,0,0) -> (10, 2, 5).
    const auto r = load_text("trs.gltf", with_nodes(R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0,
        "translation":[10,0,5],"rotation":[0,0,0.7071067811865476,0.7071067811865476],"scale":[2,2,2]}],)"));
    INFO(r.error);
    REQUIRE(r.ok);
    REQUIRE(has_vertex(r.mesh, 10, 0, 5));
    REQUIRE(has_vertex(r.mesh, 10, 2, 5));   // (1,0,0)
    REQUIRE(has_vertex(r.mesh, 8, 0, 5));    // (0,1,0)
  }
  SECTION("column-major matrix, composed down the hierarchy") {
    // Parent translates by (0,0,100); child matrix translates by (3,0,0).
    const auto r = load_text("matrix.gltf", with_nodes(R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[
        {"children":[1],"translation":[0,0,100]},
        {"mesh":0,"matrix":[1,0,0,0, 0,1,0,0, 0,0,1,0, 3,0,0,1]}],)"));
    INFO(r.error);
    REQUIRE(r.ok);
    REQUIRE(has_vertex(r.mesh, 3, 0, 100));
    REQUIRE(has_vertex(r.mesh, 4, 0, 100));
  }
  SECTION("a mesh instanced by two nodes appears twice") {
    const auto r = load_text("inst.gltf", with_nodes(R"("scene":0,"scenes":[{"nodes":[0,1]}],"nodes":[
        {"mesh":0},{"mesh":0,"translation":[0,0,-7]}],)"));
    REQUIRE(r.ok);
    REQUIRE(r.mesh.vertex_count() == 6);
    REQUIRE(r.mesh.indices.size() == 6);
    REQUIRE(has_vertex(r.mesh, 1, 0, -7));
  }
  SECTION("a cyclic node graph is rejected, not looped on") {
    const auto r = load_text("cycle.gltf", with_nodes(R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[
        {"mesh":0,"children":[1]},{"children":[0]}],)"));
    REQUIRE_FALSE(r.ok);
    REQUIRE(r.error.find("cyclic") != std::string::npos);
  }
}

TEST_CASE("H-13: glTF keys are read from the right JSON object", "[h13][gltf]") {
  // A string-scraper found "count" / "byteOffset" inside `extras` / the name string first.
  std::string j = kKhronosMinimal;
  const std::string acc = R"({ "bufferView" : 1, "byteOffset" : 0, "componentType" : 5126, "count" : 3, "type" : "VEC3",)";
  const size_t at = j.find(acc);
  REQUIRE(at != std::string::npos);
  j.replace(at, acc.size(),
            R"({ "name" : "\"count\":999", "extras" : { "count" : 500000, "byteOffset" : 4 }, "bufferView" : 1,
                "byteOffset" : 0, "componentType" : 5126, "count" : 3, "type" : "VEC3",)");
  const auto r = load_text("keys.gltf", j);
  INFO(r.error);
  REQUIRE(r.ok);
  REQUIRE(r.mesh.vertex_count() == 3);
  REQUIRE(has_vertex(r.mesh, 1, 0, 0));
}

TEST_CASE("H-13: glTF accessors are bounded by their own bufferView", "[h13][gltf]") {
  SECTION("POSITION reading past its view (but inside the buffer) is rejected") {
    // View 1 is shrunk to 24 bytes: 3 VEC3 floats (36 bytes) no longer fit.
    std::string j = kKhronosMinimal;
    const std::string v1 = R"("byteOffset" : 8, "byteLength" : 36)";
    j.replace(j.find(v1), v1.size(), R"("byteOffset" : 8, "byteLength" : 24)");
    const auto r = load_text("view.gltf", j);
    REQUIRE_FALSE(r.ok);
    REQUIRE(r.error.find("POSITION accessor invalid") != std::string::npos);
  }
  SECTION("indices reading past their view (into the positions) are rejected") {
    std::string j = kKhronosMinimal;
    const std::string c = R"("componentType" : 5123, "count" : 3)";
    j.replace(j.find(c), c.size(), R"("componentType" : 5123, "count" : 6)");
    const auto r = load_text("idxview.gltf", j);
    REQUIRE_FALSE(r.ok);
    REQUIRE(r.error.find("indices buffer truncated") != std::string::npos);
  }
  SECTION("a buffer view past its buffer's declared byteLength is unusable") {
    std::string j = kKhronosMinimal;
    const std::string bl = R"("byteLength" : 44 })";
    j.replace(j.find(bl), bl.size(), R"("byteLength" : 40 })");
    REQUIRE_FALSE(load_text("buflen.gltf", j).ok);
  }
  SECTION("out-of-range indices drop their triangle") {
    // Indices 0,1,2 -> 0,1,7 (base64 of the first 6 bytes: 00 00 01 00 07 00).
    std::string j = kKhronosMinimal;
    j.replace(j.find("AAABAAIA"), 8, "AAABAAcA");
    const auto r = load_text("badidx.gltf", j);
    REQUIRE_FALSE(r.ok);  // the only triangle is dropped -> no triangles
  }
  SECTION("malformed JSON is a clear error") {
    const auto r = load_text("bad.gltf", std::string(kKhronosMinimal).substr(0, 200));
    REQUIRE_FALSE(r.ok);
    REQUIRE(r.error.find("JSON") != std::string::npos);
  }
}

namespace {
std::string base64(const std::vector<uint8_t>& d) {
  static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  size_t i = 0;
  for (; i + 2 < d.size(); i += 3) {
    const uint32_t v = (uint32_t{d[i]} << 16) | (uint32_t{d[i + 1]} << 8) | d[i + 2];
    for (int k = 3; k >= 0; --k) out.push_back(tbl[(v >> (6 * k)) & 63]);
  }
  if (i < d.size()) {
    const uint32_t v = (uint32_t{d[i]} << 16) | (i + 1 < d.size() ? uint32_t{d[i + 1]} << 8 : 0u);
    out.push_back(tbl[(v >> 18) & 63]);
    out.push_back(tbl[(v >> 12) & 63]);
    out.push_back(i + 1 < d.size() ? tbl[(v >> 6) & 63] : '=');
    out.push_back('=');
  }
  return out;
}
}  // namespace

TEST_CASE("H-13 review: an instancing DAG cannot blow up the index buffer", "[h13][gltf]") {
  // One 3-vertex mesh with 30,000 byte indices, instanced through a 16-level DAG
  // (each node lists its child twice): 32,768 instances, ~98k vertices (under the vertex cap) but
  // ~983M indices (3.9 GB). Must be rejected quickly, not allocated.
  const size_t nidx = 30000;
  std::vector<uint8_t> buf(36 + nidx);
  const float v[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
  std::memcpy(buf.data(), v, 36);
  for (size_t i = 0; i < nidx; ++i) buf[36 + i] = static_cast<uint8_t>(i % 3);
  std::string nodes;
  const int levels = 16;
  for (int i = 0; i < levels; ++i) {
    if (i) nodes += ",";
    nodes += (i + 1 < levels) ? "{\"children\":[" + std::to_string(i + 1) + "," + std::to_string(i + 1) + "]}"
                              : std::string("{\"mesh\":0}");
  }
  const std::string json =
      std::string(R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[)") + nodes +
      R"(],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)" +
      R"("buffers":[{"uri":"data:application/octet-stream;base64,)" + base64(buf) + R"(","byteLength":)" +
      std::to_string(buf.size()) + R"(}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},)" +
      R"({"buffer":0,"byteOffset":36,"byteLength":)" + std::to_string(nidx) + R"(}],)" +
      R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)" +
      R"({"bufferView":1,"componentType":5121,"count":)" + std::to_string(nidx) + R"(,"type":"SCALAR"}]})";
  const auto t0 = std::chrono::steady_clock::now();
  const auto r = load_text("dag.gltf", json);
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  REQUIRE_FALSE(r.ok);
  REQUIRE(r.error.find("indices") != std::string::npos);
  REQUIRE(secs < 10.0);

  // The same file with 4 levels (8 instances) loads.
  std::string small_nodes;
  for (int i = 0; i < 4; ++i) {
    if (i) small_nodes += ",";
    small_nodes += (i + 1 < 4) ? "{\"children\":[" + std::to_string(i + 1) + "," + std::to_string(i + 1) + "]}"
                               : std::string("{\"mesh\":0}");
  }
  std::string small = json;
  small.replace(small.find(nodes), nodes.size(), small_nodes);
  const auto ok = load_text("dag_small.gltf", small);
  INFO(ok.error);
  REQUIRE(ok.ok);
  REQUIRE(ok.mesh.vertex_count() == 24);
  REQUIRE(ok.mesh.indices.size() == 8 * nidx);
}

TEST_CASE("BL-037: glTF parts that are not plain triangles are counted, not dropped in silence", "[mesh][gltf][bl037]") {
  std::string json = kKhronosMinimal;
  REQUIRE(load_text("plain.gltf", json).skipped_parts == 0);

  const std::string triangles = R"({ "attributes" : { "POSITION" : 1 }, "indices" : 0 })";
  const std::string strip = R"({ "attributes" : { "POSITION" : 1 }, "indices" : 0, "mode" : 5 })";
  const std::string lines = R"({ "attributes" : { "POSITION" : 1 }, "mode" : 1 })";
  json.replace(json.find(triangles), triangles.size(), triangles + "," + strip + "," + lines);
  // The same mesh placed twice: its two skipped parts still count once each.
  const std::string node = R"("nodes" : [ { "mesh" : 0 } ])";
  json.replace(json.find(node), node.size(), R"("nodes" : [ { "mesh" : 0, "children" : [ 1 ] }, { "mesh" : 0 } ])");
  const auto mixed = load_text("mixed.gltf", json);
  INFO(mixed.error);
  REQUIRE(mixed.ok);
  CHECK(mixed.mesh.triangle_count() == 2);
  CHECK(mixed.skipped_parts == 2);

  std::string only_strip = kKhronosMinimal;
  only_strip.replace(only_strip.find(triangles), triangles.size(), strip);
  const auto none = load_text("strip.gltf", only_strip);
  REQUIRE_FALSE(none.ok);
  CHECK(none.error.find("triangle strips") != std::string::npos);
}
