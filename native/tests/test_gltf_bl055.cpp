// BL-055: a glTF whose node DAG instances a mesh exponentially often is rejected from a count of
// its instanced vertices and indices, before any of them is allocated. Before, the loader grew its
// buffers up to the 2^29-index cap first (2-4 GB), which threw std::bad_alloc in a busy process.
//
// This test binary replaces the global `operator new` to record the largest single request made
// while `AllocWatch` is active, so the "no large allocation" claim is measured, not assumed.
#include <catch2/catch_test_macros.hpp>

#include "cnori/file_io.hpp"
#include "cnori/mesh.hpp"
#include "cnori/system_info.hpp"

#include <atomic>
#include <cstdint>
#if defined(_MSC_VER)
#include <malloc.h>  // _msize
#endif
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <string>
#include <vector>

namespace {

std::atomic<bool> g_watch{false};
std::atomic<size_t> g_largest{0};
std::atomic<size_t> g_total{0};
// BL-084 review: live bytes / blocks while watching (MSVC only: needs the block size on free).
std::atomic<int64_t> g_live{0}, g_live_peak{0}, g_blocks{0}, g_blocks_peak{0};

void raise_peak(std::atomic<int64_t>& peak, int64_t v) noexcept {
  int64_t cur = peak.load(std::memory_order_relaxed);
  while (v > cur && !peak.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
  }
}

void note(size_t n, void* p) noexcept {
  if (!g_watch.load(std::memory_order_relaxed)) return;
  g_total.fetch_add(n, std::memory_order_relaxed);
  size_t cur = g_largest.load(std::memory_order_relaxed);
  while (n > cur && !g_largest.compare_exchange_weak(cur, n, std::memory_order_relaxed)) {
  }
#if defined(_MSC_VER)
  raise_peak(g_live_peak, g_live.fetch_add(static_cast<int64_t>(_msize(p)), std::memory_order_relaxed) +
                              static_cast<int64_t>(_msize(p)));
  raise_peak(g_blocks_peak, g_blocks.fetch_add(1, std::memory_order_relaxed) + 1);
#else
  (void)p;
#endif
}

void unnote(void* p) noexcept {
#if defined(_MSC_VER)
  if (!p || !g_watch.load(std::memory_order_relaxed)) return;
  g_live.fetch_sub(static_cast<int64_t>(_msize(p)), std::memory_order_relaxed);
  g_blocks.fetch_sub(1, std::memory_order_relaxed);
#else
  (void)p;
#endif
}

}  // namespace

// Replaceable global allocation functions (every other form forwards to these by default).
void* operator new(size_t n) {
  if (void* p = std::malloc(n ? n : 1)) {
    note(n, p);
    return p;
  }
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept {
  unnote(p);
  std::free(p);
}
void operator delete(void* p, size_t) noexcept {
  unnote(p);
  std::free(p);
}

namespace fs = std::filesystem;

namespace {

/// Records the largest single `operator new` request, and the sum of all of them, made during its
/// lifetime. (`AlignedBuffer` columns use `aligned_alloc_bytes`, not `operator new`.)
struct AllocWatch {
  AllocWatch() {
    g_largest.store(0);
    g_total.store(0);
    g_live.store(0);
    g_live_peak.store(0);
    g_blocks.store(0);
    g_blocks_peak.store(0);
    g_watch.store(true);
  }
  ~AllocWatch() { g_watch.store(false); }
  size_t largest() const { return g_largest.load(); }
  size_t total() const { return g_total.load(); }
  /// Peak bytes and blocks held from `operator new` while watching (0 where unsupported).
  int64_t live_peak() const { return g_live_peak.load(); }
  int64_t blocks_peak() const { return g_blocks_peak.load(); }
};

fs::path tmp_file(const std::string& name) {
  const fs::path dir = fs::temp_directory_path() / "cnori_gltf_bl055";
  fs::create_directories(dir);
  return dir / name;
}

std::string third_party(const std::string& name) {
  return (fs::path(CNORI_REPO_ROOT_STR) / "native" / "tests" / "data" / "gltf_thirdparty" / name).string();
}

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

/// One mesh of `nverts` vertices (a fan of degenerate-free triangles) and `nidx` byte indices,
/// instanced 2^(levels-1) times through a DAG in which every node lists its child twice.
std::string dag_gltf(int levels, uint32_t nverts, uint32_t nidx) {
  std::vector<uint8_t> buf(size_t{nverts} * 12 + nidx);
  for (uint32_t i = 0; i < nverts; ++i) {
    const float v[3] = {static_cast<float>(i % 7), static_cast<float>(i / 7), 0.0f};
    std::memcpy(buf.data() + size_t{i} * 12, v, 12);
  }
  for (uint32_t i = 0; i < nidx; ++i) buf[size_t{nverts} * 12 + i] = static_cast<uint8_t>(i % 3);
  std::string nodes;
  for (int i = 0; i < levels; ++i) {
    if (i) nodes += ",";
    nodes += (i + 1 < levels) ? "{\"children\":[" + std::to_string(i + 1) + "," + std::to_string(i + 1) + "]}"
                              : std::string("{\"mesh\":0}");
  }
  const std::string vbytes = std::to_string(size_t{nverts} * 12);
  return std::string(R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[)") + nodes +
         R"(],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)" +
         R"("buffers":[{"uri":"data:application/octet-stream;base64,)" + base64(buf) + R"(","byteLength":)" +
         std::to_string(buf.size()) + R"(}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)" + vbytes +
         R"(},{"buffer":0,"byteOffset":)" + vbytes + R"(,"byteLength":)" + std::to_string(nidx) + R"(}],)" +
         R"("accessors":[{"bufferView":0,"componentType":5126,"count":)" + std::to_string(nverts) +
         R"(,"type":"VEC3"},{"bufferView":1,"componentType":5121,"count":)" + std::to_string(nidx) +
         R"(,"type":"SCALAR"}]})";
}

cnori::MeshLoadResult load_text(const std::string& name, const std::string& json) {
  const fs::path p = tmp_file(name);
  std::ofstream(p, std::ios::binary | std::ios::trunc) << json;
  return cnori::load_triangle_mesh(cnori::path_to_utf8(p), false);
}

constexpr size_t kSmallAlloc = size_t{64} << 20;  // far below the GB-sized buffers of the old path

}  // namespace

TEST_CASE("BL-055: an instancing DAG over the index cap is rejected without a large allocation", "[bl055][gltf]") {
  // 3 vertices, 30,000 indices, 2^15 = 32,768 instances: ~983M indices (> 2^29), ~98k vertices.
  const std::string json = dag_gltf(16, 3, 30000);
  const fs::path p = tmp_file("dag_indices.gltf");
  std::ofstream(p, std::ios::binary | std::ios::trunc) << json;
  cnori::MeshLoadResult r;
  size_t largest = 0;
  {
    AllocWatch w;
    r = cnori::load_triangle_mesh(cnori::path_to_utf8(p), false);
    largest = w.largest();
  }
  INFO("largest single allocation " << largest << " bytes");
  REQUIRE_FALSE(r.ok);
  CHECK(r.error == "glTF/GLB instances more indices than supported");
  CHECK(largest < kSmallAlloc);
}

TEST_CASE("BL-055: an instancing DAG over the vertex cap is rejected without a large allocation", "[bl055][gltf]") {
  // 30,000 vertices (3 indices), 2^14 = 16,384 instances: ~492M vertices (> 2^28).
  const std::string json = dag_gltf(15, 30000, 3);
  const fs::path p = tmp_file("dag_vertices.gltf");
  std::ofstream(p, std::ios::binary | std::ios::trunc) << json;
  cnori::MeshLoadResult r;
  size_t largest = 0;
  {
    AllocWatch w;
    r = cnori::load_triangle_mesh(cnori::path_to_utf8(p), false);
    largest = w.largest();
  }
  INFO("largest single allocation " << largest << " bytes");
  REQUIRE_FALSE(r.ok);
  CHECK(r.error == "glTF/GLB instances more vertices than supported");
  CHECK(largest < kSmallAlloc);
}

TEST_CASE("BL-055: a DAG under the caps loads every instance", "[bl055][gltf]") {
  // 2^5 = 32 instances of a 9-vertex, 300-index mesh.
  const auto r = load_text("dag_ok.gltf", dag_gltf(6, 9, 300));
  INFO(r.error);
  REQUIRE(r.ok);
  CHECK(r.mesh.vertex_count() == 32u * 9u);
  CHECK(r.mesh.indices.size() == 32u * 300u);
  for (size_t i = 0; i < r.mesh.indices.size(); ++i) {
    // Instance k's indices point into its own copy of the vertices.
    REQUIRE(r.mesh.indices[i] / 9u == i / 300u);
  }
}

TEST_CASE("BL-055: a third-party instanced glTF still loads exactly, and round-trips through GLB", "[bl055][gltf]") {
  // Khronos SimpleMeshes: one triangle instanced by two root nodes.
  const auto r = cnori::load_triangle_mesh(third_party("SimpleMeshes.gltf"), false);
  INFO(r.error);
  REQUIRE(r.ok);
  REQUIRE(r.mesh.vertex_count() == 6);
  REQUIRE(r.mesh.indices == std::vector<uint32_t>({0, 1, 2, 3, 4, 5}));

  const fs::path out = tmp_file("simple_roundtrip.glb");
  std::string err;
  REQUIRE(cnori::save_triangle_mesh(r.mesh, cnori::path_to_utf8(out), true, &err));
  const auto back = cnori::load_triangle_mesh(cnori::path_to_utf8(out), false);
  INFO(back.error);
  REQUIRE(back.ok);
  REQUIRE(back.mesh.indices == r.mesh.indices);
  for (size_t i = 0; i < r.mesh.vertex_count(); ++i) {
    CHECK(back.mesh.vx[i] == r.mesh.vx[i]);
    CHECK(back.mesh.vy[i] == r.mesh.vy[i]);
    CHECK(back.mesh.vz[i] == r.mesh.vz[i]);
  }
}

// --- BL-084: the instanced output is bounded by the machine's RAM, and staged as float ---------

TEST_CASE("BL-084: the instancing RAM bound", "[bl084][gltf]") {
  using cnori::detail::gltf_instancing_fits_ram;
  using cnori::detail::mesh_load_peak_bytes;
  constexpr uint64_t GiB = uint64_t{1} << 30;
  STATIC_CHECK(mesh_load_peak_bytes(1, 0) == 48);
  STATIC_CHECK(mesh_load_peak_bytes(0, 1) == 128);
  // Just under both fixed caps: a ~81 GB load peak, which a 16 GB machine must refuse.
  CHECK_FALSE(gltf_instancing_fits_ram(uint64_t{1} << 28, uint64_t{1} << 29, 16 * GiB));
  CHECK(gltf_instancing_fits_ram(uint64_t{1} << 28, uint64_t{1} << 29, 128 * GiB));
  // A 1M-vertex, 6M-index mesh (~816 MB peak) fits a 4 GB old PC.
  CHECK(gltf_instancing_fits_ram(1'000'000, 6'000'000, 4 * GiB));
  // Exactly three quarters is allowed, one byte more is not.
  CHECK(gltf_instancing_fits_ram(0, 3, 512));
  CHECK_FALSE(gltf_instancing_fits_ram(0, 3, 508));
  // Unknown RAM: only the fixed caps apply.
  CHECK(gltf_instancing_fits_ram(uint64_t{1} << 28, uint64_t{1} << 29, 0));
}

TEST_CASE("BL-084: an instancing DAG under the caps but over this machine's RAM is rejected without a large allocation",
          "[bl084][gltf]") {
  // 3,000 vertices and 6,000 indices, 2^15 = 32,768 instances: ~98M vertices and ~197M indices,
  // under both caps, with a ~29.9 GB load peak.
  constexpr uint64_t kInstances = uint64_t{1} << 15;
  const uint64_t ram = cnori::get_system_info().total_ram_bytes;
  if (ram == 0 || cnori::detail::gltf_instancing_fits_ram(kInstances * 3000, kInstances * 6000, ram)) {
    SKIP("this machine has enough RAM (" << ram << " bytes) for the test mesh");
  }
  const std::string json = dag_gltf(16, 3000, 6000);
  const fs::path p = tmp_file("dag_ram.gltf");
  std::ofstream(p, std::ios::binary | std::ios::trunc) << json;
  cnori::MeshLoadResult r;
  size_t largest = 0;
  {
    AllocWatch w;
    r = cnori::load_triangle_mesh(cnori::path_to_utf8(p), false);
    largest = w.largest();
  }
  INFO("largest single allocation " << largest << " bytes");
  REQUIRE_FALSE(r.ok);
  CHECK(r.error == "glTF/GLB instances a mesh too large for this computer's memory");
  CHECK(largest < kSmallAlloc);
}

TEST_CASE("BL-084: instanced vertices are staged as float, without a double copy", "[bl084][gltf]") {
  // 2^10 = 1,024 instances of a 3,000-vertex, 3-index mesh: 3,072,000 vertices.
  const std::string json = dag_gltf(11, 3000, 3);
  const fs::path p = tmp_file("dag_staging.gltf");
  std::ofstream(p, std::ios::binary | std::ios::trunc) << json;
  cnori::MeshLoadResult r;
  size_t total = 0;
  {
    AllocWatch w;
    r = cnori::load_triangle_mesh(cnori::path_to_utf8(p), false);
    total = w.total();
  }
  INFO(r.error);
  REQUIRE(r.ok);
  const size_t v = r.mesh.vertex_count();
  REQUIRE(v == 1024u * 3000u);
  // The normals pass's double accumulator is 24 B per vertex; double staging added 24 more.
  INFO("operator new total " << total << " bytes for " << v << " vertices");
  CHECK(total < v * 36);
  // Each instance is an exact copy of the source vertices (identity transforms, no shift).
  for (size_t i = 0; i < v; ++i) {
    const size_t k = i % 3000;
    REQUIRE(r.mesh.vx[i] == static_cast<float>(k % 7));
    REQUIRE(r.mesh.vy[i] == static_cast<float>(k / 7));
    REQUIRE(r.mesh.vz[i] == 0.0f);
  }
}

TEST_CASE("BL-084 review: the load-peak estimate covers a triangle soup's normals pass", "[bl084][gltf]") {
#if !defined(_MSC_VER)
  SKIP("needs _msize to track live heap bytes");
#else
  // Every triangle has its own vertices (non-indexed or instanced glTF): one edge per index, the
  // worst case for the edge map. Sizes where the map's bucket array is large relative to it.
  for (const size_t tris : {size_t{150'000}, size_t{300'000}, size_t{700'000}}) {
    cnori::TriangleMesh m;
    m.resize_vertices(tris * 3);
    m.indices.resize(tris * 3);
    for (size_t i = 0; i < tris * 3; ++i) {
      const size_t k = i % 3;
      m.vx[i] = static_cast<float>(i / 3) + (k == 1 ? 1.0f : 0.0f);
      m.vy[i] = k == 2 ? 1.0f : 0.0f;
      m.vz[i] = 0.0f;
      m.indices[i] = static_cast<uint32_t>(i);
    }
    int64_t live_peak = 0, blocks_peak = 0;
    {
      AllocWatch w;
      m.compute_normals_and_pseudonormals();
      live_peak = w.live_peak();
      blocks_peak = w.blocks_peak();
    }
    const uint64_t nv = m.vertex_count(), ni = m.indices.size();
    // Held before the pass (positions, indices) and the aligned normal columns it adds; the
    // heap's own header per block (16 B on 64-bit Windows).
    const uint64_t columns = nv * 24 + ni * 4;
    const uint64_t measured = static_cast<uint64_t>(live_peak) + static_cast<uint64_t>(blocks_peak) * 16 + columns;
    INFO(tris << " triangles: measured " << measured << " B (operator new peak " << live_peak << ", "
              << blocks_peak << " blocks), estimate " << cnori::detail::mesh_load_peak_bytes(nv, ni) << " B");
    CHECK(measured <= cnori::detail::mesh_load_peak_bytes(nv, ni));
  }
#endif
}
