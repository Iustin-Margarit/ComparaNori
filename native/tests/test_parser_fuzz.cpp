// H-13: malformed-input replay ("fuzz corpus") for every parser. Each seed is a valid file written
// by our own writers; deterministic mutants (truncations, byte flips, header numbers replaced by
// huge / negative values) are loaded through the public loaders. Every mutant must be rejected or
// loaded without a crash, an escaping exception, a >1 GB allocation or a multi-second stall
// (AGENTS §2a #9: parsers validate every offset, size and count against the file size).
#include <algorithm>
#include <catch2/catch_test_macros.hpp>

#include "cnori/file_io.hpp"
#include "cnori/geospatial_io.hpp"
#include "cnori/io.hpp"
#include "cnori/mesh.hpp"
#include "cnori/octree.hpp"
#include "cnori/synthetic.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

namespace fs = std::filesystem;

namespace {

/// Caps this test process at 1.5 GB of committed memory (Windows job object), so a parser that
/// trusts a huge count fails its allocation (std::bad_alloc, reported as a thrown exception)
/// instead of quietly committing gigabytes. ctest runs every test case in its own process.
void cap_process_memory() {
#ifdef _WIN32
  static const bool done = [] {
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (!job) return false;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION lim{};
    lim.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    lim.ProcessMemoryLimit = size_t{1536} << 20;
    SetInformationJobObject(job, JobObjectExtendedLimitInformation, &lim, sizeof(lim));
    return AssignProcessToJobObject(job, GetCurrentProcess()) != 0;
  }();
  (void)done;
#endif
}

/// The mutant being loaded, for post-mortem when a parser crashes the process.
void trace(const std::string& what) {
  std::ofstream f(fs::temp_directory_path() / "cnori-fuzz-last.txt", std::ios::trunc);
  f << what << std::endl;
}

std::vector<uint8_t> read_all(const std::string& p) {
  std::ifstream f(cnori::utf8_path(p), std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void write_all(const std::string& p, const std::vector<uint8_t>& d) {
  std::ofstream f(cnori::utf8_path(p), std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(d.data()), static_cast<std::streamsize>(d.size()));
}

struct Mutant {
  std::string what;
  std::vector<uint8_t> bytes;
};

/// Deterministic mutants of `seed`.
/// Text numbers are replaced in [num_lo, num_hi) (default: the first KB, where text headers live).
std::vector<Mutant> mutants(const std::vector<uint8_t>& seed, uint32_t rng_seed, bool text_header,
                            size_t num_lo = 0, size_t num_hi = 1024) {
  std::vector<Mutant> out;
  const size_t n = seed.size();
  // Truncations: every byte of the first 600, then 48 cuts across the file.
  for (size_t cut = 0; cut < std::min<size_t>(n, 600); cut += (cut < 200 ? 1 : 7)) {
    out.push_back({"truncate@" + std::to_string(cut), std::vector<uint8_t>(seed.begin(), seed.begin() + cut)});
  }
  for (int k = 1; k < 48; ++k) {
    const size_t cut = n * static_cast<size_t>(k) / 48;
    out.push_back({"truncate@" + std::to_string(cut), std::vector<uint8_t>(seed.begin(), seed.begin() + cut)});
  }
  // Byte flips: mostly in the header region, some anywhere.
  std::mt19937 rng(rng_seed);
  const uint8_t interesting[] = {0x00, 0xFF, 0x7F, 0x80, 0xFE, 0x01};
  for (int k = 0; k < 400; ++k) {
    Mutant m{"", seed};
    const size_t span = (k % 4 == 3) ? n : std::min<size_t>(n, 2048);
    const int flips = 1 + static_cast<int>(rng() % 4);
    for (int f = 0; f < flips && span > 0; ++f) {
      const size_t pos = rng() % span;
      const uint8_t v = (rng() % 2) ? interesting[rng() % 6] : static_cast<uint8_t>(rng());
      m.bytes[pos] = v;
      m.what += "flip@" + std::to_string(pos) + "=" + std::to_string(v) + " ";
    }
    out.push_back(std::move(m));
  }
  // Header numbers replaced by huge / negative / overflowing values (text headers).
  if (text_header) {
    const char* repl[] = {"4294967295", "18446744073709551615", "-1", "99999999999999999999999", "2147483648", "0"};
    const size_t limit = std::min<size_t>(n, num_hi);
    for (size_t i = num_lo; i < limit; ++i) {
      if (seed[i] < '0' || seed[i] > '9' || (i > 0 && seed[i - 1] >= '0' && seed[i - 1] <= '9')) continue;
      size_t j = i;
      while (j < n && seed[j] >= '0' && seed[j] <= '9') ++j;
      for (const char* r : repl) {
        Mutant m{"number@" + std::to_string(i) + "=" + r, {}};
        m.bytes.assign(seed.begin(), seed.begin() + i);
        m.bytes.insert(m.bytes.end(), r, r + std::strlen(r));
        m.bytes.insert(m.bytes.end(), seed.begin() + j, seed.end());
        out.push_back(std::move(m));
      }
    }
  }
  return out;
}

struct TempDir {
  fs::path path;
  TempDir() {
    static int counter = 0;
    path = fs::temp_directory_path() / ("cnori-fuzz-" + std::to_string(++counter));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  std::string file(const std::string& name) const { return cnori::path_to_utf8(path / name); }
};

/// CRC-32C (Castagnoli), bitwise reference.
uint32_t crc32c(const uint8_t* p, size_t n) {
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; ++i) {
    c ^= p[i];
    for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
  }
  return ~c;
}

/// Re-seals every 1024-byte E57 page with a valid big-endian CRC-32C, so mutants get past the
/// checksum gate and reach the XML / section parsing.
void e57_reseal(std::vector<uint8_t>& d) {
  if (d.size() % 1024 != 0) return;
  for (size_t p = 0; p < d.size(); p += 1024) {
    const uint32_t c = crc32c(d.data() + p, 1020);
    d[p + 1020] = static_cast<uint8_t>(c >> 24);
    d[p + 1021] = static_cast<uint8_t>(c >> 16);
    d[p + 1022] = static_cast<uint8_t>(c >> 8);
    d[p + 1023] = static_cast<uint8_t>(c);
  }
}

/// Replays every mutant of `seed_path` through `load` at `target` (same extension).
void replay(const std::string& seed_path, const std::string& target, bool text_header, uint32_t rng_seed,
            const std::function<void(const std::string&)>& load, size_t num_lo = 0, size_t num_hi = 1024,
            const std::function<void(std::vector<uint8_t>&)>& fixup = {},
            const std::vector<uint8_t>* seed_bytes = nullptr) {
  const auto seed = seed_bytes ? *seed_bytes : read_all(seed_path);
  REQUIRE(seed.size() > 16);
  cap_process_memory();
  for (Mutant m : mutants(seed, rng_seed, text_header, num_lo, num_hi)) {
    INFO("format " << fs::path(target).extension().string() << ", mutant " << m.what);
    trace(seed_path + " :: " + m.what);
    if (fixup) fixup(m.bytes);
    write_all(target, m.bytes);
    const auto t0 = std::chrono::steady_clock::now();
    CHECK_NOTHROW(load(target));
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (secs >= 5.0) {
      // A parser stall is deterministic; a one-off stall (on-access AV scan of the fresh file,
      // machine load) is not. Re-time once before flagging the mutant.
      const auto t1 = std::chrono::steady_clock::now();
      try { load(target); } catch (...) {}
      secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    }
    CHECK(secs < 5.0);
    if (secs >= 5.0) write_all(cnori::path_to_utf8(fs::temp_directory_path() / ("cnori-fuzz-slow" + fs::path(target).extension().string())), m.bytes);
  }
}

cnori::PointCloud seed_cloud() {
  cnori::SyntheticSceneOptions o;
  o.point_count = 1500;
  o.include_normals = true;
  o.seed = 3;
  return cnori::generate_synthetic_scene(o);
}

void load_cloud(const std::string& p) { (void)cnori::load_point_cloud(p); }
void load_mesh(const std::string& p) { (void)cnori::load_triangle_mesh(p); }
void load_vec(const std::string& p) { (void)cnori::load_vector_polylines(p); }
void load_lines(const std::string& p) { (void)cnori::load_line_geometry(p); }

}  // namespace

TEST_CASE("H-13: point cloud parsers survive malformed files", "[h13][fuzz]") {
  TempDir dir;
  const auto cloud = seed_cloud();
  // BL-118: the same with named scalar fields and LAS record fields (extra bytes, extension fields).
  auto fields = cloud;
  fields.gps_time.resize_uninitialized(fields.size());
  fields.las_info.resize_uninitialized(fields.size());
  auto& extra = fields.add_scalar_field("C2C_Distance", fields.size());
  for (size_t i = 0; i < fields.size(); ++i) {
    fields.gps_time[i] = 1000.0 + static_cast<double>(i);
    cnori::LasPointInfo info;
    info.point_source_id = static_cast<uint16_t>(i);
    fields.las_info[i] = info;
    extra.values[i] = static_cast<float>(i) * 0.5f;
  }
  struct Case {
    const char* ext;
    bool text;
    std::function<bool(const std::string&)> write;
  };
  const std::vector<Case> cases = {
      {"ply", true, [&](const std::string& p) { return cnori::save_ply(cloud, p, true); }},
      {"ply", true, [&](const std::string& p) { return cnori::save_ply(cloud, p, false); }},
      {"xyz", true, [&](const std::string& p) { return cnori::save_ascii(cloud, p, ' '); }},
      {"csv", true, [&](const std::string& p) { return cnori::save_ascii(cloud, p, ','); }},
      {"ptx", true, [&](const std::string& p) { return cnori::save_ptx(cloud, p); }},
      {"las", false, [&](const std::string& p) { return cnori::save_las_laz(cloud, p, false); }},
      {"laz", false, [&](const std::string& p) { return cnori::save_las_laz(cloud, p, true); }},
      {"e57", false, [&](const std::string& p) { return cnori::save_e57(cloud, p); }},
      {"pcd", true, [&](const std::string& p) { return cnori::save_pcd(cloud, p, false, false); }},
      {"pcd", true, [&](const std::string& p) { return cnori::save_pcd(cloud, p, true, false); }},
      {"pcd", true, [&](const std::string& p) { return cnori::save_pcd(cloud, p, true, true); }},
      {"las", false, [&](const std::string& p) { return cnori::save_las_laz(fields, p, false); }},
      {"laz", false, [&](const std::string& p) { return cnori::save_las_laz(fields, p, true); }},
      {"ply", true, [&](const std::string& p) { return cnori::save_ply(fields, p, true); }},
      {"xyz", true, [&](const std::string& p) { return cnori::save_ascii(fields, p, ' '); }},
      {"pcd", true, [&](const std::string& p) { return cnori::save_pcd(fields, p, true, false); }},
  };
  uint32_t k = 0;
  for (const Case& c : cases) {
    ++k;
    const std::string seed = dir.file("seed" + std::to_string(k) + "." + c.ext);
    REQUIRE(c.write(seed));
    REQUIRE(cnori::load_point_cloud(seed).ok);
    replay(seed, dir.file("mut." + std::string(c.ext)), c.text, 100 + k, load_cloud);
  }
}

/// E57 pages carry 1020 payload bytes + a CRC: the logical stream is the payloads concatenated.
std::vector<uint8_t> e57_logical(const std::vector<uint8_t>& phys) {
  std::vector<uint8_t> out;
  for (size_t p = 0; p + 1024 <= phys.size(); p += 1024) out.insert(out.end(), phys.begin() + p, phys.begin() + p + 1020);
  return out;
}

std::vector<uint8_t> e57_pages(const std::vector<uint8_t>& logical) {
  std::vector<uint8_t> out;
  for (size_t off = 0; off < logical.size(); off += 1020) {
    std::vector<uint8_t> pg(1024, 0);
    std::memcpy(pg.data(), logical.data() + off, std::min<size_t>(1020, logical.size() - off));
    out.insert(out.end(), pg.begin(), pg.end());
  }
  e57_reseal(out);
  return out;
}

/// Builds an E57 file from `bytes` (the seed) whose XML section (the last one, at logical offset
/// `xml_log`) is replaced by `xml`; header lengths are updated and every page is resealed.
std::vector<uint8_t> e57_with_xml(const std::vector<uint8_t>& bytes, uint64_t xml_log, const std::vector<uint8_t>& xml) {
  std::vector<uint8_t> logical = e57_logical(bytes);
  logical.resize(static_cast<size_t>(xml_log));
  logical.insert(logical.end(), xml.begin(), xml.end());
  const uint64_t xml_len = xml.size();
  const uint64_t phys_len = (logical.size() + 1019) / 1020 * 1024;
  std::memcpy(logical.data() + 16, &phys_len, 8);
  std::memcpy(logical.data() + 32, &xml_len, 8);
  return e57_pages(logical);
}

TEST_CASE("H-13: E57 mutants with valid page checksums reach the XML and section parsers", "[h13][fuzz]") {
  TempDir dir;
  const std::string seed = dir.file("seed.e57");
  auto seed_pc = seed_cloud();
  auto& extra = seed_pc.add_scalar_field("C2C_Distance", seed_pc.size());  // BL-118: an extension field
  std::fill(extra.values.data(), extra.values.data() + seed_pc.size(), 0.5f);
  REQUIRE(cnori::save_e57(seed_pc, seed));
  REQUIRE(cnori::load_point_cloud(seed).ok);
  const auto bytes = read_all(seed);
  // The XML section (physical offset at byte 24, logical length at 32) is the last one we write.
  uint64_t xml_off = 0, xml_len = 0;
  std::memcpy(&xml_off, bytes.data() + 24, 8);
  std::memcpy(&xml_len, bytes.data() + 32, 8);
  const uint64_t xml_log = xml_off / 1024 * 1020 + xml_off % 1024;
  const std::vector<uint8_t> logical = e57_logical(bytes);
  REQUIRE(xml_log + xml_len <= logical.size());
  REQUIRE(logical.size() - (xml_log + xml_len) < 1020);  // only page padding after the XML
  const std::vector<uint8_t> xml(logical.begin() + static_cast<std::ptrdiff_t>(xml_log),
                                 logical.begin() + static_cast<std::ptrdiff_t>(xml_log + xml_len));
  // Sanity: rebuilding with the unchanged XML loads.
  write_all(dir.file("same.e57"), e57_with_xml(bytes, xml_log, xml));
  REQUIRE(cnori::load_point_cloud(dir.file("same.e57")).ok);

  // XML-text mutants (every number, flips, truncations) inside a valid container; plus mutants of
  // the binary sections, resealed so the checksum gate does not hide them.
  replay(seed, dir.file("mut.e57"), true, 150, load_cloud, 0, xml.size(),
         [&](std::vector<uint8_t>& m) { m = e57_with_xml(bytes, xml_log, m); }, &xml);
  const std::vector<uint8_t> binary(logical.begin(), logical.begin() + static_cast<std::ptrdiff_t>(xml_log));
  replay(seed, dir.file("mut.e57"), false, 151, load_cloud, 0, 0,
         [&](std::vector<uint8_t>& m) {
           m.resize(static_cast<size_t>(xml_log), 0);
           m.insert(m.end(), xml.begin(), xml.end());
           m = e57_pages(m);
         }, &binary);

  // A well-formed E57 container whose XML nests 300k elements deep must not overflow the stack.
  std::vector<uint8_t> deep_xml;
  for (int i = 0; i < 300000; ++i) deep_xml.insert(deep_xml.end(), {'<', 'a', '>'});
  const std::vector<uint8_t> deep = e57_with_xml(bytes, xml_log, deep_xml);
  write_all(dir.file("deep.e57"), deep);
  cnori::LoadResult r;
  CHECK_NOTHROW(r = cnori::load_point_cloud(dir.file("deep.e57")));
  CHECK_FALSE(r.ok);
}

TEST_CASE("H-13: mesh parsers survive malformed files", "[h13][fuzz]") {
  TempDir dir;
  const auto mesh = cnori::make_icosphere_mesh(1.0f, 2);
  struct Case {
    const char* ext;
    bool binary;
    bool text;
  };
  const Case cases[] = {{"obj", false, true}, {"stl", true, false}, {"stl", false, true},
                        {"ply", true, true},  {"ply", false, true}, {"glb", true, false}};
  uint32_t k = 0;
  for (const Case& c : cases) {
    ++k;
    const std::string seed = dir.file("seed" + std::to_string(k) + "." + c.ext);
    REQUIRE(cnori::save_triangle_mesh(mesh, seed, c.binary));
    REQUIRE(cnori::load_triangle_mesh(seed).ok);
    replay(seed, dir.file("mut." + std::string(c.ext)), c.text, 200 + k, load_mesh);
  }
  // A .gltf with an embedded buffer and a TRS node hierarchy: every JSON number is mutated.
  const std::string gltf = dir.file("seed.gltf");
  {
    std::ofstream f(cnori::utf8_path(gltf), std::ios::binary);
    f << R"({"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"children":[1],"translation":[1,2,3]},)"
      << R"({"mesh":0,"rotation":[0,0,0.7071,0.7071],"scale":[2,2,2]}],)"
      << R"("meshes":[{"primitives":[{"attributes":{"POSITION":1},"indices":0}]}],)"
      << R"("buffers":[{"uri":"data:application/octet-stream;base64,AAABAAIAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAACAPwAAAAA=","byteLength":44}],)"
      << R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":6},{"buffer":0,"byteOffset":8,"byteLength":36}],)"
      << R"("accessors":[{"bufferView":0,"byteOffset":0,"componentType":5123,"count":3,"type":"SCALAR"},)"
      << R"({"bufferView":1,"byteOffset":0,"componentType":5126,"count":3,"type":"VEC3"}],"asset":{"version":"2.0"}})";
  }
  REQUIRE(cnori::load_triangle_mesh(gltf).ok);
  replay(gltf, dir.file("mut.gltf"), true, 299, load_mesh, 0, 4096);
}

TEST_CASE("BL-055: glTF instancing DAGs survive mutation and a hostile one is rejected", "[h13][fuzz][bl055]") {
  TempDir dir;
  // Seed: one triangle (the H-13 seed's buffer) instanced 2^5 = 32 times through a DAG in which every
  // node lists its child twice. Mutants change child indices, accessor counts and buffer sizes.
  std::string nodes;
  for (int i = 0; i < 6; ++i) {
    if (i) nodes += ",";
    nodes += (i + 1 < 6) ? "{\"children\":[" + std::to_string(i + 1) + "," + std::to_string(i + 1) + "]}"
                         : std::string("{\"mesh\":0}");
  }
  const std::string seed = dir.file("dag_seed.gltf");
  {
    std::ofstream f(cnori::utf8_path(seed), std::ios::binary);
    f << R"({"scene":0,"scenes":[{"nodes":[0]}],"nodes":[)" << nodes << "],"
      << R"("meshes":[{"primitives":[{"attributes":{"POSITION":1},"indices":0}]}],)"
      << R"("buffers":[{"uri":"data:application/octet-stream;base64,AAABAAIAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAACAPwAAAAA=","byteLength":44}],)"
      << R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":6},{"buffer":0,"byteOffset":8,"byteLength":36}],)"
      << R"("accessors":[{"bufferView":0,"byteOffset":0,"componentType":5123,"count":3,"type":"SCALAR"},)"
      << R"({"bufferView":1,"byteOffset":0,"componentType":5126,"count":3,"type":"VEC3"}],"asset":{"version":"2.0"}})";
  }
  const auto ok = cnori::load_triangle_mesh(seed, false);
  REQUIRE(ok.ok);
  REQUIRE(ok.mesh.vertex_count() == 32 * 3);
  replay(seed, dir.file("dag_mut.gltf"), true, 355, load_mesh, 0, 4096);

  // The corpus case of BL-055: 30,000 byte indices instanced 2^15 times (~983M indices). Under this
  // test's 1.5 GB commit cap the old loader threw std::bad_alloc while growing its index buffer.
  std::vector<uint8_t> buf(36 + 30000);
  const float v[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
  std::memcpy(buf.data(), v, 36);
  for (size_t i = 0; i < 30000; ++i) buf[36 + i] = static_cast<uint8_t>(i % 3);
  static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string b64;
  for (size_t i = 0; i + 2 < buf.size(); i += 3) {  // 30,036 bytes: a multiple of 3, no padding
    const uint32_t w = (uint32_t{buf[i]} << 16) | (uint32_t{buf[i + 1]} << 8) | buf[i + 2];
    for (int k = 3; k >= 0; --k) b64.push_back(tbl[(w >> (6 * k)) & 63]);
  }
  std::string deep;
  for (int i = 0; i < 16; ++i) {
    if (i) deep += ",";
    deep += (i + 1 < 16) ? "{\"children\":[" + std::to_string(i + 1) + "," + std::to_string(i + 1) + "]}"
                         : std::string("{\"mesh\":0}");
  }
  const std::string hostile = dir.file("dag_hostile.gltf");
  {
    std::ofstream f(cnori::utf8_path(hostile), std::ios::binary);
    f << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[)" << deep
      << R"(],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)"
      << R"("buffers":[{"uri":"data:application/octet-stream;base64,)" << b64 << R"(","byteLength":30036}],)"
      << R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":30000}],)"
      << R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
      << R"({"bufferView":1,"componentType":5121,"count":30000,"type":"SCALAR"}]})";
  }
  cap_process_memory();
  trace(hostile);
  cnori::MeshLoadResult r;
  REQUIRE_NOTHROW(r = cnori::load_triangle_mesh(hostile, false));
  REQUIRE_FALSE(r.ok);
  CHECK(r.error == "glTF/GLB instances more indices than supported");
}

TEST_CASE("H-31: the PLY header probe and the loader it picks survive malformed files", "[h13][h31][fuzz]") {
  TempDir dir;
  const auto mesh = cnori::make_icosphere_mesh(1.0f, 2);
  const auto cloud = seed_cloud();
  // As the UI routes: probe the header, then open with the loader its face count picks.
  const auto probe_then_load = [](const std::string& p) {
    const auto probe = cnori::probe_ply(p);
    if (!probe.ok) return;
    if (probe.face_count > 0) load_mesh(p);
    else load_cloud(p);
  };
  uint32_t k = 0;
  for (const bool binary : {true, false}) {
    ++k;
    const std::string mseed = dir.file("mesh" + std::to_string(k) + ".ply");
    REQUIRE(cnori::save_triangle_mesh(mesh, mseed, binary));
    REQUIRE(cnori::probe_ply(mseed).face_count == mesh.triangle_count());
    replay(mseed, dir.file("mut.ply"), true, 310 + k, probe_then_load);
    const std::string cseed = dir.file("cloud" + std::to_string(k) + ".ply");
    REQUIRE(cnori::save_ply(cloud, cseed, binary));
    REQUIRE(cnori::probe_ply(cseed).ok);
    replay(cseed, dir.file("mut.ply"), true, 320 + k, probe_then_load);
  }
}

TEST_CASE("H-13: vector parsers survive malformed files", "[h13][fuzz]") {
  TempDir dir;
  std::vector<cnori::Polyline3D> lines(3);
  for (size_t i = 0; i < lines.size(); ++i) {
    lines[i].name = "L" + std::to_string(i);
    for (int j = 0; j < 20; ++j) lines[i].points.push_back({j * 1.0, i * 2.0, 0.5 * j});
  }
  const std::string dxf = dir.file("seed.dxf");
  REQUIRE(cnori::save_dxf_polylines(lines, dxf));
  replay(dxf, dir.file("mut.dxf"), true, 301, load_vec);
  const std::string shp = dir.file("seed.shp");
  REQUIRE(cnori::save_shapefile_polylines(lines, shp));
  replay(shp, dir.file("mut.shp"), false, 302, load_vec);
  // BL-121: the polyline asset of a project.
  const auto g = cnori::pack_polylines_for_gpu(lines);
  const std::string geo = dir.file("seed.ply");
  REQUIRE(cnori::save_line_geometry(g.vertices, g.line_indices, geo));
  REQUIRE(cnori::load_line_geometry(geo).ok);
  replay(geo, dir.file("mut.ply"), true, 303, load_lines);
}

// Manual repro helper: CNORI_FUZZ_FILE=<path> cnori_tests "[.fuzz-replay]" loads one saved mutant.
namespace {

/// Opens a .cnori and touches everything a consumer would: every node's points, and a traversal
/// along child links, which must reach each node at most once (no cycles).
void load_cnori(const std::string& p) {
  const auto opened = cnori::open_cnori_cache(p);
  if (!opened.ok) return;
  const auto& t = *opened.octree;
  std::vector<cnori::GpuPoint20> scratch;
  for (uint32_t n = 0; n < t.nodes.size(); ++n) {
    uint32_t cnt = 0;
    const auto* pts = t.node_points(n, cnt, scratch);
    volatile float sink = 0.0f;
    for (uint32_t i = 0; i < cnt; ++i) sink = sink + pts[i].x;
  }
  if (t.nodes.empty()) return;
  std::vector<uint32_t> stack{0};
  size_t visits = 0;
  while (!stack.empty()) {
    const auto& node = t.nodes[stack.back()];
    stack.pop_back();
    REQUIRE(++visits <= t.nodes.size());
    for (uint8_t c = 0; c < node.child_count; ++c) {
      const uint32_t cid = node.first_child_index + c;
      if (cid < t.nodes.size()) stack.push_back(cid);
    }
  }
}

}  // namespace

TEST_CASE("H-08 review: .cnori caches survive malformed files", "[h13][fuzz][h08]") {
  TempDir dir;
  const auto built = cnori::build_morton_octree(seed_cloud(), {256, 64, 8});
  REQUIRE(built.ok);
  REQUIRE(built.octree->nodes.size() > 4);
  const std::string seed = dir.file("seed.cnori");
  REQUIRE(cnori::save_cnori_cache(*built.octree, seed));
  REQUIRE(cnori::open_cnori_cache(seed).ok);
  replay(seed, dir.file("mut.cnori"), false, 777, load_cnori);
}

TEST_CASE("H-08 review: .cnori node offsets that wrap around 2^64 are rejected", "[h08][cnori]") {
  TempDir dir;
  const auto built = cnori::build_morton_octree(seed_cloud(), {256, 64, 8});
  REQUIRE(built.ok);
  const std::string path = dir.file("wrap.cnori");
  REQUIRE(cnori::save_cnori_cache(*built.octree, path));
  auto bytes = read_all(path);
  // Locate node 1's record in the file (the node table holds the records verbatim).
  const auto& n1 = built.octree->nodes[1];
  REQUIRE(n1.point_count > 0);
  const auto* rec = reinterpret_cast<const uint8_t*>(&n1);
  auto it = std::search(bytes.begin(), bytes.end(), rec, rec + sizeof(cnori::OctreeNodeRecord));
  REQUIRE(it != bytes.end());
  const size_t at = static_cast<size_t>(it - bytes.begin());
  const auto opened = cnori::open_cnori_cache(path);
  REQUIRE(opened.ok);
  const uint64_t base = opened.octree->mapped_payload_base_offset;
  // The reviewer's case: base + offset wraps to just below 2^64, and + 20 B wraps past zero.
  uint64_t evil = UINT64_MAX - base;  // largest multiple of 20 below: base + evil + 20 wraps past 0
  evil -= evil % sizeof(cnori::GpuPoint20);
  // Defence in depth: the accessor alone rejects it as well (no read past the mapping).
  opened.octree->nodes[1].payload_byte_offset = evil;
  REQUIRE(opened.octree->node_point_count(1) == 0);
  cnori::OctreeNodeRecord bad = n1;
  bad.payload_byte_offset = evil;
  std::memcpy(bytes.data() + at, &bad, sizeof(bad));
  const std::string bad_path = dir.file("wrap_bad.cnori");
  write_all(bad_path, bytes);
  REQUIRE_FALSE(cnori::open_cnori_cache(bad_path).ok);
  // And a child link back to the root (a cycle) is rejected too.
  bad = n1;
  bad.child_count = 1;
  bad.first_child_index = 0;
  std::memcpy(bytes.data() + at, &bad, sizeof(bad));
  write_all(bad_path, bytes);
  REQUIRE_FALSE(cnori::open_cnori_cache(bad_path).ok);
}

TEST_CASE("H-13: replay one saved mutant", "[.fuzz-replay]") {
#ifdef _WIN32
  char* f = nullptr;
  size_t flen = 0;
  if (_dupenv_s(&f, &flen, "CNORI_FUZZ_FILE") != 0 || !f) return;
  const std::string p = f;
  std::free(f);
#else
  const char* f = std::getenv("CNORI_FUZZ_FILE");
  if (!f) return;
  const std::string p = f;
#endif
  const auto t0 = std::chrono::steady_clock::now();
  const std::string ext = fs::path(p).extension().string();
  if (ext == ".obj" || ext == ".stl" || ext == ".glb" || ext == ".gltf") {
    const auto r = cnori::load_triangle_mesh(p);
    WARN("ok=" << r.ok << " err=" << r.error);
  } else {
    const auto r = cnori::load_point_cloud(p);
    WARN("ok=" << r.ok << " err=" << r.error);
  }
  WARN("secs=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}
