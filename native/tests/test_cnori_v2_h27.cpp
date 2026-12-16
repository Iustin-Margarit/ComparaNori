// H-27a: `.cnori` v2 canonical store: every attribute round-trips bit-exactly in octree node
// order, saves are atomic, and the reader rejects corrupt or hostile files (ADR-0003, AGENTS §2a #8, #9).

#include <catch2/catch_test_macros.hpp>

#include "cnori/checksum.hpp"
#include "cnori/cloud_registry.hpp"
#include "cnori/cloud_ops.hpp"
#include "cnori/cnori_store.hpp"
#include "cnori/file_io.hpp"
#include "cnori/octree.hpp"
#include "cnori/processing.hpp"
#include "cnori/synthetic.hpp"

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

// "Măsurători ș" as UTF-8 bytes.
const std::string kNonAscii = "M\xC4\x83sur\xC4\x83tori \xC8\x99";

struct TempDir {
  TempDir() {
    static int counter = 0;
    std::random_device rd;
    path = fs::temp_directory_path() /
           cnori::utf8_path("cnori-h27-" + kNonAscii + "-" + std::to_string(rd()) + "-" + std::to_string(++counter));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  std::string file(const std::string& name) const { return cnori::path_to_utf8(path / cnori::utf8_path(name)); }
  size_t entry_count() const {
    size_t n = 0;
    for ([[maybe_unused]] const auto& e : fs::directory_iterator(path)) ++n;
    return n;
  }
  fs::path path;
};

std::vector<uint8_t> read_all(const std::string& p) {
  std::ifstream f(cnori::utf8_path(p), std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void write_all(const std::string& p, const std::vector<uint8_t>& b) {
  std::ofstream f(cnori::utf8_path(p), std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

// Mirror of the documented on-disk header (cnori_store.cpp), to re-seal mutated files.
struct HeaderV2 {
  char magic[8];
  uint32_t version, header_bytes;
  uint64_t file_bytes, total_points;
  uint32_t node_count, max_depth, column_count, flags;
  double global_shift[3];
  float local_bounds[6], root_min[3], root_size, scalar_min, scalar_max;
  uint64_t meta_offset, meta_bytes, columns_offset, nodes_offset, node_crc_offset, data_offset;
  uint32_t tables_crc, header_crc;
  uint8_t reserved[80];
};
static_assert(sizeof(HeaderV2) == 256);

struct ColumnV2 {
  uint32_t kind, elem_bytes;
  uint64_t offset, bytes;
  float stat_min, stat_max;
  uint32_t flags, reserved;
};
static_assert(sizeof(ColumnV2) == 40);

HeaderV2 header_of(const std::vector<uint8_t>& b) {
  HeaderV2 h{};
  std::memcpy(&h, b.data(), sizeof(h));
  return h;
}

/// Recomputes every node CRC (optional), the tables CRC and the header CRC, so a mutation reaches
/// the structural checks behind the checksums.
void reseal(std::vector<uint8_t>& b, bool node_crcs) {
  HeaderV2 h = header_of(b);
  if (node_crcs) {
    std::vector<ColumnV2> cols(h.column_count);
    std::memcpy(cols.data(), b.data() + h.columns_offset, cols.size() * sizeof(ColumnV2));
    uint64_t first = 0;
    for (uint32_t i = 0; i < h.node_count; ++i) {
      cnori::OctreeNodeRecord nd{};
      std::memcpy(&nd, b.data() + h.nodes_offset + uint64_t{i} * sizeof(nd), sizeof(nd));
      uint32_t crc = 0;
      for (const ColumnV2& c : cols) {
        crc = cnori::crc32c(b.data() + c.offset + first * c.elem_bytes, size_t{nd.point_count} * c.elem_bytes, crc);
      }
      std::memcpy(b.data() + h.node_crc_offset + uint64_t{i} * 4, &crc, 4);
      first += nd.point_count;
    }
  }
  h.tables_crc = cnori::crc32c(b.data() + h.meta_offset, static_cast<size_t>(h.data_offset - h.meta_offset));
  h.header_crc = 0;
  h.header_crc = cnori::crc32c(&h, sizeof(h));
  std::memcpy(b.data(), &h, sizeof(h));
}

/// A cloud with every attribute the v2 store keeps.
cnori::PointCloud full_cloud(size_t n, uint32_t seed) {
  cnori::SyntheticSceneOptions o;
  o.point_count = n;
  o.seed = seed;
  o.include_rgb = true;
  o.include_intensity = true;
  o.include_normals = true;
  o.include_classification = true;
  o.global_origin = {512'345.0, 5'412'678.0, 312.0};
  cnori::PointCloud c = cnori::generate_synthetic_scene(o);
  REQUIRE(c.size() == n);
  std::mt19937 rng(seed);
  c.las_info.resize_uninitialized(n);
  c.gps_time.resize_uninitialized(n);
  for (size_t i = 0; i < n; ++i) {
    cnori::LasPointInfo li;
    li.scan_angle = static_cast<int16_t>(rng() % 30000) ;
    li.point_source_id = static_cast<uint16_t>(rng());
    li.returns = static_cast<uint8_t>(0x21 + (i % 2));
    li.flags = static_cast<uint8_t>(rng());
    li.user_data = static_cast<uint8_t>(i);
    c.las_info.data()[i] = li;
    c.gps_time.data()[i] = 4.0e8 + static_cast<double>(i) * 1.0e-6 + 1.0 / 3.0;
  }
  c.classification.data()[0] = 200;  // > 31: LAS 1.4 only, must survive
  // Add both first: add_scalar_field push_backs, so a reference taken before the second call dangles.
  c.add_scalar_field("C2C distance", n);
  c.add_scalar_field("Roughness \xC8\x99", n);
  auto& a = c.scalar_fields[0];
  auto& b = c.scalar_fields[1];
  for (size_t i = 0; i < n; ++i) {
    a.values.data()[i] = static_cast<float>(i) * 0.25f - 3.0f;
    b.values.data()[i] = (i % 7 == 0) ? std::numeric_limits<float>::quiet_NaN() : static_cast<float>(rng() % 1000);
  }
  a.recompute_stats();
  c.point_labels.resize(n);
  for (size_t i = 0; i < n; ++i) c.point_labels[i] = (i % 3 == 0) ? "T" + std::to_string(i) : std::string();
  c.crs_wkt = "PROJCS[\"ETRS89 / UTM zone 35N\"]";
  c.las_meta.source_pdrf = 8;
  c.las_meta.global_encoding = 0x11;
  c.las_meta.has_quantization = true;
  c.las_meta.scale = {0.001, 0.001, 0.0005};
  c.las_meta.offset = {512000.0, 5412000.0, 0.0};
  c.las_meta.crs_vlrs.push_back({"LASF_Projection", 2112, "OGC WKT", {1, 2, 3, 0, 255}});
  c.sensor.has_pose = true;
  c.sensor.scan_guid = "{guid-1}";
  c.sensor.origin = {1.5, -2.5, 3.25};
  c.sensor.transform[3] = 1.5;
  c.sensor.grid_cols = 7;
  c.sensor.grid_rows = 3;
  cnori::ScanImageMetadata im;
  im.name = "img0";
  im.guid = "{img}";
  im.representation = "pinhole";
  im.width = 640;
  im.height = 480;
  im.focal_length = 0.012;
  c.sensor.images.push_back(im);
  return c;
}

template <typename Col>
bool same_bits(const Col& a, const Col& b) {
  return a.size() == b.size() && (a.size() == 0 || std::memcmp(a.data(), b.data(), a.byte_size()) == 0);
}

void require_same_cloud(const cnori::PointCloud& a, const cnori::PointCloud& b) {
  REQUIRE(a.size() == b.size());
  CHECK(same_bits(a.x, b.x));
  CHECK(same_bits(a.y, b.y));
  CHECK(same_bits(a.z, b.z));
  CHECK(same_bits(a.r, b.r));
  CHECK(same_bits(a.g, b.g));
  CHECK(same_bits(a.b, b.b));
  CHECK(same_bits(a.nx, b.nx));
  CHECK(same_bits(a.ny, b.ny));
  CHECK(same_bits(a.nz, b.nz));
  CHECK(same_bits(a.intensity, b.intensity));
  CHECK(same_bits(a.classification, b.classification));
  CHECK(same_bits(a.las_info, b.las_info));
  CHECK(same_bits(a.gps_time, b.gps_time));
  REQUIRE(a.scalar_fields.size() == b.scalar_fields.size());
  for (size_t i = 0; i < a.scalar_fields.size(); ++i) {
    CHECK(a.scalar_fields[i].name == b.scalar_fields[i].name);
    CHECK(same_bits(a.scalar_fields[i].values, b.scalar_fields[i].values));
  }
  CHECK(a.point_labels == b.point_labels);
  CHECK(a.global_shift == b.global_shift);
  CHECK(a.crs_wkt == b.crs_wkt);
  CHECK(a.las_meta.source_pdrf == b.las_meta.source_pdrf);
  CHECK(a.las_meta.global_encoding == b.las_meta.global_encoding);
  CHECK(a.las_meta.has_quantization == b.las_meta.has_quantization);
  CHECK(a.las_meta.scale == b.las_meta.scale);
  CHECK(a.las_meta.offset == b.las_meta.offset);
  REQUIRE(a.las_meta.crs_vlrs.size() == b.las_meta.crs_vlrs.size());
  for (size_t i = 0; i < a.las_meta.crs_vlrs.size(); ++i) {
    CHECK(a.las_meta.crs_vlrs[i].user_id == b.las_meta.crs_vlrs[i].user_id);
    CHECK(a.las_meta.crs_vlrs[i].record_id == b.las_meta.crs_vlrs[i].record_id);
    CHECK(a.las_meta.crs_vlrs[i].description == b.las_meta.crs_vlrs[i].description);
    CHECK(a.las_meta.crs_vlrs[i].data == b.las_meta.crs_vlrs[i].data);
  }
  CHECK(a.sensor.has_pose == b.sensor.has_pose);
  CHECK(a.sensor.scan_guid == b.sensor.scan_guid);
  CHECK(a.sensor.origin == b.sensor.origin);
  CHECK(a.sensor.transform == b.sensor.transform);
  CHECK(a.sensor.grid_cols == b.sensor.grid_cols);
  CHECK(a.sensor.grid_rows == b.sensor.grid_rows);
  REQUIRE(a.sensor.images.size() == b.sensor.images.size());
  for (size_t i = 0; i < a.sensor.images.size(); ++i) {
    CHECK(a.sensor.images[i].name == b.sensor.images[i].name);
    CHECK(a.sensor.images[i].representation == b.sensor.images[i].representation);
    CHECK(a.sensor.images[i].width == b.sensor.images[i].width);
    CHECK(a.sensor.images[i].focal_length == b.sensor.images[i].focal_length);
  }
}

template <typename Col>
Col gathered(const Col& src, const uint32_t* ord) {
  Col out;
  if (src.empty()) return out;
  out.resize_uninitialized(src.size());
  auto* d = out.data();
  for (size_t i = 0; i < src.size(); ++i) d[i] = src[ord[i]];
  return out;
}

/// `c` reordered into the node order of `o` (what a `.cnori` v2 round trip returns).
cnori::PointCloud in_node_order(const cnori::PointCloud& c, const cnori::OctreeIndex& o) {
  REQUIRE(o.point_order.size() == c.size());
  const uint32_t* ord = o.point_order.data();
  cnori::PointCloud p = c;
  p.x = gathered(c.x, ord);
  p.y = gathered(c.y, ord);
  p.z = gathered(c.z, ord);
  p.r = gathered(c.r, ord);
  p.g = gathered(c.g, ord);
  p.b = gathered(c.b, ord);
  p.nx = gathered(c.nx, ord);
  p.ny = gathered(c.ny, ord);
  p.nz = gathered(c.nz, ord);
  p.intensity = gathered(c.intensity, ord);
  p.classification = gathered(c.classification, ord);
  p.las_info = gathered(c.las_info, ord);
  p.gps_time = gathered(c.gps_time, ord);
  for (size_t f = 0; f < c.scalar_fields.size(); ++f) p.scalar_fields[f].values = gathered(c.scalar_fields[f].values, ord);
  for (size_t i = 0; i < c.point_labels.size(); ++i) p.point_labels[i] = c.point_labels[ord[i]];
  return p;
}

/// Every node's GPU tile from `a` equals the one from `b`.
void require_same_tiles(const cnori::OctreeIndex& a, const cnori::OctreeIndex& b) {
  REQUIRE(a.nodes.size() == b.nodes.size());
  REQUIRE(std::memcmp(a.nodes.data(), b.nodes.data(), a.nodes.size() * sizeof(cnori::OctreeNodeRecord)) == 0);
  std::vector<cnori::GpuPoint20> ta, tb;
  for (uint32_t i = 0; i < a.nodes.size(); ++i) {
    uint32_t na = 0, nb = 0;
    const auto* pa = a.node_points(i, na, ta);
    const auto* pb = b.node_points(i, nb, tb);
    REQUIRE(na == nb);
    if (na) REQUIRE(std::memcmp(pa, pb, size_t{na} * sizeof(cnori::GpuPoint20)) == 0);
  }
}

} // namespace

TEST_CASE("H-27: CRC-32C matches the standard check value and the bitwise reference", "[h27]") {
  const char* check = "123456789";
  CHECK(cnori::crc32c(check, 9) == 0xE3069283u);
  CHECK(cnori::crc32c_reference(check, 9) == 0xE3069283u);
  CHECK(cnori::crc32c(nullptr, 0) == 0u);
  std::vector<uint8_t> buf(100'016);
  std::mt19937 rng(7);
  for (auto& v : buf) v = static_cast<uint8_t>(rng());
  for (size_t len : {0, 1, 7, 8, 15, 16, 17, 31, 63, 64, 65, 1000, 100'003}) {
    for (size_t off : {0, 1, 3, 7}) {
      INFO("len " << len << " off " << off);
      CHECK(cnori::crc32c(buf.data() + off, len) == cnori::crc32c_reference(buf.data() + off, len));
    }
    // Chaining equals one pass.
    const size_t cut = len / 3;
    CHECK(cnori::crc32c(buf.data() + cut, len - cut, cnori::crc32c(buf.data(), cut)) == cnori::crc32c(buf.data(), len));
  }
}

TEST_CASE("H-27: .cnori v2 round-trips every attribute bit-exactly, in octree node order", "[h27]") {
  TempDir dir;
  for (size_t n : {size_t{1}, size_t{13}, size_t{100'003}}) {
    INFO("points " << n);
    const cnori::PointCloud src = full_cloud(n, static_cast<uint32_t>(n));
    const auto built = cnori::build_morton_octree(src);
    REQUIRE(built.ok);
    const std::string path = dir.file("scan " + std::to_string(n) + ".cnori");
    std::string err;
    REQUIRE(cnori::save_cnori(src, built.octree.get(), path, &err));

    const auto opened = cnori::open_cnori(path);
    REQUIRE(opened.ok);
    CHECK(opened.format_version == 2);
    REQUIRE(opened.has_cloud);
    require_same_cloud(in_node_order(src, *built.octree), opened.cloud);
    CHECK(opened.cloud.name == "scan " + std::to_string(n));
    CHECK(opened.cloud.scalar_fields[0].stats_valid);
    CHECK(opened.cloud.scalar_fields[0].min_val == src.scalar_fields[0].min_val);

    // The opened octree serves the same tiles as the one built from the source, without a rebuild.
    REQUIRE(opened.octree);
    CHECK_FALSE(opened.octree->is_mmap_backed);
    CHECK(cnori::octree_indexes_cloud(*opened.octree, opened.cloud));
    require_same_tiles(*built.octree, *opened.octree);
    CHECK(opened.octree->root_size == built.octree->root_size);
    CHECK(opened.octree->max_depth == built.octree->max_depth);
  }
  CHECK(dir.entry_count() == 3);  // no staged temporaries left
}

TEST_CASE("H-27: save reuses an octree over the same positions and rebuilds a stale one", "[h27]") {
  TempDir dir;
  cnori::PointCloud base = full_cloud(20'000, 3);
  base.freeze();
  const auto built = cnori::build_morton_octree(base);
  REQUIRE(built.ok);
  CHECK(cnori::octree_indexes_cloud(*built.octree, base));

  // A new scalar field keeps the positions: the octree still indexes the cloud.
  cnori::PointCloud with_sf = base;
  auto& sf = with_sf.add_scalar_field("Added", with_sf.size());
  for (size_t i = 0; i < with_sf.size(); ++i) sf.values.data()[i] = static_cast<float>(i);
  sf.recompute_stats();
  CHECK(cnori::octree_indexes_cloud(*built.octree, with_sf));

  // A transform writes x / y / z: the old octree no longer matches, and save builds a fresh one.
  cnori::PointCloud moved = base;
  const double m[16] = {1, 0, 0, 5, 0, 1, 0, -3, 0, 0, 1, 2, 0, 0, 0, 1};
  cnori::apply_transform_to_cloud(moved, m);
  CHECK_FALSE(cnori::octree_indexes_cloud(*built.octree, moved));
  const std::string path = dir.file("moved.cnori");
  REQUIRE(cnori::save_cnori(moved, built.octree.get(), path));
  const auto opened = cnori::open_cnori(path);
  REQUIRE(opened.ok);
  const auto fresh = cnori::build_morton_octree(moved);
  require_same_cloud(in_node_order(moved, *fresh.octree), opened.cloud);
  require_same_tiles(*fresh.octree, *opened.octree);

  // And with no octree at all.
  REQUIRE(cnori::save_cnori(with_sf, nullptr, path));
  const auto opened2 = cnori::open_cnori(path);
  REQUIRE(opened2.ok);
  require_same_cloud(in_node_order(with_sf, *built.octree), opened2.cloud);

  // Re-saving a reopened cloud reuses its identity order and gives the same file.
  const std::string again = dir.file("again.cnori");
  REQUIRE(cnori::save_cnori(opened2.cloud, opened2.octree.get(), again));
  const bool identical = read_all(again) == read_all(path);
  CHECK(identical);
}

TEST_CASE("H-27: a cancelled or failed .cnori save leaves the existing file untouched", "[h27]") {
  TempDir dir;
  const cnori::PointCloud a = full_cloud(5'000, 1);
  const cnori::PointCloud b = full_cloud(9'000, 2);
  const std::string path = dir.file("keep.cnori");
  REQUIRE(cnori::save_cnori(a, nullptr, path));
  const auto before = read_all(path);

  cnori::CancellationToken cancel;
  cancel.cancel();
  std::string err;
  CHECK_FALSE(cnori::save_cnori(b, nullptr, path, &err, &cancel));
  CHECK(err == cnori::kWriteCancelled);
  CHECK(read_all(path) == before);

  cnori::PointCloud empty;
  CHECK_FALSE(cnori::save_cnori(empty, nullptr, path, &err));
  CHECK(err.find("empty") != std::string::npos);
  cnori::PointCloud bad_sf = a;
  bad_sf.add_scalar_field("short", 10);
  CHECK_FALSE(cnori::save_cnori(bad_sf, nullptr, path, &err));
  CHECK(read_all(path) == before);
  CHECK(dir.entry_count() == 1);

  // Opening honours a cancel too.
  const auto c = cnori::open_cnori(path, &cancel);
  CHECK_FALSE(c.ok);
  CHECK(c.cancelled);
}

TEST_CASE("H-27: corrupt and hostile .cnori v2 files are rejected", "[h27]") {
  TempDir dir;
  const std::string good_path = dir.file("good.cnori");
  REQUIRE(cnori::save_cnori(full_cloud(30'000, 9), nullptr, good_path));
  const auto good = read_all(good_path);
  const HeaderV2 h = header_of(good);
  const std::string bad = dir.file("bad.cnori");

  auto expect_error = [&](std::vector<uint8_t> bytes, const std::string& needle) {
    write_all(bad, bytes);
    const auto r = cnori::open_cnori(bad);
    INFO("expected: " << needle << " / got: " << r.error);
    CHECK_FALSE(r.ok);
    CHECK(r.error.find(needle) != std::string::npos);
  };

  {  // a flipped bit in a column
    auto b = good;
    b[static_cast<size_t>(h.data_offset + 1000)] ^= 0x10;
    expect_error(b, "checksum mismatch in node");
  }
  {  // in the tables
    auto b = good;
    b[static_cast<size_t>(h.nodes_offset + 20)] ^= 0x01;
    expect_error(b, "table checksum");
  }
  {  // in the header
    auto b = good;
    b[100] ^= 0x01;
    expect_error(b, "header checksum");
  }
  {  // truncated, or with bytes appended
    auto b = good;
    b.resize(b.size() - 1);
    expect_error(b, "file size");
    b = good;
    b.push_back(0);
    expect_error(b, "file size");
    expect_error(std::vector<uint8_t>(good.begin(), good.begin() + 100), "truncated header");
  }
  {  // a newer version
    auto b = good;
    HeaderV2 x = header_of(b);
    x.version = 3;
    std::memcpy(b.data(), &x, sizeof(x));
    reseal(b, false);
    expect_error(b, "Unsupported .cnori format version: 3");
  }
  {  // a column that claims more bytes than the file has
    auto b = good;
    ColumnV2 c0{};
    std::memcpy(&c0, b.data() + h.columns_offset, sizeof(c0));
    c0.offset = b.size() - 8;
    std::memcpy(b.data() + h.columns_offset, &c0, sizeof(c0));
    reseal(b, false);
    expect_error(b, "range");
  }
  {  // a duplicate X column
    auto b = good;
    ColumnV2 c1{};
    std::memcpy(&c1, b.data() + h.columns_offset + sizeof(ColumnV2), sizeof(c1));
    c1.kind = static_cast<uint32_t>(cnori::CnoriColumnKind::X);
    std::memcpy(b.data() + h.columns_offset + sizeof(ColumnV2), &c1, sizeof(c1));
    reseal(b, false);
    expect_error(b, "duplicate column");
  }
  {  // a huge VLR count in the metadata
    auto b = good;
    // meta: u32 version, u32 wkt length + wkt, i32 pdrf, u16 enc, u8 quant, 6 doubles, u32 vlr count
    uint32_t wkt_len = 0;
    std::memcpy(&wkt_len, b.data() + h.meta_offset + 4, 4);
    const uint64_t vlr_off = h.meta_offset + 8 + wkt_len + 4 + 2 + 1 + 48;
    const uint32_t huge = 0x7FFFFFFFu;
    std::memcpy(b.data() + vlr_off, &huge, 4);
    reseal(b, false);
    expect_error(b, "VLR count");
  }
  {  // node point ranges that overlap
    auto b = good;
    cnori::OctreeNodeRecord nd{};
    std::memcpy(&nd, b.data() + h.nodes_offset, sizeof(nd));
    nd.point_count += 1;
    std::memcpy(b.data() + h.nodes_offset, &nd, sizeof(nd));
    reseal(b, false);
    expect_error(b, "node");
  }
  {  // review F-02: two columns aliased onto one file range (each in range, all checksums valid).
     // Thousands of such columns would make a small file allocate gigabytes.
    auto b = good;
    std::vector<ColumnV2> cols(h.column_count);
    std::memcpy(cols.data(), b.data() + h.columns_offset, cols.size() * sizeof(ColumnV2));
    REQUIRE(cols.back().kind == static_cast<uint32_t>(cnori::CnoriColumnKind::ScalarField));
    REQUIRE(cols[cols.size() - 2].kind == static_cast<uint32_t>(cnori::CnoriColumnKind::ScalarField));
    cols.back().offset = cols[cols.size() - 2].offset;
    std::memcpy(b.data() + h.columns_offset, cols.data(), cols.size() * sizeof(ColumnV2));
    reseal(b, true);
    expect_error(b, "range");
  }
}

TEST_CASE("H-27 review: an xyz-only cloud round-trips; a cloud with too many columns is refused", "[h27]") {
  TempDir dir;
  cnori::PointCloud c;
  const size_t n = 1'000;
  c.resize_xyz_uninitialized(n);
  for (size_t i = 0; i < n; ++i) {
    c.x[i] = static_cast<float>(i % 17);
    c.y[i] = static_cast<float>(i % 29) * 0.5f;
    c.z[i] = static_cast<float>(i) * 0.01f;
  }
  c.recompute_bounds();
  const std::string path = dir.file("xyz.cnori");
  std::string err;
  REQUIRE(cnori::save_cnori(c, nullptr, path, &err));
  CHECK(header_of(read_all(path)).column_count == 3);
  const auto opened = cnori::open_cnori(path);
  INFO(opened.error);
  REQUIRE(opened.ok);
  const auto built = cnori::build_morton_octree(c);
  require_same_cloud(in_node_order(c, *built.octree), opened.cloud);

  // 3 + 4,094 columns is more than the reader accepts: save must not write a file it cannot open.
  cnori::PointCloud wide;
  wide.resize_xyz_uninitialized(1);
  wide.x[0] = wide.y[0] = wide.z[0] = 0.0f;
  wide.recompute_bounds();
  for (int i = 0; i < 4094; ++i) wide.add_scalar_field("f" + std::to_string(i), 1);
  const std::string wide_path = dir.file("wide.cnori");
  CHECK_FALSE(cnori::save_cnori(wide, nullptr, wide_path, &err));
  CHECK(err.find("Too many scalar fields") != std::string::npos);
  CHECK(dir.entry_count() == 1);
}

TEST_CASE("H-27: random mutations behind valid checksums never crash the v2 reader", "[h27][fuzz]") {
  TempDir dir;
  const std::string good_path = dir.file("seed.cnori");
  REQUIRE(cnori::save_cnori(full_cloud(2'000, 5), nullptr, good_path));
  const auto good = read_all(good_path);
  const HeaderV2 h = header_of(good);
  const std::string mut = dir.file("mut.cnori");
  std::mt19937 rng(1234);
  int opened = 0;
  for (int round = 0; round < 400; ++round) {
    auto b = good;
    // Half the rounds hit the tables (metadata, column table, nodes), half the column data.
    const bool tables = (round % 2) == 0;
    const uint64_t lo = tables ? h.meta_offset : h.data_offset;
    const uint64_t hi = tables ? h.data_offset : b.size();
    const int flips = 1 + static_cast<int>(rng() % 4);
    for (int f = 0; f < flips; ++f) {
      const size_t at = static_cast<size_t>(lo + rng() % (hi - lo));
      b[at] = (rng() % 3 == 0) ? 0xFF : static_cast<uint8_t>(b[at] ^ (1u << (rng() % 8)));
    }
    reseal(b, !tables);
    write_all(mut, b);
    const auto r = cnori::open_cnori(mut);
    if (r.ok) {
      ++opened;
      CHECK(r.cloud.size() == 2'000);
    } else {
      CHECK_FALSE(r.error.empty());
    }
  }
  CHECK(opened < 400);  // some mutations must be caught
}

TEST_CASE("H-27: a v1 .cnori still opens view-only and converts to v2", "[h27]") {
  TempDir dir;
  cnori::SyntheticSceneOptions o;
  o.point_count = 40'000;
  o.include_rgb = true;
  o.include_intensity = true;
  const cnori::PointCloud src = cnori::generate_synthetic_scene(o);
  const auto built = cnori::build_morton_octree(src);
  REQUIRE(built.ok);
  const std::string v1 = dir.file("legacy.cnori");
  REQUIRE(cnori::save_cnori_cache(*built.octree, v1));

  const auto opened = cnori::open_cnori(v1);
  REQUIRE(opened.ok);
  CHECK(opened.format_version == 1);
  CHECK_FALSE(opened.has_cloud);
  REQUIRE(opened.octree);
  CHECK(opened.octree->is_mmap_backed);

  const auto conv = cnori::cloud_from_v1_octree(*opened.octree);
  REQUIRE(conv.ok);
  CHECK(conv.cloud.size() == src.size());
  CHECK(conv.cloud.has_rgb());
  CHECK(conv.cloud.has_intensity());
  require_same_tiles(*opened.octree, *conv.octree);

  const std::string v2 = dir.file("converted.cnori");
  REQUIRE(cnori::save_cnori(conv.cloud, conv.octree.get(), v2));
  const auto reopened = cnori::open_cnori(v2);
  REQUIRE(reopened.ok);
  CHECK(reopened.format_version == 2);
  require_same_tiles(*opened.octree, *reopened.octree);
  // A v1-backed octree is not a source for a v2 conversion of anything but itself.
  CHECK_FALSE(cnori::cloud_from_v1_octree(*built.octree).ok);
}

TEST_CASE("H-27: a v1 mmap-backed octree removed while tiles are copied stays valid for its readers", "[h27]") {
  // Was covered through N-API by tests/registry_stress.test.ts until v2 files stopped opening
  // mmap-backed: a reader that got the octree before its removal keeps the mapping alive.
  TempDir dir;
  cnori::SyntheticSceneOptions o;
  o.point_count = 200'000;
  const cnori::PointCloud src = cnori::generate_synthetic_scene(o);
  const auto built = cnori::build_morton_octree(src, {16'384, 8'192, 12});
  REQUIRE(built.ok);
  const std::string v1 = dir.file("mapped.cnori");
  REQUIRE(cnori::save_cnori_cache(*built.octree, v1));
  auto opened = cnori::open_cnori(v1);
  REQUIRE(opened.ok);
  REQUIRE(opened.octree->is_mmap_backed);
  auto& reg = cnori::CloudRegistry::global();
  const uint32_t id = reg.add_octree(std::move(opened.octree));

  std::atomic<int> started{0};
  std::atomic<int> mismatches{0};
  std::atomic<int> copies{0};
  std::vector<std::thread> readers;
  for (int t = 0; t < 4; ++t) {
    readers.emplace_back([&] {
      cnori::OctreePtr oct = reg.get_octree(id);
      started.fetch_add(1);
      if (!oct) return;
      std::vector<cnori::GpuPoint20> a, b;
      for (int round = 0; round < 3; ++round) {
        for (uint32_t i = 0; i < oct->nodes.size(); ++i) {
          uint32_t na = 0, nb = 0;
          const auto* pa = oct->node_points(i, na, a);
          const auto* pb = built.octree->node_points(i, nb, b);
          if (na != nb || (na && std::memcmp(pa, pb, size_t{na} * sizeof(cnori::GpuPoint20)) != 0)) mismatches.fetch_add(1);
          copies.fetch_add(1);
        }
      }
    });
  }
  while (started.load() < 4) std::this_thread::yield();
  REQUIRE(reg.remove_octree(id));  // the readers still hold it
  for (auto& r : readers) r.join();
  CHECK(mismatches.load() == 0);
  CHECK(copies.load() == static_cast<int>(4 * 3 * built.octree->nodes.size()));
  CHECK_FALSE(reg.get_octree(id));
}

// ------------------------------------------------------------------------------------------------
// BL-076: a deferred open checks the header, tables and node structure, and leaves each node's
// data checksum to its first read (octree) or to finish_cnori_open (the cloud).
// ------------------------------------------------------------------------------------------------

namespace {

/// The last node holding points (a leaf, never the root) and the byte offset of its first value
/// in column 0.
std::pair<uint32_t, uint64_t> last_node_column0(const std::vector<uint8_t>& b) {
  const HeaderV2 h = header_of(b);
  ColumnV2 c0{};
  std::memcpy(&c0, b.data() + h.columns_offset, sizeof(c0));
  uint64_t first = 0, last_first = 0;
  uint32_t last = 0;
  for (uint32_t i = 0; i < h.node_count; ++i) {
    cnori::OctreeNodeRecord nd{};
    std::memcpy(&nd, b.data() + h.nodes_offset + uint64_t{i} * sizeof(nd), sizeof(nd));
    if (nd.point_count > 0) {
      last = i;
      last_first = first;
    }
    first += nd.point_count;
  }
  return {last, c0.offset + last_first * c0.elem_bytes};
}

}  // namespace

TEST_CASE("BL-076: a deferred open shows the octree at once and verifies the cloud before handing it out", "[bl076]") {
  TempDir dir;
  const std::string path = dir.file("deferred.cnori");
  const cnori::PointCloud src = full_cloud(40'000, 31);
  REQUIRE(cnori::save_cnori(src, nullptr, path));
  const auto full = cnori::open_cnori(path);
  REQUIRE(full.ok);
  CHECK_FALSE(full.verifier);
  CHECK_FALSE(full.octree->verifier);

  cnori::CnoriOpenOptions defer;
  defer.defer_node_checks = true;
  auto d = cnori::open_cnori(path, nullptr, nullptr, defer);
  REQUIRE(d.ok);
  REQUIRE(d.verifier);
  REQUIRE(d.octree->verifier == d.verifier);
  CHECK_FALSE(d.verifier->all_intact());
  // The root tile reads (and is checked) on its own.
  std::vector<cnori::GpuPoint20> a(full.octree->node_point_count(0)), b(a.size());
  REQUIRE(d.octree->copy_node_points(0, a.data()) == a.size());
  REQUIRE(full.octree->copy_node_points(0, b.data()) == b.size());
  CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(cnori::GpuPoint20)) == 0);

  const std::shared_ptr<const cnori::OctreeIndex> tree = d.octree;
  const auto done = cnori::finish_cnori_open(std::move(d));
  REQUIRE(done.ok);
  CHECK_FALSE(done.verifier);
  CHECK(tree->verifier->all_intact());  // the octree's checks are now a single flag
  REQUIRE(done.cloud.size() == full.cloud.size());
  CHECK(std::memcmp(done.cloud.x.data(), full.cloud.x.data(), full.cloud.x.byte_size()) == 0);
  REQUIRE(done.cloud.scalar_fields.size() == full.cloud.scalar_fields.size());
  for (size_t i = 0; i < done.cloud.scalar_fields.size(); ++i) {
    CHECK(done.cloud.scalar_fields[i].stats_valid);
    CHECK(done.cloud.scalar_fields[i].min_val == full.cloud.scalar_fields[i].min_val);
  }

  // A full open, or a finished one, passes through finish unchanged.
  auto again = cnori::finish_cnori_open(cnori::open_cnori(path));
  CHECK(again.ok);
}

TEST_CASE("BL-076: a damaged node is hidden by the octree and fails the deferred open's finish", "[bl076]") {
  TempDir dir;
  const std::string good_path = dir.file("good.cnori");
  REQUIRE(cnori::save_cnori(full_cloud(40'000, 32), nullptr, good_path));
  auto bytes = read_all(good_path);
  const auto [bad_node, at] = last_node_column0(bytes);
  REQUIRE(bad_node > 0);
  bytes[static_cast<size_t>(at)] ^= 0x10;
  const std::string path = dir.file("bad.cnori");
  write_all(path, bytes);

  // A full open still refuses the file.
  const auto full = cnori::open_cnori(path);
  CHECK_FALSE(full.ok);
  CHECK(full.error.find("checksum mismatch in node " + std::to_string(bad_node)) != std::string::npos);

  cnori::CnoriOpenOptions defer;
  defer.defer_node_checks = true;
  auto d = cnori::open_cnori(path, nullptr, nullptr, defer);
  REQUIRE(d.ok);  // header and tables are intact
  const cnori::OctreeIndex& t = *d.octree;
  const uint32_t cnt = t.node_point_count(bad_node);
  REQUIRE(cnt > 0);
  std::vector<cnori::GpuPoint20> buf(cnt);
  std::vector<cnori::GpuPoint20> scratch;
  std::vector<float> xyz;
  uint32_t got = 99;
  cnori::GpuPoint20 one{};
  CHECK(t.copy_node_points(bad_node, buf.data()) == 0);
  CHECK(t.node_points(bad_node, got, scratch) == nullptr);
  CHECK(got == 0);
  CHECK(t.node_xyz(bad_node, got, xyz) == nullptr);
  CHECK(got == 0);
  CHECK(t.for_each_node_xyz(bad_node, [](float, float, float) {}) == 0);
  CHECK_FALSE(t.node_point(bad_node, 0, one));
  std::vector<cnori::GpuPoint20> root(t.node_point_count(0));
  CHECK(t.copy_node_points(0, root.data()) == root.size());  // intact nodes still read

  // An operator over the octree fails instead of reading a hole.
  const auto sub = cnori::subsample_octree_level(t, 64);
  CHECK_FALSE(sub.ok);
  CHECK(sub.error.find("damaged") != std::string::npos);
  // Review F-03: the v1 writer refuses too, and leaves no file.
  const std::string v1 = dir.file("v1.cnori");
  std::string werr;
  CHECK_FALSE(cnori::save_cnori_cache(t, v1, &werr));
  CHECK(werr.find("node " + std::to_string(bad_node) + " could not be read") != std::string::npos);
  CHECK_FALSE(fs::exists(cnori::utf8_path(v1)));

  const auto done = cnori::finish_cnori_open(std::move(d));
  CHECK_FALSE(done.ok);
  CHECK_FALSE(done.cancelled);
  CHECK_FALSE(done.has_cloud);
  CHECK(done.cloud.size() == 0);
  CHECK(done.error.find("checksum mismatch in node " + std::to_string(bad_node)) != std::string::npos);
  CHECK(done.error.find("bad.cnori") != std::string::npos);
}

TEST_CASE("BL-076: a deferred open still checks the header and tables, and its finish can be cancelled", "[bl076]") {
  TempDir dir;
  const std::string good_path = dir.file("good.cnori");
  REQUIRE(cnori::save_cnori(full_cloud(20'000, 33), nullptr, good_path));
  const auto good = read_all(good_path);
  const HeaderV2 h = header_of(good);
  cnori::CnoriOpenOptions defer;
  defer.defer_node_checks = true;
  const std::string bad = dir.file("bad.cnori");
  {
    auto b = good;
    b[static_cast<size_t>(h.nodes_offset + 20)] ^= 0x01;
    write_all(bad, b);
    const auto r = cnori::open_cnori(bad, nullptr, nullptr, defer);
    CHECK_FALSE(r.ok);
    CHECK(r.error.find("table checksum mismatch") != std::string::npos);
  }
  {
    auto b = good;
    b[8] ^= 0x01;  // the version field
    write_all(bad, b);
    CHECK_FALSE(cnori::open_cnori(bad, nullptr, nullptr, defer).ok);
  }
  cnori::CancellationToken cancel;
  cancel.cancel();
  auto d = cnori::open_cnori(good_path, nullptr, nullptr, defer);
  REQUIRE(d.ok);
  const auto c = cnori::finish_cnori_open(std::move(d), &cancel);
  CHECK_FALSE(c.ok);
  CHECK(c.cancelled);
  CHECK_FALSE(c.has_cloud);
}
