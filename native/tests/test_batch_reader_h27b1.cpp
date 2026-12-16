// H-27b1: streaming batch readers (LAS / LAZ, PLY, E57).
//
// The contract: concatenating every batch of a scan, then recomputing bounds and scalar-field
// stats, gives exactly what the whole-file loader returns, bit for bit. Checked on third-party
// files (lazperf's LAS / LAZ samples from PDAL, LAStools and TerraScan; the libE57Format set; the
// Blender / MeshLab PLYs), on files built here from the specs, and at batch sizes that cut
// records, LAZ chunks and E57 packets at every kind of boundary.

#include <catch2/catch_test_macros.hpp>

#include "cnori/io.hpp"
#include "cnori/point_batch_reader.hpp"
#include "e57_test_builder.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

const std::string kLas = CNORI_LAZPERF_TESTDATA;

std::string data_file(const std::string& dir, const std::string& rel) {
  return (fs::path(CNORI_REPO_ROOT_STR) / "native" / "tests" / "data" / dir / rel).string();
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
  void write(const std::string& s) const { write(std::vector<uint8_t>(s.begin(), s.end())); }
};

std::vector<uint8_t> read_bytes(const std::string& p) {
  std::ifstream i(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(i), std::istreambuf_iterator<char>()};
}

template <typename Col>
bool same_bits(const Col& a, const Col& b) {
  return a.size() == b.size() && (a.size() == 0 || std::memcmp(a.data(), b.data(), a.byte_size()) == 0);
}

void require_same_cloud(const cnori::PointCloud& a, const cnori::PointCloud& b) {
  REQUIRE(a.size() == b.size());
  CHECK(a.name == b.name);
  CHECK(a.source_path == b.source_path);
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
    CHECK(std::memcmp(&a.scalar_fields[i].min_val, &b.scalar_fields[i].min_val, 4) == 0);
    CHECK(std::memcmp(&a.scalar_fields[i].max_val, &b.scalar_fields[i].max_val, 4) == 0);
  }
  if (a.size() > 0) {  // field by field: the struct has padding after `valid`
    const float fa[6] = {a.bounds.min_x, a.bounds.min_y, a.bounds.min_z, a.bounds.max_x, a.bounds.max_y, a.bounds.max_z};
    const float fb[6] = {b.bounds.min_x, b.bounds.min_y, b.bounds.min_z, b.bounds.max_x, b.bounds.max_y, b.bounds.max_z};
    CHECK(std::memcmp(fa, fb, sizeof(fa)) == 0);
    CHECK(a.bounds.valid == b.bounds.valid);
  }
  CHECK(a.global_shift == b.global_shift);
  CHECK(a.crs_wkt == b.crs_wkt);
  CHECK(a.las_meta.source_pdrf == b.las_meta.source_pdrf);
  CHECK(a.las_meta.global_encoding == b.las_meta.global_encoding);
  CHECK(a.las_meta.has_quantization == b.las_meta.has_quantization);
  CHECK(a.las_meta.scale == b.las_meta.scale);
  CHECK(a.las_meta.offset == b.las_meta.offset);
  REQUIRE(a.las_meta.crs_vlrs.size() == b.las_meta.crs_vlrs.size());
  for (size_t i = 0; i < a.las_meta.crs_vlrs.size(); ++i) {
    CHECK(a.las_meta.crs_vlrs[i].record_id == b.las_meta.crs_vlrs[i].record_id);
    CHECK(a.las_meta.crs_vlrs[i].data == b.las_meta.crs_vlrs[i].data);
  }
  CHECK(a.sensor.has_pose == b.sensor.has_pose);
  CHECK(a.sensor.scan_guid == b.sensor.scan_guid);
  CHECK(a.sensor.origin == b.sensor.origin);
  CHECK(a.sensor.transform == b.sensor.transform);
  REQUIRE(a.sensor.images.size() == b.sensor.images.size());
  for (size_t i = 0; i < a.sensor.images.size(); ++i) CHECK(a.sensor.images[i].name == b.sensor.images[i].name);
}

enum class Rgb { Resolve, Pass };

struct Streamed {
  bool opened = false;
  std::string error;
  std::vector<cnori::PointCloud> scans;
  std::vector<uint64_t> batch_records;  // records of each batch, in order
};

/// Streams `path` in batches of `max_points` and rebuilds each scan from its batches. Colour
/// depth (LAS): settled by resolve_rgb_depth() or by a first full pass whose batches carry no RGB.
Streamed stream(const std::string& path, size_t max_points, Rgb rgb = Rgb::Resolve,
                const cnori::LoadOptions& opts = {}) {
  Streamed out;
  std::string err;
  auto r = cnori::open_point_batch_reader(path, opts, &err);
  if (!r) {
    out.error = err;
    return out;
  }
  out.opened = true;
  cnori::PointBatch b;
  if (r->rgb_pending()) {
    REQUIRE(r->schema(0).rgb);
    if (rgb == Rgb::Resolve) {
      if (!r->resolve_rgb_depth()) {
        out.error = r->error();
        return out;
      }
    } else {
      while (r->next(b, max_points)) CHECK(b.cloud.r.empty());
      if (!r->error().empty()) {
        out.error = r->error();
        return out;
      }
      r->rewind();
    }
    REQUIRE_FALSE(r->rgb_pending());
  }

  out.scans.resize(r->scan_count());
  std::vector<uint64_t> next_rec(r->scan_count(), 0);
  size_t last_scan = 0;
  while (r->next(b, max_points)) {
    REQUIRE(b.scan < r->scan_count());
    REQUIRE(b.scan >= last_scan);  // scan by scan, never interleaved
    last_scan = b.scan;
    REQUIRE(b.first_record == next_rec[b.scan]);
    REQUIRE(b.record_count > 0);
    REQUIRE(b.cloud.size() <= b.record_count);
    next_rec[b.scan] += b.record_count;
    out.batch_records.push_back(b.record_count);
    const auto& sch = r->schema(b.scan);
    if (b.cloud.size() > 0) {
      CHECK(b.cloud.has_rgb() == sch.rgb);
      CHECK(b.cloud.has_normals() == sch.normals);
      CHECK(b.cloud.has_intensity() == sch.intensity);
      CHECK(b.cloud.has_classification() == sch.classification);
      CHECK(b.cloud.has_las_info() == sch.las_info);
      CHECK(b.cloud.has_gps_time() == sch.gps_time);
      REQUIRE(b.cloud.scalar_fields.size() == sch.scalar_fields.size());
      for (size_t i = 0; i < sch.scalar_fields.size(); ++i) CHECK(b.cloud.scalar_fields[i].name == sch.scalar_fields[i]);
      CHECK(b.cloud.global_shift == r->prototype(b.scan).global_shift);
    }
    cnori::append_point_batch(out.scans[b.scan], b.cloud);
  }
  out.error = r->error();
  CHECK_FALSE(r->cancelled());
  for (size_t s = 0; s < out.scans.size(); ++s) {
    if (out.error.empty()) CHECK(next_rec[s] <= r->record_count(s));
    const cnori::PointCloud& p = r->prototype(s);
    cnori::PointCloud& c = out.scans[s];
    c.name = p.name;
    c.source_path = p.source_path;
    c.crs_wkt = p.crs_wkt;
    c.las_meta = p.las_meta;
    c.sensor = p.sensor;
    c.global_shift = p.global_shift;
    if (c.size() > 0) c.recompute_bounds();
    for (auto& sf : c.scalar_fields) sf.recompute_stats();
  }
  return out;
}

/// Every batch size cut, against the whole-file loader.
void require_streams_like_loader(const std::string& path, const std::vector<size_t>& sizes,
                                 const cnori::LoadOptions& opts = {}) {
  INFO(path);
  const auto whole = cnori::load_point_cloud(path, opts);
  REQUIRE(whole.ok);
  for (const size_t bs : sizes) {
    for (const Rgb mode : {Rgb::Resolve, Rgb::Pass}) {
      INFO("batch " << bs << (mode == Rgb::Resolve ? " (resolve)" : " (pass)"));
      const auto st = stream(path, bs, mode, opts);
      REQUIRE(st.opened);
      REQUIRE(st.error.empty());
      REQUIRE(st.scans.size() == whole.clouds.size());
      for (size_t s = 0; s < st.scans.size(); ++s) require_same_cloud(st.scans[s], whole.clouds[s]);
    }
  }
}

/// A rejected file fails the same way through both paths: at open, or at a later batch.
void require_same_failure(const std::string& path) {
  INFO(path);
  const auto whole = cnori::load_point_cloud(path);
  REQUIRE_FALSE(whole.ok);
  const auto st = stream(path, 1000);
  REQUIRE_FALSE(st.error.empty());
  CHECK(st.error == whole.error);
}

cnori::PointCloud attribute_cloud(size_t n, bool big_coords) {
  cnori::PointCloud c;
  c.name = "attrs";
  c.resize_xyz_uninitialized(n);
  c.enable_rgb_uninitialized(n);
  c.enable_normals_uninitialized(n);
  c.enable_intensity_uninitialized(n);
  c.enable_classification_uninitialized(n);
  auto& sf = c.add_scalar_field("deviation", n);
  for (size_t i = 0; i < n; ++i) {
    const float t = static_cast<float>(i);
    c.x[i] = 0.37f * t - 11.0f;
    c.y[i] = 5.0f + 0.011f * static_cast<float>((i * 7919u) % 1000u);
    c.z[i] = -2.0f + 0.003f * static_cast<float>((i * 104729u) % 3000u);
    c.r[i] = static_cast<uint8_t>(i * 3u);
    c.g[i] = static_cast<uint8_t>(i * 5u + 1u);
    c.b[i] = static_cast<uint8_t>(255u - (i & 255u));
    c.nx[i] = 0.6f;
    c.ny[i] = -0.8f;
    c.nz[i] = 0.0f;
    c.intensity[i] = static_cast<float>(i % 4096u);
    c.classification[i] = static_cast<uint8_t>(i % 32u);
    sf.values[i] = 0.001f * static_cast<float>(static_cast<int>(i % 2000u) - 1000);
  }
  if (big_coords) c.global_shift = {512000.0, 5401000.0, 300.0};
  c.recompute_bounds();
  return c;
}

/// Our LAS writer stores 8-bit colour as `value * 257`; this rewrites every record's colour so
/// the file holds 8-bit values (`red = i % 200`), then sets the red of record `wide_at` to 300.
void patch_las_colour(const std::string& path, uint64_t wide_at) {
  auto d = read_bytes(path);
  uint32_t point_offset = 0;
  uint16_t rec_len = 0;
  std::memcpy(&point_offset, d.data() + 96, 4);
  std::memcpy(&rec_len, d.data() + 105, 2);
  const int pdrf = d[104] & 0x3F;
  const size_t rgb_off = pdrf == 2 ? 20 : pdrf == 3 ? 28 : 30;
  const size_t n = (d.size() - point_offset) / rec_len;
  for (size_t i = 0; i < n; ++i) {
    uint8_t* rec = d.data() + point_offset + i * rec_len;
    const uint16_t v[3] = {static_cast<uint16_t>(i % 200u), 7, static_cast<uint16_t>(i == wide_at ? 300 : 9)};
    std::memcpy(rec + rgb_off, v, 6);
  }
  std::ofstream o(path, std::ios::binary | std::ios::trunc);
  o.write(reinterpret_cast<const char*>(d.data()), static_cast<std::streamsize>(d.size()));
}

}  // namespace

TEST_CASE("H-27b1: LAS / LAZ batches equal load_las_laz bit for bit (third-party files)", "[h27b1][las]") {
  // autzen_trim (PDAL, PDRF 3, ~110k points, GeoKeys + WKT), 1815 (las2las), extrabytes,
  // point-time-1.4 (TerraScan LAS 1.4 LAZ, WKT), rand1_6, and an empty LAS 1.3 pair.
  for (const char* name : {"autzen_trim.las", "autzen_trim.laz", "1815.las", "1815.laz", "point-color-time.las",
                           "point-color-time.las.laz", "point-color.las", "point-color.las.laz",
                           "point-time-1.4.las.laz", "extrabytes.las", "extrabytes.laz", "rand1_6.las", "point10.las",
                           "point10.las.laz", "no-points-1.3.las", "no-points-1.3.laz"}) {
    require_streams_like_loader(kLas + "/" + name, {7, 1000, 65536, size_t{1} << 40});
  }
  // Single-record batches on the small files.
  for (const char* name : {"1815.las", "1815.laz", "point-color.las.laz"}) {
    require_streams_like_loader(kLas + "/" + name, {1});
  }
}

TEST_CASE("H-27b1: LAZ batches are whole chunks; LAS batches are exactly the size asked", "[h27b1][las]") {
  const auto laz = stream(kLas + "/autzen_trim.laz", 1);
  REQUIRE(laz.error.empty());
  const auto big = stream(kLas + "/autzen_trim.laz", size_t{1} << 40);
  REQUIRE(big.batch_records.size() == 1);
  // Size 1: one chunk per batch; every chunk but the last holds the file's fixed chunk size.
  REQUIRE(laz.batch_records.size() > 1);
  for (size_t i = 0; i + 1 < laz.batch_records.size(); ++i) CHECK(laz.batch_records[i] == laz.batch_records[0]);
  CHECK(laz.batch_records.back() <= laz.batch_records[0]);
  // Two chunks fit: batches hold two chunks.
  const auto two = stream(kLas + "/autzen_trim.laz", static_cast<size_t>(laz.batch_records[0]) * 2 + 1);
  CHECK(two.batch_records[0] == laz.batch_records[0] * 2);

  const auto las = stream(kLas + "/autzen_trim.las", 1000);
  REQUIRE(las.error.empty());
  for (size_t i = 0; i + 1 < las.batch_records.size(); ++i) CHECK(las.batch_records[i] == 1000);
}

TEST_CASE("H-27b1: LAS colour depth stays pending until a pass or a scan settles it", "[h27b1][las]") {
  const auto src = attribute_cloud(5000, true);
  for (const uint64_t wide_at : {uint64_t{4999}, uint64_t{~0ull}}) {
    INFO("value > 255 at record " << wide_at);
    TmpFile f("cnori_h27b1_rgb.las");
    std::string err;
    REQUIRE(cnori::save_las_laz(src, f.path, false, &err));
    patch_las_colour(f.path, wide_at);
    const auto whole = cnori::load_point_cloud(f.path);
    REQUIRE(whole.ok);
    // 8-bit values stay as they are; one value above 255 makes the whole file 16-bit (>> 8).
    if (wide_at == 4999) {
      CHECK(whole.clouds[0].r[4998] == 0);
      CHECK(whole.clouds[0].b[4999] == 1);
    } else {
      CHECK(whole.clouds[0].r[199] == 199);
    }

    auto r = cnori::open_point_batch_reader(f.path, {}, &err);
    REQUIRE(r);
    REQUIRE(r->rgb_pending());
    cnori::PointBatch b;
    REQUIRE(r->next(b, 1000));
    CHECK(b.cloud.r.empty());          // unknown yet: no colour
    REQUIRE(r->resolve_rgb_depth());   // scans from record 0, then returns to where it was
    REQUIRE_FALSE(r->rgb_pending());
    REQUIRE(r->next(b, 1000));
    CHECK(b.first_record == 1000);
    REQUIRE(b.cloud.r.size() == b.cloud.size());
    CHECK(b.cloud.r[0] == whole.clouds[0].r[1000]);

    require_streams_like_loader(f.path, {1, 999, 5000});
  }
}

TEST_CASE("H-27b1: PLY batches equal load_ply bit for bit (third-party, binary, ASCII)", "[h27b1][ply]") {
  for (const char* name : {"points_ascii.ply", "points_bin.ply", "points_emptyascii.ply", "points_emptyface.ply", "tet.ply"}) {
    require_streams_like_loader(data_file("ply_thirdparty", name), {1, 2, 7, 1000});
  }
  const auto src = attribute_cloud(70000, true);
  for (const bool binary : {true, false}) {
    INFO((binary ? "binary" : "ascii"));
    TmpFile f(binary ? "cnori_h27b1_bin.ply" : "cnori_h27b1_ascii.ply");
    std::string err;
    REQUIRE(cnori::save_ply(src, f.path, binary, &err));
    require_streams_like_loader(f.path, {1000, 32768, 65537, size_t{1} << 40});
    cnori::LoadOptions no_shift;
    no_shift.auto_global_shift = false;
    require_streams_like_loader(f.path, {4096}, no_shift);
  }
  {
    // Big-endian doubles, blank lines in an ASCII body, a body shorter than its header, and
    // faces after the vertices.
    TmpFile be("cnori_h27b1_be.ply");
    std::vector<uint8_t> d;
    const std::string h = "ply\nformat binary_big_endian 1.0\nelement vertex 5\nproperty double x\nproperty double y\n"
                          "property double z\nproperty ushort red\nproperty ushort green\nproperty ushort blue\nend_header\n";
    d.assign(h.begin(), h.end());
    for (int i = 0; i < 5; ++i) {
      const double v[3] = {700000.5 + i, 5300000.25 - i, 120.0 + 0.5 * i};
      for (const double x : v) {
        uint8_t b[8];
        std::memcpy(b, &x, 8);
        for (int k = 7; k >= 0; --k) d.push_back(b[k]);
      }
      for (const uint16_t c : {static_cast<uint16_t>(1000 * i), uint16_t{65535}, uint16_t{0}}) {
        d.push_back(static_cast<uint8_t>(c >> 8));
        d.push_back(static_cast<uint8_t>(c & 255));
      }
    }
    be.write(d);
    require_streams_like_loader(be.path, {1, 2, 5});

    TmpFile asc("cnori_h27b1_blank.ply");
    asc.write(std::string("ply\nformat ascii 1.0\nelement vertex 6\nproperty float x\nproperty float y\nproperty float z\n"
                          "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
                          "1 2 3\n\n4 5 6\r\n\n\n7 8 9\n10 11 12\n13 14 15\n16 17 18\n3 0 1 2\n"));
    require_streams_like_loader(asc.path, {1, 2, 4, 100});

    TmpFile shorter("cnori_h27b1_short_body.ply");
    shorter.write(std::string("ply\nformat ascii 1.0\nelement vertex 9\nproperty float x\nproperty float y\nproperty float z\n"
                              "end_header\n1 2 3\n4 5 6\n7 8 9\n10 11 12\n"));
    const auto w = cnori::load_point_cloud(shorter.path);
    REQUIRE(w.ok);
    REQUIRE(w.clouds[0].size() == 4);
    require_streams_like_loader(shorter.path, {1, 3, 100});
  }
}

TEST_CASE("H-27b1: a short ASCII PLY line reads its missing values as 0, not the previous line's", "[h27b1][ply]") {
  TmpFile f("cnori_h27b1_short_line.ply");
  f.write(std::string("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
                      "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
                      "1 2 3 10 20 30\n4 5\n7 8 9 nan 300 -4\n"));
  const auto r = cnori::load_point_cloud(f.path);
  REQUIRE(r.ok);
  const auto& c = r.clouds[0];
  REQUIRE(c.size() == 3);
  CHECK(c.x[1] == 4.0f);
  CHECK(c.z[1] == 0.0f);  // was 3 (the line before), or whatever line the thread saw last
  CHECK(c.r[1] == 0);
  CHECK(c.r[2] == 0);      // NaN
  CHECK(c.g[2] == 255);
  CHECK(c.b[2] == 0);
  require_streams_like_loader(f.path, {1, 2});
}

TEST_CASE("H-27b1 review F-02: binary PLY float colours clamp to a byte; NaN reads as 0", "[h27b1][ply]") {
  // Little-endian float x y z red green blue, and a double classification.
  const std::string h = "ply\nformat binary_little_endian 1.0\nelement vertex 6\nproperty float x\nproperty float y\n"
                        "property float z\nproperty float red\nproperty float green\nproperty float blue\n"
                        "property double classification\nend_header\n";
  std::vector<uint8_t> d(h.begin(), h.end());
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const float rgb[6][3] = {{nan, 0.5f, 1.0f}, {-3.0f, 300.0f, 254.9f}, {inf, -inf, 0.0f},
                           {nan, nan, nan},   {0.25f, 2.0f, 128.7f},   {1.5f, 0.999f, -0.0f}};
  const double cls[6] = {std::numeric_limits<double>::quiet_NaN(), 2.0, 300.0, -1.0, 6.9, 0.0};
  for (int i = 0; i < 6; ++i) {
    const float v[6] = {float(i), 2.0f * float(i), 1.0f, rgb[i][0], rgb[i][1], rgb[i][2]};
    const auto* vb = reinterpret_cast<const uint8_t*>(v);
    d.insert(d.end(), vb, vb + sizeof(v));
    const auto* cb = reinterpret_cast<const uint8_t*>(&cls[i]);
    d.insert(d.end(), cb, cb + sizeof(double));
  }
  TmpFile f("cnori_h27b1_f02_nan_rgb.ply");
  f.write(d);
  const auto r = cnori::load_point_cloud(f.path);
  REQUIRE(r.ok);
  const auto& c = r.clouds[0];
  REQUIRE(c.size() == 6);
  REQUIRE(c.r.size() == 6);
  // [0, 1] scales by 255, then every value truncates into [0, 255]; NaN and -inf give 0.
  const uint8_t er[6] = {0, 0, 255, 0, 63, 1}, eg[6] = {127, 255, 0, 0, 2, 254}, eb[6] = {255, 254, 0, 0, 128, 0};
  for (size_t i = 0; i < 6; ++i) {
    INFO("point " << i);
    CHECK(c.r[i] == er[i]);
    CHECK(c.g[i] == eg[i]);
    CHECK(c.b[i] == eb[i]);
  }
  REQUIRE(c.classification.size() == 6);
  const uint8_t ec[6] = {0, 2, 255, 0, 6, 0};
  for (size_t i = 0; i < 6; ++i) CHECK(c.classification[i] == ec[i]);
  require_streams_like_loader(f.path, {1, 4, 100});
}

TEST_CASE("H-27b1: E57 batches equal load_e57 per scan (third-party and hand-built files)", "[h27b1][e57]") {
  for (const char* rel : {"reference/bunnyDouble.e57", "reference/bunnyInt32.e57", "self/ColouredCubeDouble.e57",
                          "self/ColouredCubeFloat.e57", "3rdParty/las2e57/ColourRepresentation.e57",
                          "self/ZeroPoints.e57"}) {
    require_streams_like_loader(data_file("e57_thirdparty", rel), {1, 7, 1000, size_t{1} << 40});
  }

  // Spherical points under a pose with UTM-sized translation; the first 20 records and every
  // 13th are invalid, so the shift comes from record 20 and batches drop records.
  using namespace e57test;
  const size_t n = 3000;
  BitWriter rg, az, el, inv, cr, cg, cb, in;
  for (size_t i = 0; i < n; ++i) {
    rg.put_f32(1.0f + static_cast<float>(i % 50) * 0.5f);
    az.put_f64(static_cast<double>(i) * 0.005);
    el.put_f64(-0.5 + static_cast<double>(i % 100) * 0.01);
    inv.put(i < 20 || i % 13 == 0 ? 1u : 0u, 1);
    cr.put(i % 4, 2);
    cg.put(3, 2);
    cb.put(0, 2);
    in.put(i % 1000, 10);
  }
  const std::string proto =
      "<sphericalRange type=\"Float\" precision=\"single\"/>"
      "<sphericalAzimuth type=\"Float\" precision=\"double\"/>"
      "<sphericalElevation type=\"Float\"/>"
      "<sphericalInvalidState type=\"Integer\" minimum=\"0\" maximum=\"1\"/>"
      "<colorRed type=\"Integer\" minimum=\"0\" maximum=\"3\"/>"
      "<colorGreen type=\"Integer\" minimum=\"0\" maximum=\"3\"/>"
      "<colorBlue type=\"Integer\" minimum=\"0\" maximum=\"3\"/>"
      "<intensity type=\"Integer\" minimum=\"0\" maximum=\"1023\"/>";
  const std::string pose =
      "<pose type=\"Structure\"><rotation type=\"Structure\"><w type=\"Float\">0.9238795325112867</w>"
      "<x type=\"Float\">0</x><y type=\"Float\">0</y><z type=\"Float\">0.3826834323650898</z></rotation>"
      "<translation type=\"Structure\"><x type=\"Float\">512345.25</x><y type=\"Float\">5401234.5</y>"
      "<z type=\"Float\">312.75</z></translation></pose>";
  for (const bool empty_packets : {false, true}) {
    TmpFile f(empty_packets ? "cnori_h27b1_sph_empty.e57" : "cnori_h27b1_sph.e57");
    f.write(build_e57(proto, n, {rg.bytes, az.bytes, el.bytes, inv.bytes, cr.bytes, cg.bytes, cb.bytes, in.bytes}, pose,
                      empty_packets));
    const auto whole = cnori::load_point_cloud(f.path);
    REQUIRE(whole.ok);
    REQUIRE(whole.clouds[0].global_shift[0] != 0.0);
    require_streams_like_loader(f.path, {1, 7, 19, 21, 1000, size_t{1} << 40});
    // The first batch of 20 records holds no valid point: it is empty, and the next one sets the shift.
    std::string err;
    auto r = cnori::open_point_batch_reader(f.path, {}, &err);
    REQUIRE(r);
    cnori::PointBatch b;
    REQUIRE(r->next(b, 20));
    CHECK(b.cloud.size() == 0);
    CHECK(b.record_count == 20);
    REQUIRE(r->next(b, 20));
    CHECK(b.cloud.size() > 0);
    CHECK(r->prototype(0).global_shift == whole.clouds[0].global_shift);
  }

  // Our own multi-scan writer: three scans with poses, images and different attributes.
  auto a = attribute_cloud(2500, true);
  a.sensor.has_pose = true;
  a.sensor.scan_guid = "{scan-a}";
  auto bc = attribute_cloud(1300, false);
  bc.name = "second";
  bc.sensor.scan_guid = "{scan-b}";
  bc.nx.clear_and_free();
  bc.ny.clear_and_free();
  bc.nz.clear_and_free();
  auto cc = attribute_cloud(1, true);
  cc.name = "single";
  TmpFile multi("cnori_h27b1_multi.e57");
  std::string err;
  REQUIRE(cnori::save_e57_multi({&a, &bc, &cc}, multi.path, &err));
  const auto whole = cnori::load_point_cloud(multi.path);
  REQUIRE(whole.ok);
  REQUIRE(whole.clouds.size() == 3);
  require_streams_like_loader(multi.path, {1, 7, 1299, 1300, 1301, size_t{1} << 40});
}

TEST_CASE("H-27b1: rewind repeats the batches; a cancelled batch is read again", "[h27b1]") {
  TmpFile ply("cnori_h27b1_cancel.ply");
  std::string err;
  REQUIRE(cnori::save_ply(attribute_cloud(9000, true), ply.path, false, &err));
  const std::vector<std::string> files = {kLas + "/autzen_trim.las", kLas + "/autzen_trim.laz", ply.path,
                                          data_file("e57_thirdparty", "reference/bunnyInt32.e57")};
  for (const auto& path : files) {
    INFO(path);
    const auto whole = cnori::load_point_cloud(path);
    REQUIRE(whole.ok);
    auto r = cnori::open_point_batch_reader(path, {}, &err);
    REQUIRE(r);
    REQUIRE(r->resolve_rgb_depth());
    cnori::PointBatch b;
    std::vector<uint64_t> firsts;
    while (r->next(b, 3000)) firsts.push_back(b.first_record);
    REQUIRE(firsts.size() > 2);

    // Rewind, read two batches, cancel the third, then go on: nothing is lost or repeated.
    r->rewind();
    cnori::PointCloud rebuilt;
    REQUIRE(r->next(b, 3000));
    cnori::append_point_batch(rebuilt, b.cloud);
    REQUIRE(r->next(b, 3000));
    cnori::append_point_batch(rebuilt, b.cloud);
    cnori::CancellationToken cancel;
    cancel.cancel();
    REQUIRE_FALSE(r->next(b, 3000, &cancel));
    CHECK(r->cancelled());
    CHECK_FALSE(r->error().empty());
    std::vector<uint64_t> again = {0, firsts[1]};
    while (r->next(b, 3000)) {
      again.push_back(b.first_record);
      cnori::append_point_batch(rebuilt, b.cloud);
    }
    CHECK(r->error().empty());
    CHECK(again == firsts);
    REQUIRE(rebuilt.size() == whole.clouds[0].size());
    CHECK(same_bits(rebuilt.x, whole.clouds[0].x));
    CHECK(same_bits(rebuilt.z, whole.clouds[0].z));
    CHECK(same_bits(rebuilt.r, whole.clouds[0].r));
  }
}

TEST_CASE("H-27b1: rejected files fail like the whole-file loader, at open or at the batch", "[h27b1][fuzz]") {
  for (const char* rel : {"self/bad-crc.e57", "self/InvalidCVHeader.e57", "self/InvalidFileLength.e57",
                          "self/NoPrototype.e57", "self/MultipleScansHomogeneousError.e57", "self/empty.e57",
                          "self/ZeroPointsInvalid.e57"}) {
    const std::string path = data_file("e57_thirdparty", rel);
    if (!cnori::load_point_cloud(path).ok) require_same_failure(path);
  }

  // E57 whose record count exceeds its streams: the batches before the end come out, then the
  // batch that runs out fails with the loader's message.
  using namespace e57test;
  const size_t n = 3000;
  BitWriter xs, ys, zs;
  for (size_t i = 0; i < n; ++i) {
    xs.put_f64(static_cast<double>(i));
    ys.put_f64(1.0);
    zs.put_f64(2.0);
  }
  const std::string proto = "<cartesianX type=\"Float\"/><cartesianY type=\"Float\"/><cartesianZ type=\"Float\"/>";
  TmpFile e57("cnori_h27b1_trunc.e57");
  e57.write(build_e57(proto, n + 40, {xs.bytes, ys.bytes, zs.bytes}));
  require_same_failure(e57.path);
  {
    std::string err;
    auto r = cnori::open_point_batch_reader(e57.path, {}, &err);
    REQUIRE(r);
    cnori::PointBatch b;
    REQUIRE(r->next(b, 1000));
    CHECK(b.cloud.size() == 1000);
  }

  // LAS cut in half; LAZ with a chunk table pointer past the end; LAZ with a corrupt count.
  auto las = read_bytes(kLas + "/autzen_trim.las");
  las.resize(las.size() / 2);
  TmpFile cut("cnori_h27b1_cut.las");
  cut.write(las);
  require_same_failure(cut.path);

  auto laz = read_bytes(kLas + "/autzen_trim.laz");
  uint32_t point_offset = 0;
  std::memcpy(&point_offset, laz.data() + 96, 4);
  {
    auto bad = laz;
    const int64_t past = static_cast<int64_t>(bad.size()) + 100;
    std::memcpy(bad.data() + point_offset, &past, 8);
    TmpFile f("cnori_h27b1_badtable.laz");
    f.write(bad);
    require_same_failure(f.path);
  }
  {
    auto bad = laz;
    const uint32_t legacy = 0xFFFFFFF0u;
    std::memcpy(bad.data() + 107, &legacy, 4);
    TmpFile f("cnori_h27b1_badcount.laz");
    f.write(bad);
    require_same_failure(f.path);
  }

  // PLY that declares more vertices than its body holds; PLY without z.
  TmpFile big("cnori_h27b1_bigcount.ply");
  big.write(std::string("ply\nformat binary_little_endian 1.0\nelement vertex 1000\nproperty float x\n"
                        "property float y\nproperty float z\nend_header\n0123456789ab"));
  require_same_failure(big.path);
  TmpFile noz("cnori_h27b1_noz.ply");
  noz.write(std::string("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nend_header\n1 2\n"));
  require_same_failure(noz.path);
}

TEST_CASE("H-27b1: formats without a batch reader are refused", "[h27b1]") {
  std::string err;
  CHECK_FALSE(cnori::open_point_batch_reader("cloud.xyz", {}, &err));
  CHECK(err.find("No batch reader") != std::string::npos);
  CHECK_FALSE(cnori::open_point_batch_reader("missing.las", {}, &err));
  CHECK_FALSE(err.empty());
}
