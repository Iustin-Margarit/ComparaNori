// BL-118 / BL-051: named scalar fields and LAS record fields survive every point cloud format, and
// the extra bytes of LAS files written by other programs are read.
#include "e57_test_builder.hpp"

#include "cnori/cloud_ops.hpp"
#include "cnori/file_io.hpp"
#include "cnori/io.hpp"
#include "cnori/point_batch_reader.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

struct Tmp {
  std::string path;
  explicit Tmp(const std::string& name) : path((fs::temp_directory_path() / ("cnori_bl118_" + name)).string()) {}
  ~Tmp() {
    std::error_code ec;
    fs::remove(path, ec);
  }
};

std::vector<uint8_t> read_all(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}
void write_all(const std::string& p, const std::vector<uint8_t>& b) {
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

bool same(float a, float b) { return (std::isnan(a) && std::isnan(b)) || std::memcmp(&a, &b, 4) == 0; }

/// Every LAS record field, three scalar fields (one with awkward characters, one with NaN).
cnori::PointCloud make_cloud(size_t n = 3000) {
  cnori::PointCloud c;
  c.name = "fields";
  c.resize_xyz_uninitialized(n);
  c.enable_intensity_uninitialized(n);
  c.enable_classification_uninitialized(n);
  c.las_info.resize_uninitialized(n);
  c.gps_time.resize_uninitialized(n);
  // All added before any is used: adding a field may move the others.
  for (const char* f : {"C2C_Distance", "Dip (deg)", "intensity"}) c.add_scalar_field(f, n);  // the last: a standard column's name
  auto &dist = c.scalar_fields[0], &dip = c.scalar_fields[1], &sig = c.scalar_fields[2];
  for (size_t i = 0; i < n; ++i) {
    c.x[i] = static_cast<float>(i % 50) * 0.5f;
    c.y[i] = static_cast<float>(i / 50) * 0.5f;
    c.z[i] = static_cast<float>(i % 7) * 0.25f;
    c.intensity[i] = static_cast<float>(i % 1000);
    c.classification[i] = static_cast<uint8_t>(i % 19);
    c.gps_time[i] = 312345678.123456 + static_cast<double>(i) * 1e-5;
    cnori::LasPointInfo p;
    p.returns = static_cast<uint8_t>((1 + i % 3) | (3u << 4));
    p.scan_angle = static_cast<int16_t>(static_cast<int>(i % 4000) - 2000);
    p.point_source_id = static_cast<uint16_t>(60000 + i % 11);
    p.user_data = static_cast<uint8_t>(i % 251);
    c.las_info[i] = p;
    dist.values[i] = i % 10 == 3 ? kNaN : static_cast<float>(i) * 1.2345678e-6f;
    dip.values[i] = static_cast<float>(i % 90) + 0.125f;
    sig.values[i] = -static_cast<float>(i);
  }
  for (auto& sf : c.scalar_fields) sf.recompute_stats();
  c.recompute_bounds();
  return c;
}

void check_las_fields(const cnori::PointCloud& a, const cnori::PointCloud& b) {
  REQUIRE(a.size() == b.size());
  REQUIRE(b.has_gps_time());
  REQUIRE(b.has_las_info());
  REQUIRE(b.has_classification());
  size_t bad = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const auto &p = a.las_info[i], &q = b.las_info[i];
    if (!(a.gps_time[i] == b.gps_time[i] && a.classification[i] == b.classification[i] && p.returns == q.returns &&
          p.scan_angle == q.scan_angle && p.point_source_id == q.point_source_id && p.user_data == q.user_data)) {
      ++bad;
    }
  }
  CHECK(bad == 0);
}

void check_field(const cnori::PointCloud& a, const std::string& name, const cnori::PointCloud& b, const std::string& as) {
  INFO("field " << name << " as " << as);
  const cnori::ScalarField* fa = a.find_scalar_field(name);
  const cnori::ScalarField* fb = b.find_scalar_field(as);
  REQUIRE(fa);
  REQUIRE(fb);
  REQUIRE(fa->values.size() == fb->values.size());
  size_t bad = 0;
  for (size_t i = 0; i < fa->values.size(); ++i) bad += same(fa->values[i], fb->values[i]) ? 0 : 1;
  CHECK(bad == 0);
  CHECK(fb->stats_valid);
  CHECK(fb->min_val == fa->min_val);
  CHECK(fb->max_val == fa->max_val);
}

cnori::PointCloud load_one(const std::string& path) {
  auto r = cnori::load_point_cloud(path);
  INFO(r.error);
  REQUIRE(r.ok);
  REQUIRE(r.clouds.size() == 1);
  return std::move(r.clouds[0]);
}

/// The streaming reader must give the same columns as the loader.
void check_batches(const std::string& path, const cnori::PointCloud& whole) {
  std::string err;
  auto rd = cnori::open_point_batch_reader(path, {}, &err);
  INFO(err);
  REQUIRE(rd);
  const auto& s = rd->schema(0);
  CHECK(s.gps_time == whole.has_gps_time());
  CHECK(s.las_info == whole.has_las_info());
  CHECK(s.classification == whole.has_classification());
  std::vector<std::string> names;
  for (const auto& sf : whole.scalar_fields) names.push_back(sf.name);
  CHECK(s.scalar_fields == names);
  cnori::PointCloud all;
  cnori::PointBatch b;
  while (rd->next(b, 700)) cnori::append_point_batch(all, b.cloud);
  REQUIRE(rd->error().empty());
  REQUIRE(all.size() == whole.size());
  const auto bytes_eq = [](const auto& x, const auto& y) {
    return x.size() == y.size() && (x.size() == 0 || std::memcmp(x.data(), y.data(), x.byte_size()) == 0);
  };
  CHECK(bytes_eq(all.gps_time, whole.gps_time));
  CHECK(bytes_eq(all.las_info, whole.las_info));
  CHECK(bytes_eq(all.classification, whole.classification));
  REQUIRE(all.scalar_fields.size() == whole.scalar_fields.size());
  for (size_t f = 0; f < names.size(); ++f) CHECK(bytes_eq(all.scalar_fields[f].values, whole.scalar_fields[f].values));
}

}  // namespace

TEST_CASE("BL-118: LAS and LAZ store scalar fields as extra bytes", "[bl118][las]") {
  auto c = make_cloud();
  const bool las14 = GENERATE_COPY(false, true);
  if (!las14) {  // LAS 1.2 holds whole degrees; any other angle needs 1.4
    for (size_t i = 0; i < c.size(); ++i) {
      c.las_info[i].scan_angle = static_cast<int16_t>(std::lround((static_cast<int>(i % 41) - 20) / 0.006));
    }
  }
  c.add_scalar_field("A field name that is much longer than LAS allows", c.size());
  c.add_scalar_field("A field name that is much longer than LAS permits", c.size());
  for (size_t f = 3; f < 5; ++f) {
    for (size_t i = 0; i < c.size(); ++i) c.scalar_fields[f].values[i] = static_cast<float>(f * 1000 + i);
    c.scalar_fields[f].recompute_stats();
  }
  for (const char* ext : {"las", "laz"}) {
    INFO(ext << (las14 ? " 1.4" : " 1.2"));
    const Tmp t(std::string(las14 ? "14." : "12.") + ext);
    std::string err;
    REQUIRE(cnori::save_point_cloud(c, t.path, {}, &err));
    const auto r = load_one(t.path);
    REQUIRE(r.scalar_fields.size() == 5);
    check_field(c, "C2C_Distance", r, "C2C_Distance");
    check_field(c, "Dip (deg)", r, "Dip (deg)");
    check_field(c, "intensity", r, "intensity");
    check_field(c, "A field name that is much longer than LAS allows", r, "A field name that is much longe");
    check_field(c, "A field name that is much longer than LAS permits", r, "A field name that is much lon_2");
    check_las_fields(c, r);
    CHECK(read_all(t.path)[25] == (las14 ? 4 : 2));
    check_batches(t.path, r);
    // Saving what was loaded gives the same file content again.
    const Tmp t2(std::string("again.") + ext);
    REQUIRE(cnori::save_point_cloud(r, t2.path, {}, &err));
    const bool same_file = read_all(t.path) == read_all(t2.path);
    CHECK(same_file);
  }
}

TEST_CASE("BL-118: a LAS file without scalar fields is written as before", "[bl118][las]") {
  auto c = make_cloud(200);
  c.scalar_fields.clear();
  for (size_t i = 0; i < c.size(); ++i) c.las_info[i].scan_angle = 0;  // fractions of a degree need LAS 1.4
  const Tmp t("plain.las");
  REQUIRE(cnori::save_las_laz(c, t.path, false));
  const auto b = read_all(t.path);
  uint16_t rec_len = 0;
  std::memcpy(&rec_len, b.data() + 105, 2);
  CHECK(rec_len == 28);  // PDRF 1
  uint32_t vlrs = 1;
  std::memcpy(&vlrs, b.data() + 100, 4);
  CHECK(vlrs == 0);
}

TEST_CASE("BL-118: too many scalar fields for LAS is an error, not a broken file", "[bl118][las]") {
  cnori::PointCloud c = make_cloud(3);
  c.scalar_fields.clear();
  for (int k = 0; k < 342; ++k) c.add_scalar_field("f" + std::to_string(k), 3);
  const Tmp t("many.las");
  std::string err;
  CHECK_FALSE(cnori::save_las_laz(c, t.path, false, &err));
  CHECK(err.find("at most 341 scalar fields") != std::string::npos);
  CHECK_FALSE(fs::exists(t.path));
  c.scalar_fields.pop_back();
  REQUIRE(cnori::save_las_laz(c, t.path, false, &err));
  CHECK(load_one(t.path).scalar_fields.size() == 341);
}

TEST_CASE("BL-051: extra bytes of a third-party LAS / LAZ file are read", "[bl118][las]") {
  // lazperf's extrabytes.las (from LAStools / PDAL's test data): Colors uint16[3], 7 reserved bytes,
  // Flags int8[2], Intensity uint32, Time uint64. Expected values come from the raw bytes.
  const std::string base = CNORI_LAZPERF_TESTDATA;
  const auto raw = read_all(base + "/extrabytes.las");
  uint32_t off = 0;
  std::memcpy(&off, raw.data() + 96, 4);
  for (const char* f : {"/extrabytes.las", "/extrabytes.laz"}) {
    INFO(f);
    const auto c = load_one(base + f);
    REQUIRE(c.size() == 1065);
    const std::vector<std::string> want = {"Colors0", "Colors1", "Colors2", "Flags0", "Flags1", "Intensity (extra)", "Time"};
    REQUIRE(c.scalar_fields.size() == want.size());
    size_t bad = 0;
    for (size_t i = 0; i < c.size(); ++i) {
      const uint8_t* r = raw.data() + off + i * 61 + 34;
      uint16_t col[3];
      uint32_t inten = 0;
      uint64_t time = 0;
      std::memcpy(col, r, 6);
      std::memcpy(&inten, r + 15, 4);
      std::memcpy(&time, r + 19, 8);
      const float v[7] = {float(col[0]), float(col[1]), float(col[2]), float(static_cast<int8_t>(r[13])),
                          float(static_cast<int8_t>(r[14])), float(inten), float(time)};
      for (size_t k = 0; k < 7; ++k) bad += c.scalar_fields[k].values[i] == v[k] ? 0 : 1;
    }
    CHECK(bad == 0);
    for (size_t k = 0; k < want.size(); ++k) CHECK(c.scalar_fields[k].name == want[k]);
    CHECK(c.scalar_fields[6].max_val > 0.0f);
    check_batches(base + f, c);
  }
}

TEST_CASE("BL-051: extra bytes scale, offset, no-data and damaged descriptors", "[bl118][las]") {
  cnori::PointCloud c = make_cloud(4);
  c.scalar_fields.clear();
  c.classification.resize(0);
  c.las_info.resize(0);
  c.gps_time.resize(0);
  for (const char* f : {"a", "b"}) c.add_scalar_field(f, 4);
  auto &a = c.scalar_fields[0], &b = c.scalar_fields[1];
  for (size_t i = 0; i < 4; ++i) {
    a.values[i] = 0.0f;
    b.values[i] = static_cast<float>(i) + 0.5f;
  }
  const Tmp t("desc.las");
  REQUIRE(cnori::save_las_laz(c, t.path, false));
  const auto good = read_all(t.path);
  const size_t d0 = 227 + 54, pts = d0 + 2 * 192, rec = 28;
  const auto load = [&](const std::vector<uint8_t>& bytes) {
    write_all(t.path, bytes);
    return load_one(t.path);
  };
  const auto put_f64 = [](std::vector<uint8_t>& v, size_t at, double x) { std::memcpy(v.data() + at, &x, 8); };

  SECTION("int32 with scale, offset and a no-data value") {
    auto f = good;
    f[d0 + 2] = 6;
    f[d0 + 3] = 0x01 | 0x08 | 0x10;
    const int64_t nd = -9999;
    std::memcpy(f.data() + d0 + 40, &nd, 8);
    put_f64(f, d0 + 112, 0.01);
    put_f64(f, d0 + 136, 100.0);
    const int32_t v[4] = {0, 250, -9999, -50};
    for (size_t i = 0; i < 4; ++i) std::memcpy(f.data() + pts + i * rec + 20, &v[i], 4);
    const auto r = load(f);
    REQUIRE(r.scalar_fields.size() == 2);
    CHECK(r.scalar_fields[0].values[0] == 100.0f);
    CHECK(r.scalar_fields[0].values[1] == 102.5f);
    CHECK(std::isnan(r.scalar_fields[0].values[2]));
    CHECK(r.scalar_fields[0].values[3] == 99.5f);
    CHECK(r.scalar_fields[1].values[3] == 3.5f);
  }
  SECTION("undocumented bytes are stepped over") {
    auto f = good;
    f[d0 + 2] = 0;
    f[d0 + 3] = 4;
    const auto r = load(f);
    REQUIRE(r.scalar_fields.size() == 1);
    CHECK(r.scalar_fields[0].name == "b");
    CHECK(r.scalar_fields[0].values[2] == 2.5f);
  }
  SECTION("descriptors that reach past the record are ignored") {
    auto f = good;
    f[d0 + 2] = 10;       // double: 8 of the 8 extra bytes, nothing left for "b"
    CHECK(load(f).scalar_fields.size() == 1);
    f[d0 + 2] = 30;       // three doubles
    CHECK(load(f).scalar_fields.empty());
    f[d0 + 2] = 200;      // reserved type
    CHECK(load(f).scalar_fields.empty());
    f[d0 + 2] = 0;
    f[d0 + 3] = 255;
    CHECK(load(f).scalar_fields.empty());
  }
  SECTION("equal, empty and unterminated names") {
    auto f = good;
    f[d0 + 192 + 4] = 'a';
    auto r = load(f);
    REQUIRE(r.scalar_fields.size() == 2);
    CHECK(r.scalar_fields[1].name == "a_2");
    std::memset(f.data() + d0 + 4, 'n', 32);
    f[d0 + 192 + 4] = 0;
    r = load(f);
    CHECK(r.scalar_fields[0].name == std::string(32, 'n'));
    CHECK(r.scalar_fields[1].name == "Extra_2");
  }
  SECTION("a scale that is zero or not finite counts as none") {
    auto f = good;
    f[d0 + 192 + 3] = 0x18;
    put_f64(f, d0 + 192 + 112, 0.0);
    put_f64(f, d0 + 192 + 136, std::numeric_limits<double>::infinity());
    CHECK(load(f).scalar_fields[1].values[1] == 1.5f);
  }
}

TEST_CASE("BL-118: PLY keeps the LAS record fields", "[bl118][ply]") {
  const auto c = make_cloud();
  for (const bool binary : {true, false}) {
    INFO((binary ? "binary" : "ascii"));
    const Tmp t(binary ? "bin.ply" : "asc.ply");
    REQUIRE(cnori::save_ply(c, t.path, binary));
    const auto r = load_one(t.path);
    REQUIRE(r.scalar_fields.size() == 3);
    check_las_fields(c, r);
    check_field(c, "C2C_Distance", r, "C2C_Distance");
    check_field(c, "Dip (deg)", r, "Dip_(deg)");
    check_field(c, "intensity", r, "scalar_intensity");
    check_batches(t.path, r);
  }
}

TEST_CASE("BL-118: E57 keeps scalar fields and LAS record fields", "[bl118][e57]") {
  auto c = make_cloud();
  c.scalar_fields.emplace_back();  // the standard time stamp column stays where it was
  c.scalar_fields.back().name = "TimeStamp";
  c.scalar_fields.back().values.resize_uninitialized(c.size());
  for (size_t i = 0; i < c.size(); ++i) c.scalar_fields.back().values[i] = static_cast<float>(i) * 0.5f;
  c.scalar_fields.back().recompute_stats();
  const Tmp t("f.e57");
  std::string err;
  REQUIRE(cnori::save_e57(c, t.path, &err));
  auto r = load_one(t.path);
  REQUIRE(r.scalar_fields.size() == 4);
  check_las_fields(c, r);
  check_field(c, "TimeStamp", r, "TimeStamp");
  check_field(c, "C2C_Distance", r, "C2C_Distance");
  check_field(c, "Dip (deg)", r, "Dip__deg_");
  check_field(c, "intensity", r, "scalar_intensity");
  check_batches(t.path, r);

  // Many fields: a packet holds at most 64 KB, so it must take fewer points.
  auto many = make_cloud(2500);
  for (int k = 0; k < 60; ++k) {
    auto& sf = many.add_scalar_field("field " + std::to_string(k), many.size());
    for (size_t i = 0; i < many.size(); ++i) sf.values[i] = static_cast<float>(k) + static_cast<float>(i) * 0.001f;
    sf.recompute_stats();
  }
  REQUIRE(cnori::save_e57(many, t.path, &err));
  r = load_one(t.path);
  REQUIRE(r.scalar_fields.size() == 63);
  check_field(many, "field 59", r, "field_59");
  check_las_fields(many, r);
}

TEST_CASE("BL-118: E57 extension fields of another program are read, unused standard ones are not", "[bl118][e57]") {
  const size_t n = 40;
  std::vector<std::vector<uint8_t>> streams(6);
  e57test::BitWriter x, y, z, row, amp, flag;
  for (size_t i = 0; i < n; ++i) {
    x.put_f64(static_cast<double>(i));
    y.put_f64(1.0);
    z.put_f64(2.0);
    row.put(i, 8);
    amp.put_f64(static_cast<double>(i) * 0.25);
    flag.put(i % 5, 3);
  }
  streams = {x.bytes, y.bytes, z.bytes, row.bytes, amp.bytes, flag.bytes};
  const std::string proto =
      "<cartesianX type=\"Float\"/><cartesianY type=\"Float\"/><cartesianZ type=\"Float\"/>"
      "<rowIndex type=\"Integer\" minimum=\"0\" maximum=\"255\"/>"
      "<abc:amplitude type=\"Float\"/><abc:flag type=\"Integer\" minimum=\"0\" maximum=\"4\"/>";
  const Tmp t("ext.e57");
  write_all(t.path, e57test::build_e57(proto, n, streams));
  const auto c = load_one(t.path);
  REQUIRE(c.scalar_fields.size() == 2);
  CHECK(c.scalar_fields[0].name == "amplitude");
  CHECK(c.scalar_fields[0].values[7] == 1.75f);
  CHECK(c.scalar_fields[1].name == "flag");
  CHECK(c.scalar_fields[1].values[9] == 4.0f);
}

TEST_CASE("BL-118: PCD keeps scalar fields and LAS record fields", "[bl118][pcd]") {
  const auto c = make_cloud();
  const Tmp t("f.pcd");
  for (const int mode : {0, 1, 2}) {
    INFO("mode " << mode);
    REQUIRE(cnori::save_pcd(c, t.path, mode >= 1, mode == 2));
    const auto r = load_one(t.path);
    REQUIRE(r.scalar_fields.size() == 3);
    check_las_fields(c, r);
    check_field(c, "C2C_Distance", r, "C2C_Distance");  // not lower-cased
    check_field(c, "Dip (deg)", r, "Dip_(deg)");
    check_field(c, "intensity", r, "scalar_intensity");
  }
}

TEST_CASE("BL-118: text files name their columns when there are scalar fields", "[bl118][xyz]") {
  auto c = make_cloud();
  c.enable_rgb_uninitialized(c.size());
  for (size_t i = 0; i < c.size(); ++i) c.r[i] = c.g[i] = c.b[i] = static_cast<uint8_t>(i);
  for (const char delim : {' ', ',', '\t'}) {
    INFO("delimiter code " << int(delim));
    const Tmp t("f.xyz");
    REQUIRE(cnori::save_ascii(c, t.path, delim));
    const auto r = load_one(t.path);
    REQUIRE(r.scalar_fields.size() == 3);
    check_las_fields(c, r);
    check_field(c, "C2C_Distance", r, "C2C_Distance");
    check_field(c, "Dip (deg)", r, delim == ' ' ? "Dip_(deg)" : "Dip (deg)");
    check_field(c, "intensity", r, "scalar_intensity");
    CHECK(r.has_rgb());
    CHECK(r.intensity[17] == 17.0f);
    CHECK(r.r[99] == 99);
  }
  // A field called like a number must not turn the header into a data line.
  cnori::PointCloud d;
  d.resize_xyz_uninitialized(2);
  for (size_t i = 0; i < 2; ++i) d.x[i] = d.y[i] = d.z[i] = static_cast<float>(i);
  auto& sf = d.add_scalar_field("2", 2);
  sf.values[0] = 5.0f;
  sf.values[1] = 6.0f;
  const Tmp t("n.xyz");
  REQUIRE(cnori::save_ascii(d, t.path, ' '));
  REQUIRE(load_one(t.path).find_scalar_field("scalar_2"));
  d.point_labels = {"T1", ""};
  REQUIRE(cnori::save_ascii(d, t.path, ' '));
  const auto r = load_one(t.path);
  REQUIRE(r.size() == 2);
  REQUIRE(r.find_scalar_field("scalar_2"));
  CHECK(r.find_scalar_field("scalar_2")->values[1] == 6.0f);
  CHECK(r.point_labels[0] == "T1");
  CHECK(r.point_labels[1].empty());
}

TEST_CASE("BL-118: a text file without scalar fields keeps the plain layout", "[bl118][xyz]") {
  auto c = make_cloud(3);
  c.scalar_fields.clear();
  c.classification.resize(0);
  c.las_info.resize(0);
  c.gps_time.resize(0);
  const Tmp t("plain.xyz");
  REQUIRE(cnori::save_ascii(c, t.path, ' '));
  const auto b = read_all(t.path);
  CHECK(std::string(b.begin(), b.begin() + 35) == "0.000000 0.000000 0.000000 0.000000");
}

TEST_CASE("BL-118: the header line CloudCompare writes names the columns", "[bl118][xyz]") {
  const Tmp t("cc.asc");
  const auto load = [&](const std::string& s) {
    write_all(t.path, {s.begin(), s.end()});
    return load_one(t.path);
  };
  auto c = load("//X Y Z R G B C2C_absolute_distances\n1 2 3 10 20 30 0.5\n4 5 6 11 21 31 0.25\n");
  CHECK(c.size() == 2);
  CHECK(c.has_rgb());
  REQUIRE(c.find_scalar_field("C2C_absolute_distances"));
  CHECK(c.find_scalar_field("C2C_absolute_distances")->values[1] == 0.25f);
  // With the point count line of .pts files.
  c = load("//X Y Z Roughness\n2\n1 2 3 0.5\n4 5 6 0.25\n");
  CHECK(c.size() == 2);
  REQUIRE(c.find_scalar_field("Roughness"));
  // Ordinary comments change nothing.
  c = load("// scan of x, y and z axes\n1 2 3 7\n4 5 6 8\n");
  CHECK(c.size() == 2);
  CHECK(c.has_intensity());
}

TEST_CASE("BL-118: foreign text columns named like LAS fields change only when every value fits", "[bl118][xyz]") {
  const Tmp t("foreign.csv");
  const std::string text = "X,Y,Z,Classification,ReturnNumber,ScanAngle\n1,2,3,2,1,-12.345\n4,5,6,2.5,2,3\n";
  write_all(t.path, {text.begin(), text.end()});
  const auto c = load_one(t.path);
  CHECK_FALSE(c.has_classification());
  REQUIRE(c.find_scalar_field("Classification"));
  CHECK(c.find_scalar_field("Classification")->values[1] == 2.5f);
  REQUIRE(c.find_scalar_field("ScanAngle"));  // -12.345 is not on the 0.006 degree grid
  CHECK_FALSE(c.find_scalar_field("ReturnNumber"));
  REQUIRE(c.has_las_info());
  CHECK(c.las_info[1].return_number() == 2);
}
