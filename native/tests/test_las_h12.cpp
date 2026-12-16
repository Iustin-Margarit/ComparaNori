// H-12: LAS/LAZ fidelity. Every point field (returns, flags, scan angle, user data, point source
// id, GPS time, full 8-bit classification) and the CRS records survive import and export; the
// exporter picks a point format and scale/offset that hold the data. Checked against third-party
// files (PDAL, LAStools, TerraScan samples shipped with lazperf), not only our own writer.
#include <catch2/catch_test_macros.hpp>

#include "cnori/cloud_ops.hpp"
#include "cnori/io.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

const std::string kData = CNORI_LAZPERF_TESTDATA;

std::vector<uint8_t> read_all(const std::string& p) {
  std::ifstream f(fs::path(p), std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

template <typename T>
T rd(const std::vector<uint8_t>& d, size_t off) {
  T v{};
  std::memcpy(&v, d.data() + off, sizeof(T));
  return v;
}

/// Minimal independent reading of an uncompressed LAS header (spec offsets).
struct RawHeader {
  uint8_t minor = 0;
  uint16_t global_encoding = 0;
  uint16_t header_size = 0;
  uint32_t point_offset = 0;
  uint32_t vlr_count = 0;
  int pdrf = 0;
  uint16_t rec_len = 0;
  uint64_t count = 0;
  uint32_t legacy_count = 0;
  uint64_t by_return[15] = {};
  double scale[3] = {}, offset[3] = {};
};

RawHeader raw_header(const std::vector<uint8_t>& d) {
  RawHeader h;
  h.global_encoding = rd<uint16_t>(d, 6);
  h.minor = d[25];
  h.header_size = rd<uint16_t>(d, 94);
  h.point_offset = rd<uint32_t>(d, 96);
  h.vlr_count = rd<uint32_t>(d, 100);
  h.pdrf = d[104] & 0x3F;
  h.rec_len = rd<uint16_t>(d, 105);
  h.legacy_count = rd<uint32_t>(d, 107);
  h.count = h.legacy_count;
  for (int r = 0; r < 5; ++r) h.by_return[r] = rd<uint32_t>(d, 111 + 4 * r);
  for (int a = 0; a < 3; ++a) {
    h.scale[a] = rd<double>(d, 131 + 8 * a);
    h.offset[a] = rd<double>(d, 155 + 8 * a);
  }
  if (h.minor >= 4) {
    h.count = rd<uint64_t>(d, 247);
    for (int r = 0; r < 15; ++r) h.by_return[r] = rd<uint64_t>(d, 255 + 8 * r);
  }
  return h;
}

/// One uncompressed record, decoded straight from the spec tables.
struct RawPoint {
  int32_t q[3];
  uint16_t intensity;
  uint8_t ret, nret, cls, user, flags4, channel;
  bool scan_dir, edge;
  double scan_deg;
  uint16_t psid;
  double gps;
  bool has_gps;
};

RawPoint raw_point(const std::vector<uint8_t>& d, const RawHeader& h, uint64_t i) {
  const size_t o = h.point_offset + i * h.rec_len;
  RawPoint p{};
  for (int a = 0; a < 3; ++a) p.q[a] = rd<int32_t>(d, o + 4 * a);
  p.intensity = rd<uint16_t>(d, o + 12);
  if (h.pdrf >= 6) {
    p.ret = d[o + 14] & 0x0F;
    p.nret = d[o + 14] >> 4;
    p.flags4 = d[o + 15] & 0x0F;
    p.channel = (d[o + 15] >> 4) & 0x03;
    p.scan_dir = (d[o + 15] >> 6) & 1;
    p.edge = (d[o + 15] >> 7) & 1;
    p.cls = d[o + 16];
    p.user = d[o + 17];
    p.scan_deg = rd<int16_t>(d, o + 18) * 0.006;
    p.psid = rd<uint16_t>(d, o + 20);
    p.gps = rd<double>(d, o + 22);
    p.has_gps = true;
  } else {
    p.ret = d[o + 14] & 0x07;
    p.nret = (d[o + 14] >> 3) & 0x07;
    p.scan_dir = (d[o + 14] >> 6) & 1;
    p.edge = (d[o + 14] >> 7) & 1;
    p.cls = d[o + 15] & 0x1F;
    p.flags4 = (d[o + 15] >> 5) & 0x07;  // synthetic, key-point, withheld
    p.scan_deg = static_cast<int8_t>(d[o + 16]);
    p.user = d[o + 17];
    p.psid = rd<uint16_t>(d, o + 18);
    p.has_gps = h.pdrf == 1 || h.pdrf == 3;
    if (p.has_gps) p.gps = rd<double>(d, o + 20);
  }
  return p;
}

/// Every point of `c` matches the raw records of the LAS file `path`.
void check_against_raw(const cnori::PointCloud& c, const std::string& path) {
  const auto d = read_all(path);
  const RawHeader h = raw_header(d);
  REQUIRE(c.size() == h.count);
  REQUIRE(c.has_las_info());
  REQUIRE(c.has_gps_time() == (h.pdrf == 1 || h.pdrf == 3 || h.pdrf >= 6));
  for (uint64_t i = 0; i < h.count; ++i) {
    const RawPoint p = raw_point(d, h, i);
    const float lc[3] = {c.x[i], c.y[i], c.z[i]};
    for (int a = 0; a < 3; ++a) {
      const double expect = p.q[a] * h.scale[a] + h.offset[a];
      const double got = static_cast<double>(lc[a]) + c.global_shift[a];
      INFO(path << " point " << i << " axis " << a);
      REQUIRE(std::abs(got - expect) <= std::abs(static_cast<double>(lc[a])) * 1.2e-7 + 1e-9);
    }
    const cnori::LasPointInfo& li = c.las_info[i];
    INFO(path << " point " << i);
    REQUIRE(c.intensity[i] == static_cast<float>(p.intensity));
    REQUIRE(c.classification[i] == p.cls);
    REQUIRE(li.return_number() == p.ret);
    REQUIRE(li.number_of_returns() == p.nret);
    REQUIRE((li.flags & 0x0F) == p.flags4);
    REQUIRE(((li.flags >> 4) & 1) == static_cast<int>(p.scan_dir));
    REQUIRE(((li.flags >> 5) & 1) == static_cast<int>(p.edge));
    REQUIRE((li.flags >> 6) == p.channel);
    REQUIRE(li.user_data == p.user);
    REQUIRE(li.point_source_id == p.psid);
    REQUIRE(std::abs(li.scan_angle * 0.006 - p.scan_deg) <= 0.003);
    if (p.has_gps) REQUIRE(std::memcmp(&c.gps_time[i], &p.gps, 8) == 0);
  }
}

cnori::PointCloud load(const std::string& path) {
  auto r = cnori::load_las_laz(path);
  INFO(path << ": " << r.error);
  REQUIRE(r.ok);
  REQUIRE(r.clouds.size() == 1);
  return std::move(r.clouds[0]);
}

/// The two clouds hold identical points and attributes (bit-exact).
void require_same(const cnori::PointCloud& a, const cnori::PointCloud& b) {
  REQUIRE(a.size() == b.size());
  REQUIRE(a.has_rgb() == b.has_rgb());
  REQUIRE(a.has_gps_time() == b.has_gps_time());
  REQUIRE(a.has_las_info() == b.has_las_info());
  for (size_t i = 0; i < a.size(); ++i) {
    INFO("point " << i);
    for (int ax = 0; ax < 3; ++ax) {
      const double ga = static_cast<double>((ax == 0 ? a.x : ax == 1 ? a.y : a.z)[i]) + a.global_shift[ax];
      const double gb = static_cast<double>((ax == 0 ? b.x : ax == 1 ? b.y : b.z)[i]) + b.global_shift[ax];
      REQUIRE(std::abs(ga - gb) <= 1e-3);
    }
    REQUIRE(a.intensity[i] == b.intensity[i]);
    REQUIRE(a.classification[i] == b.classification[i]);
    if (a.has_las_info()) REQUIRE(std::memcmp(&a.las_info[i], &b.las_info[i], sizeof(cnori::LasPointInfo)) == 0);
    if (a.has_gps_time()) REQUIRE(std::memcmp(&a.gps_time[i], &b.gps_time[i], 8) == 0);
    if (a.has_rgb()) REQUIRE((a.r[i] == b.r[i] && a.g[i] == b.g[i] && a.b[i] == b.b[i]));
  }
}

struct TmpDir {
  fs::path dir;
  TmpDir() : dir(fs::temp_directory_path() / ("cnori_h12_" + std::to_string(reinterpret_cast<uintptr_t>(this)))) {
    fs::create_directories(dir);
  }
  ~TmpDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  std::string file(const std::string& name) const { return (dir / name).string(); }
};

}  // namespace

TEST_CASE("H-12: third-party LAS files decode every point field", "[h12][las]") {
  for (const char* name : {"autzen_trim.las", "1815.las", "point-time.las", "point-color-time.las", "rand1_6.las"}) {
    const std::string path = kData + "/" + name;
    check_against_raw(load(path), path);
  }
}

TEST_CASE("H-12: third-party LAZ decodes exactly like its LAS twin; 1.4 LAZ loads", "[h12][las]") {
  require_same(load(kData + "/autzen_trim.las"), load(kData + "/autzen_trim.laz"));
  require_same(load(kData + "/1815.las"), load(kData + "/1815.laz"));
  require_same(load(kData + "/point-color-time.las"), load(kData + "/point-color-time.las.laz"));
  const auto t14 = load(kData + "/point-time-1.4.las.laz");  // TerraScan LAS 1.4 with an OGC WKT CRS
  REQUIRE(t14.size() == 1065);
  REQUIRE(t14.has_gps_time());
  REQUIRE(!t14.crs_wkt.empty());
}

TEST_CASE("H-12: CRS records and the GPS time type are read", "[h12][las]") {
  const auto autzen = load(kData + "/autzen_trim.las");  // PDAL: GeoKeys + WKT (+ a non-standard liblas copy)
  std::vector<uint16_t> ids;
  for (const auto& v : autzen.las_meta.crs_vlrs) ids.push_back(v.record_id);
  REQUIRE(ids == std::vector<uint16_t>{34735, 34736, 34737, 2112});
  REQUIRE(autzen.crs_wkt.find("PROJCS") != std::string::npos);
  REQUIRE(autzen.las_meta.source_pdrf == 3);
  const auto las2las = load(kData + "/1815.las");  // las2las: GeoKeys only, adjusted standard GPS time
  REQUIRE(las2las.las_meta.crs_vlrs.size() == 3);
  REQUIRE((las2las.las_meta.global_encoding & 1) == 1);
}

TEST_CASE("H-12: a third-party file round-trips through our LAS and LAZ writers", "[h12][las]") {
  TmpDir tmp;
  for (const char* name : {"autzen_trim.las", "1815.las", "rand1_6.las"}) {
    const std::string src_path = kData + "/" + name;
    const auto src = load(src_path);
    const auto sd = read_all(src_path);
    const RawHeader sh = raw_header(sd);
    for (const bool laz : {false, true}) {
      const std::string out = tmp.file(std::string(name) + (laz ? ".laz" : ".las"));
      std::string err;
      REQUIRE(cnori::save_las_laz(src, out, laz, &err));
      const auto od = read_all(out);
      const RawHeader oh = raw_header(od);
      INFO(name << (laz ? " -> LAZ" : " -> LAS"));
      // Same point format family (1.4 stays 1.4), same grid, same counts and per-return counts.
      REQUIRE(oh.pdrf == sh.pdrf);
      REQUIRE((oh.minor >= 4) == (sh.minor >= 4));
      REQUIRE(oh.count == sh.count);
      // Per-return counts are the real ones (rand1_6.las leaves its header's at zero).
      uint64_t want[15] = {};
      for (uint64_t i = 0; i < sh.count; ++i) {
        const uint8_t rn = raw_point(sd, sh, i).ret;
        if (rn >= 1 && rn <= (oh.minor >= 4 ? 15 : 5)) ++want[rn - 1];
      }
      for (int r = 0; r < 15; ++r) REQUIRE(oh.by_return[r] == want[r]);
      for (int a = 0; a < 3; ++a) {
        REQUIRE(oh.scale[a] == sh.scale[a]);
        REQUIRE(oh.offset[a] == sh.offset[a]);
      }
      REQUIRE((oh.global_encoding & 1) == (sh.global_encoding & 1));
      const auto back = load(out);
      require_same(src, back);
      // CRS records come back byte-identical.
      REQUIRE(back.las_meta.crs_vlrs.size() == src.las_meta.crs_vlrs.size());
      for (size_t v = 0; v < src.las_meta.crs_vlrs.size(); ++v) {
        REQUIRE(back.las_meta.crs_vlrs[v].record_id == src.las_meta.crs_vlrs[v].record_id);
        REQUIRE(back.las_meta.crs_vlrs[v].data == src.las_meta.crs_vlrs[v].data);
      }
      if (!laz) {
        // Uncompressed: every record is byte-identical to the source after xyz, except 16-bit RGB,
        // which the cloud holds as 8 bits (BL-049). xyz is identical when the source grid is
        // coarser than float32 at the local magnitude (autzen: 1 cm); 1815.las uses 10 um at up to
        // 1 km local, where float32 resolves ~61 um, so its grid values move by that much (BL-050);
        // rand1_6.las is random int32 at 1 m over +-2.1e9 m.
        const size_t keep = sh.pdrf == 3 ? 28 : sh.rec_len;
        for (uint64_t i = 0; i < sh.count; ++i) {
          const uint8_t* orec = od.data() + oh.point_offset + i * oh.rec_len;
          const uint8_t* srec = sd.data() + sh.point_offset + i * sh.rec_len;
          REQUIRE(std::memcmp(orec + 12, srec + 12, keep - 12) == 0);
          for (int a = 0; a < 3; ++a) {
            const double dq = static_cast<double>(rd<int32_t>(od, oh.point_offset + i * oh.rec_len + 4 * a)) -
                              static_cast<double>(rd<int32_t>(sd, sh.point_offset + i * sh.rec_len + 4 * a));
            // float32 resolution at this point's local magnitude (rand1_6.las spans +-2.1e9 m)
            const float local = (a == 0 ? src.x : a == 1 ? src.y : src.z)[i];
            REQUIRE(std::abs(dq) * sh.scale[a] <= 1.5e-4 + std::abs(static_cast<double>(local)) * 1.2e-7);
          }
          if (std::string(name) == "autzen_trim.las") REQUIRE(std::memcmp(orec, srec, 12) == 0);
        }
      }
    }
  }
}

TEST_CASE("H-12: data that needs LAS 1.4 is written as PDRF 6/7 and round-trips exactly", "[h12][las]") {
  TmpDir tmp;
  cnori::PointCloud c;
  const size_t n = 1000;
  c.resize_xyz_uninitialized(n);
  c.enable_rgb_uninitialized(n);
  c.enable_intensity_uninitialized(n);
  c.enable_classification_uninitialized(n);
  c.las_info.resize_uninitialized(n);
  c.gps_time.resize_uninitialized(n);
  for (size_t i = 0; i < n; ++i) {
    c.x[i] = static_cast<float>(i) * 0.01f;
    c.y[i] = static_cast<float>(i % 37);
    c.z[i] = -static_cast<float>(i % 11);
    c.r[i] = static_cast<uint8_t>(i);
    c.g[i] = static_cast<uint8_t>(i * 3);
    c.b[i] = static_cast<uint8_t>(i * 7);
    c.intensity[i] = static_cast<float>(i * 13 % 65536);
    c.classification[i] = static_cast<uint8_t>(i % 256);  // > 31: needs PDRF 6+
    cnori::LasPointInfo li;
    li.returns = static_cast<uint8_t>((1 + i % 15) | ((1 + (i * 7) % 15) << 4));  // up to 15 of 15
    li.flags = static_cast<uint8_t>(i % 256);  // overlap bit and scanner channel included
    li.scan_angle = static_cast<int16_t>(static_cast<int>(i) * 61 - 30000);
    li.point_source_id = static_cast<uint16_t>(i * 101);
    li.user_data = static_cast<uint8_t>(i * 5);
    c.las_info[i] = li;
    c.gps_time[i] = 1.2345e9 + static_cast<double>(i) * 1e-6;
  }
  c.crs_wkt = "PROJCS[\"test\"]";
  c.global_shift = {500000.0, 5000000.0, 0.0};
  c.recompute_bounds();
  for (const bool laz : {false, true}) {
    const std::string out = tmp.file(laz ? "v14.laz" : "v14.las");
    std::string err;
    REQUIRE(cnori::save_las_laz(c, out, laz, &err));
    const RawHeader h = raw_header(read_all(out));
    REQUIRE(h.minor == 4);
    REQUIRE(h.pdrf == 7);
    REQUIRE(h.legacy_count == 0);
    REQUIRE(h.count == n);
    REQUIRE((h.global_encoding & 0x10) != 0);  // WKT CRS
    uint64_t by_ret = 0;
    for (int r = 0; r < 15; ++r) by_ret += h.by_return[r];
    REQUIRE(by_ret == n);
    const auto back = load(out);
    REQUIRE(back.crs_wkt == c.crs_wkt);
    require_same(c, back);
  }

  // The same cloud with legacy-safe values and no LAS history is written as LAS 1.2 PDRF 3.
  for (size_t i = 0; i < n; ++i) {
    c.classification[i] = static_cast<uint8_t>(i % 32);
    cnori::LasPointInfo li = c.las_info[i];
    li.returns = static_cast<uint8_t>((1 + i % 7) | ((1 + i % 7) << 4));
    li.flags = static_cast<uint8_t>(li.flags & 0x37);  // no overlap bit, no channel
    li.scan_angle = static_cast<int16_t>(std::lround((static_cast<int>(i % 181) - 90) / 0.006));
    c.las_info[i] = li;
  }
  const std::string out = tmp.file("legacy.las");
  std::string err;
  REQUIRE(cnori::save_las_laz(c, out, false, &err));
  const RawHeader h = raw_header(read_all(out));
  REQUIRE(h.minor == 2);
  REQUIRE(h.pdrf == 3);
  require_same(c, load(out));
}

TEST_CASE("H-12: scale and offset follow the extent; nothing wraps around int32", "[h12][las]") {
  TmpDir tmp;
  // 600 km wide (the old fixed 0.1 mm grid with offset = shift wrapped past 214 km), and a cloud far
  // from the origin with no global shift.
  for (const double shift : {400000.0, 0.0}) {
    cnori::PointCloud c;
    c.resize_xyz_uninitialized(3);
    const float base = shift == 0.0 ? 3.0e6f : 0.0f;
    c.x[0] = base;
    c.x[1] = base + 300000.0f;
    c.x[2] = base + 600000.0f;
    for (size_t i = 0; i < 3; ++i) {
      c.y[i] = static_cast<float>(i);
      c.z[i] = 1.5f;
    }
    c.global_shift = {shift, 0.0, 0.0};
    c.recompute_bounds();
    const std::string out = tmp.file("wide.laz");
    std::string err;
    REQUIRE(cnori::save_las_laz(c, out, true, &err));
    const auto back = load(out);
    REQUIRE(back.size() == 3);
    for (size_t i = 0; i < 3; ++i) {
      const double want = static_cast<double>(c.x[i]) + shift;
      const double got = static_cast<double>(back.x[i]) + back.global_shift[0];
      REQUIRE(std::abs(got - want) <= 0.1);  // float32 at these magnitudes, not a wrap of km
    }
  }
}

TEST_CASE("H-12: non-finite points are skipped, not written as garbage", "[h12][las]") {
  TmpDir tmp;
  cnori::PointCloud c;
  c.resize_xyz_uninitialized(10);
  for (size_t i = 0; i < 10; ++i) {
    c.x[i] = static_cast<float>(i);
    c.y[i] = 0.0f;
    c.z[i] = 0.0f;
  }
  c.x[3] = std::numeric_limits<float>::quiet_NaN();
  c.z[7] = std::numeric_limits<float>::infinity();
  c.recompute_bounds();
  for (const bool laz : {false, true}) {
    const std::string out = tmp.file(laz ? "nan.laz" : "nan.las");
    std::string err;
    REQUIRE(cnori::save_las_laz(c, out, laz, &err));
    const auto back = load(out);
    REQUIRE(back.size() == 8);
    REQUIRE(raw_header(read_all(out)).count == 8);
  }
}

TEST_CASE("H-12: subset and merge keep the LAS attributes", "[h12][las]") {
  const auto src = load(kData + "/autzen_trim.las");
  cnori::PointCloud sub;
  const std::vector<uint32_t> idx = {5, 0, 109999, 42};
  cnori::copy_cloud_subset(src, idx, sub);
  REQUIRE(sub.has_las_info());
  REQUIRE(sub.has_gps_time());
  REQUIRE(sub.las_meta.crs_vlrs.size() == 4);
  for (size_t k = 0; k < idx.size(); ++k) {
    REQUIRE(std::memcmp(&sub.las_info[k], &src.las_info[idx[k]], 8) == 0);
    REQUIRE(sub.gps_time[k] == src.gps_time[idx[k]]);
  }
  auto plain = std::make_shared<cnori::PointCloud>();
  plain->resize_xyz_uninitialized(2);
  for (size_t i = 0; i < 2; ++i) plain->x[i] = plain->y[i] = plain->z[i] = 0.0f;
  const auto merged = cnori::merge_clouds({std::make_shared<const cnori::PointCloud>(sub), plain});
  REQUIRE(merged.size() == 6);
  REQUIRE(merged.has_las_info());
  REQUIRE(merged.has_gps_time());
  REQUIRE(std::memcmp(&merged.las_info[1], &src.las_info[0], 8) == 0);
  REQUIRE(merged.las_info[4].return_number() == 1);  // defaults for the cloud without LAS fields
  REQUIRE(merged.gps_time[5] == 0.0);
}

TEST_CASE("H-12: corrupt VLR / EVLR tables do not crash the reader", "[h12][las][fuzz]") {
  TmpDir tmp;
  {
    auto d = read_all(kData + "/autzen_trim.las");
    const uint16_t hs = rd<uint16_t>(d, 94);
    const uint16_t huge = 0xFFFF;
    std::memcpy(d.data() + hs + 20, &huge, 2);  // first VLR claims 64 KB of data
    const std::string p = tmp.file("bad_vlr.las");
    std::ofstream(fs::path(p), std::ios::binary).write(reinterpret_cast<const char*>(d.data()), static_cast<std::streamsize>(d.size()));
    const auto r = cnori::load_las_laz(p);
    if (r.ok) REQUIRE(r.clouds[0].size() == 110000);
  }
  {
    auto d = read_all(kData + "/rand1_6.las");
    const uint64_t far = uint64_t{1} << 62;
    const uint32_t many = 0xFFFFFFFFu;
    std::memcpy(d.data() + 235, &far, 8);  // EVLRs past the end of the file
    std::memcpy(d.data() + 243, &many, 4);
    const std::string p = tmp.file("bad_evlr.las");
    std::ofstream(fs::path(p), std::ios::binary).write(reinterpret_cast<const char*>(d.data()), static_cast<std::streamsize>(d.size()));
    const auto r = cnori::load_las_laz(p);
    if (r.ok) REQUIRE(r.clouds[0].las_meta.crs_vlrs.empty());
  }
}

TEST_CASE("H-12 review: scan angles past 90 degrees force LAS 1.4; a dropped WKT clears its bit", "[h12][las]") {
  TmpDir tmp;
  cnori::PointCloud c;
  c.resize_xyz_uninitialized(3);
  c.las_info.resize_uninitialized(3);
  for (size_t i = 0; i < 3; ++i) {
    c.x[i] = static_cast<float>(i);
    c.y[i] = 0.0f;
    c.z[i] = 0.0f;
    c.las_info[i] = cnori::LasPointInfo{};
  }
  c.las_info[1].scan_angle = 25000;  // 150 degrees: LAS 1.4 only
  c.las_info[2].scan_angle = -16000;
  c.crs_wkt.assign(70000, 'W');      // too big for a VLR: dropped
  c.recompute_bounds();
  for (const bool laz : {false, true}) {
    const std::string out = tmp.file(laz ? "angle.laz" : "angle.las");
    std::string err;
    REQUIRE(cnori::save_las_laz(c, out, laz, &err));
    const RawHeader h = raw_header(read_all(out));
    REQUIRE(h.minor == 4);
    REQUIRE(h.pdrf == 6);
    REQUIRE((h.global_encoding & 0x10) == 0);
    REQUIRE(h.vlr_count == (laz ? 1u : 0u));
    const auto back = load(out);
    REQUIRE(back.las_info[1].scan_angle == 25000);
    REQUIRE(back.las_info[2].scan_angle == -16000);
  }
}
