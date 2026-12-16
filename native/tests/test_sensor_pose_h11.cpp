// H-11a: one sensor-pose meaning across PTX, E57 and PCD (sensor_pose.hpp). Points are always in
// the world frame; a file's pose is applied exactly once on import; exporters that store local
// points + pose write local = inverse(pose) * world. The PTX / PCD inputs here are written by hand
// from the format specs, independent of our writers.
#include <catch2/catch_test_macros.hpp>

#include "cnori/io.hpp"
#include "cnori/sensor_pose.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct TmpDir {
  fs::path dir;
  TmpDir() : dir(fs::temp_directory_path() / ("cnori_h11_" + std::to_string(reinterpret_cast<uintptr_t>(this)))) {
    fs::create_directories(dir);
  }
  ~TmpDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  std::string file(const std::string& name) const { return (dir / name).string(); }
};

/// 30 degrees about Z, then a UTM-sized translation.
cnori::Mat4 test_pose() {
  const double a = 30.0 * 3.14159265358979323846 / 180.0;
  const double c = std::cos(a), s = std::sin(a);
  return {c, -s, 0, 500123.25, s, c, 0, 5000456.5, 0, 0, 1, 101.75, 0, 0, 0, 1};
}

std::array<double, 3> world_of(const cnori::PointCloud& cl, size_t i) {
  return {cl.x[i] + cl.global_shift[0], cl.y[i] + cl.global_shift[1], cl.z[i] + cl.global_shift[2]};
}

/// A PTX scan block as the spec lays it out: cols, rows, scanner origin, 3 axes, then the 4x4
/// registration matrix transposed (row-vector convention), then scanner-local points.
void write_ptx_scan(std::ostream& o, const cnori::Mat4& m, const std::vector<std::array<double, 3>>& local) {
  o << std::setprecision(17);
  o << 1 << "\n" << local.size() << "\n";
  o << m[3] << " " << m[7] << " " << m[11] << "\n";
  for (int a = 0; a < 3; ++a) o << m[static_cast<size_t>(a)] << " " << m[static_cast<size_t>(4 + a)] << " " << m[static_cast<size_t>(8 + a)] << "\n";
  for (int c = 0; c < 4; ++c) {
    o << m[static_cast<size_t>(c)] << " " << m[static_cast<size_t>(4 + c)] << " " << m[static_cast<size_t>(8 + c)] << " " << m[static_cast<size_t>(12 + c)] << "\n";
  }
  for (const auto& p : local) o << p[0] << " " << p[1] << " " << p[2] << " 0.5\n";
}

/// The E57 logical byte stream (each 1024-byte page ends in a 4-byte CRC) and its XML.
struct E57View {
  std::vector<uint8_t> logical;
  std::string xml;
  static uint64_t to_logical(uint64_t phys) { return phys / 1024 * 1020 + phys % 1024; }
};

E57View read_e57(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  const std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  E57View v;
  for (size_t p = 0; p < raw.size(); p += 1024) {
    const size_t len = std::min<size_t>(1020, raw.size() - p);
    v.logical.insert(v.logical.end(), raw.begin() + static_cast<std::ptrdiff_t>(p), raw.begin() + static_cast<std::ptrdiff_t>(p + len));
  }
  uint64_t xml_phys = 0, xml_len = 0;
  std::memcpy(&xml_phys, raw.data() + 24, 8);
  std::memcpy(&xml_len, raw.data() + 32, 8);
  const uint64_t xl = E57View::to_logical(xml_phys);
  v.xml.assign(reinterpret_cast<const char*>(v.logical.data() + xl), xml_len);
  return v;
}

double xml_number(const std::string& xml, const std::string& tag) {
  const std::regex re("<" + tag + "[^>]*>([^<]+)</" + tag + ">");
  std::smatch m;
  REQUIRE(std::regex_search(xml, m, re));
  return std::stod(m[1].str());
}

}  // namespace

TEST_CASE("H-11: PTX registration matrices are applied by default (multi-station loads registered)", "[h11][pose][ptx]") {
  TmpDir tmp;
  const cnori::Mat4 identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  const cnori::Mat4 pose = test_pose();
  const cnori::Mat4 inv = cnori::pose_inverse_rigid(pose);
  // Station 2 sees the same three world points as station 1, in its own frame.
  const std::vector<std::array<double, 3>> world = {{500100.0, 5000400.0, 100.0}, {500110.5, 5000420.25, 102.0}, {500090.0, 5000450.0, 99.5}};
  std::vector<std::array<double, 3>> local2 = world;
  for (auto& p : local2) cnori::pose_apply_point(inv, p[0], p[1], p[2]);
  const std::string path = tmp.file("two_stations.ptx");
  {
    std::ofstream o(path);
    write_ptx_scan(o, identity, world);
    write_ptx_scan(o, pose, local2);
  }
  const auto r = cnori::load_ptx(path);
  REQUIRE(r.ok);
  REQUIRE(r.clouds.size() == 2);
  for (size_t s = 0; s < 2; ++s) {
    REQUIRE(r.clouds[s].size() == 3);
    for (size_t i = 0; i < 3; ++i) {
      const auto w = world_of(r.clouds[s], i);
      for (int a = 0; a < 3; ++a) REQUIRE(std::abs(w[a] - world[i][static_cast<size_t>(a)]) < 1e-3);
    }
  }
  REQUIRE(r.clouds[1].sensor.has_pose);
  for (size_t k = 0; k < 16; ++k) REQUIRE(std::abs(r.clouds[1].sensor.transform[k] - pose[k]) < 1e-9);

  // Opting out keeps the scanner frame, and then the pose is identity (points and pose agree).
  cnori::LoadOptions raw;
  raw.apply_ptx_transform = false;
  const auto rl = cnori::load_ptx(path, raw);
  REQUIRE(rl.ok);
  REQUIRE(cnori::pose_is_identity(rl.clouds[1].sensor.transform));
  for (size_t i = 0; i < 3; ++i) {
    const auto w = world_of(rl.clouds[1], i);
    for (int a = 0; a < 3; ++a) REQUIRE(std::abs(w[a] - local2[i][static_cast<size_t>(a)]) < 1e-3);
  }
}

TEST_CASE("H-11: PTX export writes scanner-local points + the pose; re-import lands on the same world points", "[h11][pose][ptx]") {
  TmpDir tmp;
  const cnori::Mat4 pose = test_pose();
  const std::vector<std::array<double, 3>> local = {{1.0, 2.0, 3.0}, {-4.5, 0.25, 1.0}, {10.0, -3.0, -2.0}};
  const std::string src = tmp.file("src.ptx");
  {
    std::ofstream o(src);
    write_ptx_scan(o, pose, local);
  }
  const auto a = cnori::load_ptx(src);
  REQUIRE(a.ok);
  const std::string out = tmp.file("out.ptx");
  std::string err;
  REQUIRE(cnori::save_ptx(a.clouds[0], out, &err));
  // The written points are the scanner-local ones (not world points under a pose again).
  std::ifstream in(out);
  std::string line;
  for (int l = 0; l < 10; ++l) std::getline(in, line);
  for (size_t i = 0; i < local.size(); ++i) {
    std::getline(in, line);
    std::istringstream ls(line);
    double p[3];
    ls >> p[0] >> p[1] >> p[2];
    for (int k = 0; k < 3; ++k) REQUIRE(std::abs(p[k] - local[i][static_cast<size_t>(k)]) < 1e-3);
  }
  const auto b = cnori::load_ptx(out);
  REQUIRE(b.ok);
  for (size_t i = 0; i < local.size(); ++i) {
    const auto wa = world_of(a.clouds[0], i);
    const auto wb = world_of(b.clouds[0], i);
    for (int k = 0; k < 3; ++k) REQUIRE(std::abs(wa[static_cast<size_t>(k)] - wb[static_cast<size_t>(k)]) < 1e-3);
  }
}

TEST_CASE("H-11: E57 scan poses are applied once on import and written once on export", "[h11][pose][e57]") {
  TmpDir tmp;
  const cnori::Mat4 pose = test_pose();
  cnori::PointCloud c;
  const size_t n = 500;
  c.resize_xyz_uninitialized(n);
  c.enable_normals_uninitialized(n);
  c.global_shift = {500000.0, 5000000.0, 0.0};
  for (size_t i = 0; i < n; ++i) {
    c.x[i] = 100.0f + static_cast<float>(i % 23);
    c.y[i] = 400.0f + static_cast<float>(i % 17) * 0.5f;
    c.z[i] = 100.0f + static_cast<float>(i % 5);
    c.nx[i] = 0.0f;
    c.ny[i] = 0.6f;
    c.nz[i] = 0.8f;
  }
  c.sensor.has_pose = true;
  c.sensor.transform = pose;
  c.sensor.origin = {pose[3], pose[7], pose[11]};
  c.recompute_bounds();

  const std::string out = tmp.file("posed.e57");
  std::string err;
  REQUIRE(cnori::save_e57(c, out, &err));
  // In the file: the pose, and cartesianBounds of scanner-local coordinates (not world ones).
  const E57View v = read_e57(out);
  REQUIRE(v.xml.find("<pose") != std::string::npos);
  REQUIRE(std::abs(xml_number(v.xml, "xMaximum")) < 1000.0);  // local: tens of metres, not 500 km

  const auto r = cnori::load_e57(out);
  REQUIRE(r.ok);
  REQUIRE(r.clouds.size() == 1);
  const auto& b = r.clouds[0];
  REQUIRE(b.size() == n);
  REQUIRE(b.sensor.has_pose);
  for (size_t k = 0; k < 16; ++k) REQUIRE(std::abs(b.sensor.transform[k] - pose[k]) < 1e-9);
  for (size_t i = 0; i < n; ++i) {
    const auto wa = world_of(c, i);
    const auto wb = world_of(b, i);
    for (int k = 0; k < 3; ++k) REQUIRE(std::abs(wa[static_cast<size_t>(k)] - wb[static_cast<size_t>(k)]) < 2e-3);
    REQUIRE(std::abs(b.nx[i] - c.nx[i]) < 1e-5);
    REQUIRE(std::abs(b.ny[i] - c.ny[i]) < 1e-5);
    REQUIRE(std::abs(b.nz[i] - c.nz[i]) < 1e-5);
  }

  // A scaled (non-rigid) pose is not an E57 pose: world points, no pose, same world result.
  c.sensor.transform[0] *= 2.0;
  REQUIRE(cnori::save_e57(c, out, &err));
  REQUIRE(read_e57(out).xml.find("<pose") == std::string::npos);
  const auto r2 = cnori::load_e57(out);
  REQUIRE(r2.ok);
  REQUIRE(!r2.clouds[0].sensor.has_pose);
  for (size_t i = 0; i < n; i += 37) {
    const auto wa = world_of(c, i);
    const auto wb = world_of(r2.clouds[0], i);
    for (int k = 0; k < 3; ++k) REQUIRE(std::abs(wa[static_cast<size_t>(k)] - wb[static_cast<size_t>(k)]) < 2e-3);
  }
}

TEST_CASE("H-11: E57 scans beyond 2048 data packets are written without a truncated index", "[h11][e57]") {
  TmpDir tmp;
  cnori::PointCloud c;
  const size_t n = 2048 * 1024 + 777;  // 2049 packets of 1024 points
  c.resize_xyz_uninitialized(n);
  for (size_t i = 0; i < n; ++i) {
    c.x[i] = static_cast<float>(i % 1000);
    c.y[i] = static_cast<float>(i / 1000);
    c.z[i] = 0.0f;
  }
  c.recompute_bounds();
  const std::string out = tmp.file("big.e57");
  std::string err;
  REQUIRE(cnori::save_e57(c, out, &err));
  const E57View v = read_e57(out);
  std::smatch m;
  REQUIRE(std::regex_search(v.xml, m, std::regex("fileOffset=\"([0-9]+)\"")));
  const uint64_t cv = E57View::to_logical(std::stoull(m[1].str()));
  uint64_t index_phys = 1;
  std::memcpy(&index_phys, v.logical.data() + cv + 24, 8);
  REQUIRE(index_phys == 0);
  const auto r = cnori::load_e57(out);
  REQUIRE(r.ok);
  REQUIRE(r.clouds[0].size() == n);
  REQUIRE(r.clouds[0].x[n - 1] == c.x[n - 1]);
}

TEST_CASE("H-11: PCD VIEWPOINT is the sensor pose in the cloud's frame; points are not moved", "[h11][pose][pcd]") {
  TmpDir tmp;
  const std::string path = tmp.file("vp.pcd");
  {
    std::ofstream o(path);
    o << "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 2\nHEIGHT 1\n"
         "VIEWPOINT 10 20 30 0.70710678 0 0 0.70710678\nPOINTS 2\nDATA ascii\n1 2 3\n4 5 6\n";
  }
  const auto r = cnori::load_pcd(path);
  REQUIRE(r.ok);
  const auto& c = r.clouds[0];
  REQUIRE(c.sensor.has_pose);
  REQUIRE(c.sensor.origin == std::array<double, 3>{10, 20, 30});
  REQUIRE(std::abs(c.sensor.transform[1] + 1.0) < 1e-6);  // 90 degrees about Z
  const auto w0 = world_of(c, 0);
  REQUIRE(std::abs(w0[0] - 1) < 1e-6);
  REQUIRE(std::abs(w0[1] - 2) < 1e-6);
  REQUIRE(std::abs(w0[2] - 3) < 1e-6);
}

namespace {

/// The 10 PTX header lines of the first scan of `path`, as numbers per line.
std::vector<std::vector<double>> ptx_header(const std::string& path) {
  std::ifstream in(path);
  std::vector<std::vector<double>> h;
  std::string line;
  for (int l = 0; l < 10 && std::getline(in, line); ++l) {
    std::istringstream ls(line);
    std::vector<double> v;
    double d = 0.0;
    while (ls >> d) v.push_back(d);
    h.push_back(v);
  }
  return h;
}

cnori::PointCloud small_cloud() {
  cnori::PointCloud c;
  c.name = "h11r";
  c.resize_xyz_uninitialized(3);
  for (size_t i = 0; i < 3; ++i) {
    c.x[i] = static_cast<float>(i);
    c.y[i] = 2.0f * static_cast<float>(i);
    c.z[i] = 1.0f;
  }
  c.recompute_bounds();
  return c;
}

}  // namespace

TEST_CASE("H-11 review: the PTX scanner position line matches the matrix written", "[h11][pose][ptx][review]") {
  TmpDir tmp;
  std::string err;
  SECTION("non-rigid pose: world points, identity matrix, so the position is the origin") {
    cnori::PointCloud c = small_cloud();
    c.sensor.has_pose = true;
    c.sensor.transform = {2, 0, 0, 10, 0, 2, 0, 20, 0, 0, 2, 30, 0, 0, 0, 1};  // scaled registration
    c.sensor.origin = {10, 20, 30};
    const std::string out = tmp.file("nonrigid.ptx");
    REQUIRE(cnori::save_ptx(c, out, &err));
    const auto h = ptx_header(out);
    REQUIRE(h.size() == 10);
    for (size_t k = 0; k < 3; ++k) {
      REQUIRE(h[2][k] == 0.0);     // scanner position
      REQUIRE(h[9][k] == 0.0);     // matrix translation row
    }
  }
  SECTION("rigid pose with a stale sensor.origin: the position is the pose translation") {
    cnori::PointCloud c = small_cloud();
    c.sensor.has_pose = true;
    c.sensor.transform = test_pose();
    c.sensor.origin = {1, 2, 3};  // out of step with the pose
    const std::string out = tmp.file("stale.ptx");
    REQUIRE(cnori::save_ptx(c, out, &err));
    const auto h = ptx_header(out);
    REQUIRE(h.size() == 10);
    const auto& m = c.sensor.transform;
    const double t[3] = {m[3], m[7], m[11]};
    for (size_t k = 0; k < 3; ++k) {
      REQUIRE(h[2][k] == t[k]);
      REQUIRE(h[9][k] == t[k]);
    }
  }
}

TEST_CASE("H-11 review: PTX global shift found past thousands of leading missing returns", "[h11][ptx][review]") {
  TmpDir tmp;
  const std::string path = tmp.file("sky.ptx");
  const size_t missing = 5000;
  {
    std::ofstream o(path);
    o << std::setprecision(17) << 1 << "\n" << (missing + 2) << "\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n";
    o << "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n";
    for (size_t i = 0; i < missing; ++i) o << "0 0 0 0.5\n";
    o << "512345.125 5312345.25 101.5 0.5\n512346.5 5312344.75 102.0 0.5\n";
  }
  const auto r = cnori::load_ptx(path);
  REQUIRE(r.ok);
  REQUIRE(r.clouds.size() == 1);
  const auto& c = r.clouds[0];
  REQUIRE(std::abs(c.global_shift[0]) > 1e4);
  REQUIRE(std::abs(c.global_shift[1]) > 1e4);
  // Stored small in float32, and the world values come back to the millimetre.
  bool found = false;
  for (size_t i = 0; i < c.size(); ++i) {
    const auto w = world_of(c, i);
    if (std::abs(w[0] - 512345.125) < 1e-3 && std::abs(w[1] - 5312345.25) < 1e-3 && std::abs(w[2] - 101.5) < 1e-3) found = true;
    if (std::abs(w[0]) > 1.0) REQUIRE(std::abs(c.x[i]) < 1e4f);
  }
  REQUIRE(found);
}
