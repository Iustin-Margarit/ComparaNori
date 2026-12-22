// H-31: a `.ply` with faces opens as a mesh. `probe_ply` reads only the header; the UI routes on
// its face count (src/ui/actions/fileRouting.ts). Checked against third-party files (trimesh /
// Blender / MeshLab, native/tests/data/ply_thirdparty) and our own writers (AGENTS §2a #8, #9).

#include <catch2/catch_test_macros.hpp>

#include "cnori/file_io.hpp"
#include "cnori/io.hpp"
#include "cnori/mesh.hpp"

#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string third_party(const std::string& name) {
  return (fs::path(CNORI_REPO_ROOT_STR) / "native" / "tests" / "data" / "ply_thirdparty" / name).string();
}

// "Măsurători ș" as UTF-8 bytes.
const std::string kNonAscii = "M\xC4\x83sur\xC4\x83tori \xC8\x99";

struct TempDir {
  TempDir() {
    static int counter = 0;
    std::random_device rd;
    path = fs::temp_directory_path() /
           cnori::utf8_path("cnori-h31-" + kNonAscii + "-" + std::to_string(rd()) + "-" + std::to_string(++counter));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  std::string file(const std::string& name) const { return cnori::path_to_utf8(path / cnori::utf8_path(name)); }
  std::string write(const std::string& name, const std::string& bytes) const {
    const std::string p = file(name);
    std::ofstream(cnori::utf8_path(p), std::ios::binary) << bytes;
    return p;
  }
  fs::path path;
};

} // namespace

TEST_CASE("H-31: third-party PLY headers give the right kind, and each loads with its loader", "[h31][ply]") {
  struct Case {
    const char* file;
    const char* format;
    uint64_t vertices;
    uint64_t faces;
    size_t triangles;  // after the mesh loader triangulates polygons
  };
  const Case cases[] = {
      {"points_ascii.ply", "ascii", 5, 0, 0},
      {"points_bin.ply", "binary_little_endian", 5, 0, 0},
      {"points_emptyascii.ply", "ascii", 12, 0, 0},
      {"points_emptyface.ply", "ascii", 1024, 0, 0},
      {"tet.ply", "binary_little_endian", 4, 4, 4},
      {"plane_tri.ply", "ascii", 4, 2, 2},
      {"cube_blender_uv.ply", "ascii", 24, 6, 12},
      {"cube_blender_uv_meshlab.ply", "binary_little_endian", 24, 12, 12},
      {"multi.ply", "ascii", 4, 1, 2},
      {"tet_big_endian.ply", "binary_big_endian", 4, 4, 4},
      {"tet_face_props_be.ply", "binary_big_endian", 4, 4, 5},
      {"tet_face_props_ascii.ply", "ascii", 4, 4, 5},
  };
  for (const Case& c : cases) {
    INFO(c.file);
    const auto probe = cnori::probe_ply(third_party(c.file));
    INFO(probe.error);
    REQUIRE(probe.ok);
    CHECK(probe.format == c.format);
    CHECK(probe.vertex_count == c.vertices);
    CHECK(probe.face_count == c.faces);
    if (probe.face_count > 0) {
      const auto m = cnori::load_triangle_mesh(third_party(c.file));
      INFO(m.error);
      REQUIRE(m.ok);
      CHECK(m.mesh.vertex_count() == c.vertices);
      CHECK(m.mesh.triangle_count() == c.triangles);
    } else {
      const auto r = cnori::load_point_cloud(third_party(c.file));
      INFO(r.error);
      REQUIRE(r.ok);
      REQUIRE(r.clouds.size() == 1);
      CHECK(r.clouds[0].size() == c.vertices);
    }
  }
}

TEST_CASE("11.0: a big-endian PLY mesh (plyfile writer) loads with exact values", "[h31][ply]") {
  // CloudCompare opens the Stanford / Open3D Armadillo (binary_big_endian); ours refused it.
  const auto m = cnori::load_triangle_mesh(third_party("tet_big_endian.ply"), /*auto_global_shift=*/false);
  INFO(m.error);
  REQUIRE(m.ok);
  REQUIRE(m.mesh.vertex_count() == 4);
  REQUIRE(m.mesh.triangle_count() == 4);
  CHECK(m.mesh.vx[1] == 1.5f);
  CHECK(m.mesh.vy[2] == 2.25f);
  CHECK(m.mesh.vz[3] == 3.125f);
  REQUIRE(m.mesh.vr.size() == 4);
  CHECK(m.mesh.vr[0] == 255);
  CHECK(m.mesh.vg[1] == 255);
  CHECK(m.mesh.vb[2] == 255);
  CHECK(m.mesh.vb[3] == 30);
  const std::vector<uint32_t> expect = {0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2};
  CHECK(m.mesh.indices == expect);
}

TEST_CASE("11.0: face properties around the index list are skipped (Armadillo layout)", "[h31][ply]") {
  // `uchar intensity` before `vertex_indices` and a float list after it; one quad face.
  const std::vector<uint32_t> expect = {0, 2, 1, 0, 1, 3, 1, 2, 3, 1, 3, 0, 0, 3, 2};
  for (const char* file : {"tet_face_props_be.ply", "tet_face_props_ascii.ply"}) {
    INFO(file);
    const auto m = cnori::load_triangle_mesh(third_party(file), /*auto_global_shift=*/false);
    INFO(m.error);
    REQUIRE(m.ok);
    CHECK(m.mesh.vertex_count() == 4);
    CHECK(m.mesh.indices == expect);
  }
}

namespace {
void write_bytes(const std::string& path, const std::string& bytes) {
  std::ofstream f(cnori::utf8_path(path), std::ios::binary);
  f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}
const char* kTriVerts = "0 0 0\n1 0 0\n0 1 0\n";
}  // namespace

TEST_CASE("11.0 review F-01: hostile ASCII PLY list counts allocate nothing and drop the face", "[h31][ply][fuzz]") {
  TempDir dir;
  for (const char* line : {"4000000000 0 1 2", "nan 0 1 2", "inf 0 1 2", "1e300 0 1 2"}) {
    INFO(line);
    const std::string p = dir.file("hostile.ply");
    write_bytes(p, std::string("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
                               "property float z\nelement face 2\nproperty list uchar int vertex_indices\nend_header\n") +
                       kTriVerts + line + "\n3 0 1 2\n");
    const auto m = cnori::load_triangle_mesh(p, false);
    INFO(m.error);
    REQUIRE(m.ok);
    CHECK(m.mesh.indices == std::vector<uint32_t>{0, 1, 2});  // only the good face
  }
}

TEST_CASE("11.0 review F-03: a skipped ASCII list with negative values keeps the index list in step", "[h31][ply]") {
  TempDir dir;
  const std::string p = dir.file("texcoord.ply");
  write_bytes(p, std::string("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
                             "property float z\nelement face 1\nproperty list uchar float texcoord\n"
                             "property list uchar int vertex_indices\nend_header\n") +
                     kTriVerts + "6 0.0 -0.5 1.0 0.0 0.5 1.0 3 0 1 2\n");
  const auto m = cnori::load_triangle_mesh(p, false);
  INFO(m.error);
  REQUIRE(m.ok);
  CHECK(m.mesh.indices == std::vector<uint32_t>{0, 1, 2});
}

TEST_CASE("11.0 review F-04: signed binary PLY counts and indices are sign-extended", "[h31][ply][fuzz]") {
  // 300 vertices, `list char short`: face 1 has index -1 (0xFFFF), which unsigned reading turned
  // into 65535 and, for a char index, into 255 < 300 (a real vertex). Face 2 is good.
  TempDir dir;
  const int nv = 300;
  std::string verts;
  for (int i = 0; i < nv; ++i) {
    const float xyz[3] = {static_cast<float>(i), 0.f, 0.f};
    verts.append(reinterpret_cast<const char*>(xyz), 12);
  }
  auto header = [&](const char* ctype, const char* itype) {
    return std::string("ply\nformat binary_little_endian 1.0\nelement vertex ") + std::to_string(nv) +
           "\nproperty float x\nproperty float y\nproperty float z\nelement face 2\nproperty list " + ctype + " " + itype +
           " vertex_indices\nend_header\n";
  };
  {
    const std::string p = dir.file("char_idx.ply");
    std::string faces;
    const int8_t f1[4] = {3, 0, 1, -1};
    const int8_t f2[4] = {3, 0, 1, 2};
    faces.append(reinterpret_cast<const char*>(f1), 4);
    faces.append(reinterpret_cast<const char*>(f2), 4);
    write_bytes(p, header("char", "char") + verts + faces);
    const auto m = cnori::load_triangle_mesh(p, false);
    INFO(m.error);
    REQUIRE(m.ok);
    CHECK(m.mesh.indices == std::vector<uint32_t>{0, 1, 2});
  }
  {
    // A negative count stops the face reading (the rest of the record cannot be located).
    const std::string p = dir.file("neg_count.ply");
    std::string faces;
    const int8_t c1 = -1;
    faces.append(reinterpret_cast<const char*>(&c1), 1);
    write_bytes(p, header("char", "int") + verts + faces + std::string(16, '\0'));
    const auto m = cnori::load_triangle_mesh(p, false);
    CHECK(m.mesh.indices.empty());
  }
}

TEST_CASE("H-31: our own PLY writers probe as cloud or mesh", "[h31][ply]") {
  TempDir dir;
  cnori::PointCloud cloud;
  cloud.resize_xyz_uninitialized(7);
  for (size_t i = 0; i < 7; ++i) {
    cloud.x[i] = static_cast<float>(i);
    cloud.y[i] = 1.0f;
    cloud.z[i] = 2.0f;
  }
  cloud.recompute_bounds();
  for (const bool binary : {true, false}) {
    const std::string p = dir.file(std::string("cloud ") + (binary ? "bin" : "ascii") + ".ply");
    REQUIRE(cnori::save_ply(cloud, p, binary));
    const auto probe = cnori::probe_ply(p);
    REQUIRE(probe.ok);
    CHECK(probe.vertex_count == 7);
    CHECK(probe.face_count == 0);

    const cnori::TriangleMesh mesh = cnori::make_icosphere_mesh(1.0f, 1);
    const std::string mp = dir.file(std::string("mesh ") + (binary ? "bin" : "ascii") + ".ply");
    REQUIRE(cnori::save_triangle_mesh(mesh, mp, binary));
    const auto mprobe = cnori::probe_ply(mp);
    REQUIRE(mprobe.ok);
    CHECK(mprobe.vertex_count == mesh.vertex_count());
    CHECK(mprobe.face_count == mesh.triangle_count());
  }
}

TEST_CASE("BL-117: scalar field names never change what a saved PLY means", "[bl117][ply]") {
  TempDir dir;
  cnori::PointCloud cloud;
  const size_t n = 13;
  cloud.resize_xyz_uninitialized(n);
  for (size_t i = 0; i < n; ++i) {
    cloud.x[i] = static_cast<float>(i);
    cloud.y[i] = 1.0f;
    cloud.z[i] = 2.0f;
  }
  // Written as they were, each of these ended up as a coordinate, a colour, a shortened name or a
  // second field of the same name.
  const std::vector<std::pair<std::string, std::string>> fields = {
      {"x offset", "x_offset"},   {"Dip (deg)", "Dip_(deg)"}, {"x", "scalar_x"},
      {"red", "scalar_red"},      {"a", "scalar_a"},          {"intensity", "scalar_intensity"},
      {"my field", "my_field"},   {"my_field", "my_field_2"}, {"tab\tand\nline", "tab_and_line"},
      {"", "scalar"},             {"roughness", "roughness"}};
  for (size_t f = 0; f < fields.size(); ++f) {
    auto& sf = cloud.add_scalar_field(fields[f].first, n);
    for (size_t i = 0; i < n; ++i) sf.values[i] = static_cast<float>(100 * (f + 1) + i);
  }
  cloud.recompute_bounds();

  for (const bool binary : {true, false}) {
    INFO("binary " << binary);
    const std::string p = dir.file(binary ? "names bin.ply" : "names ascii.ply");
    REQUIRE(cnori::save_ply(cloud, p, binary));
    const auto r = cnori::load_point_cloud(p);
    REQUIRE(r.ok);
    REQUIRE(r.clouds.size() == 1);
    const cnori::PointCloud& c = r.clouds[0];
    REQUIRE(c.size() == n);
    CHECK_FALSE(c.has_rgb());
    CHECK_FALSE(c.has_intensity());
    REQUIRE(c.scalar_fields.size() == fields.size());
    for (size_t i = 0; i < n; ++i) REQUIRE(c.x[i] == static_cast<float>(i));
    for (size_t f = 0; f < fields.size(); ++f) {
      INFO("field " << fields[f].first);
      CHECK(c.scalar_fields[f].name == fields[f].second);
      CHECK(c.scalar_fields[f].values[n - 1] == static_cast<float>(100 * (f + 1) + n - 1));
    }
  }
}

TEST_CASE("H-31: the PLY probe reads only a well-formed header and rejects the rest", "[h31][ply]") {
  TempDir dir;
  const std::string body = "0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";

  // CRLF line ends, comments and obj_info lines, another element after the face element.
  const auto crlf = cnori::probe_ply(dir.write(
      "crlf.ply",
      "ply\r\nformat ascii 1.0\r\ncomment made by hand\r\nobj_info x\r\nelement vertex 3\r\nproperty float x\r\n"
      "property float y\r\nproperty float z\r\nelement face 1\r\nproperty list uchar int vertex_indices\r\n"
      "element edge 0\r\nproperty int vertex1\r\nend_header\r\n" + body));
  INFO(crlf.error);
  REQUIRE(crlf.ok);
  CHECK(crlf.vertex_count == 3);
  CHECK(crlf.face_count == 1);

  // The body is never read: a header followed by garbage still probes.
  const auto garbage = cnori::probe_ply(dir.write(
      "garbage.ply", "ply\nformat binary_little_endian 1.0\nelement vertex 9\nproperty float x\nend_header\n\x01\x02"));
  REQUIRE(garbage.ok);
  CHECK(garbage.face_count == 0);

  auto expect_error = [&](const std::string& name, const std::string& bytes, const std::string& needle) {
    const auto r = cnori::probe_ply(dir.write(name, bytes));
    INFO(name << ": " << r.error);
    CHECK_FALSE(r.ok);
    CHECK(r.error.find(needle) != std::string::npos);
  };
  expect_error("magic.ply", "solid cube\nfacet normal 0 0 1\n", "missing 'ply' magic");
  expect_error("empty.ply", "", "");  // MappedFile refuses or the probe calls it empty
  expect_error("count.ply", "ply\nformat ascii 1.0\nelement face -3\nend_header\n", "Invalid PLY element count");
  expect_error("noformat.ply", "ply\nelement vertex 1\nend_header\n", "no format line");
  expect_error("noend.ply", "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n", "no end_header");
  // A header that does not end within the 1 MiB cap is refused without reading further.
  std::string long_header = "ply\nformat ascii 1.0\n";
  while (long_header.size() <= cnori::kPlyMaxHeaderBytes) long_header += "comment padding padding padding padding\n";
  long_header += "element vertex 1\nelement face 1\nend_header\n";
  expect_error("long.ply", long_header, "no end_header within 1 MiB");
  CHECK_FALSE(cnori::probe_ply(dir.file("missing.ply")).ok);
}
