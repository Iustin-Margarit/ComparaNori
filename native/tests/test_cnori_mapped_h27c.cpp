// H-27c: `.cnori` v2 columns mapped from the file instead of copied (ADR-0003 stage 4).
//
//  - CowColumn external views: reads never copy, the first write copies that column only.
//  - A mapped file can be replaced by a save, or deleted, while views of it are alive; the views
//    keep reading the old contents.

#include <catch2/catch_test_macros.hpp>

#include "cnori/cache_budget.hpp"
#include "cnori/cloud_registry.hpp"
#include "cnori/cnori_store.hpp"
#include "cnori/comparison.hpp"
#include "cnori/bvh.hpp"
#include "cnori/cloud_ops.hpp"
#include "cnori/mesh.hpp"
#include "cnori/processing.hpp"
#include "cnori/registration.hpp"
#include "cnori/simd_kernels.hpp"
#include "cnori/cow_column.hpp"
#include "cnori/file_io.hpp"
#include "cnori/kdtree.hpp"
#include "cnori/octree.hpp"
#include "cnori/platform.hpp"
#include "cnori/synthetic.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#endif

namespace fs = std::filesystem;

namespace {

struct TempDir {
  TempDir() {
    std::random_device rd;
    path = fs::temp_directory_path() / ("cnori-h27c-" + std::to_string(rd()));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  std::string file(const std::string& name) const { return cnori::path_to_utf8(path / name); }
  fs::path path;
};

void write_floats(const std::string& utf8, const std::vector<float>& v) {
  std::ofstream f(cnori::utf8_path(utf8), std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

std::vector<uint8_t> read_all(const std::string& p) {
  std::ifstream f(cnori::utf8_path(p), std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

/// A cloud with RGB, intensity, normals, classification and one scalar field.
cnori::PointCloud scene(size_t n, uint32_t seed) {
  cnori::SyntheticSceneOptions o;
  o.point_count = n;
  o.seed = seed;
  o.include_rgb = true;
  o.include_intensity = true;
  o.include_normals = true;
  o.include_classification = true;
  o.global_origin = {512'345.0, 5'412'678.0, 312.0};
  cnori::PointCloud c = cnori::generate_synthetic_scene(o);
  auto& sf = c.add_scalar_field("Height", n);
  for (size_t i = 0; i < n; ++i) sf.values.data()[i] = c.z[i] * 2.0f;
  sf.recompute_stats();
  return c;
}

/// Calls `fn` for every column of `c`.
template <typename Fn>
void each_column(const cnori::PointCloud& c, Fn&& fn) {
  fn(c.x); fn(c.y); fn(c.z); fn(c.r); fn(c.g); fn(c.b); fn(c.nx); fn(c.ny); fn(c.nz);
  fn(c.intensity); fn(c.classification);
  for (const auto& sf : c.scalar_fields) fn(sf.values);
}

#if defined(_WIN32)
/// True if no handle of this process (or any other) has the file open: exclusive open succeeds.
bool file_unused(const std::string& utf8) {
  const std::wstring w = cnori::utf8_path(utf8).wstring();
  HANDLE h = CreateFileW(w.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) return false;
  CloseHandle(h);
  return true;
}
#endif

std::shared_ptr<cnori::MappedFile> map(const std::string& utf8) {
  auto mf = std::make_shared<cnori::MappedFile>();
  std::string err;
  REQUIRE(mf->open(utf8, &err));
  return mf;
}

}  // namespace

TEST_CASE("H-27c: an external column reads in place and copies itself on the first write", "[h27c]") {
  TempDir dir;
  const std::string p = dir.file("col.bin");
  std::vector<float> values(1000);
  for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i) * 0.5f;
  write_floats(p, values);
  auto mf = map(p);
  const auto* data = reinterpret_cast<const float*>(mf->data());

  auto col = cnori::CowColumn<float>::external(mf, data, values.size());
  CHECK(col.is_external());
  CHECK(col.frozen());
  CHECK(col.size() == 1000);
  const auto& ccol = col;
  CHECK(ccol.data() == data);  // no copy
  CHECK(ccol[999] == 499.5f);

  // Copies share the view; the storage handle identifies it and keeps the mapping alive.
  cnori::CowColumn<float> copy = col;
  CHECK(copy.shares_storage_with(col));
  CHECK(col.storage().get() == data);
  std::weak_ptr<cnori::MappedFile> alive = mf;
  mf.reset();
  CHECK_FALSE(alive.expired());  // held by the columns

  // The first write copies this column only; the other view still reads the file.
  copy[3] = -1.0f;
  CHECK_FALSE(copy.is_external());
  CHECK_FALSE(copy.shares_storage_with(col));
  const auto& ccopy = copy;
  CHECK(ccopy.data() != data);
  CHECK(ccopy[3] == -1.0f);
  CHECK(ccopy[4] == 2.0f);
  CHECK(ccol[3] == 1.5f);

  // Moving keeps the view; clearing drops it; the mapping closes with the last view.
  cnori::CowColumn<float> moved = std::move(col);
  CHECK(moved.is_external());
  CHECK(moved.size() == 1000);
  moved.clear();
  CHECK(moved.empty());
  CHECK(alive.expired());
}

TEST_CASE("H-27c: a mapped file can be replaced by a save and deleted; views keep the old bytes", "[h27c]") {
  TempDir dir;
  const std::string p = dir.file("cloud.cnori");
  write_floats(p, std::vector<float>(4096, 1.0f));
  auto mf = map(p);
  auto view = cnori::CowColumn<float>::external(mf, reinterpret_cast<const float*>(mf->data()), 4096);
  mf.reset();

  {  // save over the mapped file
    cnori::StagedFile staged(p);
    std::string err;
    const bool replaceable = staged.destination_replaceable(&err);
    INFO(err);
    CHECK(replaceable);
    write_floats(cnori::path_to_utf8(staged.temp_path()), std::vector<float>(10, 2.0f));
    const bool committed = staged.commit(&err);
    INFO(err);
    REQUIRE(committed);
  }
  CHECK(fs::file_size(cnori::utf8_path(p)) == 10 * sizeof(float));
  const auto& cv = view;
  CHECK(cv[0] == 1.0f);
  CHECK(cv[4095] == 1.0f);
  {
    auto fresh = map(p);
    CHECK(reinterpret_cast<const float*>(fresh->data())[0] == 2.0f);
  }

  // A second save over it while the old mapping is still alive.
  {
    cnori::StagedFile staged(p);
    std::string err;
    write_floats(cnori::path_to_utf8(staged.temp_path()), std::vector<float>(20, 3.0f));
    const bool committed = staged.commit(&err);
    INFO(err);
    REQUIRE(committed);
  }
  CHECK(cv[100] == 1.0f);

  // Delete a file that is mapped.
  const std::string q = dir.file("other.cnori");
  write_floats(q, std::vector<float>(64, 5.0f));
  auto mq = map(q);
  auto vq = cnori::CowColumn<float>::external(mq, reinterpret_cast<const float*>(mq->data()), 64);
  mq.reset();
  std::error_code ec;
  CHECK(fs::remove(cnori::utf8_path(q), ec));
  CHECK_FALSE(ec);
  const auto& cvq = vq;
  CHECK(cvq[63] == 5.0f);
  CHECK_FALSE(fs::exists(cnori::utf8_path(q)));
  // The name is free again at once (not "delete pending").
  write_floats(q, std::vector<float>(8, 6.0f));
  CHECK(fs::file_size(cnori::utf8_path(q)) == 8 * sizeof(float));
}

TEST_CASE("H-27c: a v2 open maps every column instead of copying it", "[h27c]") {
  TempDir dir;
  const cnori::PointCloud src = scene(100'003, 5u);
  const std::string path = dir.file("scan.cnori");
  std::string err;
  REQUIRE(cnori::save_cnori(src, nullptr, path, &err));

  auto opened = cnori::open_cnori(path);
  REQUIRE(opened.ok);
  const cnori::PointCloud& c = opened.cloud;
  size_t columns = 0;
  each_column(c, [&](const auto& col) {
    CHECK(col.is_external());
    CHECK(col.size() == src.size());
    ++columns;
  });
  CHECK(columns == 12);
  CHECK(c.memory_bytes() == 0);  // nothing copied into RAM
  CHECK(c.mapped_bytes() == src.size() * (3 * 4 + 3 + 3 * 4 + 4 + 1 + 4));
  // The octree reads the same views, with an implicit identity order (no 4 B/pt array).
  REQUIRE(opened.octree);
  CHECK(opened.octree->identity_order);
  CHECK(opened.octree->point_order.size() == 0);
  CHECK(opened.octree->order_size() == src.size());
  CHECK(opened.octree->source->x.shares_storage_with(c.x));
  CHECK(cnori::octree_indexes_cloud(*opened.octree, c));
  CHECK(opened.octree->resident_bytes() == opened.octree->nodes.size() * sizeof(cnori::OctreeNodeRecord));

  // Registered, it costs the registry no RAM; the KD-tree cache keys on the mapped storage.
  auto& reg = cnori::CloudRegistry::global();
  const size_t before = reg.total_memory_bytes();
  const uint32_t id = reg.add(std::move(opened.cloud));
  CHECK(reg.total_memory_bytes() == before);
  {
    const auto head = reg.get(id);
    const auto stats0 = cnori::kdtree_cache_stats();
    const auto t1 = cnori::shared_kdtree(*head);
    const auto t2 = cnori::shared_kdtree(*head);
    CHECK(t1 == t2);
    CHECK(cnori::kdtree_cache_stats().builds == stats0.builds + 1);
  }
  CHECK(reg.remove(id));
  cnori::purge_kdtree_cache();
}

TEST_CASE("H-27c: an edit of a mapped cloud copies only the columns it writes; the file is unchanged",
          "[h27c]") {
  TempDir dir;
  const std::string path = dir.file("edit.cnori");
  std::string err;
  REQUIRE(cnori::save_cnori(scene(20'000, 6u), nullptr, path, &err));
  const auto bytes_before = read_all(path);

  auto opened = cnori::open_cnori(path);
  REQUIRE(opened.ok);
  cnori::PointCloud edited = opened.cloud;  // shares every view
  edited.x.data()[0] = 1234.5f;
  edited.scalar_fields[0].values.data()[7] = -1.0f;
  CHECK_FALSE(edited.x.is_external());
  CHECK_FALSE(edited.scalar_fields[0].values.is_external());
  CHECK(edited.y.is_external());
  CHECK(edited.y.shares_storage_with(opened.cloud.y));
  CHECK(edited.memory_bytes() == 2 * 20'000 * sizeof(float));
  const auto& orig = opened.cloud;
  CHECK(orig.x[0] != 1234.5f);
  CHECK(orig.x.is_external());
  CHECK(read_all(path) == bytes_before);

  // Saving the edit elsewhere and reopening gives the edited values (x moved, so the save rebuilt
  // the node order: look the values up instead of indexing them).
  const std::string out = dir.file("edited.cnori");
  REQUIRE(cnori::save_cnori(edited, opened.octree.get(), out, &err));
  const auto again = cnori::open_cnori(out);
  REQUIRE(again.ok);
  const auto& ax = again.cloud.x;
  const auto& asf = again.cloud.scalar_fields[0].values;
  CHECK(std::find(ax.begin(), ax.end(), 1234.5f) != ax.end());
  CHECK(std::find(asf.begin(), asf.end(), -1.0f) != asf.end());
}

TEST_CASE("H-27c: a mapped cloud's file can be saved over and deleted; the mapping closes with the last view",
          "[h27c]") {
  TempDir dir;
  const std::string path = dir.file("live.cnori");
  std::string err;
  REQUIRE(cnori::save_cnori(scene(30'000, 7u), nullptr, path, &err));
  auto opened = cnori::open_cnori(path);
  REQUIRE(opened.ok);
  const float x0 = opened.cloud.x[0];
#if defined(_WIN32)
  CHECK_FALSE(file_unused(path));  // mapped
#endif

  // Save an edited copy over the file the cloud maps.
  cnori::PointCloud edited = opened.cloud;
  edited.x.data()[0] = x0 + 1.0f;
  REQUIRE(cnori::save_cnori(edited, opened.octree.get(), path, &err));
  CHECK(opened.cloud.x[0] == x0);  // the open cloud still reads its old bytes
  {
    const auto re = cnori::open_cnori(path);
    REQUIRE(re.ok);
    CHECK(re.cloud.x[0] == x0 + 1.0f);
  }
  // Re-save the open (unedited) cloud over the same path: byte-identical to a save from RAM.
  REQUIRE(cnori::save_cnori(opened.cloud, opened.octree.get(), path, &err));
  {
    const auto re = cnori::open_cnori(path);
    REQUIRE(re.ok);
    CHECK(re.cloud.x[0] == x0);
  }

  // Delete the file while the cloud maps it.
  const std::string other = dir.file("other.cnori");
  REQUIRE(cnori::save_cnori(scene(1'000, 8u), nullptr, other, &err));
  auto held = cnori::open_cnori(other);
  REQUIRE(held.ok);
  std::error_code ec;
  CHECK(fs::remove(cnori::utf8_path(other), ec));
  CHECK(held.cloud.size() == 1'000);
  CHECK(std::isfinite(held.cloud.z[999]));

#if defined(_WIN32)
  // The mapping closes with the last view: the cloud's columns, then the octree's shared ones.
  const std::string life = dir.file("lifetime.cnori");
  REQUIRE(cnori::save_cnori(scene(2'000, 9u), nullptr, life, &err));
  {
    auto lo = cnori::open_cnori(life);
    REQUIRE(lo.ok);
    cnori::PointCloud copy = lo.cloud;
    CHECK_FALSE(file_unused(life));
    lo.cloud = cnori::PointCloud{};
    copy = cnori::PointCloud{};
    CHECK_FALSE(file_unused(life));  // the octree's source still views x / y / z / RGB / intensity
    lo.octree.reset();
    CHECK(file_unused(life));
  }
#endif
}

TEST_CASE("H-27c: read-only work on mapped clouds copies nothing; an operator's new field is the only RAM", "[h27c]") {
  TempDir dir;
  std::string err;
  const std::string a = dir.file("a.cnori"), b = dir.file("b.cnori");
  REQUIRE(cnori::save_cnori(scene(40'000, 11u), nullptr, a, &err));
  REQUIRE(cnori::save_cnori(scene(40'000, 12u), nullptr, b, &err));
  const auto ref = cnori::open_cnori(a);
  auto cmp = cnori::open_cnori(b);
  REQUIRE(ref.ok);
  REQUIRE(cmp.ok);

  // Bounds and tiles read the views in place.
  const auto& rc = ref.cloud;
  const auto bb = cnori::compute_bounds_soa(rc.x.data(), rc.y.data(), rc.z.data(), rc.size());
  CHECK(bb.valid);
  std::vector<cnori::GpuPoint20> tile(ref.octree->node_point_count(0));
  CHECK(ref.octree->copy_node_points(0, tile.data()) == tile.size());

  // C2C writes one new scalar field into the compared cloud; every mapped column stays mapped.
  cnori::PointCloud compared = cmp.cloud;
  const auto c2c = cnori::compute_c2c_distance(ref.cloud, compared);
  REQUIRE(c2c.ok);
  each_column(ref.cloud, [](const auto& col) { CHECK(col.is_external()); });
  CHECK(compared.x.is_external());
  CHECK(compared.y.is_external());
  CHECK(compared.z.is_external());
  CHECK(compared.scalar_fields.size() == 2);
  CHECK_FALSE(compared.scalar_fields.back().values.is_external());
  CHECK(compared.memory_bytes() == compared.size() * sizeof(float));  // only the new field
  CHECK(ref.cloud.memory_bytes() == 0);
}

TEST_CASE("H-27c review F-01: a retained version holding only mapped columns is not evicted by the budget",
          "[h27c][h28]") {
  const size_t saved_limit = cnori::CacheBudget::global().limit();
  struct Restore {
    size_t limit;
    ~Restore() { cnori::CacheBudget::global().set_limit(limit); }
  } restore{saved_limit};

  TempDir dir;
  const std::string path = dir.file("undo.cnori");
  std::string err;
  const size_t n = 30'000;
  REQUIRE(cnori::save_cnori(scene(n, 13u), nullptr, path, &err));
  auto opened = cnori::open_cnori(path);
  REQUIRE(opened.ok);

  cnori::CloudRegistry reg;
  const uint32_t id = reg.add(std::move(opened.cloud));
  auto move_x = [&](float dx) {
    const auto head = reg.get(id);
    cnori::PointCloud next = *head;
    float* x = next.x.data();  // detaches x from the mapping (n * 4 owned bytes)
    for (size_t i = 0; i < next.size(); ++i) x[i] += dx;
    REQUIRE(reg.commit(id, head, std::move(next)) == cnori::CommitStatus::Committed);
  };
  move_x(1.0f);  // v1 (all mapped, 0 bytes) is retained
  move_x(2.0f);  // v2 (owned x) is retained
  REQUIRE(reg.retained_versions(id) == std::vector<uint64_t>{1, 2});
  REQUIRE(reg.history_stats().bytes == n * sizeof(float));

  // Over the budget: v2 is the only step holding RAM. v1 is older but frees nothing, so it stays.
  cnori::CacheBudget::global().set_limit(n * sizeof(float) / 2);
  CHECK(reg.retained_versions(id) == std::vector<uint64_t>{1});
  CHECK(reg.history_stats().bytes == 0);
  CHECK(reg.restore_version(id, 1) == cnori::RestoreStatus::Restored);
  CHECK(reg.get(id)->x.is_external());
}

TEST_CASE("H-27c review F-03: a mapped file opened by a relative path with a folder can be saved over",
          "[h27c]") {
  TempDir dir;
  fs::create_directories(dir.path / "sub");
  const fs::path cwd = fs::current_path();
  struct RestoreCwd {
    fs::path p;
    ~RestoreCwd() {
      std::error_code ec;
      fs::current_path(p, ec);
    }
  } restore{cwd};
  fs::current_path(dir.path);

  const std::string rel = "sub/cloud.cnori";
  std::string err;
  REQUIRE(cnori::save_cnori(scene(5'000, 14u), nullptr, rel, &err));
  auto opened = cnori::open_cnori(rel);
  REQUIRE(opened.ok);
  const float x0 = opened.cloud.x[0];

  cnori::PointCloud edited = opened.cloud;
  edited.x.data()[0] = x0 + 1.0f;
  const bool saved = cnori::save_cnori(edited, opened.octree.get(), rel, &err);
  INFO(err);
  REQUIRE(saved);  // regression guard: the POSIX rename must work for relative targets too
  CHECK(opened.cloud.x[0] == x0);
  const auto re = cnori::open_cnori(rel);
  REQUIRE(re.ok);
  CHECK(re.cloud.x[0] == x0 + 1.0f);
}

namespace {

/// The columns of `c` that are in RAM (owned), by name; mapped and empty columns are left out.
std::vector<std::string> owned_columns(const cnori::PointCloud& c) {
  std::vector<std::string> out;
  const auto add = [&](const char* name, const auto& col) {
    if (!col.empty() && !col.is_external()) out.emplace_back(name);
  };
  add("x", c.x); add("y", c.y); add("z", c.z);
  add("r", c.r); add("g", c.g); add("b", c.b);
  add("nx", c.nx); add("ny", c.ny); add("nz", c.nz);
  add("intensity", c.intensity); add("classification", c.classification);
  for (const auto& sf : c.scalar_fields) add(sf.name.c_str(), sf.values);
  return out;
}

using Names = std::vector<std::string>;

}  // namespace

TEST_CASE("H-27c4: every in-place operator copies only the columns it writes from a mapped cloud", "[h27c]") {
  TempDir dir;
  std::string err;
  const std::string path = dir.file("ops.cnori");
  REQUIRE(cnori::save_cnori(scene(20'000, 21u), nullptr, path, &err));
  const auto opened = cnori::open_cnori(path);
  REQUIRE(opened.ok);
  REQUIRE(owned_columns(opened.cloud).empty());
  const auto bytes_before = read_all(path);

  SECTION("C2M adds its distance field") {
    const cnori::TriangleMesh mesh = cnori::make_icosphere_mesh(1.0f, 3);
    cnori::MeshBvh bvh;
    bvh.build(mesh);
    cnori::PointCloud c = opened.cloud;
    REQUIRE(cnori::compute_c2m_distance(mesh, bvh, c).ok);
    CHECK(owned_columns(c) == Names{c.scalar_fields.back().name});
  }
  SECTION("M3C2 adds its result fields only") {
    cnori::PointCloud c = opened.cloud;
    const size_t before = c.scalar_fields.size();
    cnori::M3C2Options o;
    o.normal_scale = 2.0f;
    o.proj_scale = 2.0f;
    REQUIRE(cnori::compute_m3c2_distance(c, opened.cloud, o).ok);
    REQUIRE(c.scalar_fields.size() > before);
    Names added;
    for (size_t i = before; i < c.scalar_fields.size(); ++i) added.push_back(c.scalar_fields[i].name);
    CHECK(owned_columns(c) == added);
  }
  SECTION("normals rewrite nx / ny / nz only") {
    cnori::PointCloud c = opened.cloud;
    cnori::NormalEstimationOptions o;
    o.use_knn = true;
    o.k_neighbors = 12;
    o.orient = cnori::NormalOrientMode::PlusZ;
    REQUIRE(cnori::estimate_normals(c, o).ok);
    CHECK(owned_columns(c) == Names{"nx", "ny", "nz"});
  }
  SECTION("geometric features add one field per feature") {
    cnori::PointCloud c = opened.cloud;
    const size_t before = c.scalar_fields.size();
    REQUIRE(cnori::compute_geometric_features(c, 2.0f, cnori::GF_Roughness | cnori::GF_Planarity).ok);
    REQUIRE(c.scalar_fields.size() == before + 2);
    CHECK(owned_columns(c) == Names{c.scalar_fields[before].name, c.scalar_fields[before + 1].name});
  }
  SECTION("the SF calculator adds its output field") {
    cnori::PointCloud c = opened.cloud;
    REQUIRE(cnori::evaluate_sf_expression(c, "Height * 0.5 + Z", "Expr").ok);
    CHECK(owned_columns(c) == Names{"Expr"});
  }
  SECTION("a rigid transform rewrites positions and normals only") {
    const double m[16] = {0, -1, 0, 1.5, 1, 0, 0, -2.0, 0, 0, 1, 0.25, 0, 0, 0, 1};
    cnori::PointCloud c = opened.cloud;
    cnori::apply_transform_to_cloud(c, m);
    CHECK(owned_columns(c) == Names{"x", "y", "z", "nx", "ny", "nz"});
    std::array<double, 16> g{};
    std::copy(std::begin(m), std::end(m), g.begin());
    cnori::PointCloud d = opened.cloud;
    cnori::apply_global_transform_to_cloud(d, g);
    CHECK(owned_columns(d) == Names{"x", "y", "z", "nx", "ny", "nz"});
  }
  // The source stays mapped and its file untouched, whatever the operator did to its copy.
  CHECK(owned_columns(opened.cloud).empty());
  CHECK(read_all(path) == bytes_before);
}
