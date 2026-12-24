// H-05 (ADR-0002): copy-on-write columns, immutable registry versions, optimistic commits,
// per-version mesh BVHs, and a reader/writer stress test.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "cnori/bvh.hpp"
#include "cnori/cloud_registry.hpp"
#include "cnori/comparison.hpp"
#include "cnori/cow_column.hpp"
#include "cnori/gis_lidar.hpp"
#include "cnori/mesh.hpp"
#include "cnori/octree.hpp"
#include "cnori/registration.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

using Catch::Matchers::WithinAbs;

namespace {

cnori::PointCloud make_line_cloud(size_t n) {
  cnori::PointCloud c;
  c.name = "line";
  c.resize_xyz_uninitialized(n);
  for (size_t i = 0; i < n; ++i) {
    c.x[i] = static_cast<float>(i);
    c.y[i] = 0.0f;
    c.z[i] = 0.0f;
  }
  c.recompute_bounds();
  return c;
}

double sum_x(const cnori::PointCloud& c) {
  double s = 0.0;
  const float* px = c.x.data();
  for (size_t i = 0; i < c.size(); ++i) s += px[i];
  return s;
}

const std::array<double, 16> kShiftX1 = {1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

}  // namespace

TEST_CASE("CowColumn shares on copy and detaches only the column that is written", "[h05][cow]") {
  cnori::CowColumn<float> a;
  a.resize(17);  // SIMD tail size
  for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>(i);

  cnori::CowColumn<float> b = a;
  REQUIRE(b.shares_storage_with(a));
  const auto& cb = b;
  REQUIRE(cb[16] == 16.0f);  // const read: still shared
  REQUIRE(b.shares_storage_with(a));

  b[3] = 99.0f;  // write: b detaches
  REQUIRE_FALSE(b.shares_storage_with(a));
  REQUIRE(a[3] == 3.0f);
  REQUIRE(b[3] == 99.0f);

  // The *source* of a copy also detaches on its next write (its exclusivity was revoked).
  cnori::CowColumn<float> c = a;
  a[0] = -1.0f;
  REQUIRE(c[0] == 0.0f);
  REQUIRE(a[0] == -1.0f);

  // clear() on a shared column leaves the other holder intact.
  cnori::CowColumn<float> d = c;
  d.clear();
  REQUIRE(d.empty());
  REQUIRE(c.size() == 17);

  // A frozen column detaches before any write, even when nothing else shares it now.
  cnori::CowColumn<float> e(4);
  const float* before = static_cast<const cnori::CowColumn<float>&>(e).data();
  e.freeze();
  e[0] = 1.0f;  // sole owner: detach reuses the buffer (no copy) but goes through the check
  REQUIRE(static_cast<const cnori::CowColumn<float>&>(e).data() == before);

  // reset_uninitialized never copies the old shared data.
  cnori::CowColumn<float> f = c;
  f.reset_uninitialized(1000);
  REQUIRE(f.size() == 1000);
  REQUIRE(c.size() == 17);

  // Empty edge cases.
  cnori::CowColumn<uint8_t> g;
  REQUIRE(g.empty());
  REQUIRE(static_cast<const cnori::CowColumn<uint8_t>&>(g).data() == nullptr);
  cnori::CowColumn<uint8_t> h = g;
  h.push_back(7);
  REQUIRE(h.size() == 1);
  REQUIRE(g.empty());
}

TEST_CASE("Registry versions: snapshots are immutable, commits are compare-and-swap", "[h05][registry]") {
  cnori::CloudRegistry reg;
  const uint32_t id = reg.add(make_line_cloud(1000));
  uint64_t v0 = 0;
  const cnori::CloudVersionPtr base = reg.get(id, v0);
  REQUIRE(v0 == 1);
  REQUIRE(sum_x(*base) == 499500.0);

  // Edit a private copy: the snapshot does not change.
  cnori::PointCloud next = *base;
  cnori::apply_transform_to_cloud(next, kShiftX1.data());
  REQUIRE(sum_x(*base) == 499500.0);

  uint64_t v1 = 0;
  REQUIRE(reg.commit(id, base, std::move(next), &v1) == cnori::CommitStatus::Committed);
  REQUIRE(v1 == 2);
  REQUIRE(sum_x(*reg.get(id)) == 500500.0);
  REQUIRE(sum_x(*base) == 499500.0);  // an in-flight reader of v1 is unaffected
  REQUIRE(reg.summarize(id).version == 2);

  // A second writer that started from the old snapshot loses instead of overwriting.
  cnori::PointCloud stale = *base;
  REQUIRE(reg.commit(id, base, std::move(stale)) == cnori::CommitStatus::Conflict);
  REQUIRE(sum_x(*reg.get(id)) == 500500.0);

  REQUIRE(reg.commit(999, base, cnori::PointCloud{}) == cnori::CommitStatus::NotFound);
  REQUIRE(reg.remove(id));
  REQUIRE(reg.get(id) == nullptr);
  REQUIRE(sum_x(*base) == 499500.0);  // snapshot outlives removal
}

TEST_CASE("Adding a scalar field shares every untouched column with the previous version", "[h05][memory]") {
  cnori::CloudRegistry reg;
  cnori::PointCloud c = make_line_cloud(100'000);
  c.enable_intensity_uninitialized(c.size());
  for (size_t i = 0; i < c.size(); ++i) c.intensity[i] = 1.0f;
  const uint32_t id = reg.add(std::move(c));
  const auto base = reg.get(id);

  cnori::PointCloud next = *base;
  auto& sf = next.add_scalar_field("Roughness", next.size());
  for (size_t i = 0; i < next.size(); ++i) sf.values[i] = 0.5f;
  REQUIRE(reg.commit(id, base, std::move(next)) == cnori::CommitStatus::Committed);

  const auto head = reg.get(id);
  REQUIRE(head->x.shares_storage_with(base->x));
  REQUIRE(head->y.shares_storage_with(base->y));
  REQUIRE(head->z.shares_storage_with(base->z));
  REQUIRE(head->intensity.shares_storage_with(base->intensity));
  REQUIRE(head->scalar_fields.size() == 1);
  REQUIRE(base->scalar_fields.empty());
}

TEST_CASE("Mesh commits drop the cached BVH: C2M after a transform uses the new geometry", "[h05][mesh][bvh]") {
  cnori::CloudRegistry reg;
  const uint32_t mesh_id = reg.add_mesh(cnori::make_icosphere_mesh(5.0f, 3));

  cnori::PointCloud probe;
  probe.resize_xyz_uninitialized(1);
  probe.x[0] = 10.0f;
  probe.y[0] = 0.0f;
  probe.z[0] = 0.0f;
  probe.recompute_bounds();

  auto first = reg.get_mesh_with_bvh(mesh_id);
  REQUIRE(first.mesh);
  REQUIRE(first.bvh);
  auto again = reg.get_mesh_with_bvh(mesh_id);
  REQUIRE(again.bvh == first.bvh);  // cached for the same version

  cnori::PointCloud before = probe;
  cnori::C2MOptions opts{};
  const auto r0 = cnori::compute_c2m_distance(*first.mesh, *first.bvh, before, opts);
  REQUIRE(r0.ok);
  REQUIRE_THAT(std::abs(r0.mean), WithinAbs(5.0, 0.1));

  cnori::TriangleMesh moved = *first.mesh;
  const std::array<double, 16> shift10 = {1, 0, 0, 10, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  cnori::apply_global_transform_to_mesh(moved, shift10, false);
  REQUIRE(reg.commit_mesh(mesh_id, first.mesh, std::move(moved)) == cnori::CommitStatus::Committed);

  auto second = reg.get_mesh_with_bvh(mesh_id);
  REQUIRE(second.mesh != first.mesh);
  REQUIRE(second.bvh != first.bvh);
  cnori::PointCloud after = probe;
  const auto r1 = cnori::compute_c2m_distance(*second.mesh, *second.bvh, after, opts);
  REQUIRE(r1.ok);
  REQUIRE_THAT(std::abs(r1.mean), WithinAbs(5.0, 0.1));  // probe now sits at the sphere's centre

  // A committer holding the old version loses.
  REQUIRE(reg.commit_mesh(mesh_id, first.mesh, cnori::TriangleMesh(*first.mesh)) == cnori::CommitStatus::Conflict);
}

TEST_CASE("Readers never observe a half-written version while writers commit (stress)", "[h05][concurrency]") {
  cnori::CloudRegistry reg;
  constexpr size_t kN = 50'000;
  const uint32_t id = reg.add(make_line_cloud(kN));
  std::atomic<bool> stop{false};
  std::atomic<int> torn{0};
  std::atomic<int> reads{0};

  auto reader = [&]() {
    while (!stop.load(std::memory_order_relaxed)) {
      const auto snap = reg.get(id);
      // Version k is the line shifted by k: x[i] - i must be the same k for every point.
      const float k = snap->x[0];
      for (size_t i = 0; i < kN; i += 97) {
        if (snap->x[i] - static_cast<float>(i) != k) {
          torn.fetch_add(1);
          break;
        }
      }
      reads.fetch_add(1);
    }
  };

  std::vector<std::thread> readers;
  for (int t = 0; t < 4; ++t) readers.emplace_back(reader);

  int committed = 0;
  int conflicts = 0;
  std::thread writer2([&]() {
    for (int j = 0; j < 100; ++j) {
      const auto base = reg.get(id);
      cnori::PointCloud next = *base;
      cnori::apply_transform_to_cloud(next, kShiftX1.data());
      if (reg.commit(id, base, std::move(next)) == cnori::CommitStatus::Committed) {
        // counted below via the version number
      }
    }
  });
  for (int j = 0; j < 100; ++j) {
    const auto base = reg.get(id);
    cnori::PointCloud next = *base;
    cnori::apply_transform_to_cloud(next, kShiftX1.data());
    if (reg.commit(id, base, std::move(next)) == cnori::CommitStatus::Committed) ++committed;
    else ++conflicts;
  }
  writer2.join();
  stop = true;
  for (auto& t : readers) t.join();

  uint64_t version = 0;
  const auto head = reg.get(id, version);
  REQUIRE(torn.load() == 0);
  REQUIRE(reads.load() > 0);
  // Every successful commit advanced the head by exactly +1: no lost or doubled updates.
  REQUIRE(static_cast<uint64_t>(head->x[0]) == version - 1);
  REQUIRE(head->x[kN - 1] == static_cast<float>(kN - 1) + head->x[0]);
  INFO("committed by main=" << committed << " conflicts=" << conflicts);
  REQUIRE(committed + conflicts == 100);
}

TEST_CASE("Concurrent first writes to a shared column detach exactly once (parallel_for builders)", "[h05][cow][concurrency]") {
  // Regression: apply_transform_to_cloud calls cloud.x.data() from every pool thread. With more
  // points than one parallel_for chunk (65536) the threads raced inside detach() and crashed.
  cnori::CloudRegistry reg;
  constexpr size_t kN = 300'000;
  const uint32_t id = reg.add(make_line_cloud(kN));
  const auto base = reg.get(id);
  for (int round = 0; round < 20; ++round) {
    cnori::PointCloud next = *base;
    cnori::apply_transform_to_cloud(next, kShiftX1.data());
    REQUIRE(next.x[kN - 1] == static_cast<float>(kN));
    REQUIRE(next.x[0] == 1.0f);
    REQUIRE_FALSE(next.x.shares_storage_with(base->x));
    REQUIRE(next.y.shares_storage_with(base->y) == false);  // written by the same kernel
  }
  REQUIRE(sum_x(*base) == static_cast<double>(kN) * (kN - 1) / 2.0);  // snapshot untouched

  // Raw: many threads take the mutable pointer of one shared column at the same time.
  cnori::CowColumn<float> src(1024);
  for (int round = 0; round < 200; ++round) {
    cnori::CowColumn<float> col = src;
    std::atomic<const float*> first{nullptr};
    std::atomic<int> mismatches{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < 8; ++t) {
      ts.emplace_back([&]() {
        float* p = col.data();
        const float* expected = nullptr;
        if (!first.compare_exchange_strong(expected, p) && expected != p) mismatches.fetch_add(1);
      });
    }
    for (auto& t : ts) t.join();
    REQUIRE(mismatches.load() == 0);
    REQUIRE_FALSE(col.shares_storage_with(src));
  }
}

TEST_CASE("CloudRegistry::clear releases clouds, meshes, octrees and rasters (H-07 part)", "[h05][h07][registry]") {
  cnori::CloudRegistry reg;
  const uint32_t cid = reg.add(make_line_cloud(10));
  const uint32_t mid = reg.add_mesh(cnori::make_icosphere_mesh(1.0f, 1));
  const uint32_t oid = reg.add_octree(std::make_shared<cnori::OctreeIndex>());
  const uint32_t rid = reg.add_raster(cnori::RasterGrid{});
  const auto held = reg.get(cid);  // a live snapshot survives clear()
  const auto before = reg.counts();
  REQUIRE((before.clouds == 1 && before.meshes == 1 && before.octrees == 1 && before.rasters == 1));
  reg.clear();
  const auto after = reg.counts();
  REQUIRE((after.clouds == 0 && after.meshes == 0 && after.octrees == 0 && after.rasters == 0));
  REQUIRE(reg.get(cid) == nullptr);
  REQUIRE(reg.get_mesh(mid) == nullptr);
  REQUIRE(reg.get_octree(oid) == nullptr);
  REQUIRE(reg.get_raster(rid) == nullptr);
  REQUIRE(held->size() == 10);
}

TEST_CASE("CloudRegistry::set_id_base keeps the ids of two engine starts apart (12.1a)", "[registry][12_1]") {
  cnori::CloudRegistry reg;
  reg.set_id_base(1'000'000);
  const uint32_t cid = reg.add(make_line_cloud(10));
  CHECK(cid == 1'000'001);
  CHECK(reg.add_octree(std::make_shared<cnori::OctreeIndex>()) == 1'000'001);
  CHECK(reg.add_mesh(cnori::make_icosphere_mesh(1.0f, 1)) == 1'000'001);
  CHECK(reg.add_raster(cnori::RasterGrid{}) == 1'000'001);
  // An id of the first engine names nothing here.
  CHECK(reg.get(1) == nullptr);
  CHECK(reg.get_octree(1) == nullptr);
  CHECK(reg.get_mesh(1) == nullptr);
  // It never goes back, so it cannot hand out an id twice.
  reg.set_id_base(0);
  CHECK(reg.add(make_line_cloud(10)) == cid + 1);
}

TEST_CASE("BL-134: a cloud's summary gives the length unit of its GeoKeys, whatever the record holds", "[registry][units]") {
  const auto unit_of = [](std::vector<uint16_t> words, size_t cut_bytes = 0) {
    cnori::PointCloud c;
    c.resize_xyz_uninitialized(1);
    c.x[0] = c.y[0] = c.z[0] = 0.0f;
    cnori::LasVlr v;
    v.user_id = "LASF_Projection";
    v.record_id = 34735;
    for (uint16_t w : words) {
      v.data.push_back(static_cast<uint8_t>(w & 0xff));
      v.data.push_back(static_cast<uint8_t>(w >> 8));
    }
    v.data.resize(v.data.size() - cut_bytes);
    c.las_meta.crs_vlrs.push_back(std::move(v));
    cnori::CloudRegistry reg;
    return reg.summarize(reg.add(std::move(c))).linear_unit_code;
  };
  CHECK(unit_of({1, 1, 0, 2, 1024, 0, 1, 1, 3076, 0, 1, 9002}) == 9002u);  // international foot
  CHECK(unit_of({1, 1, 0, 1, 1024, 0, 1, 1}) == 0u);                       // no unit key
  CHECK(unit_of({1, 1, 0, 60000, 3076, 0, 1, 9003}) == 9003u);             // a count the record cannot hold
  CHECK(unit_of({1, 1, 0, 1, 3076, 0, 1, 9003}, 1) == 0u);                 // cut in the middle of the key
  CHECK(unit_of({1, 1}) == 0u);
}
