// H-06: CloudRegistry under concurrent load — tile fetch, commits, list/summarize, add/remove churn
// of clouds, octrees, meshes (with BVH builds) and rasters, and job tokens, all at once.
//
// MSVC has no ThreadSanitizer, so this is a stress test with data checks instead: every read is
// verified against data that is known for the version it claims to be, and everything removed must
// be freed once the last reader drops it. Run it under TSAN on Linux when CI exists (BL-034).

#include <catch2/catch_test_macros.hpp>

#include "cnori/bvh.hpp"
#include "cnori/cloud_ops.hpp"
#include "cnori/cloud_registry.hpp"
#include "cnori/gis_lidar.hpp"
#include "cnori/mesh.hpp"
#include "cnori/octree.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace {

/// Version k of the stress cloud is the line x = i shifted by k (x[i] - i == k for every i).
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

cnori::PointCloud make_grid_cloud(size_t side) {
  cnori::PointCloud c;
  c.name = "grid";
  c.resize_xyz_uninitialized(side * side);
  c.enable_rgb_uninitialized(side * side);
  for (size_t j = 0; j < side; ++j) {
    for (size_t i = 0; i < side; ++i) {
      const size_t k = j * side + i;
      c.x[k] = static_cast<float>(i) * 0.1f;
      c.y[k] = static_cast<float>(j) * 0.1f;
      c.z[k] = std::sin(static_cast<float>(k) * 0.01f);
      c.r[k] = static_cast<uint8_t>(i);
      c.g[k] = static_cast<uint8_t>(j);
      c.b[k] = 9;
    }
  }
  c.recompute_bounds();
  return c;
}

uint64_t fnv1a(const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

/// What a tile fetch returns for every node, hashed: the reference the readers compare against.
std::vector<uint64_t> node_hashes(const cnori::OctreeIndex& t) {
  std::vector<uint64_t> h(t.nodes.size(), 0);
  for (uint32_t n = 0; n < t.nodes.size(); ++n) {
    uint32_t cnt = 0;
    std::vector<cnori::GpuPoint20> scratch;
    const auto* pts = t.node_points(n, cnt, scratch);
    h[n] = pts ? fnv1a(pts, cnt * sizeof(cnori::GpuPoint20)) : 0;
  }
  return h;
}

const std::array<double, 16> kShiftX1 = {1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

}  // namespace

TEST_CASE("Registry stress: tile fetch, commits, listing and add/remove churn at the same time",
          "[h06][registry][concurrency]") {
  cnori::CloudRegistry reg;
  const size_t jobs_before = reg.job_count();

  // Octree served to the tile readers, plus the per-node reference hashes.
  auto built = cnori::build_morton_octree(make_grid_cloud(300));  // 90k points
  REQUIRE(built.ok);
  const std::vector<uint64_t> ref = node_hashes(*built.octree);
  REQUIRE(ref.size() > 8);
  std::weak_ptr<const cnori::OctreeIndex> octree_watch = built.octree;
  std::atomic<uint32_t> live_octree{reg.add_octree(std::move(built.octree))};
  built.octree.reset();  // the registry holds the only reference

  constexpr size_t kLine = 20'000;
  const uint32_t line_id = reg.add(make_line_cloud(kLine));
  const uint32_t mesh_id = reg.add_mesh(cnori::make_icosphere_mesh(1.0f, 4));
  REQUIRE(reg.get_mesh_with_bvh(mesh_id).bvh);  // cached before the first commit

  std::atomic<bool> stop{false};
  std::atomic<int> errors{0};
  std::atomic<uint64_t> tile_reads{0}, list_reads{0}, bvh_reads{0}, commits{0};
  std::vector<std::weak_ptr<const cnori::PointCloud>> removed_clouds;
  std::vector<std::weak_ptr<const cnori::TriangleMesh>> replaced_meshes;
  std::mutex watch_mtx;

  std::vector<std::thread> threads;

  // 1. Tile readers (what FetchOctreeTilesBatch's worker does), including while the octree id
  //    they hold is removed and re-added by the churn thread.
  for (int t = 0; t < 3; ++t) {
    threads.emplace_back([&, t]() {
      std::mt19937 rng(static_cast<uint32_t>(t));
      while (!stop.load(std::memory_order_relaxed)) {
        const auto tree = reg.get_octree(live_octree.load());
        if (!tree) continue;  // removed between the load and the lookup: fine
        for (int k = 0; k < 16; ++k) {
          const uint32_t n = static_cast<uint32_t>(rng() % ref.size());
          uint32_t cnt = 0;
          std::vector<cnori::GpuPoint20> scratch;
          const auto* pts = tree->node_points(n, cnt, scratch);
          const uint64_t h = pts ? fnv1a(pts, cnt * sizeof(cnori::GpuPoint20)) : 0;
          if (h != ref[n]) errors.fetch_add(1);
        }
        tile_reads.fetch_add(1);
      }
    });
  }

  // 2. Octree churn: remove the served id and register the same tree under a new id.
  threads.emplace_back([&]() {
    while (!stop.load(std::memory_order_relaxed)) {
      const uint32_t old_id = live_octree.load();
      const uint32_t new_id = reg.add_octree(reg.get_octree(old_id));
      live_octree.store(new_id);
      if (!reg.remove_octree(old_id)) errors.fetch_add(1);
      std::this_thread::yield();
    }
  });

  // 3. Two CAS writers on the line cloud: each successful commit shifts it by exactly +1.
  for (int t = 0; t < 2; ++t) {
    threads.emplace_back([&]() {
      while (!stop.load(std::memory_order_relaxed)) {
        const auto base = reg.get(line_id);
        cnori::PointCloud next = *base;
        cnori::apply_transform_to_cloud(next, kShiftX1.data());
        const auto st = reg.commit(line_id, base, std::move(next));
        if (st == cnori::CommitStatus::Committed) commits.fetch_add(1);
        else if (st != cnori::CommitStatus::Conflict) errors.fetch_add(1);
      }
    });
  }

  // 4. Listing / summarizing (what the scene tree polls): version and data must belong together.
  for (int t = 0; t < 2; ++t) {
    threads.emplace_back([&]() {
      while (!stop.load(std::memory_order_relaxed)) {
        for (const auto& s : reg.list()) {
          if (s.id != line_id) continue;
          // Version v holds the line shifted by v - 1.
          if (s.local_bounds.min_x != static_cast<float>(s.version - 1) || s.point_count != kLine) errors.fetch_add(1);
        }
        const auto s = reg.summarize(line_id);
        if (s.local_bounds.min_x != static_cast<float>(s.version - 1)) errors.fetch_add(1);
        uint64_t v = 0;
        const auto snap = reg.get(line_id, v);
        if (snap->x[kLine / 2] - static_cast<float>(kLine / 2) != static_cast<float>(v - 1)) errors.fetch_add(1);
        (void)reg.total_memory_bytes();
        list_reads.fetch_add(1);
      }
    });
  }

  // 5. Cloud churn: temporary clouds are added, read and removed; they must be freed afterwards.
  threads.emplace_back([&]() {
    while (!stop.load(std::memory_order_relaxed)) {
      const uint32_t id = reg.add(make_line_cloud(5'000));
      auto snap = reg.get(id);
      {
        std::lock_guard<std::mutex> lock(watch_mtx);
        removed_clouds.push_back(snap);
      }
      if (!reg.remove(id)) errors.fetch_add(1);
      if (reg.get(id)) errors.fetch_add(1);
      if (snap->size() != 5'000) errors.fetch_add(1);  // our snapshot outlives the removal
    }
  });

  // 6. Mesh: commits move the unit sphere by +10 in x while readers ask for a BVH. A BVH must always
  //    belong to the mesh version it is returned with: queried with a 0.1 search radius, a stale
  //    BVH (bounds 10 units away) prunes every node and finds nothing.
  threads.emplace_back([&]() {
    while (!stop.load(std::memory_order_relaxed)) {
      const auto base = reg.get_mesh(mesh_id);
      cnori::TriangleMesh next = *base;
      for (size_t i = 0; i < next.vertex_count(); ++i) next.vx[i] += 10.0f;
      next.recompute_bounds();
      if (reg.commit_mesh(mesh_id, base, std::move(next)) == cnori::CommitStatus::Committed) {
        std::lock_guard<std::mutex> lock(watch_mtx);
        replaced_meshes.push_back(base);
      }
      // Let readers build and cache a BVH for this version before the next commit replaces it.
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  });
  for (int t = 0; t < 2; ++t) {
    threads.emplace_back([&]() {
      while (!stop.load(std::memory_order_relaxed)) {
        const auto mb = reg.get_mesh_with_bvh(mesh_id);
        if (!mb.mesh || !mb.bvh) {
          errors.fetch_add(1);
          continue;
        }
        const auto hit = mb.bvh->closest_point(*mb.mesh, mb.mesh->vx[0], mb.mesh->vy[0], mb.mesh->vz[0], 0.01f);
        if (!hit.hit || !(hit.dist2 < 1e-4f)) errors.fetch_add(1);
        bvh_reads.fetch_add(1);
      }
    });
  }

  // 7. Rasters and job tokens churn.
  threads.emplace_back([&]() {
    while (!stop.load(std::memory_order_relaxed)) {
      cnori::RasterGrid g;
      g.width = g.height = 64;
      g.heights.assign(64 * 64, 1.0f);
      const uint32_t rid = reg.add_raster(std::move(g));
      const auto r = reg.get_raster(rid);
      if (!r || r->heights.size() != 64 * 64) errors.fetch_add(1);
      if (!reg.remove_raster(rid) || reg.get_raster(rid)) errors.fetch_add(1);

      std::shared_ptr<cnori::CancellationToken> tok;
      const uint32_t jid = reg.create_job_token(tok);
      if (!reg.cancel_job(jid) || !tok->is_cancelled()) errors.fetch_add(1);
      reg.release_job_token(jid);
    }
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  stop = true;
  for (auto& t : threads) t.join();

  INFO("tile reads " << tile_reads << ", list reads " << list_reads << ", bvh reads " << bvh_reads
                     << ", commits " << commits);
  CHECK(errors.load() == 0);
  CHECK(tile_reads.load() > 0);
  CHECK(list_reads.load() > 0);
  CHECK(bvh_reads.load() > 0);
  CHECK(commits.load() > 0);

  // No lost or doubled commit: the head version counts every successful commit exactly once.
  uint64_t version = 0;
  const auto head = reg.get(line_id, version);
  CHECK(version == commits.load() + 1);
  CHECK(head->x[0] == static_cast<float>(commits.load()));

  // Everything removed or replaced is freed once nobody holds it any more.
  CHECK(reg.job_count() == jobs_before);
  for (const auto& w : removed_clouds) CHECK(w.expired());
  for (const auto& w : replaced_meshes) CHECK(w.expired());  // also releases their cached BVHs
  CHECK_FALSE(octree_watch.expired());  // still registered under live_octree
  REQUIRE(reg.remove_octree(live_octree.load()));
  CHECK(octree_watch.expired());  // every re-registration and reader reference is gone
}

TEST_CASE("Registry: removing an octree, raster or mesh releases it after the last reader",
          "[h06][registry]") {
  cnori::CloudRegistry reg;
  auto built = cnori::build_morton_octree(make_grid_cloud(64));
  REQUIRE(built.ok);
  std::weak_ptr<const cnori::OctreeIndex> ow = built.octree;
  const uint32_t oid = reg.add_octree(std::move(built.octree));
  built.octree.reset();

  cnori::RasterGrid g;
  g.width = g.height = 8;
  g.heights.assign(64, 2.0f);
  const uint32_t rid = reg.add_raster(std::move(g));
  std::weak_ptr<const cnori::RasterGrid> rw = reg.get_raster(rid);

  const uint32_t mid = reg.add_mesh(cnori::make_icosphere_mesh(1.0f, 2));
  auto mb = reg.get_mesh_with_bvh(mid);
  std::weak_ptr<const cnori::TriangleMesh> mw = mb.mesh;
  std::weak_ptr<const cnori::MeshBvh> bw = mb.bvh;

  // A reader (e.g. a tile fetch in flight) holds the octree while it is removed.
  auto reader = reg.get_octree(oid);
  REQUIRE(reg.remove_octree(oid));
  CHECK_FALSE(ow.expired());
  uint32_t cnt = 0;
  std::vector<cnori::GpuPoint20> scratch;
  CHECK(reader->node_points(0, cnt, scratch) != nullptr);  // still readable
  reader.reset();
  CHECK(ow.expired());

  REQUIRE(reg.remove_raster(rid));
  CHECK(rw.expired());

  REQUIRE(reg.remove_mesh(mid));
  CHECK_FALSE(mw.expired());  // `mb` (a reader) still holds mesh + BVH
  CHECK_FALSE(bw.expired());
  mb = {};
  CHECK(mw.expired());
  CHECK(bw.expired());
}
