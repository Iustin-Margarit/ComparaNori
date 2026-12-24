#pragma once

#include "cnori/bvh.hpp"
#include "cnori/cloud_ops.hpp"
#include "cnori/gis_lidar.hpp"
#include "cnori/mesh.hpp"
#include "cnori/octree.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cnori {

/// ADR-0002: a committed cloud version. Immutable; share it freely across threads.
using CloudVersionPtr = std::shared_ptr<const PointCloud>;
using MeshVersionPtr = std::shared_ptr<const TriangleMesh>;
/// H-06: octrees and rasters are immutable once registered (tile fetch, pick and export read them
/// concurrently from worker threads without a lock).
using OctreePtr = std::shared_ptr<const OctreeIndex>;
using RasterPtr = std::shared_ptr<const RasterGrid>;

struct CloudSummary {
  uint32_t id = 0;
  uint64_t version = 0;
  std::string name;
  std::string source_path;
  std::string crs_wkt;
  uint32_t linear_unit_code = 0;  ///< BL-134: EPSG unit of the LAS GeoKeys (9002 = foot); 0 = not given
  uint8_t las_not_kept = 0;       ///< LasMetadata::NotKept bits
  size_t point_count = 0;
  size_t memory_bytes = 0;
  std::array<double, 3> global_shift = {0.0, 0.0, 0.0};
  AABB3f local_bounds;
  AABB3d global_bounds;
  bool has_rgb = false;
  bool has_normals = false;
  bool has_intensity = false;
  bool has_classification = false;
  bool has_labels = false;
  bool has_sensor_pose = false;
  uint32_t grid_cols = 0;
  uint32_t grid_rows = 0;
  std::vector<std::string> scalar_field_names;
};

/// Outcome of committing a new version over a snapshot (optimistic concurrency, ADR-0002 §2).
enum class CommitStatus { Committed, NotFound, Conflict };

/// H-28: outcome of moving a cloud's head to a retained version (undo / redo).
enum class RestoreStatus { Restored, NotFound, NotRetained };

/// H-28: versions kept for undo / redo across all clouds of a registry.
struct VersionHistoryStats {
  size_t versions = 0;  ///< retained versions (heads excluded)
  size_t bytes = 0;     ///< column bytes they hold that no head shares (counted once)
  uint64_t evictions = 0;
};

/// Thread-safe native owner for all loaded PointClouds (keeps multi-GB SoA data outside V8 heap).
///
/// ADR-0002: the registry holds the *head version* of every cloud and mesh as an immutable
/// snapshot. `get()` returns that snapshot; nobody can mutate it. An operation that changes a cloud
/// copies the snapshot (columns are shared copy-on-write), edits its private copy, and calls
/// `commit()` with the snapshot it started from. If another operation committed in the meantime the
/// commit is refused (`Conflict`) instead of silently overwriting that change.
/// The mutex is held only for map lookups and pointer swaps, never during compute and never while
/// a removed or replaced object is destroyed (H-06: frees of multi-GB columns, BVHs, octree payloads
/// and unmaps happen after unlocking, in whichever thread drops the last reference).
class CloudRegistry {
public:
  static CloudRegistry& global();

  CloudRegistry();
  ~CloudRegistry();
  CloudRegistry(const CloudRegistry&) = delete;
  CloudRegistry& operator=(const CloudRegistry&) = delete;

  uint32_t add(PointCloud&& cloud);
  CloudVersionPtr get(uint32_t id) const;
  /// Head snapshot and its version number, read atomically.
  CloudVersionPtr get(uint32_t id, uint64_t& out_version) const;
  /// Version numbers only grow: a commit gets the next unused number, even after an undo.
  CommitStatus commit(uint32_t id, const CloudVersionPtr& base, PointCloud&& next, uint64_t* out_version = nullptr);
  bool remove(uint32_t id);

  // ---- H-28 / ADR-0002 §4: undo / redo over retained versions ------------------------------
  // A commit keeps the head it replaces as a retained version. `restore_version` makes a retained
  // version the head again (the head it replaces is retained in turn): undo and redo are O(1)
  // pointer moves, never copies. Retained versions are released explicitly (the UI history no
  // longer reaches them) or evicted oldest first under the global RAM budget (CacheBudget, H-09),
  // where they are charged only for the column bytes no head shares (copy-on-write).

  RestoreStatus restore_version(uint32_t id, uint64_t version, uint64_t* out_version = nullptr);
  /// Drops these retained versions of `id` (the head is never dropped); returns how many were.
  size_t release_versions(uint32_t id, const std::vector<uint64_t>& versions);
  /// The retained versions of `id`, ascending (the head excluded).
  std::vector<uint64_t> retained_versions(uint32_t id) const;
  VersionHistoryStats history_stats() const;
  void clear();

  CloudSummary summarize(uint32_t id) const;
  static CloudSummary summarize_cloud(uint32_t id, const PointCloud& cloud, uint64_t version = 1);
  std::vector<CloudSummary> list() const;
  size_t total_memory_bytes() const;

  /// Number of live entries per map (H-07: leak tests check that deleting entities empties these).
  struct Counts {
    size_t clouds = 0;
    size_t octrees = 0;
    size_t meshes = 0;
    size_t rasters = 0;
  };
  Counts counts() const;

  // Cooperative job cancellation registry (JS sends jobId to cancel any running AsyncWorker)
  uint32_t create_job_token(std::shared_ptr<CancellationToken>& out_token);
  bool cancel_job(uint32_t job_id);
  void release_job_token(uint32_t job_id);
  size_t job_count() const;

  // Out-of-core OctreeIndex registry (in-memory or mmap-backed .cnori)
  uint32_t add_octree(OctreePtr octree);
  OctreePtr get_octree(uint32_t octree_id) const;
  bool remove_octree(uint32_t octree_id);

  // TriangleMesh + cached SAH BVH registry (Phase 6)
  uint32_t add_mesh(TriangleMesh&& mesh);
  MeshVersionPtr get_mesh(uint32_t mesh_id) const;
  CommitStatus commit_mesh(uint32_t mesh_id, const MeshVersionPtr& base, TriangleMesh&& next);
  /// The head mesh together with a BVH built for exactly that version (never a stale one).
  struct MeshWithBvh {
    MeshVersionPtr mesh;
    std::shared_ptr<const MeshBvh> bvh;
  };
  /// A build stopped by `cancel` is neither cached nor returned (`bvh` is null).
  MeshWithBvh get_mesh_with_bvh(uint32_t mesh_id, const CancellationToken* cancel = nullptr);
  bool remove_mesh(uint32_t mesh_id);
  MeshSummary summarize_mesh(uint32_t mesh_id) const;
  static MeshSummary summarize_mesh_obj(uint32_t mesh_id, const TriangleMesh& mesh);

  // RasterGrid cache (Phase 7: DEM / GeoTIFF / Contour / Volume export)
  uint32_t add_raster(RasterGrid&& grid);
  RasterPtr get_raster(uint32_t raster_id) const;
  bool remove_raster(uint32_t raster_id);

  /// 12.1a: every id handed out from now on is above `base`. A restarted engine gets its own range,
  /// so an id of the engine that crashed can never name an object of this one. Never goes back.
  void set_id_base(uint32_t base);

private:
  class HistoryCache;
  friend class HistoryCache;
  /// Bytes of retained versions not shared with any cloud's head, each buffer counted once across
  /// all clouds (caller holds `mtx_`).
  size_t history_bytes_locked() const;
  /// Column buffers some cloud's head holds (caller holds `mtx_`).
  std::unordered_set<const void*> head_buffers_locked() const;

  mutable std::mutex mtx_;
  uint32_t next_cloud_id_ = 1;
  uint32_t next_job_id_ = 1;
  uint32_t next_octree_id_ = 1;
  uint32_t next_mesh_id_ = 1;
  uint32_t next_raster_id_ = 1;
  struct RetainedVersion {
    CloudVersionPtr snapshot;
    uint64_t stamp = 0;  ///< CacheBudget clock when it stopped being the head
  };
  struct CloudEntry {
    CloudVersionPtr head;
    uint64_t version = 1;
    uint64_t next_version = 2;
    std::map<uint64_t, RetainedVersion> retained;
  };
  struct MeshEntry {
    MeshVersionPtr head;
    std::shared_ptr<const MeshBvh> bvh;  // built for `head`; reset on commit
  };
  std::unordered_map<uint32_t, CloudEntry> clouds_;
  std::unordered_map<uint32_t, std::shared_ptr<CancellationToken>> jobs_;
  std::unordered_map<uint32_t, OctreePtr> octrees_;
  std::unordered_map<uint32_t, MeshEntry> meshes_;
  std::unordered_map<uint32_t, RasterPtr> rasters_;
  std::atomic<uint64_t> history_evictions_{0};
  std::unique_ptr<HistoryCache> history_cache_;
};

} // namespace cnori
