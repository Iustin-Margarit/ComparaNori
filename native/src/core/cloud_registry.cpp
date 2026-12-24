#include "cnori/cloud_registry.hpp"

#include "cnori/cache_budget.hpp"
#include "cnori/cloud_ops.hpp"
#include "cnori/kdtree.hpp"

#include <algorithm>
#include <limits>
#include <tuple>
#include <unordered_set>

namespace cnori {

namespace {

/// Calls `fn(buffer key, bytes)` for every column of `c` (one key per shared buffer). A column
/// viewing a mapped file (H-27c) reports 0 bytes: it holds page cache, not RAM the budget owns.
template <typename Fn>
void for_each_column(const PointCloud& c, Fn&& fn) {
  auto one = [&](const auto& col) {
    if (const auto st = col.storage()) fn(static_cast<const void*>(st.get()), col.is_external() ? 0 : col.byte_size());
  };
  one(c.x);
  one(c.y);
  one(c.z);
  one(c.r);
  one(c.g);
  one(c.b);
  one(c.nx);
  one(c.ny);
  one(c.nz);
  one(c.intensity);
  one(c.classification);
  one(c.las_info);
  one(c.gps_time);
  for (const ScalarField& sf : c.scalar_fields) one(sf.values);
}

} // namespace

/// H-28: the registry's retained versions as one cache under the global RAM budget. Eviction
/// drops the version that stopped being a head the longest ago.
class CloudRegistry::HistoryCache final : public BudgetedCache {
public:
  explicit HistoryCache(CloudRegistry& reg) : reg_(reg) {}

  size_t cached_bytes() const override {
    std::lock_guard<std::mutex> lock(reg_.mtx_);
    return reg_.history_bytes_locked();
  }

  // Only versions that hold a buffer no head holds are candidates: dropping one whose every column
  // a head shares frees nothing, so such an undo step costs nothing and is kept (review F-04).
  uint64_t oldest_use() const override {
    std::lock_guard<std::mutex> lock(reg_.mtx_);
    const auto heads = reg_.head_buffers_locked();
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (const auto& [id, e] : reg_.clouds_) {
      for (const auto& [v, r] : e.retained) {
        if (r.stamp < oldest && holds_unshared(r, heads)) oldest = r.stamp;
      }
    }
    return oldest;
  }

  size_t evict_oldest() override {
    CloudVersionPtr dropped;  // released after unlocking (may free large columns)
    size_t freed = 0;
    {
      std::lock_guard<std::mutex> lock(reg_.mtx_);
      const auto heads = reg_.head_buffers_locked();
      CloudEntry* owner = nullptr;
      uint64_t version = 0;
      uint64_t oldest = std::numeric_limits<uint64_t>::max();
      for (auto& [id, e] : reg_.clouds_) {
        for (const auto& [v, r] : e.retained) {
          if (r.stamp < oldest && holds_unshared(r, heads)) {
            oldest = r.stamp;
            owner = &e;
            version = v;
          }
        }
      }
      if (!owner) return 0;
      const size_t before = reg_.history_bytes_locked();
      dropped = std::move(owner->retained[version].snapshot);
      owner->retained.erase(version);
      const size_t after = reg_.history_bytes_locked();
      // Something was dropped even if it shared every column: never report 0 (that means "stop").
      freed = std::max<size_t>(1, before > after ? before - after : 0);
    }
    dropped.reset();
    reg_.history_evictions_.fetch_add(1, std::memory_order_relaxed);
    return freed;
  }

private:
  // A mapped column (0 bytes) is never "unshared": dropping it frees no RAM, so a version holding
  // only mapped columns is a free undo step like a fully shared one (review F-01, H-27c).
  static bool holds_unshared(const RetainedVersion& r, const std::unordered_set<const void*>& heads) {
    if (!r.snapshot) return false;
    bool any = false;
    for_each_column(*r.snapshot, [&](const void* key, size_t b) { any = any || (b > 0 && heads.count(key) == 0); });
    return any;
  }

  CloudRegistry& reg_;
};

CloudRegistry& CloudRegistry::global() {
  static CloudRegistry reg;
  return reg;
}

CloudRegistry::CloudRegistry() : history_cache_(std::make_unique<HistoryCache>(*this)) {
  CacheBudget::global().add(history_cache_.get());
}

CloudRegistry::~CloudRegistry() {
  // Waits for a running eviction pass, which may be calling into this registry.
  CacheBudget::global().remove(history_cache_.get());
}

std::unordered_set<const void*> CloudRegistry::head_buffers_locked() const {
  std::unordered_set<const void*> heads;
  for (const auto& [id, e] : clouds_) {
    if (e.head) for_each_column(*e.head, [&](const void* key, size_t) { heads.insert(key); });
  }
  return heads;
}

size_t CloudRegistry::history_bytes_locked() const {
  // One set across every cloud: a copy-on-write clone shares buffers with another cloud's versions,
  // so per-cloud counting would charge a buffer a head holds, or count one buffer twice (review F-07).
  size_t bytes = 0;
  std::unordered_set<const void*> seen = head_buffers_locked();
  for (const auto& [id, e] : clouds_) {
    for (const auto& [v, r] : e.retained) {
      if (!r.snapshot) continue;
      for_each_column(*r.snapshot, [&](const void* key, size_t b) {
        if (seen.insert(key).second) bytes += b;
      });
    }
  }
  return bytes;
}

void CloudRegistry::set_id_base(uint32_t base) {
  std::lock_guard<std::mutex> lock(mtx_);
  for (uint32_t* next : {&next_cloud_id_, &next_octree_id_, &next_mesh_id_, &next_raster_id_}) {
    if (*next <= base) *next = base + 1;
  }
}

uint32_t CloudRegistry::add(PointCloud&& cloud) {
  cloud.freeze();
  auto head = std::make_shared<const PointCloud>(std::move(cloud));
  std::lock_guard<std::mutex> lock(mtx_);
  const uint32_t id = next_cloud_id_++;
  clouds_.emplace(id, CloudEntry{std::move(head), 1});
  return id;
}

CloudVersionPtr CloudRegistry::get(uint32_t id) const {
  uint64_t unused = 0;
  return get(id, unused);
}

CloudVersionPtr CloudRegistry::get(uint32_t id, uint64_t& out_version) const {
  std::lock_guard<std::mutex> lock(mtx_);
  auto it = clouds_.find(id);
  if (it == clouds_.end()) {
    out_version = 0;
    return nullptr;
  }
  out_version = it->second.version;
  return it->second.head;
}

CommitStatus CloudRegistry::commit(uint32_t id, const CloudVersionPtr& base, PointCloud&& next, uint64_t* out_version) {
  // Freeze and wrap outside the lock; only the compare-and-swap happens under it.
  next.freeze();
  auto head = std::make_shared<const PointCloud>(std::move(next));
  {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = clouds_.find(id);
    if (it == clouds_.end()) return CommitStatus::NotFound;
    CloudEntry& e = it->second;
    if (e.head != base) return CommitStatus::Conflict;
    // H-28: the replaced head stays as a retained version (undo); the budget bounds them.
    e.retained[e.version] = RetainedVersion{std::move(e.head), CacheBudget::global().tick()};
    e.head = std::move(head);
    e.version = e.next_version++;
    if (out_version) *out_version = e.version;
  }
  // Outside the lock: an eviction pass calls back into this registry.
  CacheBudget::global().enforce();
  // H-14: a KD-tree of coordinates nobody references any more is dropped with them.
  purge_kdtree_cache();
  return CommitStatus::Committed;
}

bool CloudRegistry::remove(uint32_t id) {
  CloudEntry released;  // head and retained versions, freed after unlocking
  {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = clouds_.find(id);
    if (it == clouds_.end()) return false;
    released = std::move(it->second);
    clouds_.erase(it);
  }
  released = CloudEntry{};
  purge_kdtree_cache();
  return true;
}

RestoreStatus CloudRegistry::restore_version(uint32_t id, uint64_t version, uint64_t* out_version) {
  {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = clouds_.find(id);
    if (it == clouds_.end()) return RestoreStatus::NotFound;
    CloudEntry& e = it->second;
    if (e.version != version) {
      auto r = e.retained.find(version);
      if (r == e.retained.end() || !r->second.snapshot) return RestoreStatus::NotRetained;
      CloudVersionPtr target = std::move(r->second.snapshot);
      e.retained.erase(r);
      e.retained[e.version] = RetainedVersion{std::move(e.head), CacheBudget::global().tick()};
      e.head = std::move(target);
      e.version = version;
    }
    if (out_version) *out_version = e.version;
  }
  CacheBudget::global().enforce();
  return RestoreStatus::Restored;
}

size_t CloudRegistry::release_versions(uint32_t id, const std::vector<uint64_t>& versions) {
  std::vector<CloudVersionPtr> released;  // freed after unlocking
  {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = clouds_.find(id);
    if (it == clouds_.end()) return 0;
    for (uint64_t v : versions) {
      auto r = it->second.retained.find(v);
      if (r == it->second.retained.end()) continue;
      released.push_back(std::move(r->second.snapshot));
      it->second.retained.erase(r);
    }
  }
  const size_t n = released.size();
  released.clear();
  if (n > 0) purge_kdtree_cache();
  return n;
}

std::vector<uint64_t> CloudRegistry::retained_versions(uint32_t id) const {
  std::vector<uint64_t> out;
  std::lock_guard<std::mutex> lock(mtx_);
  auto it = clouds_.find(id);
  if (it == clouds_.end()) return out;
  for (const auto& [v, r] : it->second.retained) out.push_back(v);
  return out;
}

VersionHistoryStats CloudRegistry::history_stats() const {
  VersionHistoryStats st;
  std::lock_guard<std::mutex> lock(mtx_);
  for (const auto& [id, e] : clouds_) st.versions += e.retained.size();
  st.bytes = history_bytes_locked();
  st.evictions = history_evictions_.load(std::memory_order_relaxed);
  return st;
}

void CloudRegistry::clear() {
  // H-07: clear every registry, not only clouds (rasters/meshes/octrees used to leak here).
  std::unordered_map<uint32_t, CloudEntry> clouds;
  std::unordered_map<uint32_t, MeshEntry> meshes;
  std::unordered_map<uint32_t, OctreePtr> octrees;
  std::unordered_map<uint32_t, RasterPtr> rasters;
  {
    std::lock_guard<std::mutex> lock(mtx_);
    clouds.swap(clouds_);
    meshes.swap(meshes_);
    octrees.swap(octrees_);
    rasters.swap(rasters_);
  }
  // Destructors (possibly multi-GB frees) run here, outside the lock.
  clouds.clear();
  purge_kdtree_cache();
}

namespace {

/// BL-134: ProjLinearUnitsGeoKey (3076) of the LAS GeoKeyDirectory record, 0 when there is none.
/// The record comes from the file: every read stays inside its bytes.
uint32_t linear_unit_of(const std::vector<LasVlr>& vlrs) {
  for (const LasVlr& v : vlrs) {
    if (v.record_id != 34735 || v.user_id != "LASF_Projection") continue;
    const auto u16 = [&](size_t i) {
      return static_cast<uint32_t>(v.data[i * 2]) | (static_cast<uint32_t>(v.data[i * 2 + 1]) << 8);
    };
    const size_t words = v.data.size() / 2;
    if (words < 4) continue;
    const size_t keys = std::min<size_t>(u16(3), (words - 4) / 4);
    for (size_t k = 0; k < keys; ++k) {
      const size_t at = 4 + k * 4;
      if (u16(at) == 3076 && u16(at + 1) == 0) return u16(at + 3);
    }
  }
  return 0;
}

}  // namespace

CloudSummary CloudRegistry::summarize_cloud(uint32_t id, const PointCloud& cloud, uint64_t version) {
  CloudSummary s{};
  s.id = id;
  s.version = version;
  s.name = cloud.name;
  s.source_path = cloud.source_path;
  s.crs_wkt = cloud.crs_wkt;
  s.linear_unit_code = linear_unit_of(cloud.las_meta.crs_vlrs);
  s.las_not_kept = cloud.las_meta.not_kept;
  s.point_count = cloud.size();
  s.memory_bytes = cloud.memory_bytes();
  s.global_shift = cloud.global_shift;
  s.local_bounds = cloud.bounds;
  s.global_bounds = cloud.global_bounds();
  s.has_rgb = cloud.has_rgb();
  s.has_normals = cloud.has_normals();
  s.has_intensity = cloud.has_intensity();
  s.has_classification = cloud.has_classification();
  s.has_labels = cloud.has_labels();
  s.has_sensor_pose = cloud.sensor.has_pose;
  s.grid_cols = cloud.sensor.grid_cols;
  s.grid_rows = cloud.sensor.grid_rows;
  s.scalar_field_names.reserve(cloud.scalar_fields.size() + 7);
  for (const auto& sf : cloud.scalar_fields) {
    s.scalar_field_names.push_back(sf.name);
  }
  append_non_constant_builtin_scalar_names(cloud, s.scalar_field_names);
  return s;
}

CloudSummary CloudRegistry::summarize(uint32_t id) const {
  uint64_t version = 0;
  auto ptr = get(id, version);
  if (!ptr) return CloudSummary{};
  return summarize_cloud(id, *ptr, version);
}

std::vector<CloudSummary> CloudRegistry::list() const {
  // Snapshot the heads under the lock; summarize (immutable data) outside it.
  std::vector<std::tuple<uint32_t, CloudVersionPtr, uint64_t>> heads;
  {
    std::lock_guard<std::mutex> lock(mtx_);
    heads.reserve(clouds_.size());
    for (const auto& [id, e] : clouds_) heads.emplace_back(id, e.head, e.version);
  }
  std::vector<CloudSummary> out;
  out.reserve(heads.size());
  for (const auto& [id, ptr, version] : heads) {
    if (ptr) out.push_back(summarize_cloud(id, *ptr, version));
  }
  return out;
}

size_t CloudRegistry::total_memory_bytes() const {
  std::vector<CloudVersionPtr> heads;
  {
    std::lock_guard<std::mutex> lock(mtx_);
    heads.reserve(clouds_.size());
    for (const auto& [id, e] : clouds_) heads.push_back(e.head);
  }
  size_t total = 0;
  for (const auto& h : heads) {
    if (h) total += h->memory_bytes();
  }
  return total;
}

CloudRegistry::Counts CloudRegistry::counts() const {
  std::lock_guard<std::mutex> lock(mtx_);
  return Counts{clouds_.size(), octrees_.size(), meshes_.size(), rasters_.size()};
}

uint32_t CloudRegistry::create_job_token(std::shared_ptr<CancellationToken>& out_token) {
  std::lock_guard<std::mutex> lock(mtx_);
  const uint32_t id = next_job_id_++;
  out_token = std::make_shared<CancellationToken>();
  jobs_.emplace(id, out_token);
  return id;
}

bool CloudRegistry::cancel_job(uint32_t job_id) {
  std::lock_guard<std::mutex> lock(mtx_);
  auto it = jobs_.find(job_id);
  if (it == jobs_.end() || !it->second) return false;
  it->second->cancel();
  return true;
}

void CloudRegistry::release_job_token(uint32_t job_id) {
  std::lock_guard<std::mutex> lock(mtx_);
  jobs_.erase(job_id);
}

size_t CloudRegistry::job_count() const {
  std::lock_guard<std::mutex> lock(mtx_);
  return jobs_.size();
}

uint32_t CloudRegistry::add_octree(OctreePtr octree) {
  std::lock_guard<std::mutex> lock(mtx_);
  const uint32_t id = next_octree_id_++;
  octrees_.emplace(id, std::move(octree));
  return id;
}

OctreePtr CloudRegistry::get_octree(uint32_t octree_id) const {
  std::lock_guard<std::mutex> lock(mtx_);
  auto it = octrees_.find(octree_id);
  return it != octrees_.end() ? it->second : nullptr;
}

bool CloudRegistry::remove_octree(uint32_t octree_id) {
  OctreePtr released;  // destroyed after unlocking (payload free / unmap)
  std::lock_guard<std::mutex> lock(mtx_);
  auto it = octrees_.find(octree_id);
  if (it == octrees_.end()) return false;
  released = std::move(it->second);
  octrees_.erase(it);
  return true;
}

uint32_t CloudRegistry::add_mesh(TriangleMesh&& mesh) {
  mesh.freeze();
  auto head = std::make_shared<const TriangleMesh>(std::move(mesh));
  std::lock_guard<std::mutex> lock(mtx_);
  const uint32_t id = next_mesh_id_++;
  meshes_.emplace(id, MeshEntry{std::move(head), nullptr});
  return id;
}

MeshVersionPtr CloudRegistry::get_mesh(uint32_t mesh_id) const {
  std::lock_guard<std::mutex> lock(mtx_);
  auto it = meshes_.find(mesh_id);
  return it != meshes_.end() ? it->second.head : nullptr;
}

CommitStatus CloudRegistry::commit_mesh(uint32_t mesh_id, const MeshVersionPtr& base, TriangleMesh&& next) {
  next.freeze();
  auto head = std::make_shared<const TriangleMesh>(std::move(next));
  MeshVersionPtr replaced;
  std::shared_ptr<const MeshBvh> stale_bvh;
  std::lock_guard<std::mutex> lock(mtx_);
  auto it = meshes_.find(mesh_id);
  if (it == meshes_.end()) return CommitStatus::NotFound;
  if (it->second.head != base) return CommitStatus::Conflict;
  replaced = std::move(it->second.head);
  stale_bvh = std::move(it->second.bvh);  // the BVH belongs to the old geometry
  it->second.head = std::move(head);
  it->second.bvh = nullptr;
  return CommitStatus::Committed;
}

CloudRegistry::MeshWithBvh CloudRegistry::get_mesh_with_bvh(uint32_t mesh_id, const CancellationToken* cancel) {
  MeshVersionPtr mesh;
  {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = meshes_.find(mesh_id);
    if (it == meshes_.end() || !it->second.head) return {};
    if (it->second.bvh) return {it->second.head, it->second.bvh};
    mesh = it->second.head;
  }
  // Build outside the lock for exactly this version; cache it only if it is still the head.
  auto bvh = std::make_shared<MeshBvh>();
  bvh->build(*mesh, cancel);
  if (cancel && cancel->is_cancelled()) return {mesh, nullptr};
  std::shared_ptr<const MeshBvh> cbvh = std::move(bvh);
  {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = meshes_.find(mesh_id);
    if (it != meshes_.end() && it->second.head == mesh && !it->second.bvh) it->second.bvh = cbvh;
  }
  return {mesh, cbvh};
}

bool CloudRegistry::remove_mesh(uint32_t mesh_id) {
  MeshEntry released;
  std::lock_guard<std::mutex> lock(mtx_);
  auto it = meshes_.find(mesh_id);
  if (it == meshes_.end()) return false;
  released = std::move(it->second);
  meshes_.erase(it);
  return true;
}

MeshSummary CloudRegistry::summarize_mesh_obj(uint32_t mesh_id, const TriangleMesh& mesh) {
  MeshSummary s{};
  s.id = mesh_id;
  s.name = mesh.name;
  s.source_path = mesh.source_path;
  s.vertex_count = mesh.vertex_count();
  s.triangle_count = mesh.triangle_count();
  s.memory_bytes = mesh.memory_bytes();
  mesh.compute_area_and_volume(s.surface_area, s.signed_volume);
  s.global_shift = mesh.global_shift;
  s.local_bounds = mesh.bounds;
  s.global_bounds = mesh.global_bounds();
  s.has_normals = mesh.has_normals();
  s.has_rgb = mesh.has_rgb();
  for (const auto& sf : mesh.scalar_fields) s.scalar_field_names.push_back(sf.name);
  return s;
}

MeshSummary CloudRegistry::summarize_mesh(uint32_t mesh_id) const {
  auto ptr = get_mesh(mesh_id);
  if (!ptr) return MeshSummary{};
  return summarize_mesh_obj(mesh_id, *ptr);
}

uint32_t CloudRegistry::add_raster(RasterGrid&& grid) {
  RasterPtr ptr = std::make_shared<const RasterGrid>(std::move(grid));  // allocate outside the lock
  std::lock_guard<std::mutex> lock(mtx_);
  const uint32_t id = next_raster_id_++;
  rasters_.emplace(id, std::move(ptr));
  return id;
}

RasterPtr CloudRegistry::get_raster(uint32_t raster_id) const {
  std::lock_guard<std::mutex> lock(mtx_);
  auto it = rasters_.find(raster_id);
  return it != rasters_.end() ? it->second : nullptr;
}

bool CloudRegistry::remove_raster(uint32_t raster_id) {
  RasterPtr released;  // destroyed after unlocking
  std::lock_guard<std::mutex> lock(mtx_);
  auto it = rasters_.find(raster_id);
  if (it == rasters_.end()) return false;
  released = std::move(it->second);
  rasters_.erase(it);
  return true;
}

} // namespace cnori
