#pragma once

#include "cnori/cloud_ops.hpp"
#include "cnori/platform.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cnori {

constexpr uint32_t kCnoriFormatVersion = 1;
constexpr uint32_t kDefaultMaxNodePoints = 32'768;
constexpr uint32_t kDefaultInternalLodPoints = 16'384;
constexpr uint32_t kDefaultMaxOctreeDepth = 12;

/// Fixed 64-byte octree node descriptor (stored directly in .cnori binary cache header).
struct alignas(8) OctreeNodeRecord {
  uint32_t node_id = 0;
  int32_t parent_id = -1;
  uint32_t first_child_index = 0; // Index into nodes[] of first child (children stored contiguously)
  uint8_t child_count = 0;        // Number of active children (0..8)
  uint8_t child_mask = 0;         // Bitmask of occupied octants (0..7)
  uint8_t level = 0;              // Depth in octree (0 = root)
  uint8_t reserved = 0;
  uint32_t point_count = 0;       // Points stored additively in THIS node
  uint32_t subtree_points = 0;    // Total points in this node + all descendants
  uint64_t payload_byte_offset = 0; // Byte offset into packed GpuPoint20 payload blob
  float center[3] = {0.0f, 0.0f, 0.0f};
  float radius = 0.0f;            // Bounding sphere radius of cubic octree cell
  float spacing = 0.0f;           // Approximate point spacing at this LOD level
  float reserved_f = 0.0f;
};
static_assert(sizeof(OctreeNodeRecord) == 56, "Unexpected OctreeNodeRecord layout size");

struct OctreeBuildOptions {
  uint32_t max_node_points = kDefaultMaxNodePoints;
  uint32_t internal_lod_points = kDefaultInternalLodPoints;
  uint32_t max_depth = kDefaultMaxOctreeDepth;
  /// BL-102: levels above this one take their LOD sample by plain rank stride (every k-th point in
  /// Morton order, so its density follows the scan's); deeper levels sample evenly in space. The
  /// streaming ingest replays its top L levels from a histogram and needs the rank rule there; 0
  /// (the default) samples every level evenly.
  uint32_t rank_lod_levels = 0;
  /// 11.0 review U-01: the scalar field the tiles carry for colouring (a name in
  /// `PointCloud::scalar_fields`, e.g. "C2C_Distance"). Empty or not found: intensity, else Z.
  std::string scalar_field;
};

class NodeTileCache;

/// BL-076: lazy per-node integrity checks of a `.cnori` v2 file opened with deferred checks. Each
/// node's CRC (over its slices of every column) is computed once, on first read or by
/// `verify_all`; the outcome is kept per node. Thread-safe; keeps the mapping alive.
class CnoriNodeVerifier {
public:
  struct Column {
    uint64_t offset = 0;
    uint32_t elem_bytes = 0;
  };
  CnoriNodeVerifier(std::shared_ptr<const void> keep_alive, const uint8_t* file, std::vector<Column> columns,
                    std::vector<uint64_t> first, std::vector<uint32_t> counts, std::vector<uint32_t> crcs);

  /// True when node `node_id` is intact (computed on the first call, then remembered).
  bool verify_node(uint32_t node_id) const noexcept;
  /// Verifies every node not verified yet, in parallel. Returns false on a cancel (`*cancelled`)
  /// or a mismatch (`*bad_node`).
  bool verify_all(const CancellationToken* cancel, ProgressReporter* progress, bool* cancelled,
                  int64_t* bad_node) const;
  /// True once every node has been verified intact.
  bool all_intact() const noexcept { return all_intact_.load(std::memory_order_acquire); }
  size_t node_count() const noexcept { return counts_.size(); }

private:
  enum : uint8_t { kUnknown = 0, kIntact = 1, kDamaged = 2 };
  uint8_t check(uint32_t node_id) const noexcept;

  std::shared_ptr<const void> keep_alive_;
  const uint8_t* file_;
  std::vector<Column> columns_;
  std::vector<uint64_t> first_;
  std::vector<uint32_t> counts_;
  std::vector<uint32_t> crcs_;
  std::unique_ptr<std::atomic<uint8_t>[]> state_;
  mutable std::atomic<bool> all_intact_{false};
};

/// Out-of-core capable additive Morton-code Octree.
/// Backed EITHER by an in-memory packed GpuPoint20 blob OR a zero-copy MappedFile (.cnori cache).
class OctreeIndex {
public:
  OctreeIndex();
  ~OctreeIndex();
  OctreeIndex(const OctreeIndex&) = delete;
  OctreeIndex& operator=(const OctreeIndex&) = delete;

  std::string name;
  std::string source_path;
  uint64_t total_points = 0;
  uint32_t max_depth = 0;
  std::array<double, 3> global_shift = {0.0, 0.0, 0.0};
  AABB3f local_bounds;
  float root_min[3] = {0.0f, 0.0f, 0.0f};
  float root_size = 1.0f;
  float scalar_min = 0.0f;
  float scalar_max = 1.0f;
  bool has_rgb = false;
  bool has_intensity = false;
  /// 11.0 review U-01: index into `source->scalar_fields` of the field the tiles carry as their
  /// scalar (-1: built-in LAS scalar if `scalar_builtin != None`, else intensity, else Z), and its name.
  int32_t scalar_field_index = -1;
  BuiltinScalarKind scalar_builtin = BuiltinScalarKind::None;
  double scalar_gps_shift = 0.0;
  std::string scalar_field_name;
  /// Name of what the tiles' scalar holds: the field, "Intensity" or "Z".
  std::string scalar_name() const {
    return (scalar_field_index >= 0 || scalar_builtin != BuiltinScalarKind::None)
               ? scalar_field_name
               : (has_intensity ? "Intensity" : "Z");
  }
  bool is_mmap_backed = false;

  std::vector<OctreeNodeRecord> nodes;

  // Backing store 1 (built from a PointCloud, H-08 / ADR-0003 stage 2): no second copy of the
  // points. `source` is an immutable snapshot sharing the cloud's x/y/z/r/g/b/intensity columns
  // (copy-on-write, so later edits of the cloud never reach it), and `point_order` lists the
  // source point ids node by node (4 B/pt). GpuPoint20 tiles are packed on demand.
  std::shared_ptr<const PointCloud> source;
  AlignedBuffer<uint32_t, 64> point_order;
  /// H-27c: the source is already in node order (a `.cnori` v2 open), so slot k holds point k and
  /// `point_order` stays empty (no 4 B/pt array for a mapped cloud).
  bool identity_order = false;

  /// Number of node-ordered slots (the point count when the order is the identity).
  uint64_t order_size() const noexcept { return identity_order ? total_points : point_order.size(); }
  /// The source point id stored at node-order slot `slot`.
  uint32_t order_at(uint64_t slot) const noexcept {
    return identity_order ? static_cast<uint32_t>(slot) : point_order[static_cast<size_t>(slot)];
  }
  /// H-09: packed tiles of an in-memory octree, kept under the global CacheBudget (LRU).
  std::unique_ptr<NodeTileCache> tile_cache;
  /// BL-076: set while the `.cnori` this octree reads was opened with deferred node checks. Every
  /// node read goes through `node_intact`: a damaged node reads as empty.
  std::shared_ptr<const CnoriNodeVerifier> verifier;
  /// False for a node whose data failed its checksum (only with a `verifier`).
  bool node_intact(uint32_t node_id) const noexcept { return !verifier || verifier->verify_node(node_id); }

  // Backing store 2: OS memory-mapped .cnori cache file (instant < 5 ms cold open!)
  MappedFile mapped_file;
  uint64_t mapped_payload_base_offset = 0;

  /// Number of points stored in `node_id` (0 for an unknown node or one whose payload range
  /// lies outside the backing store).
  uint32_t node_point_count(uint32_t node_id) const noexcept;

  /// Writes the node's points as GpuPoint20 to `dst` (room for node_point_count() entries) and
  /// returns how many were written. With `use_cache`, an in-memory octree serves the tile from,
  /// and adds it to, its tile cache (tile fetches); call CacheBudget::global().enforce() after a
  /// batch of cached copies.
  uint32_t copy_node_points(uint32_t node_id, GpuPoint20* dst, bool use_cache = false) const;

  /// The `index`-th point of `node_id` as a GpuPoint20; false if out of range.
  bool node_point(uint32_t node_id, uint32_t index, GpuPoint20& out) const noexcept;

  /// Read access to a node's points: a zero-copy view of an mmap-backed cache, or the points
  /// packed into `scratch` (resized as needed) for an in-memory octree. Valid until `scratch`
  /// changes. Returns nullptr and `out_count = 0` for an empty or unknown node.
  const GpuPoint20* node_points(uint32_t node_id, uint32_t& out_count, std::vector<GpuPoint20>& scratch) const;

  /// Calls `fn(x, y, z)` for each point of `node_id` without packing tiles (picking and other
  /// read-only geometry queries). Returns the number of points visited.
  template <typename Fn>
  uint32_t for_each_node_xyz(uint32_t node_id, Fn&& fn) const {
    const uint32_t cnt = node_point_count(node_id);
    if (cnt == 0 || !node_intact(node_id)) return 0;
    const auto& n = nodes[node_id];
    if (is_mmap_backed) {
      const auto* p = reinterpret_cast<const GpuPoint20*>(mapped_file.data() + mapped_payload_base_offset + n.payload_byte_offset);
      for (uint32_t i = 0; i < cnt; ++i) fn(p[i].x, p[i].y, p[i].z);
      return cnt;
    }
    const uint64_t first = n.payload_byte_offset / sizeof(GpuPoint20);
    const float* px = source->x.data();
    const float* py = source->y.data();
    const float* pz = source->z.data();
    if (identity_order) {
      for (uint32_t i = 0; i < cnt; ++i) fn(px[first + i], py[first + i], pz[first + i]);
      return cnt;
    }
    const uint32_t* ids = point_order.data() + first;
    for (uint32_t i = 0; i < cnt; ++i) fn(px[ids[i]], py[ids[i]], pz[ids[i]]);
    return cnt;
  }

  /// The node's points as interleaved x, y, z floats in `scratch` (3 floats per point): only the
  /// coordinate columns are gathered. Returns nullptr and `out_count = 0` for an empty node.
  const float* node_xyz(uint32_t node_id, uint32_t& out_count, std::vector<float>& scratch) const {
    out_count = node_point_count(node_id);
    if (out_count == 0 || !node_intact(node_id)) {
      out_count = 0;
      return nullptr;
    }
    if (scratch.size() < size_t{out_count} * 3) scratch.resize(size_t{out_count} * 3);
    float* o = scratch.data();
    for_each_node_xyz(node_id, [&o](float x, float y, float z) {
      o[0] = x;
      o[1] = y;
      o[2] = z;
      o += 3;
    });
    return scratch.data();
  }

  /// Memory held by this octree beyond its source cloud (node records + point order).
  size_t resident_bytes() const noexcept {
    return nodes.size() * sizeof(OctreeNodeRecord) + point_order.size() * sizeof(uint32_t);
  }

  size_t payload_byte_size() const noexcept {
    return static_cast<size_t>(total_points) * sizeof(GpuPoint20);
  }
};

struct OctreeBuildResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  std::shared_ptr<OctreeIndex> octree;
  double elapsed_ms = 0.0;
};

/// Parallel Morton-code radix-sort additive octree builder.
OctreeBuildResult build_morton_octree(
    const PointCloud& cloud,
    const OctreeBuildOptions& opts = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Writes an OctreeIndex to a flat memory-mappable `.cnori` binary cache file.
bool save_cnori_cache(
    const OctreeIndex& octree,
    const std::string& path,
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Opens a `.cnori` binary cache via OS `mmap` in < 5 ms without reading point payloads into RAM.
OctreeBuildResult open_cnori_cache(
    const std::string& path);

} // namespace cnori
