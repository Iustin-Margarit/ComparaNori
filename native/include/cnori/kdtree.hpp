#pragma once

#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace cnori {

/// High-speed cache-friendly static 3D KD-Tree with SoA reordered leaf coordinates.
/// Supports lock-free concurrent kNN and radius queries across all CPU threads.
class KdTree3f {
public:
  struct Node {
    uint32_t left_or_start = 0; // Internal: left child index; Leaf: start index in perm[]
    uint32_t right_or_count = 0; // Internal: right child index; Leaf: point count
    float split_val = 0.0f;
    uint8_t axis = 0;           // 0=X, 1=Y, 2=Z
    uint8_t is_leaf = 0;
    uint16_t pad = 0;
  };
  static_assert(sizeof(Node) == 16, "KdTree3f::Node must remain 16 bytes");

  /// `cancel` is polled inside the build (every subtree of >= 65,536 points); a cancelled build
  /// leaves the tree empty. `progress` (optional) counts points placed into finished subtrees.
  /// Points with a NaN / Inf coordinate are not indexed (no query ever returns them; H-14).
  /// Large trees are built in parallel; the result does not depend on the thread count.
  void build(const PointCloud& cloud, const CancellationToken* cancel = nullptr,
             StageProgress* progress = nullptr);
  void build(const float* x, const float* y, const float* z, size_t count,
             const CancellationToken* cancel = nullptr, StageProgress* progress = nullptr);

  /// Number of indexed (finite) points.
  size_t size() const noexcept { return perm_.size(); }
  bool empty() const noexcept { return perm_.empty(); }
  /// Points left out of the last build because a coordinate was NaN or Inf.
  size_t skipped_nonfinite() const noexcept { return skipped_nonfinite_; }
  size_t node_count() const noexcept { return nodes_.size(); }
  size_t memory_bytes() const noexcept {
    return nodes_.capacity() * sizeof(Node) + perm_.capacity() * sizeof(uint32_t) + 3 * px_.capacity() * sizeof(float);
  }
  /// Test hook: the build must produce the same tree whatever the thread count; forces the
  /// sequential builder when true.
  bool force_sequential_build = false;

  /// Finds up to `k` nearest neighbors of `(qx, qy, qz)`.
  /// Outputs original point indices into `out_idx` and squared distances into `out_dist2`,
  /// sorted ascending by distance. Returns number of neighbors found (<= k).
  uint32_t knn_search(
      float qx, float qy, float qz,
      uint32_t k,
      uint32_t* out_idx,
      float* out_dist2) const noexcept;

  /// Finds all neighbors within squared radius `r2` (up to `max_out` if `max_out > 0`).
  uint32_t radius_search(
      float qx, float qy, float qz,
      float r2,
      std::vector<uint32_t>& out_idx,
      std::vector<float>* out_dist2 = nullptr,
      uint32_t max_out = 0) const;

  /// Counts points within squared radius `r2`, stopping early once `early_stop` is reached.
  uint32_t radius_count(
      float qx, float qy, float qz,
      float r2,
      uint32_t early_stop = 0xFFFFFFFFu) const noexcept;

  /// Summary statistics of point projections along a cylinder axis (for fast M3C2).
  struct CylinderProjectionStats {
    uint32_t count = 0;
    double mean = 0.0;
    double m2 = 0.0;  ///< Sum of squared deviations from mean (Welford)
  };

  /// Computes exact projection statistics (count, mean, Welford M2) along unit normal `n`
  /// for all indexed points inside the cylinder centered at `q` with radius `r_proj` and
  /// half-length `max_depth`. Uses tight cylinder AABB + 3-axis OBB SAT pruning on node bounds
  /// and scans contiguous SoA leaves with zero heap allocations.
  CylinderProjectionStats cylinder_projection_stats(
      double qx, double qy, double qz,
      double nx, double ny, double nz,
      double r_proj, double max_depth) const noexcept;

  /// Computes the 3x3 covariance matrix and count of all indexed points within squared radius `r2`
  /// of `q`, scanning contiguous SoA leaves with zero heap allocations.
  uint32_t radius_covariance(
      float qx, float qy, float qz,
      float r2,
      double out_cov[3][3]) const noexcept;

private:
  static constexpr uint32_t kLeafSize = 32;
  /// Subtrees at least this large poll the cancellation token; finished subtrees of at most this
  /// size advance the build progress.
  static constexpr uint32_t kPollChunk = 65536;

  // Set only for the duration of build().
  const CancellationToken* build_cancel_ = nullptr;
  StageProgress* build_progress_ = nullptr;

  std::vector<Node> nodes_;
  std::vector<uint32_t> perm_; // Reordered original point indices
  size_t skipped_nonfinite_ = 0;
  // Reordered contiguous coordinates for sequential cache-line leaf scans
  AlignedBuffer<float, 64> px_;
  AlignedBuffer<float, 64> py_;
  AlignedBuffer<float, 64> pz_;
  float root_min_[3] = {0.0f, 0.0f, 0.0f};
  float root_max_[3] = {0.0f, 0.0f, 0.0f};

  struct Split {
    bool leaf = true;
    uint8_t axis = 0;
    float value = 0.0f;
    uint32_t mid = 0;
  };
  /// Chooses the split of perm_[start, start + count) and partitions it (nth_element); the same
  /// decision for the sequential and the parallel builder.
  Split split_range(uint32_t start, uint32_t count, const float* x, const float* y, const float* z);

  /// Builds a subtree into `out` (local indices, root at out.size() on entry); leaf points are
  /// accumulated in `pending` and flushed to the progress every kPollChunk points.
  uint32_t build_recursive(std::vector<Node>& out, uint32_t start, uint32_t count,
                           const float* x, const float* y, const float* z, uint64_t& pending);
  void build_parallel(const float* x, const float* y, const float* z);
};

/// H-14: KD-trees shared by every operation on the same immutable coordinates.
///
/// A cloud whose x/y/z columns are frozen (every registry version) gets a tree keyed by that
/// column storage: a later operation on the same version, or on a newer version that did not
/// change the coordinates (copy-on-write), reuses it instead of rebuilding. The cache holds the
/// storage itself, so it can never be rewritten in place under a cached tree; entries nobody else
/// references any more are dropped on every access, and tree bytes count against the global
/// CacheBudget (H-09), which evicts least-recently-used entries across all engine caches. A cloud with
/// writable columns (a work-in-progress copy) gets a fresh, uncached tree.
/// A cancelled build is returned empty and never cached.
std::shared_ptr<const KdTree3f> shared_kdtree(
    const PointCloud& cloud, const CancellationToken* cancel = nullptr, StageProgress* progress = nullptr);

struct KdTreeCacheStats {
  size_t entries = 0;
  size_t bytes = 0;
  uint64_t hits = 0;
  uint64_t builds = 0;
};
KdTreeCacheStats kdtree_cache_stats();
/// Drops entries whose coordinates nobody else references (called when clouds are removed).
void purge_kdtree_cache();
void clear_kdtree_cache();

} // namespace cnori
