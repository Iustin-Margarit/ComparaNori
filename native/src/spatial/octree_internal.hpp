#pragma once
// Internals of the Morton octree builder shared with the streaming `.cnori` ingest (H-27b2).
//
// The ingest must give every node exactly the points `build_morton_octree` gives it, so both run
// the same code: the cubic root frame, the scalar range, the radix sort and the level-by-level
// split of a frontier of disjoint Morton-sorted ranges. Not a public header.

#include "cnori/octree.hpp"
#include "cnori/simd_probe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cnori::octree_detail {

/// The builder's clamped parameters.
struct SplitParams {
  uint32_t max_node_pts = 0;
  uint32_t lod_pts = 0;
  uint32_t max_depth = 0;
  uint32_t rank_lod_levels = 0;  // levels < this use the rank-stride LOD sample (see OctreeBuildOptions)
};

inline SplitParams split_params(const OctreeBuildOptions& opts) noexcept {
  SplitParams p;
  p.max_node_pts = std::max<uint32_t>(opts.max_node_points, 256);
  p.lod_pts = std::min(std::max<uint32_t>(opts.internal_lod_points, 128), p.max_node_pts);
  p.max_depth = std::min<uint32_t>(opts.max_depth, 18);
  p.rank_lod_levels = opts.rank_lod_levels;
  return p;
}

/// The cubic root cell around `bounds`, so every octant subdivision produces exact cubes.
struct RootFrame {
  AABB3f cubic;
  float root_size = 1.0f;
};

inline RootFrame root_frame(const AABB3f& bounds) noexcept {
  const float ext_x = bounds.max_x - bounds.min_x;
  const float ext_y = bounds.max_y - bounds.min_y;
  const float ext_z = bounds.max_z - bounds.min_z;
  RootFrame f;
  f.root_size = std::max({ext_x, ext_y, ext_z, 1e-3f}) * 1.0001f;
  const float cx = 0.5f * (bounds.min_x + bounds.max_x);
  const float cy = 0.5f * (bounds.min_y + bounds.max_y);
  const float cz = 0.5f * (bounds.min_z + bounds.max_z);
  const float half = 0.5f * f.root_size;
  f.cubic.min_x = cx - half;
  f.cubic.min_y = cy - half;
  f.cubic.min_z = cz - half;
  f.cubic.max_x = cx + half;
  f.cubic.max_y = cy + half;
  f.cubic.max_z = cz + half;
  f.cubic.valid = true;
  return f;
}

/// Scalar range for GPU LUT normalisation: intensity if present, else Z elevation.
inline void scalar_range(bool has_intensity, const MinMaxResult& intensity_mm, const AABB3f& bounds, float& out_min,
                         float& out_max) noexcept {
  if (has_intensity) {
    out_min = intensity_mm.valid ? intensity_mm.min_val : 0.0f;
    out_max = (intensity_mm.valid && intensity_mm.max_val > intensity_mm.min_val) ? intensity_mm.max_val
                                                                                 : (out_min + 1.0f);
  } else {
    out_min = bounds.min_z;
    out_max = (bounds.max_z > bounds.min_z) ? bounds.max_z : (bounds.min_z + 1.0f);
  }
}

/// A child cell's minimum corner and size from its parent's (the builder's float chain).
inline void child_cell(const float parent_min[3], float parent_size, uint32_t octant, float out_min[3],
                       float& out_size) noexcept {
  out_size = parent_size * 0.5f;
  out_min[0] = parent_min[0] + ((octant & 1u) ? out_size : 0.0f);
  out_min[1] = parent_min[1] + ((octant & 2u) ? out_size : 0.0f);
  out_min[2] = parent_min[2] + ((octant & 4u) ? out_size : 0.0f);
}

/// Geometry fields of a node record from its cell.
inline void set_node_geometry(OctreeNodeRecord& rec, float min_x, float min_y, float min_z, float cell_size) noexcept {
  const float half_cell = cell_size * 0.5f;
  rec.center[0] = min_x + half_cell;
  rec.center[1] = min_y + half_cell;
  rec.center[2] = min_z + half_cell;
  rec.radius = half_cell * 1.7320508f;  // sqrt(3) * half_cell
  rec.spacing = cell_size / std::max(std::sqrt(static_cast<float>(std::max<uint32_t>(rec.point_count, 1))), 1.0f);
}

/// BL-102: how many of `keep` LOD picks each sub-cell gets, given its point count. Every sub-cell
/// gets min(count, q) for the largest q that fits; the remaining picks go one each to sub-cells with
/// more than q points, spread by stride. Sums to min(keep, total). Deterministic.
inline void spread_picks(const std::vector<uint32_t>& counts, uint32_t keep, std::vector<uint32_t>& out) {
  out.assign(counts.size(), 0);
  if (counts.empty() || keep == 0) return;
  uint32_t max_c = 0;
  uint64_t total = 0;
  for (const uint32_t c : counts) {
    max_c = std::max(max_c, c);
    total += c;
  }
  if (total <= keep) {
    out = counts;
    return;
  }
  auto filled = [&](uint32_t q) {
    uint64_t s = 0;
    for (const uint32_t c : counts) s += std::min(c, q);
    return s;
  };
  // filled(lo) <= keep < filled(hi); q is at least keep / m (every sub-cell full up to that) and
  // below keep, which keeps the search short.
  uint32_t lo = keep / static_cast<uint32_t>(counts.size());
  uint32_t hi = std::min(max_c, keep + 1);
  if (filled(hi) <= keep) hi = max_c;  // unreachable when total > keep; kept for safety
  while (hi - lo > 1) {
    const uint32_t mid = lo + (hi - lo) / 2;
    if (filled(mid) <= keep) lo = mid;
    else hi = mid;
  }
  const uint64_t left = keep - filled(lo);
  uint64_t eligible = 0;
  for (const uint32_t c : counts) eligible += c > lo ? 1u : 0u;
  uint64_t e = 0;
  for (size_t i = 0; i < counts.size(); ++i) {
    out[i] = std::min(counts[i], lo);
    if (counts[i] > lo) {
      if (((e + 1) * left) / eligible > (e * left) / eligible) ++out[i];
      ++e;
    }
  }
}

/// Parallel 8-pass LSD radix sort of 63-bit Morton keys with their point indices. Stable: equal
/// keys keep their input order.
void parallel_radix_sort_morton(AlignedBuffer<uint64_t, 64>& keys, AlignedBuffer<uint32_t, 64>& vals,
                                const CancellationToken* cancel);

struct TempNode {
  int32_t parent_id = -1;  // index in the same TempNode vector; -1 for a seed
  uint8_t level = 0;
  uint8_t octant = 0;
  float min_x = 0.0f, min_y = 0.0f, min_z = 0.0f;
  float cell_size = 1.0f;
  std::vector<uint32_t> point_indices;  // owned additively by this node
  std::vector<uint32_t> children;       // indices into the TempNode vector
  uint32_t subtree_points = 0;
};

struct RangeTask {
  uint32_t node_idx;
  size_t begin;
  size_t end;
};

/// Splits a frontier level by level, as `build_morton_octree` does from its root. `nodes` holds
/// the seed nodes (one per frontier task, with level, cell and octant set); children are appended
/// in breadth-first order, so a node's index orders it as the builder's node ids do. `codes` /
/// `ids` are Morton-sorted within every task range and are compacted in place. Returns false on
/// cancel. `achieved_depth` is raised to the deepest level created.
bool split_frontier(uint64_t* codes, uint32_t* ids, std::vector<TempNode>& nodes, std::vector<RangeTask> frontier,
                    const SplitParams& p, const CancellationToken* cancel, uint32_t& achieved_depth);

/// Removes the LOD picks of a split node from rank range [s, s + r) of its C-point sequence,
/// where `codes` / `ids` [begin, begin + r) hold those ranks in order. The kept points are
/// compacted to the front (order kept); `on_pick(id, k)` receives each picked point and its index
/// k in the node's own point list. Returns the number kept. Same rule as the builder: rank t is
/// picked iff floor((t + 1) * keep / C) > floor(t * keep / C).
template <typename OnPick>
size_t remove_picks(uint64_t* codes, uint32_t* ids, size_t begin, size_t r, uint64_t s, uint64_t keep, uint64_t c,
                    OnPick&& on_pick) {
  uint64_t accum = (s * keep) % c;  // the builder's accumulator after s ranks
  uint64_t picked = (s * keep) / c;
  size_t write = begin;
  for (size_t i = begin; i < begin + r; ++i) {
    accum += keep;
    if (accum >= c) {
      accum -= c;
      on_pick(ids[i], picked++);
    } else {
      codes[write] = codes[i];
      ids[write] = ids[i];
      ++write;
    }
  }
  return write - begin;
}

/// Points of rank range [s, s + r) a split node with C points and `keep` picks takes.
inline uint64_t picks_in(uint64_t s, uint64_t r, uint64_t keep, uint64_t c) noexcept {
  return ((s + r) * keep) / c - (s * keep) / c;
}

} // namespace cnori::octree_detail
