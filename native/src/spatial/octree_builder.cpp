#include "cnori/octree.hpp"
#include "octree_internal.hpp"
#include "cnori/cache_budget.hpp"
#include "cnori/checked_parse.hpp"
#include "cnori/simd_kernels.hpp"
#include "cnori/simd_probe.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace cnori {

namespace octree_detail {

/// Parallel multi-threaded 8-pass LSD Radix Sort on 63-bit Morton keys + uint32 point indices.
/// Zero locks, zero atomics during scatter — achieves 60M-140M keys/sec on multi-core CPUs.
void parallel_radix_sort_morton(
    AlignedBuffer<uint64_t, 64>& keys,
    AlignedBuffer<uint32_t, 64>& vals,
    const CancellationToken* cancel) {
  const size_t n = keys.size();
  if (n <= 1) return;

  AlignedBuffer<uint64_t, 64> tmp_keys(n);
  AlignedBuffer<uint32_t, 64> tmp_vals(n);

  auto& pool = ThreadPool::global();
  const uint32_t num_threads = (n < 65536) ? 1u : pool.thread_count();

  // Thread-local 256-entry histograms
  std::vector<std::array<size_t, 256>> hists(num_threads);
  std::vector<std::array<size_t, 256>> offsets(num_threads);

  uint64_t* src_k = keys.data();
  uint32_t* src_v = vals.data();
  uint64_t* dst_k = tmp_keys.data();
  uint32_t* dst_v = tmp_vals.data();

  const size_t chunk = (n + num_threads - 1) / num_threads;

  // 8 passes of 8 bits cover full 64-bit key (63-bit Morton code fits in bits 0..62)
  for (int pass = 0; pass < 8; ++pass) {
    if (cancel && cancel->is_cancelled()) return;
    const unsigned shift = static_cast<unsigned>(pass * 8);

    // 1. Parallel per-thread histogram
    pool.parallel_for(
        num_threads,
        1,
        [&](size_t tb, size_t te, uint32_t) {
          for (size_t t = tb; t < te; ++t) {
            auto& h = hists[t];
            h.fill(0);
            const size_t b = t * chunk;
            const size_t e = std::min(b + chunk, n);
            for (size_t i = b; i < e; ++i) {
              ++h[(src_k[i] >> shift) & 0xFFu];
            }
          }
        },
        cancel);

    if (cancel && cancel->is_cancelled()) return;

    // 2. Check if all keys share the exact same byte (skip scatter pass cleanly!)
    std::array<size_t, 256> bucket_totals{};
    bool single_bucket = false;
    for (size_t bucket = 0; bucket < 256; ++bucket) {
      size_t sum = 0;
      for (uint32_t t = 0; t < num_threads; ++t) {
        sum += hists[t][bucket];
      }
      bucket_totals[bucket] = sum;
      if (sum == n) {
        single_bucket = true;
        break;
      }
    }
    if (single_bucket) continue;

    // 3. Exclusive prefix sum across buckets & threads -> exact disjoint write offsets
    size_t running = 0;
    for (size_t bucket = 0; bucket < 256; ++bucket) {
      for (uint32_t t = 0; t < num_threads; ++t) {
        offsets[t][bucket] = running;
        running += hists[t][bucket];
      }
    }

    // 4. Parallel lock-free scatter
    pool.parallel_for(
        num_threads,
        1,
        [&](size_t tb, size_t te, uint32_t) {
          for (size_t t = tb; t < te; ++t) {
            auto local_off = offsets[t];
            const size_t b = t * chunk;
            const size_t e = std::min(b + chunk, n);
            for (size_t i = b; i < e; ++i) {
              const uint64_t k = src_k[i];
              const uint32_t idx = static_cast<uint32_t>((k >> shift) & 0xFFu);
              const size_t dst = local_off[idx]++;
              dst_k[dst] = k;
              dst_v[dst] = src_v[i];
            }
          }
        },
        cancel);

    std::swap(src_k, dst_k);
    std::swap(src_v, dst_v);
  }

  // If final data ended up in tmp buffers, swap them back into `keys`/`vals` (O(1) pointer swap!)
  if (src_k != keys.data()) {
    keys = std::move(tmp_keys);
    vals = std::move(tmp_vals);
  }
}

bool split_frontier(uint64_t* c_raw, uint32_t* i_raw, std::vector<TempNode>& temp_nodes, std::vector<RangeTask> frontier,
                    const SplitParams& p, const CancellationToken* cancel, uint32_t& achieved_depth) {
  // Because `codes` and `ids` are already Morton-sorted, every frontier node owns a strictly
  // disjoint sub-range [begin, end). We sample LOD points and compact remaining points in-place
  // inside [begin, end) across all threads with zero child array copies.
  const uint32_t max_node_pts = p.max_node_pts;
  const uint32_t lod_pts = p.lod_pts;
  const uint32_t max_depth = p.max_depth;

  struct SplitOutput {
    std::array<size_t, 8> child_begin{};
    std::array<size_t, 8> child_end{};
    uint8_t child_mask = 0;
  };

  while (!frontier.empty()) {
    if (cancel && cancel->is_cancelled()) return false;

    const size_t fcount = frontier.size();
    std::vector<SplitOutput> splits(fcount);

    // Parallel in-place LOD sampling + octant boundary detection across all disjoint frontier ranges
    ThreadPool::global().parallel_for(
        fcount,
        1,
        [&](size_t fb, size_t fe, uint32_t) {
          for (size_t fi = fb; fi < fe; ++fi) {
            if (cancel && cancel->is_cancelled()) return;
            const auto& task = frontier[fi];
            auto& tn = temp_nodes[task.node_idx];
            const size_t count = task.end - task.begin;
            tn.subtree_points = static_cast<uint32_t>(count);

            if (count <= max_node_pts || tn.level >= max_depth) {
              tn.point_indices.assign(i_raw + task.begin, i_raw + task.end);
              continue;
            }

            const uint32_t keep = std::min<uint32_t>(lod_pts, static_cast<uint32_t>(count));
            tn.point_indices.reserve(keep);

            // In-place compaction: picked LOD indices go into tn.point_indices;
            // remaining elements stay Morton-sorted in [task.begin, write_pos)!
            size_t write_pos = task.begin;
            // Picks `k` of the `c` points [b, b + c) by rank stride (rank t is picked iff
            // floor((t + 1) k / c) > floor(t k / c)); the rest are compacted.
            auto stride_pick = [&](size_t b, size_t c, uint64_t k) {
              uint64_t accum = 0;
              uint64_t kept = 0;
              for (size_t i = b; i < b + c; ++i) {
                accum += k;
                if (accum >= c && kept < k) {
                  accum -= c;
                  tn.point_indices.push_back(i_raw[i]);
                  ++kept;
                } else {
                  c_raw[write_pos] = c_raw[i];
                  i_raw[write_pos] = i_raw[i];
                  ++write_pos;
                }
              }
            };

            if (tn.level < p.rank_lod_levels) {
              stride_pick(task.begin, count, keep);  // the ingest's replayed levels (rank rule)
            } else {
              // BL-102: an even sample in space. A rank stride follows the scan's density, so a
              // terrestrial scan's coarse levels were nearly all points near the scanner and far
              // walls stayed empty until deep levels (Station018: root points 0.12 m apart in a
              // 711 m cell). Take the finest sub-cell depth D whose occupied sub-cells fit in
              // `keep`, give each sub-cell its share (spread_picks) and pick by rank stride inside it.
              constexpr uint32_t kMaxDepth = 21;
              // Large nodes (the top levels: one to a few nodes per level) are scanned in
              // parallel chunks; the in-place compaction below stays sequential.
              constexpr size_t kChunk = size_t{1} << 16;
              const size_t nchunks = count >= 4 * kChunk ? (count + kChunk - 1) / kChunk : 1;
              std::vector<std::array<uint32_t, kMaxDepth + 2>> starts_part(nchunks);
              auto count_starts = [&](size_t c0, size_t c1) {
                for (size_t ch = c0; ch < c1; ++ch) {
                  auto& st = starts_part[ch];
                  st.fill(0);
                  const size_t b0 = std::max(task.begin + 1, task.begin + ch * kChunk);
                  const size_t b1 = nchunks == 1 ? task.end : std::min(task.end, task.begin + (ch + 1) * kChunk);
                  for (size_t i = b0; i < b1; ++i) {
                    const uint64_t x = c_raw[i] ^ c_raw[i - 1];
                    if (x == 0) continue;
                    const int h = 63 - std::countl_zero(x);  // highest differing bit
                    const uint32_t d0 = static_cast<uint32_t>((63 - h + 2) / 3);
                    ++st[std::min(d0, kMaxDepth + 1)];
                  }
                }
              };
              if (nchunks == 1) count_starts(0, 1);
              else ThreadPool::global().parallel_for(nchunks, 1, [&](size_t c0, size_t c1, uint32_t) { count_starts(c0, c1); });
              std::array<uint64_t, kMaxDepth + 2> starts{};  // new sub-cells first seen at depth D
              for (const auto& st : starts_part)
                for (size_t d = 0; d < starts.size(); ++d) starts[d] += st[d];
              uint32_t depth = tn.level + 1;
              uint64_t occupied = 1, runs_at_depth = 1;
              for (uint32_t d = 1; d <= kMaxDepth; ++d) {
                occupied += starts[d];
                if (d <= tn.level) continue;
                if (occupied > keep) break;
                depth = d;
                runs_at_depth = occupied;
              }
              // Sub-cell runs at `depth`: their starts, found per chunk, then joined in order.
              const unsigned sh = static_cast<unsigned>(63 - 3 * depth);
              std::vector<std::vector<uint32_t>> bounds_part(nchunks);
              auto find_bounds = [&](size_t c0, size_t c1) {
                for (size_t ch = c0; ch < c1; ++ch) {
                  auto& bp = bounds_part[ch];
                  const size_t b0 = std::max(task.begin + 1, task.begin + ch * kChunk);
                  const size_t b1 = nchunks == 1 ? task.end : std::min(task.end, task.begin + (ch + 1) * kChunk);
                  for (size_t i = b0; i < b1; ++i) {
                    if ((c_raw[i] >> sh) != (c_raw[i - 1] >> sh)) bp.push_back(static_cast<uint32_t>(i - task.begin));
                  }
                }
              };
              if (nchunks == 1) find_bounds(0, 1);
              else ThreadPool::global().parallel_for(nchunks, 1, [&](size_t c0, size_t c1, uint32_t) { find_bounds(c0, c1); });
              std::vector<uint32_t> run_len;
              run_len.reserve(static_cast<size_t>(runs_at_depth));
              uint32_t prev = 0;
              for (const auto& bp : bounds_part) {
                for (const uint32_t at : bp) {
                  run_len.push_back(at - prev);
                  prev = at;
                }
              }
              run_len.push_back(static_cast<uint32_t>(count) - prev);
              std::vector<uint32_t> share;
              spread_picks(run_len, keep, share);
              size_t b = task.begin;
              for (size_t r = 0; r < run_len.size(); ++r) {
                stride_pick(b, run_len[r], share[r]);
                b += run_len[r];
              }
            }

            // Locate contiguous octant runs in [task.begin, write_pos)
            const unsigned oct_shift = static_cast<unsigned>(60 - 3 * tn.level);
            auto& out = splits[fi];
            size_t cur = task.begin;
            while (cur < write_pos) {
              const uint8_t oct = static_cast<uint8_t>((c_raw[cur] >> oct_shift) & 7u);
              // Binary search upper bound of this octant within [cur, write_pos)
              size_t lo = cur + 1;
              size_t hi = write_pos;
              while (lo < hi) {
                const size_t mid = lo + ((hi - lo) >> 1);
                if (static_cast<uint8_t>((c_raw[mid] >> oct_shift) & 7u) == oct) {
                  lo = mid + 1;
                } else {
                  hi = mid;
                }
              }
              out.child_begin[oct] = cur;
              out.child_end[oct] = lo;
              out.child_mask |= static_cast<uint8_t>(1u << oct);
              cur = lo;
            }
          }
        },
        cancel);

    if (cancel && cancel->is_cancelled()) return false;

    // Sequentially append child TempNode descriptors (tiny: <= 8 * fcount entries, < 0.1 ms!)
    std::vector<RangeTask> next_frontier;
    for (size_t fi = 0; fi < fcount; ++fi) {
      const auto& out = splits[fi];
      if (out.child_mask == 0) continue;

      const uint32_t parent_idx = frontier[fi].node_idx;
      const uint8_t next_level = static_cast<uint8_t>(temp_nodes[parent_idx].level + 1);
      if (next_level > achieved_depth) achieved_depth = next_level;

      const float child_size = temp_nodes[parent_idx].cell_size * 0.5f;
      const float base_x = temp_nodes[parent_idx].min_x;
      const float base_y = temp_nodes[parent_idx].min_y;
      const float base_z = temp_nodes[parent_idx].min_z;

      for (uint8_t oct = 0; oct < 8; ++oct) {
        if ((out.child_mask & (1u << oct)) == 0) continue;
        const uint32_t child_id = static_cast<uint32_t>(temp_nodes.size());
        TempNode cn{};
        cn.parent_id = static_cast<int32_t>(parent_idx);
        cn.level = next_level;
        cn.octant = oct;
        cn.cell_size = child_size;
        cn.min_x = base_x + ((oct & 1u) ? child_size : 0.0f);
        cn.min_y = base_y + ((oct & 2u) ? child_size : 0.0f);
        cn.min_z = base_z + ((oct & 4u) ? child_size : 0.0f);
        cn.subtree_points = static_cast<uint32_t>(out.child_end[oct] - out.child_begin[oct]);
        temp_nodes.push_back(std::move(cn));
        temp_nodes[parent_idx].children.push_back(child_id);
        next_frontier.push_back(RangeTask{child_id, out.child_begin[oct], out.child_end[oct]});
      }
    }

    frontier = std::move(next_frontier);
  }
  return true;
}

} // namespace octree_detail

namespace {

/// Packs `cnt` GpuPoint20 tiles: slot k is source point `id_of(k)`. Everything is a by-value
/// parameter so the loop keeps the pointers in registers (a lambda capturing them by reference
/// reloaded them on every store: H-27c measured 23 vs 13 ms for 10M points).
template <typename IdOf>
void pack_tiles(const float* px, const float* py, const float* pz, const uint8_t* pr, const uint8_t* pg,
                const uint8_t* pb, const float* pint, IdOf id_of, uint32_t cnt, GpuPoint20* dst) noexcept {
  if (pr) {
    for (uint32_t k = 0; k < cnt; ++k) {
      const uint32_t pid = id_of(k);
      // Alpha = 255 marks valid RGB.
      const uint32_t rgba = 0xFF000000u | static_cast<uint32_t>(pr[pid]) | (static_cast<uint32_t>(pg[pid]) << 8) |
                            (static_cast<uint32_t>(pb[pid]) << 16);
      dst[k] = GpuPoint20{px[pid], py[pid], pz[pid], rgba, pint ? pint[pid] : pz[pid]};
    }
  } else {
    for (uint32_t k = 0; k < cnt; ++k) {
      const uint32_t pid = id_of(k);
      // Alpha = 0 tells the shader to colour by scalar / elevation in Auto mode.
      dst[k] = GpuPoint20{px[pid], py[pid], pz[pid], 0x00FFFFFFu, pint ? pint[pid] : pz[pid]};
    }
  }
}

} // namespace

OctreeBuildResult build_morton_octree(
    const PointCloud& cloud,
    const OctreeBuildOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t_start = now_seconds();
  OctreeBuildResult res;

  auto tree = std::make_shared<OctreeIndex>();
  tree->name = cloud.name;
  tree->source_path = cloud.source_path;
  tree->total_points = cloud.size();
  tree->global_shift = cloud.global_shift;
  tree->has_rgb = cloud.has_rgb();
  tree->has_intensity = cloud.has_intensity();
  tree->is_mmap_backed = false;

  const size_t n = cloud.size();
  if (n == 0) {
    res.ok = true;
    res.octree = std::move(tree);
    res.elapsed_ms = (now_seconds() - t_start) * 1000.0;
    return res;
  }

  if (progress) progress->report(0.05f, "Computing cubic octree bounds", true);

  AABB3f bounds = cloud.bounds;
  if (!bounds.valid) {
    bounds = compute_bounds_soa(cloud.x.data(), cloud.y.data(), cloud.z.data(), n);
  }
  tree->local_bounds = bounds;

  // Scalar range (intensity if present, else Z elevation) for GPU LUT normalisation, and the
  // cubic root cell. Shared with the streaming ingest (octree_internal.hpp).
  // 11.0 review U-01: a named scalar field (a distance just computed, say) or a built-in LAS
  // virtual scalar (GpsTime, Classification, ...) replaces intensity / Z.
  const ScalarField* shown_field = nullptr;
  BuiltinScalarKind shown_builtin = BuiltinScalarKind::None;
  std::string shown_builtin_name;
  double shown_gps_shift = 0.0;
  if (!opts.scalar_field.empty()) {
    for (const auto& sf : cloud.scalar_fields) {
      if (sf.name == opts.scalar_field && sf.values.size() == n) {
        shown_field = &sf;
        break;
      }
    }
    if (!shown_field) {
      std::string canonical;
      const BuiltinScalarKind bk = parse_builtin_scalar_name(opts.scalar_field, &canonical);
      if (bk != BuiltinScalarKind::None && has_builtin_scalar(cloud, bk)) {
        shown_builtin = bk;
        shown_builtin_name = std::move(canonical);
        if (bk == BuiltinScalarKind::GpsTime) {
          shown_gps_shift = compute_gps_time_display_shift(cloud);
        }
      }
    }
  }
  if (shown_field) {
    octree_detail::scalar_range(true, compute_minmax_f32(shown_field->values.data(), n), bounds, tree->scalar_min,
                                tree->scalar_max);
  } else if (shown_builtin != BuiltinScalarKind::None) {
    MinMaxResult bmm{};
    bmm.min_val = std::numeric_limits<float>::infinity();
    bmm.max_val = -std::numeric_limits<float>::infinity();
    auto& pool = ThreadPool::global();
    const uint32_t nb = static_cast<uint32_t>(std::max<size_t>(1, pool.block_count(n, 32768)));
    std::vector<float> bmin(nb, std::numeric_limits<float>::infinity());
    std::vector<float> bmax(nb, -std::numeric_limits<float>::infinity());
    std::vector<uint8_t> bvalid(nb, 0);
    pool.parallel_for(n, 32768, [&](size_t b, size_t e, uint32_t widx) {
      float mn = std::numeric_limits<float>::infinity();
      float mx = -std::numeric_limits<float>::infinity();
      bool any = false;
      for (size_t i = b; i < e; ++i) {
        const float v = eval_builtin_scalar(cloud, shown_builtin, shown_gps_shift, i);
        if (!std::isfinite(v)) continue;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        any = true;
      }
      if (any) {
        bmin[widx] = mn;
        bmax[widx] = mx;
        bvalid[widx] = 1;
      }
    });
    for (uint32_t b = 0; b < nb; ++b) {
      if (!bvalid[b]) continue;
      if (bmin[b] < bmm.min_val) bmm.min_val = bmin[b];
      if (bmax[b] > bmm.max_val) bmm.max_val = bmax[b];
      bmm.valid = true;
    }
    octree_detail::scalar_range(true, bmm, bounds, tree->scalar_min, tree->scalar_max);
  } else {
    octree_detail::scalar_range(tree->has_intensity,
                                tree->has_intensity ? compute_minmax_f32(cloud.intensity.data(), n) : MinMaxResult{},
                                bounds, tree->scalar_min, tree->scalar_max);
  }
  const octree_detail::RootFrame frame = octree_detail::root_frame(bounds);
  const AABB3f& cubic_bounds = frame.cubic;
  const float root_size = frame.root_size;

  tree->root_min[0] = cubic_bounds.min_x;
  tree->root_min[1] = cubic_bounds.min_y;
  tree->root_min[2] = cubic_bounds.min_z;
  tree->root_size = root_size;

  // 1. Parallel 63-bit Morton encoding (runtime-dispatched kernel, H-24)
  if (progress) progress->report(0.15f, "Encoding 63-bit Morton codes", true);

  AlignedBuffer<uint64_t, 64> codes(n);
  AlignedBuffer<uint32_t, 64> indices(n);

  ThreadPool::global().parallel_for(
      n,
      65536,
      [&](size_t begin, size_t end, uint32_t) {
        morton3d_encode(
            cloud.x.data() + begin,
            cloud.y.data() + begin,
            cloud.z.data() + begin,
            end - begin,
            cubic_bounds,
            codes.data() + begin);
        for (size_t i = begin; i < end; ++i) {
          indices[i] = static_cast<uint32_t>(i);
        }
      },
      cancel);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Octree build cancelled during Morton encode";
    return res;
  }

  // 2. Parallel multi-threaded LSD Radix Sort on 63-bit Morton codes
  if (progress) progress->report(0.35f, "Sorting Morton keys (parallel radix sort)", true);
  octree_detail::parallel_radix_sort_morton(codes, indices, cancel);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Octree build cancelled during radix sort";
    return res;
  }

  // 3. Additive hierarchical LOD partitioning, level by level from the root (split_frontier).
  if (progress) progress->report(0.65f, "Building additive LOD hierarchy (parallel)", true);

  const octree_detail::SplitParams params = octree_detail::split_params(opts);
  std::vector<octree_detail::TempNode> temp_nodes;
  temp_nodes.reserve(std::max<size_t>(16, n / (params.max_node_pts / 2) + 16));

  octree_detail::TempNode root{};
  root.parent_id = -1;
  root.level = 0;
  root.min_x = cubic_bounds.min_x;
  root.min_y = cubic_bounds.min_y;
  root.min_z = cubic_bounds.min_z;
  root.cell_size = root_size;
  root.subtree_points = static_cast<uint32_t>(n);
  temp_nodes.push_back(std::move(root));

  uint32_t achieved_depth = 0;
  if (!octree_detail::split_frontier(codes.data(), indices.data(), temp_nodes, {octree_detail::RangeTask{0, 0, n}},
                                     params, cancel, achieved_depth)) {
    res.cancelled = true;
    res.error = "Octree build cancelled during hierarchy split";
    return res;
  }

  // Free Morton buffers before packing GPU payload
  codes.clear_and_free();
  indices.clear_and_free();

  // 4. Finalize flat OctreeNodeRecord array + parallel-pack 20-byte GpuPoint20 payload blob
  if (progress) progress->report(0.85f, "Ordering octree node points", true);

  const size_t node_count = temp_nodes.size();
  tree->max_depth = achieved_depth;
  tree->nodes.resize(node_count);
  tree->point_order.resize_uninitialized(n);

  uint64_t running_byte_off = 0;
  for (size_t i = 0; i < node_count; ++i) {
    const auto& tn = temp_nodes[i];
    auto& rec = tree->nodes[i];
    rec.node_id = static_cast<uint32_t>(i);
    rec.parent_id = tn.parent_id;
    rec.level = tn.level;
    rec.point_count = static_cast<uint32_t>(tn.point_indices.size());
    rec.subtree_points = tn.subtree_points;
    rec.payload_byte_offset = running_byte_off;
    running_byte_off += static_cast<uint64_t>(rec.point_count) * sizeof(GpuPoint20);

    octree_detail::set_node_geometry(rec, tn.min_x, tn.min_y, tn.min_z, tn.cell_size);

    rec.child_count = static_cast<uint8_t>(tn.children.size());
    rec.first_child_index = tn.children.empty() ? 0u : tn.children[0];
    uint8_t mask = 0;
    for (uint32_t cid : tn.children) {
      mask |= static_cast<uint8_t>(1u << temp_nodes[cid].octant);
    }
    rec.child_mask = mask;
  }

  // H-08: no packed second copy of the points. Record each node's source point ids in node
  // order and keep an immutable snapshot of the columns the GPU tiles are packed from.
  uint32_t* order = tree->point_order.data();
  ThreadPool::global().parallel_for(
      node_count,
      4,
      [&](size_t nb, size_t ne, uint32_t) {
        for (size_t ni = nb; ni < ne; ++ni) {
          if (cancel && cancel->is_cancelled()) return;
          const auto& idx_list = temp_nodes[ni].point_indices;
          if (idx_list.empty()) continue;
          std::memcpy(order + tree->nodes[ni].payload_byte_offset / sizeof(GpuPoint20), idx_list.data(),
                      idx_list.size() * sizeof(uint32_t));
        }
      },
      cancel);

  auto snapshot = std::make_shared<PointCloud>();
  snapshot->x = cloud.x;
  snapshot->y = cloud.y;
  snapshot->z = cloud.z;
  if (tree->has_rgb) {
    snapshot->r = cloud.r;
    snapshot->g = cloud.g;
    snapshot->b = cloud.b;
  }
  if (tree->has_intensity) snapshot->intensity = cloud.intensity;
  if (shown_field) {
    ScalarField sf;
    sf.name = shown_field->name;
    sf.values = shown_field->values;  // copy-on-write share, no copy
    snapshot->scalar_fields.push_back(std::move(sf));
    tree->scalar_field_index = 0;
    tree->scalar_field_name = shown_field->name;
  } else if (shown_builtin != BuiltinScalarKind::None) {
    if (shown_builtin == BuiltinScalarKind::Classification) {
      snapshot->classification = cloud.classification;  // copy-on-write share, no copy
    } else if (shown_builtin == BuiltinScalarKind::GpsTime) {
      snapshot->gps_time = cloud.gps_time;
      snapshot->las_meta.gps_time_shift = shown_gps_shift;
    } else {
      snapshot->las_info = cloud.las_info;
    }
    tree->scalar_builtin = shown_builtin;
    tree->scalar_gps_shift = shown_gps_shift;
    tree->scalar_field_name = shown_builtin_name;
  }
  snapshot->freeze();
  tree->source = std::move(snapshot);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Octree build cancelled during GPU tile packing";
    return res;
  }

  if (progress) progress->report(1.0f, "Morton octree ready", true);
  res.ok = true;
  res.octree = std::move(tree);
  res.elapsed_ms = (now_seconds() - t_start) * 1000.0;
  return res;
}

// H-09: packed GpuPoint20 tiles of one in-memory octree, LRU-evicted under the global CacheBudget.
// Repeated tile fetches (camera moves back and forth) become a memcpy instead of a gather.
class NodeTileCache final : public BudgetedCache {
public:
  NodeTileCache() { CacheBudget::global().add(this); }
  ~NodeTileCache() override { CacheBudget::global().remove(this); }
  NodeTileCache(const NodeTileCache&) = delete;
  NodeTileCache& operator=(const NodeTileCache&) = delete;

  /// Copies a cached tile into dst; false on a miss.
  bool copy_out(uint32_t node_id, GpuPoint20* dst, uint32_t cnt) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = index_.find(node_id);
    if (it == index_.end() || it->second->count != cnt) return false;
    it->second->last_use = CacheBudget::global().tick();
    lru_.splice(lru_.begin(), lru_, it->second);
    std::memcpy(dst, it->second->data.get(), static_cast<size_t>(cnt) * sizeof(GpuPoint20));
    return true;
  }

  void insert(uint32_t node_id, const GpuPoint20* src, uint32_t cnt) {
    // A single tile larger than the whole budget would only be evicted again.
    if (static_cast<size_t>(cnt) * sizeof(GpuPoint20) > CacheBudget::global().limit()) return;
    std::unique_ptr<GpuPoint20[]> copy(new GpuPoint20[cnt]);
    std::memcpy(copy.get(), src, static_cast<size_t>(cnt) * sizeof(GpuPoint20));
    std::lock_guard<std::mutex> lock(mtx_);
    if (index_.count(node_id)) return;  // another thread filled it
    lru_.push_front(Entry{node_id, cnt, CacheBudget::global().tick(), std::move(copy)});
    index_.emplace(node_id, lru_.begin());
    bytes_ += static_cast<size_t>(cnt) * sizeof(GpuPoint20);
  }

  size_t cached_bytes() const override {
    std::lock_guard<std::mutex> lock(mtx_);
    return bytes_;
  }
  uint64_t oldest_use() const override {
    std::lock_guard<std::mutex> lock(mtx_);
    return lru_.empty() ? UINT64_MAX : lru_.back().last_use;
  }
  size_t evict_oldest() override {
    std::unique_ptr<GpuPoint20[]> victim;  // freed after the lock is released
    size_t freed = 0;
    {
      std::lock_guard<std::mutex> lock(mtx_);
      if (lru_.empty()) return 0;
      Entry& e = lru_.back();
      freed = static_cast<size_t>(e.count) * sizeof(GpuPoint20);
      victim = std::move(e.data);
      index_.erase(e.node_id);
      lru_.pop_back();
      bytes_ -= freed;
    }
    return freed;
  }

private:
  struct Entry {
    uint32_t node_id;
    uint32_t count;
    uint64_t last_use;
    std::unique_ptr<GpuPoint20[]> data;
  };
  mutable std::mutex mtx_;
  std::list<Entry> lru_;  // most recently used first
  std::unordered_map<uint32_t, std::list<Entry>::iterator> index_;
  size_t bytes_ = 0;
};

OctreeIndex::OctreeIndex() : tile_cache(std::make_unique<NodeTileCache>()) {}
OctreeIndex::~OctreeIndex() = default;

uint32_t OctreeIndex::node_point_count(uint32_t node_id) const noexcept {
  if (node_id >= nodes.size()) return 0;
  const auto& n = nodes[node_id];
  if (n.point_count == 0 || n.payload_byte_offset % sizeof(GpuPoint20) != 0) return 0;
  const uint64_t bytes = static_cast<uint64_t>(n.point_count) * sizeof(GpuPoint20);
  if (is_mmap_backed) {
    // Overflow-safe (H-08 review): open_cnori_cache validates nodes too; this guards any other path.
    const uint64_t size = mapped_file.size();
    if (!range_ok(mapped_payload_base_offset, 0, size) ||
        !range_ok(n.payload_byte_offset, bytes, size - mapped_payload_base_offset)) {
      return 0;
    }
    return n.point_count;
  }
  const uint64_t first = n.payload_byte_offset / sizeof(GpuPoint20);
  if (!source || first + n.point_count > order_size()) return 0;
  return n.point_count;
}

uint32_t OctreeIndex::copy_node_points(uint32_t node_id, GpuPoint20* dst, bool use_cache) const {
  const uint32_t cnt = node_point_count(node_id);
  if (cnt == 0 || !dst || !node_intact(node_id)) return 0;
  const auto& n = nodes[node_id];
  if (is_mmap_backed) {
    std::memcpy(dst, mapped_file.data() + mapped_payload_base_offset + n.payload_byte_offset,
                static_cast<size_t>(cnt) * sizeof(GpuPoint20));
    return cnt;
  }
  if (use_cache && tile_cache && tile_cache->copy_out(node_id, dst, cnt)) return cnt;
  const PointCloud& c = *source;
  const uint64_t first = n.payload_byte_offset / sizeof(GpuPoint20);
  const float* px = c.x.data();
  const float* py = c.y.data();
  const float* pz = c.z.data();
  const uint8_t* pr = has_rgb ? c.r.data() : nullptr;
  const uint8_t* pg = has_rgb ? c.g.data() : nullptr;
  const uint8_t* pb = has_rgb ? c.b.data() : nullptr;
  if (scalar_builtin != BuiltinScalarKind::None) {
    const BuiltinScalarKind bk = scalar_builtin;
    const double gs = scalar_gps_shift;
    if (identity_order) {
      const uint32_t base = static_cast<uint32_t>(first);
      for (uint32_t k = 0; k < cnt; ++k) {
        const uint32_t id = base + k;
        const uint32_t rgba = pr ? (0xFF000000u | static_cast<uint32_t>(pr[id]) | (static_cast<uint32_t>(pg[id]) << 8) |
                                    (static_cast<uint32_t>(pb[id]) << 16))
                                 : 0x00FFFFFFu;
        dst[k] = GpuPoint20{px[id], py[id], pz[id], rgba, eval_builtin_scalar(c, bk, gs, id)};
      }
    } else {
      const uint32_t* ids = point_order.data() + first;
      for (uint32_t k = 0; k < cnt; ++k) {
        const uint32_t id = ids[k];
        const uint32_t rgba = pr ? (0xFF000000u | static_cast<uint32_t>(pr[id]) | (static_cast<uint32_t>(pg[id]) << 8) |
                                    (static_cast<uint32_t>(pb[id]) << 16))
                                 : 0x00FFFFFFu;
        dst[k] = GpuPoint20{px[id], py[id], pz[id], rgba, eval_builtin_scalar(c, bk, gs, id)};
      }
    }
  } else {
    const float* pint = scalar_field_index >= 0 ? c.scalar_fields[static_cast<size_t>(scalar_field_index)].values.data()
                       : has_intensity        ? c.intensity.data()
                                              : nullptr;
    if (identity_order) {
      // H-27c: a v2 open is in node order, so slot first + k is point first + k.
      const uint32_t base = static_cast<uint32_t>(first);
      pack_tiles(px, py, pz, pr, pg, pb, pint, [base](uint32_t k) { return base + k; }, cnt, dst);
    } else {
      const uint32_t* ids = point_order.data() + first;
      pack_tiles(px, py, pz, pr, pg, pb, pint, [ids](uint32_t k) { return ids[k]; }, cnt, dst);
    }
  }
  if (use_cache && tile_cache) tile_cache->insert(node_id, dst, cnt);
  return cnt;
}

bool OctreeIndex::node_point(uint32_t node_id, uint32_t index, GpuPoint20& out) const noexcept {
  const uint32_t cnt = node_point_count(node_id);
  if (index >= cnt || !node_intact(node_id)) return false;
  const auto& n = nodes[node_id];
  if (is_mmap_backed) {
    std::memcpy(&out, mapped_file.data() + mapped_payload_base_offset + n.payload_byte_offset + uint64_t{index} * sizeof(GpuPoint20),
                sizeof(GpuPoint20));
    return true;
  }
  const PointCloud& c = *source;
  const uint32_t pid = order_at(n.payload_byte_offset / sizeof(GpuPoint20) + index);
  const uint32_t rgba = has_rgb ? (0xFF000000u | static_cast<uint32_t>(c.r[pid]) | (static_cast<uint32_t>(c.g[pid]) << 8) |
                                   (static_cast<uint32_t>(c.b[pid]) << 16))
                                : 0x00FFFFFFu;
  const float scalar =
      scalar_builtin != BuiltinScalarKind::None ? eval_builtin_scalar(c, scalar_builtin, scalar_gps_shift, pid)
      : scalar_field_index >= 0                 ? c.scalar_fields[static_cast<size_t>(scalar_field_index)].values[pid]
      : has_intensity                           ? c.intensity[pid]
                                                : c.z[pid];
  out = GpuPoint20{c.x[pid], c.y[pid], c.z[pid], rgba, scalar};
  return true;
}

const GpuPoint20* OctreeIndex::node_points(uint32_t node_id, uint32_t& out_count, std::vector<GpuPoint20>& scratch) const {
  out_count = node_point_count(node_id);
  if (out_count == 0 || !node_intact(node_id)) {
    out_count = 0;
    return nullptr;
  }
  if (is_mmap_backed) {
    return reinterpret_cast<const GpuPoint20*>(mapped_file.data() + mapped_payload_base_offset +
                                               nodes[node_id].payload_byte_offset);
  }
  if (scratch.size() < out_count) scratch.resize(out_count);
  copy_node_points(node_id, scratch.data());
  return scratch.data();
}

} // namespace cnori
