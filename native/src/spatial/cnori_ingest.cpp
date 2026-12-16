// H-27b2: streaming ingest into `.cnori` v2 (see cnori/cnori_ingest.hpp for the passes).
//
// How the nodes above level L are replayed (facts from the builder, octree_builder.cpp):
//  - the radix sort is stable, so points sharing a code stay in input order;
//  - node ids are breadth-first, and within one level that is the Morton order of the cells;
//  - (BL-102: the builder samples evenly in space below `rank_lod_levels`; the whole-file build
//    matches this file when that option is L, as the H-27b2 parity test sets it)
//  - a split node with C points keeps keep = min(lod, C) of them: rank t of its sequence is picked
//    iff floor((t + 1) * keep / C) > floor(t * keep / C), and becomes its floor(t * keep / C)-th
//    point. A rank range [s, s + r) therefore loses floor((s + r) keep / C) - floor(s keep / C);
//  - a node splits iff C > max_node_points and its level < max_depth; otherwise it keeps all C.
// A level-L cell's points form a contiguous rank range in every ancestor's sequence, so one
// Morton-order walk over the cells gives, per cell and level, the start rank `s` and the count
// `r` still there; consecutive cells of one ancestor land in consecutive slots of its point list.

#include "cnori/cnori_ingest.hpp"

#include "cnori/cache_budget.hpp"
#include "cnori/checksum.hpp"
#include "cnori/file_io.hpp"
#include "cnori/platform.hpp"
#include "cnori/simd_kernels.hpp"
#include "cnori/simd_probe.hpp"
#include "cnori_v2_format.hpp"
#include "octree_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <filesystem>
#include <limits>
#include <unordered_map>
#include <vector>

namespace cnori {

namespace {

using namespace octree_detail;

constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();
constexpr uint32_t kMaxHistogramLevel = 7;  // 8^7 = 2M cells, 8 MiB of counts

// ------------------------------------------------------------------------------------------------
// Columns of a batch, in the order `save_cnori` writes them
// ------------------------------------------------------------------------------------------------

struct ColSpec {
  CnoriColumnKind kind;
  uint32_t elem;
  size_t sf = 0;  // scalar-field index
};

std::vector<ColSpec> columns_of(const PointBatchSchema& s) {
  std::vector<ColSpec> cols;
  auto add = [&](CnoriColumnKind k, size_t sf = 0) { cols.push_back({k, cnori_v2::elem_bytes_of(k), sf}); };
  add(CnoriColumnKind::X);
  add(CnoriColumnKind::Y);
  add(CnoriColumnKind::Z);
  if (s.rgb) {
    add(CnoriColumnKind::R);
    add(CnoriColumnKind::G);
    add(CnoriColumnKind::B);
  }
  if (s.normals) {
    add(CnoriColumnKind::NX);
    add(CnoriColumnKind::NY);
    add(CnoriColumnKind::NZ);
  }
  if (s.intensity) add(CnoriColumnKind::Intensity);
  if (s.classification) add(CnoriColumnKind::Classification);
  if (s.las_info) add(CnoriColumnKind::LasInfo);
  if (s.gps_time) add(CnoriColumnKind::GpsTime);
  for (size_t i = 0; i < s.scalar_fields.size(); ++i) add(CnoriColumnKind::ScalarField, i);
  return cols;
}

/// The batch's data for column `k` and its element count (0 if the batch lacks it).
const uint8_t* column_of(const PointCloud& c, const ColSpec& k, size_t& count) {
  auto take = [&](const auto& col) {
    count = col.size();
    return reinterpret_cast<const uint8_t*>(col.data());
  };
  switch (k.kind) {
    case CnoriColumnKind::X: return take(c.x);
    case CnoriColumnKind::Y: return take(c.y);
    case CnoriColumnKind::Z: return take(c.z);
    case CnoriColumnKind::R: return take(c.r);
    case CnoriColumnKind::G: return take(c.g);
    case CnoriColumnKind::B: return take(c.b);
    case CnoriColumnKind::NX: return take(c.nx);
    case CnoriColumnKind::NY: return take(c.ny);
    case CnoriColumnKind::NZ: return take(c.nz);
    case CnoriColumnKind::Intensity: return take(c.intensity);
    case CnoriColumnKind::Classification: return take(c.classification);
    case CnoriColumnKind::LasInfo: return take(c.las_info);
    case CnoriColumnKind::GpsTime: return take(c.gps_time);
    case CnoriColumnKind::ScalarField:
      if (k.sf < c.scalar_fields.size()) return take(c.scalar_fields[k.sf].values);
      break;
  }
  count = 0;
  return nullptr;
}

void merge_minmax(MinMaxResult& acc, const MinMaxResult& b) noexcept {
  if (!b.valid) return;
  if (!acc.valid) {
    acc = b;
    return;
  }
  if (b.min_val < acc.min_val) acc.min_val = b.min_val;
  if (b.max_val > acc.max_val) acc.max_val = b.max_val;
}

void gather_elems(uint32_t elem, const uint8_t* base, const uint32_t* ids, uint8_t* dst, size_t cnt) noexcept {
  switch (elem) {
    case 1:
      for (size_t k = 0; k < cnt; ++k) dst[k] = base[ids[k]];
      break;
    case 4: {
      const auto* s = reinterpret_cast<const uint32_t*>(base);
      auto* d = reinterpret_cast<uint32_t*>(dst);
      for (size_t k = 0; k < cnt; ++k) d[k] = s[ids[k]];
      break;
    }
    default: {
      const auto* s = reinterpret_cast<const uint64_t*>(base);
      auto* d = reinterpret_cast<uint64_t*>(dst);
      for (size_t k = 0; k < cnt; ++k) d[k] = s[ids[k]];
      break;
    }
  }
}

void encode_parallel(const float* x, const float* y, const float* z, size_t n, const AABB3f& cubic, uint64_t* codes,
                     const CancellationToken* cancel) {
  ThreadPool::global().parallel_for(
      n, 65536,
      [&](size_t b, size_t e, uint32_t) { morton3d_encode(x + b, y + b, z + b, e - b, cubic, codes + b); }, cancel);
}

// ------------------------------------------------------------------------------------------------
// The octree above level L, and the walk over the level-L cells
// ------------------------------------------------------------------------------------------------

/// A node of the final octree, per level in breadth-first (= Morton) order.
struct GNode {
  uint32_t parent = kNone;  // index in the previous level's list
  uint8_t octant = 0;
  uint32_t subtree = 0;     // C: points reaching this node
  uint32_t point_count = 0;
  float min[3] = {0.0f, 0.0f, 0.0f};
  float size = 0.0f;
  // Replayed nodes (levels < L):
  uint32_t prefix = 0;      // cell id at this level
  uint32_t keep = 0;
  bool split = false;
  uint64_t first_slot = 0;  // set once every node is known
};

/// One level of a cell's route: the ancestor at this level, the cell's start rank in its
/// sequence and the points of the cell still there.
struct RouteStep {
  uint32_t node;
  uint64_t s;
  uint32_t r;
};

/// Walks the level-L cells in Morton order and yields each cell's route through the replayed
/// levels. Must see every cell, in order, once per pass.
class CellWalker {
public:
  CellWalker(const std::vector<std::vector<GNode>>& levels, uint32_t L) : levels_(levels), L_(L), cur_(L, 0), run_(L, 0) {}

  /// Fills `route` (one step per level the cell reaches) for cell `cell` with `h` points. Returns
  /// the points left for the cell's level-L node; 0 when an ancestor took them all. `absorbed`
  /// is true when a leaf ancestor (the last step) keeps every remaining point.
  uint32_t step(uint32_t cell, uint32_t h, std::vector<RouteStep>& route, bool& absorbed) {
    route.clear();
    absorbed = false;
    uint32_t r = h;
    for (uint32_t l = 0; l < L_; ++l) {
      const auto& lev = levels_[l];
      const uint32_t pref = cell >> (3 * (L_ - l));
      size_t& c = cur_[l];
      while (c < lev.size() && lev[c].prefix < pref) {
        ++c;
        run_[l] = 0;
      }
      if (c >= lev.size() || lev[c].prefix != pref || r == 0) return 0;  // nothing of the cell reaches here
      const GNode& node = lev[c];
      const uint64_t s = run_[l];
      run_[l] += r;
      route.push_back({static_cast<uint32_t>(c), s, r});
      if (!node.split) {
        absorbed = true;
        return 0;
      }
      r -= static_cast<uint32_t>(picks_in(s, r, node.keep, node.subtree));
    }
    return r;
  }

private:
  const std::vector<std::vector<GNode>>& levels_;
  uint32_t L_;
  std::vector<size_t> cur_;
  std::vector<uint64_t> run_;
};

/// BL-068: the histogram built on the header's frame is valid only for the very same frame.
bool same_frame(const RootFrame& a, const RootFrame& b) noexcept {
  return a.cubic.valid == b.cubic.valid && a.cubic.min_x == b.cubic.min_x && a.cubic.min_y == b.cubic.min_y &&
         a.cubic.min_z == b.cubic.min_z && a.cubic.max_x == b.cubic.max_x && a.cubic.max_y == b.cubic.max_y &&
         a.cubic.max_z == b.cubic.max_z && a.root_size == b.root_size;
}

/// BL-092: refuses to start (or to write the output) when the volume holding `out_path` has less
/// than `need` bytes free. `test_free` (options) replaces the OS's answer; an OS that cannot say
/// lets the ingest go on (a later write failure still ends it cleanly).
bool disk_has_room(const std::string& out_path, uint64_t need, uint64_t test_free, std::string& err) {
  uint64_t free_bytes = test_free;
  std::filesystem::path dir = utf8_path(out_path).parent_path();
  if (dir.empty()) dir = std::filesystem::current_path();
  if (free_bytes == 0) {
    std::error_code ec;
    const auto sp = std::filesystem::space(dir, ec);
    if (ec) return true;
    free_bytes = sp.available;
  }
  if (free_bytes >= need) return true;
  const double gib = 1024.0 * 1024.0 * 1024.0;
  char buf[160];
  std::snprintf(buf, sizeof buf, "needs about %.1f GB, %.1f GB free", static_cast<double>(need) / gib,
                static_cast<double>(free_bytes) / gib);
  err = "Not enough free disk space to stream this file into " + path_to_utf8(dir) + " (" + buf +
        "). Free some space on that drive and open the file again.";
  return false;
}

// ------------------------------------------------------------------------------------------------
// The ingest
// ------------------------------------------------------------------------------------------------

struct SpillChunk {
  uint64_t offset;
  uint32_t count;
};

/// Removes the spill file however the ingest ends.
struct SpillFile {
  std::string path;
  PositionalFile file;
  ~SpillFile() {
    file.close();
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove(utf8_path(path), ec);
    }
  }
};

class Ingest {
public:
  Ingest(PointBatchReader& rd, size_t scan, const CnoriIngestOptions& opts, const CancellationToken* cancel,
         ProgressReporter* progress)
      : rd_(rd), scan_(scan), opts_(opts), cancel_(cancel), progress_(progress), p_(split_params(opts.octree)) {}

  CnoriIngestResult run(const std::string& out_path);

private:
  bool cancelled() const { return cancel_ && cancel_->is_cancelled(); }
  bool fail(const std::string& e) {
    if (error_.empty()) error_ = e;
    return false;
  }
  template <typename Fn>
  bool for_each_batch(Fn&& fn);

  struct BoundsAcc {
    MinMaxResult x, y, z;
    uint64_t n = 0;
  };
  void bounds_begin(BoundsAcc& acc);
  bool bounds_add(BoundsAcc& acc, const PointCloud& c);
  void bounds_end(const BoundsAcc& acc);
  bool pass_bounds();
  bool pass_histogram(bool with_bounds);
  void replay();
  bool pass_spill();
  bool load_bucket(size_t b, size_t ncols);
  bool build_bucket(size_t b, bool route);
  bool pass_structure();
  void assemble();
  void plan();
  bool pass_write();
  bool write_runs();
  bool seal();

  PointBatchReader& rd_;
  size_t scan_;
  const CnoriIngestOptions& opts_;
  const CancellationToken* cancel_;
  ProgressReporter* progress_;
  SplitParams p_;
  std::string error_;
  bool cancel_seen_ = false;
  CnoriIngestStats stats_;

  PointBatchSchema schema_;
  std::vector<ColSpec> cols_;
  uint32_t row_bytes_ = 0;
  uint64_t n_ = 0;
  AABB3f bounds_{};
  MinMaxResult int_mm_{};
  std::vector<MinMaxResult> sf_mm_;
  RootFrame frame_{};
  float scalar_min_ = 0.0f, scalar_max_ = 1.0f;

  uint32_t L_ = 0;
  std::vector<uint32_t> cell_ids_;  // non-empty level-L cells, ascending
  std::vector<uint32_t> cell_h_;
  std::vector<size_t> bucket_first_cell_;  // + one past the last
  std::vector<uint32_t> bucket_start_id_;
  std::vector<uint64_t> bucket_pts_;

  std::vector<std::vector<GNode>> levels_;
  std::unique_ptr<CellWalker> walker_;
  std::vector<uint32_t> seed_parent_;   // per seed of the current bucket: its level L-1 parent
  std::vector<uint32_t> next_in_level_;  // pass 5: the next node of each level to meet
  std::vector<uint64_t> level_offset_;
  uint32_t node_count_ = 0;
  uint32_t max_depth_ = 0;
  std::vector<OctreeNodeRecord> records_;

  SpillFile spill_;
  std::vector<std::vector<SpillChunk>> chunks_;

  // Per-bucket working set.
  std::vector<AlignedBuffer<uint8_t, 64>> colbuf_;
  AlignedBuffer<uint64_t, 64> codes_;
  AlignedBuffer<uint32_t, 64> ids_;
  std::vector<TempNode> tnodes_;
  struct Run {
    uint64_t slot;
    std::vector<uint32_t> ids;
  };
  std::vector<Run> runs_;

  cnori_v2::Header hdr_{};
  std::vector<cnori_v2::ColumnRecord> recs_;
  std::vector<uint8_t> meta_;
  PositionalFile out_;
  std::string out_tmp_;
};

template <typename Fn>
bool Ingest::for_each_batch(Fn&& fn) {
  rd_.rewind();
  PointBatch b;
  while (rd_.next(b, opts_.batch_points, cancel_)) {
    if (b.scan < scan_) continue;
    if (b.scan > scan_) return true;
    if (!fn(b.cloud)) return false;
    if (cancelled()) {
      cancel_seen_ = true;
      return false;
    }
  }
  if (rd_.cancelled()) {
    cancel_seen_ = true;
    return false;
  }
  if (!rd_.error().empty()) return fail(rd_.error());
  return true;
}

void Ingest::bounds_begin(BoundsAcc& acc) {
  acc = BoundsAcc{};
  int_mm_ = MinMaxResult{};
  sf_mm_.assign(schema_.scalar_fields.size(), MinMaxResult{});
}

bool Ingest::bounds_add(BoundsAcc& acc, const PointCloud& c) {
  const size_t m = c.size();
  acc.n += m;
  if (m == 0) return true;
  merge_minmax(acc.x, compute_minmax_f32(c.x.data(), m));
  merge_minmax(acc.y, compute_minmax_f32(c.y.data(), m));
  merge_minmax(acc.z, compute_minmax_f32(c.z.data(), m));
  if (schema_.intensity) {
    if (c.intensity.size() != m) return fail("a batch lacks the intensity column");
    merge_minmax(int_mm_, compute_minmax_f32(c.intensity.data(), m));
  }
  if (c.scalar_fields.size() != schema_.scalar_fields.size()) return fail("a batch lacks a scalar field");
  for (size_t i = 0; i < sf_mm_.size(); ++i) {
    const auto& v = c.scalar_fields[i].values;
    if (v.size() != m) return fail("a batch lacks a scalar field");
    merge_minmax(sf_mm_[i], compute_minmax_f32(v.data(), m));
  }
  return true;
}

void Ingest::bounds_end(const BoundsAcc& acc) {
  bounds_ = AABB3f{};
  // As PointCloud::recompute_bounds: valid only when every axis has a non-NaN value.
  if (acc.x.valid && acc.y.valid && acc.z.valid) {
    bounds_.min_x = acc.x.min_val;
    bounds_.min_y = acc.y.min_val;
    bounds_.min_z = acc.z.min_val;
    bounds_.max_x = acc.x.max_val;
    bounds_.max_y = acc.y.max_val;
    bounds_.max_z = acc.z.max_val;
    bounds_.valid = true;
  }
}

bool Ingest::pass_bounds() {
  BoundsAcc acc;
  bounds_begin(acc);
  const bool ok = for_each_batch([&](const PointCloud& c) {
    if (!bounds_add(acc, c)) return false;
    report_progress(progress_, 0.0f, "Ingest: bounds");
    return true;
  });
  if (!ok) return false;
  n_ = acc.n;
  bounds_end(acc);
  return true;
}

bool Ingest::pass_histogram(bool with_bounds) {
  // BL-068: `with_bounds` also takes the exact bounds and value ranges in this pass (the frame
  // came from the header); run() checks them against that frame.
  BoundsAcc exact_box;
  if (with_bounds) bounds_begin(exact_box);
  // The fallback after a header frame runs this pass a second time.
  cell_ids_.clear();
  cell_h_.clear();
  bucket_first_cell_.clear();
  bucket_start_id_.clear();
  bucket_pts_.clear();
  const uint32_t lmax = std::min(kMaxHistogramLevel, p_.max_depth);
  const unsigned shift = 63 - 3 * lmax;
  std::vector<uint32_t> hist(size_t{1} << (3 * lmax), 0);
  AlignedBuffer<uint64_t, 64> codes;
  uint64_t seen = 0;
  const bool ok = for_each_batch([&](const PointCloud& c) {
    const size_t m = c.size();
    seen += m;
    if (m == 0) return true;
    // Bounded before the histogram is touched: n_ fits uint32, so no count can wrap.
    if (seen > n_) return fail("the file changed while it was ingested (point count differs between passes)");
    if (with_bounds && !bounds_add(exact_box, c)) return false;
    codes.resize_uninitialized(m);
    encode_parallel(c.x.data(), c.y.data(), c.z.data(), m, frame_.cubic, codes.data(), cancel_);
    const uint64_t* cd = codes.data();
    for (size_t i = 0; i < m; ++i) ++hist[static_cast<size_t>(cd[i] >> shift)];
    report_progress(progress_, 0.15f, "Ingest: cell histogram");
    return true;
  });
  if (!ok) return false;
  // Review (re-review F-01): every later pass sizes itself from n_ and these counts.
  if (seen != n_) return fail("the file changed while it was ingested (point count differs between passes)");
  if (with_bounds) bounds_end(exact_box);

  // Bucket capacity from the budget: a bucket holds its rows, codes, ids, the radix sort's copies
  // and the node / slot lists (about row + 32 B per point), next to one batch and its partition.
  const uint64_t budget = opts_.ram_budget_bytes ? opts_.ram_budget_bytes : CacheBudget::global().limit();
  // A batch never holds more than the scan (review F-03: an unbounded batch size overflowed this).
  const uint64_t eff_batch = std::min<uint64_t>(opts_.batch_points, n_);
  const uint64_t reserve = eff_batch * (uint64_t{row_bytes_} * 2 + 8) + hist.size() * 8;
  const uint64_t per_point = uint64_t{row_bytes_} + 32;
  uint64_t cap = opts_.bucket_points;
  if (cap == 0) cap = std::max<uint64_t>(65536, budget > reserve ? (budget - reserve) / per_point : 0);
  stats_.bucket_capacity = cap;

  // The smallest L whose largest cell fits a bucket (coarser levels sum groups of 8 cells).
  std::vector<std::vector<uint32_t>> per_level(lmax + 1);
  per_level[lmax] = std::move(hist);
  for (uint32_t l = lmax; l > 0; --l) {
    const auto& fine = per_level[l];
    auto& coarse = per_level[l - 1];
    coarse.assign(fine.size() / 8, 0);
    for (size_t i = 0; i < fine.size(); ++i) coarse[i >> 3] += fine[i];
  }
  L_ = lmax;
  for (uint32_t l = 0; l <= lmax; ++l) {
    const auto& lev = per_level[l];
    if (*std::max_element(lev.begin(), lev.end()) <= cap) {
      L_ = l;
      break;
    }
  }
  const auto& h = per_level[L_];
  for (size_t i = 0; i < h.size(); ++i) {
    if (h[i] == 0) continue;
    cell_ids_.push_back(static_cast<uint32_t>(i));
    cell_h_.push_back(h[i]);
  }
  per_level.clear();

  // Buckets: runs of whole cells up to the capacity (a larger cell is a bucket of its own).
  uint64_t acc = 0;
  for (size_t i = 0; i < cell_ids_.size(); ++i) {
    if (bucket_first_cell_.empty() || (acc > 0 && acc + cell_h_[i] > cap)) {
      bucket_first_cell_.push_back(i);
      bucket_start_id_.push_back(cell_ids_[i]);
      bucket_pts_.push_back(0);
      acc = 0;
    }
    acc += cell_h_[i];
    bucket_pts_.back() += cell_h_[i];
  }
  bucket_first_cell_.push_back(cell_ids_.size());
  stats_.level = L_;
  stats_.buckets = static_cast<uint32_t>(bucket_pts_.size());
  stats_.largest_bucket = *std::max_element(bucket_pts_.begin(), bucket_pts_.end());
  stats_.over_budget = stats_.largest_bucket > cap;
  return true;
}

void Ingest::replay() {
  levels_.assign(std::max<size_t>(L_ + 1, 1), {});
  std::vector<uint32_t> r = cell_h_;
  std::vector<uint8_t> alive(cell_ids_.size(), 1);
  for (uint32_t l = 0; l < L_; ++l) {
    const unsigned sh = 3 * (L_ - l);
    auto& lev = levels_[l];
    size_t pp = 0;  // parent cursor in levels_[l - 1]
    for (size_t i = 0; i < cell_ids_.size();) {
      const uint32_t pref = cell_ids_[i] >> sh;
      size_t j = i;
      uint64_t c = 0;
      while (j < cell_ids_.size() && (cell_ids_[j] >> sh) == pref) {
        if (alive[j]) c += r[j];
        ++j;
      }
      if (c == 0) {
        for (size_t k = i; k < j; ++k) alive[k] = 0;
        i = j;
        continue;
      }
      GNode nd;
      nd.prefix = pref;
      nd.subtree = static_cast<uint32_t>(c);
      if (l == 0) {
        nd.min[0] = frame_.cubic.min_x;
        nd.min[1] = frame_.cubic.min_y;
        nd.min[2] = frame_.cubic.min_z;
        nd.size = frame_.root_size;
      } else {
        const auto& up = levels_[l - 1];
        while (pp + 1 < up.size() && up[pp].prefix < (pref >> 3)) ++pp;
        nd.parent = static_cast<uint32_t>(pp);
        nd.octant = static_cast<uint8_t>(pref & 7u);
        child_cell(up[pp].min, up[pp].size, nd.octant, nd.min, nd.size);
      }
      nd.split = c > p_.max_node_pts && l < p_.max_depth;
      if (nd.split) {
        nd.keep = static_cast<uint32_t>(std::min<uint64_t>(p_.lod_pts, c));
        nd.point_count = nd.keep;
        uint64_t s = 0;
        for (size_t k = i; k < j; ++k) {
          if (!alive[k]) continue;
          const uint64_t picks = picks_in(s, r[k], nd.keep, c);
          s += r[k];
          r[k] -= static_cast<uint32_t>(picks);
        }
      } else {
        nd.point_count = nd.subtree;
        for (size_t k = i; k < j; ++k) alive[k] = 0;
      }
      lev.push_back(nd);
      i = j;
    }
  }
}

bool Ingest::pass_spill() {
  std::string err;
  if (!spill_.file.create(spill_.path, &err, /*scratch=*/true)) return fail(err);
  chunks_.assign(bucket_pts_.size(), {});
  const unsigned shift = 63 - 3 * L_;
  AlignedBuffer<uint64_t, 64> codes;
  std::vector<uint32_t> bucket_of, perm;
  std::vector<uint8_t> part;
  uint64_t spill_end = 0;
  std::vector<uint64_t> seen(bucket_pts_.size(), 0);
  const bool ok = for_each_batch([&](const PointCloud& c) {
    const size_t m = c.size();
    if (m == 0) return true;
    std::vector<const uint8_t*> src(cols_.size());
    for (size_t k = 0; k < cols_.size(); ++k) {
      size_t cnt = 0;
      src[k] = column_of(c, cols_[k], cnt);
      if (cnt != m) return fail("a batch lacks a column its scan declares");
    }
    codes.resize_uninitialized(m);
    encode_parallel(c.x.data(), c.y.data(), c.z.data(), m, frame_.cubic, codes.data(), cancel_);
    // Counting sort of the batch by bucket (stable: input order within a bucket).
    const size_t nb = bucket_pts_.size();
    std::vector<uint64_t> count(nb + 1, 0);
    bucket_of.resize(m);
    for (size_t i = 0; i < m; ++i) {
      const uint32_t cell = static_cast<uint32_t>(codes[i] >> shift);
      // A cell before the first bucket can only come from a file that changed since pass 2 (review F-01).
      const auto it = std::upper_bound(bucket_start_id_.begin(), bucket_start_id_.end(), cell);
      if (it == bucket_start_id_.begin()) return fail("the file changed while it was ingested (a point left the bounds)");
      const size_t b = static_cast<size_t>(it - bucket_start_id_.begin()) - 1;
      bucket_of[i] = static_cast<uint32_t>(b);
      ++count[b + 1];
    }
    for (size_t b = 0; b < nb; ++b) count[b + 1] += count[b];
    perm.resize(m);
    {
      std::vector<uint64_t> at(count.begin(), count.end() - 1);
      for (size_t i = 0; i < m; ++i) perm[static_cast<size_t>(at[bucket_of[i]]++)] = static_cast<uint32_t>(i);
    }
    // Segment of bucket b: its points' columns one after another (X, Y, Z first).
    part.resize(m * row_bytes_);
    ThreadPool::global().parallel_for(nb, 1, [&](size_t b0, size_t b1, uint32_t) {
      for (size_t b = b0; b < b1; ++b) {
        const size_t cnt = static_cast<size_t>(count[b + 1] - count[b]);
        if (cnt == 0) continue;
        uint8_t* dst = part.data() + static_cast<size_t>(count[b]) * row_bytes_;
        const uint32_t* ids = perm.data() + count[b];
        for (size_t k = 0; k < cols_.size(); ++k) {
          gather_elems(cols_[k].elem, src[k], ids, dst, cnt);
          dst += cnt * cols_[k].elem;
        }
      }
    });
    if (!spill_.file.write_at(spill_end, part.data(), part.size())) return fail("Failed to write the ingest spill file");
    for (size_t b = 0; b < nb; ++b) {
      const uint64_t cnt = count[b + 1] - count[b];
      if (cnt == 0) continue;
      chunks_[b].push_back({spill_end + count[b] * row_bytes_, static_cast<uint32_t>(cnt)});
      seen[b] += cnt;
    }
    spill_end += part.size();
    report_progress(progress_, 0.3f, "Ingest: spill");
    return true;
  });
  if (!ok) return false;
  stats_.spill_bytes = spill_end;
  if (seen != bucket_pts_) return fail("the file changed while it was ingested (point counts differ between passes)");
  return true;
}

/// Loads bucket `b`'s first `ncols` columns (3: x / y / z only) into `colbuf_`.
bool Ingest::load_bucket(size_t b, size_t ncols) {
  const size_t pts = static_cast<size_t>(bucket_pts_[b]);
  colbuf_.resize(cols_.size());
  for (size_t k = 0; k < ncols; ++k) colbuf_[k].resize_uninitialized(pts * cols_[k].elem);
  size_t at = 0;
  std::vector<uint8_t> seg;
  for (const SpillChunk& ch : chunks_[b]) {
    size_t bytes = 0;
    for (size_t k = 0; k < ncols; ++k) bytes += size_t{ch.count} * cols_[k].elem;
    seg.resize(bytes);
    if (!spill_.file.read_at(ch.offset, seg.data(), bytes)) return fail("Failed to read the ingest spill file");
    const uint8_t* p = seg.data();
    for (size_t k = 0; k < ncols; ++k) {
      const size_t len = size_t{ch.count} * cols_[k].elem;
      std::memcpy(colbuf_[k].data() + at * cols_[k].elem, p, len);
      p += len;
    }
    at += ch.count;
    if (cancelled()) {
      cancel_seen_ = true;
      return false;
    }
  }
  return true;
}

/// Sorts bucket `b` (x / y / z loaded), removes the ancestors' picks cell by cell and splits its
/// level-L subtrees into `tnodes_`. With `route`, also collects every point's slot run
/// (ancestor picks, leaf ancestors, and the subtree nodes) into `runs_`.
bool Ingest::build_bucket(size_t b, bool route) {
  const size_t pts = static_cast<size_t>(bucket_pts_[b]);
  const float* x = reinterpret_cast<const float*>(colbuf_[0].data());
  const float* y = reinterpret_cast<const float*>(colbuf_[1].data());
  const float* z = reinterpret_cast<const float*>(colbuf_[2].data());
  codes_.resize_uninitialized(pts);
  ids_.resize_uninitialized(pts);
  encode_parallel(x, y, z, pts, frame_.cubic, codes_.data(), cancel_);
  for (size_t i = 0; i < pts; ++i) ids_[i] = static_cast<uint32_t>(i);
  parallel_radix_sort_morton(codes_, ids_, cancel_);
  if (cancelled()) {
    cancel_seen_ = true;
    return false;
  }

  tnodes_.clear();
  runs_.clear();
  std::vector<RangeTask> seeds;
  std::vector<uint32_t> seed_parent;
  std::unordered_map<uint64_t, size_t> anc_run;  // (level, node) -> index in runs_
  std::vector<RouteStep> path;
  const unsigned shift = 63 - 3 * L_;
  uint64_t* cd = codes_.data();
  uint32_t* id = ids_.data();
  size_t cb = 0;
  for (size_t k = bucket_first_cell_[b]; k < bucket_first_cell_[b + 1]; ++k) {
    const uint32_t cell = cell_ids_[k];
    const uint32_t h = cell_h_[k];
    if (cb + h > pts || (cd[cb] >> shift) != cell || (cd[cb + h - 1] >> shift) != cell) {
      return fail("the file changed while it was ingested (cell contents differ between passes)");
    }
    bool absorbed = false;  // the route's last step is a leaf ancestor
    const uint32_t left = walker_->step(cell, h, path, absorbed);
    // Walk the ancestors: each split one removes its picks from the front of [cb, cb + r).
    for (size_t st = 0; st < path.size(); ++st) {
      const RouteStep& rs = path[st];
      const GNode& node = levels_[st][rs.node];
      Run* run = nullptr;
      if (route) {
        const uint64_t key = (uint64_t{static_cast<uint32_t>(st)} << 32) | rs.node;
        auto it = anc_run.find(key);
        if (it == anc_run.end()) {
          it = anc_run.emplace(key, runs_.size()).first;
          runs_.push_back({0, {}});
        }
        run = &runs_[it->second];
      }
      if (!node.split) {  // a leaf ancestor keeps the rest, ranks s .. s + r
        if (run) {
          const uint64_t slot = node.first_slot + rs.s;
          if (run->ids.empty()) run->slot = slot;
          if (run->slot + run->ids.size() != slot) return fail("internal error: ingest slots are not contiguous");
          run->ids.insert(run->ids.end(), id + cb, id + cb + rs.r);
        }
        break;
      }
      bool contiguous = true;
      const size_t kept = remove_picks(cd, id, cb, rs.r, rs.s, node.keep, node.subtree, [&](uint32_t pid, uint64_t pos) {
        if (!run) return;
        const uint64_t slot = node.first_slot + pos;
        if (run->ids.empty()) run->slot = slot;
        if (run->slot + run->ids.size() != slot) contiguous = false;
        run->ids.push_back(pid);
      });
      if (!contiguous) return fail("internal error: ingest slots are not contiguous");
      if (kept != rs.r - picks_in(rs.s, rs.r, node.keep, node.subtree)) return fail("internal error: ingest pick count mismatch");
    }
    if (left > 0) {
      TempNode tn{};
      tn.level = static_cast<uint8_t>(L_);
      tn.octant = static_cast<uint8_t>(L_ == 0 ? 0 : (cell & 7u));
      float mn[3];
      float sz = 0.0f;
      uint32_t parent = kNone;
      if (L_ == 0) {
        mn[0] = frame_.cubic.min_x;
        mn[1] = frame_.cubic.min_y;
        mn[2] = frame_.cubic.min_z;
        sz = frame_.root_size;
      } else {
        parent = path.back().node;
        const GNode& up = levels_[L_ - 1][parent];
        child_cell(up.min, up.size, tn.octant, mn, sz);
      }
      tn.min_x = mn[0];
      tn.min_y = mn[1];
      tn.min_z = mn[2];
      tn.cell_size = sz;
      seeds.push_back({static_cast<uint32_t>(tnodes_.size()), cb, cb + left});
      seed_parent.push_back(parent);
      tnodes_.push_back(std::move(tn));
    }
    cb += h;
  }
  if (cb != pts) return fail("the file changed while it was ingested (bucket size differs between passes)");

  uint32_t depth = 0;
  if (!split_frontier(cd, id, tnodes_, std::move(seeds), p_, cancel_, depth)) {
    cancel_seen_ = true;
    return false;
  }
  seed_parent_ = std::move(seed_parent);
  return true;
}

bool Ingest::pass_structure() {
  walker_ = std::make_unique<CellWalker>(levels_, L_);
  for (size_t b = 0; b < bucket_pts_.size(); ++b) {
    if (!load_bucket(b, 3) || !build_bucket(b, false)) return false;
    // Append the bucket's nodes to their levels: seeds first (level L), then breadth-first.
    std::vector<uint32_t> gidx(tnodes_.size());
    for (size_t i = 0; i < tnodes_.size(); ++i) {
      const TempNode& tn = tnodes_[i];
      if (levels_.size() <= tn.level) levels_.resize(size_t{tn.level} + 1);
      auto& lev = levels_[tn.level];
      GNode g;
      g.parent = tn.parent_id < 0 ? seed_parent_[i] : gidx[static_cast<size_t>(tn.parent_id)];
      g.octant = tn.octant;
      g.subtree = tn.subtree_points;
      g.point_count = static_cast<uint32_t>(tn.point_indices.size());
      g.min[0] = tn.min_x;
      g.min[1] = tn.min_y;
      g.min[2] = tn.min_z;
      g.size = tn.cell_size;
      gidx[i] = static_cast<uint32_t>(lev.size());
      lev.push_back(g);
    }
    report_progress(progress_, 0.5f + 0.15f * static_cast<float>(b + 1) / static_cast<float>(bucket_pts_.size()),
                    "Ingest: octree structure");
  }
  tnodes_.clear();
  return true;
}

/// Node ids, slots and records, once every node is known.
void Ingest::assemble() {
  while (!levels_.empty() && levels_.back().empty()) levels_.pop_back();
  level_offset_.assign(levels_.size() + 1, 0);
  for (size_t l = 0; l < levels_.size(); ++l) level_offset_[l + 1] = level_offset_[l] + levels_[l].size();
  node_count_ = static_cast<uint32_t>(level_offset_.back());
  max_depth_ = levels_.empty() ? 0 : static_cast<uint32_t>(levels_.size() - 1);
  records_.assign(node_count_, OctreeNodeRecord{});
  uint64_t slot = 0;
  for (size_t l = 0; l < levels_.size(); ++l) {
    for (size_t i = 0; i < levels_[l].size(); ++i) {
      GNode& g = levels_[l][i];
      g.first_slot = slot;
      const uint32_t nid = static_cast<uint32_t>(level_offset_[l] + i);
      OctreeNodeRecord& rec = records_[nid];
      rec.node_id = nid;
      rec.parent_id = g.parent == kNone ? -1 : static_cast<int32_t>(level_offset_[l - 1] + g.parent);
      rec.level = static_cast<uint8_t>(l);
      rec.point_count = g.point_count;
      rec.subtree_points = g.subtree;
      rec.payload_byte_offset = slot * sizeof(GpuPoint20);
      set_node_geometry(rec, g.min[0], g.min[1], g.min[2], g.size);
      if (rec.parent_id >= 0) {
        OctreeNodeRecord& up = records_[static_cast<size_t>(rec.parent_id)];
        if (up.child_count == 0) up.first_child_index = nid;
        ++up.child_count;
        up.child_mask = static_cast<uint8_t>(up.child_mask | (1u << g.octant));
      }
      slot += g.point_count;
    }
  }
}

bool Ingest::write_runs() {
  // Adjacent runs (the subtree nodes of one level) become one write.
  std::sort(runs_.begin(), runs_.end(), [](const Run& a, const Run& b) { return a.slot < b.slot; });
  std::vector<Run> merged;
  for (Run& r : runs_) {
    if (r.ids.empty()) continue;
    if (!merged.empty() && merged.back().slot + merged.back().ids.size() == r.slot) {
      merged.back().ids.insert(merged.back().ids.end(), r.ids.begin(), r.ids.end());
    } else {
      merged.push_back(std::move(r));
    }
  }
  runs_ = std::move(merged);
  std::atomic<bool> io_ok{true};
  for (size_t k = 0; k < cols_.size(); ++k) {
    const uint32_t elem = cols_[k].elem;
    const uint8_t* base = colbuf_[k].data();
    const uint64_t col_off = recs_[k].offset;
    ThreadPool::global().parallel_for(runs_.size(), 1, [&](size_t r0, size_t r1, uint32_t) {
      std::vector<uint8_t> stage;
      for (size_t ri = r0; ri < r1; ++ri) {
        const Run& r = runs_[ri];
        stage.resize(r.ids.size() * elem);
        gather_elems(elem, base, r.ids.data(), stage.data(), r.ids.size());
        if (!out_.write_at(col_off + r.slot * elem, stage.data(), stage.size())) io_ok = false;
      }
    });
    if (!io_ok) return fail("Failed while writing .cnori: " + out_tmp_);
  }
  return true;
}

bool Ingest::pass_write() {
  walker_ = std::make_unique<CellWalker>(levels_, L_);
  for (size_t b = 0; b < bucket_pts_.size(); ++b) {
    if (!load_bucket(b, cols_.size()) || !build_bucket(b, true)) return false;
    // The subtree nodes: their global index follows the order they were appended in pass 4.
    for (size_t i = 0; i < tnodes_.size(); ++i) {
      TempNode& tn = tnodes_[i];
      const uint32_t li = next_in_level_[tn.level]++;
      const GNode& g = levels_[tn.level][li];
      if (g.point_count != tn.point_indices.size()) return fail("internal error: ingest node sizes differ between passes");
      if (!tn.point_indices.empty()) runs_.push_back({g.first_slot, std::move(tn.point_indices)});
    }
    if (!write_runs()) return false;
    report_progress(progress_, 0.65f + 0.3f * static_cast<float>(b + 1) / static_cast<float>(bucket_pts_.size()),
                    "Ingest: writing columns");
    if (cancelled()) {
      cancel_seen_ = true;
      return false;
    }
  }
  return true;
}

void Ingest::plan() {
  PointCloud meta_cloud = rd_.prototype(scan_);
  meta_cloud.scalar_fields.clear();
  for (const std::string& name : schema_.scalar_fields) {
    ScalarField sf;
    sf.name = name;
    meta_cloud.scalar_fields.push_back(std::move(sf));
  }
  meta_cloud.point_labels.clear();
  meta_ = cnori_v2::write_meta(meta_cloud, nullptr);

  const float root_min[3] = {frame_.cubic.min_x, frame_.cubic.min_y, frame_.cubic.min_z};
  hdr_ = cnori_v2::make_header(n_, node_count_, max_depth_, static_cast<uint32_t>(cols_.size()),
                               rd_.prototype(scan_).global_shift, bounds_, root_min, frame_.root_size, scalar_min_,
                               scalar_max_);
  recs_.assign(cols_.size(), cnori_v2::ColumnRecord{});
  for (size_t k = 0; k < cols_.size(); ++k) {
    recs_[k].kind = static_cast<uint32_t>(cols_[k].kind);
    if (cols_[k].kind == CnoriColumnKind::ScalarField) {
      const MinMaxResult& mm = sf_mm_[cols_[k].sf];  // as save_cnori: stats always stored
      recs_[k].stat_min = mm.min_val;
      recs_[k].stat_max = mm.max_val;
      recs_[k].flags = mm.valid ? 1u : 0u;
    }
  }
  cnori_v2::plan_layout(hdr_, recs_, meta_.size());
}

bool Ingest::seal() {
  // Node CRCs over the written columns, chained in column order as save_cnori computes them.
  std::vector<uint32_t> node_crc(node_count_, 0);
  {
    MappedFile mf;
    std::string err;
    if (!mf.open(out_tmp_, &err)) return fail(err);
    if (mf.size() != hdr_.file_bytes) return fail("internal error: ingest output size mismatch");
    const uint8_t* file = mf.data();
    ThreadPool::global().parallel_for(
        node_count_, 8,
        [&](size_t a, size_t e, uint32_t) {
          // BL-091: what this worker has checksummed leaves the working set as it goes (advisory:
          // a neighbour still reading a shared edge page just faults it back in).
          MappedColumnReleaser release(file, recs_);
          for (size_t nid = a; nid < e; ++nid) {
            const OctreeNodeRecord& nd = records_[nid];
            if (nd.point_count == 0) continue;
            const uint64_t first = nd.payload_byte_offset / sizeof(GpuPoint20);
            uint32_t crc = 0;
            for (const auto& r : recs_) {
              crc = crc32c(file + r.offset + first * r.elem_bytes, size_t{nd.point_count} * r.elem_bytes, crc);
            }
            node_crc[nid] = crc;
            release.add(first, nd.point_count);
          }
        },
        cancel_);
    if (cancelled()) {
      cancel_seen_ = true;
      return false;
    }
  }
  const std::vector<uint8_t> tables = cnori_v2::seal_tables(hdr_, meta_, recs_, records_.data(), node_crc.data());
  if (!out_.write_at(0, &hdr_, sizeof(hdr_)) || !out_.write_at(sizeof(hdr_), tables.data(), tables.size())) {
    return fail("Failed while writing .cnori: " + out_tmp_);
  }
  out_.close();
  return true;
}

CnoriIngestResult Ingest::run(const std::string& out_path) {
  const double t0 = now_seconds();
  CnoriIngestResult res;
  auto finish = [&](bool ok) {
    res.ok = ok;
    res.cancelled = !ok && (cancel_seen_ || cancelled());
    if (!ok) res.error = res.cancelled ? std::string(kWriteCancelled) : error_;
    res.stats = stats_;
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  };
  if (scan_ >= rd_.scan_count()) {
    fail("scan " + std::to_string(scan_) + " does not exist");
    return finish(false);
  }
  schema_ = rd_.schema(scan_);
  cols_ = columns_of(schema_);
  if (cols_.size() > cnori_v2::kMaxColumns) {
    fail("Too many scalar fields for .cnori (" + std::to_string(schema_.scalar_fields.size()) + ")");
    return finish(false);
  }
  for (const ColSpec& c : cols_) row_bytes_ += c.elem;

  // 1-2. Bounds, then the cell histogram on the frame they give. BL-068: when the header states
  // the bounds (LAS / LAZ), the histogram is built on them and the exact bounds are taken in the
  // same pass; only if they give a different frame does a second histogram pass run. Either way
  // the first full pass settles a LAS file's colour depth.
  AABB3f header_box{};
  const uint64_t declared = rd_.record_count(scan_);
  const bool speculate = opts_.use_header_bounds && declared > 0 &&
                         declared <= std::numeric_limits<uint32_t>::max() && rd_.header_bounds(scan_, header_box);
  if (speculate) {
    n_ = declared;
    frame_ = root_frame(header_box);
    if (!pass_histogram(/*with_bounds=*/true)) return finish(false);
  } else if (!pass_bounds()) {
    return finish(false);
  }
  if (n_ == 0) {
    res.empty_input = true;
    fail("Cannot save an empty point cloud as .cnori");
    return finish(false);
  }
  if (n_ > std::numeric_limits<uint32_t>::max()) {
    fail(".cnori v2 stores at most 2^32 - 1 points per cloud");
    return finish(false);
  }
  stats_.points = n_;
  if (rd_.rgb_pending() && !rd_.resolve_rgb_depth(cancel_)) {
    if (rd_.cancelled()) cancel_seen_ = true;
    fail(rd_.error());
    return finish(false);
  }
  const RootFrame exact = root_frame(bounds_);
  stats_.header_bounds_used = speculate && same_frame(exact, frame_);
  if (!stats_.header_bounds_used) {
    frame_ = exact;
    if (!pass_histogram(/*with_bounds=*/false)) return finish(false);
  }
  scalar_range(schema_.intensity, int_mm_, bounds_, scalar_min_, scalar_max_);
  replay();

  // 3. Spill, next to the output (BL-092: only if the spill and the output both fit).
  std::string disk_err;
  if (!disk_has_room(out_path, ingest_disk_bytes(n_, row_bytes_), opts_.free_disk_bytes, disk_err)) {
    fail(disk_err);
    return finish(false);
  }
  StagedFile staged(out_path);
  out_tmp_ = path_to_utf8(staged.temp_path());
  spill_.path = out_tmp_ + ".spill";
  if (!pass_spill()) return finish(false);

  // 4. Structure below L, then ids, slots and the file layout.
  if (!pass_structure()) return finish(false);
  assemble();
  stats_.node_count = node_count_;
  if (level_offset_.empty() || records_.empty()) {
    fail("internal error: ingest produced no octree");
    return finish(false);
  }
  plan();

  // 5. Columns straight to their slots; then CRCs and tables. The exact size is known now and the
  // spill is on disk: check again, in case something else filled the drive meanwhile.
  std::string err;
  if (opts_.free_disk_bytes == 0 && !disk_has_room(out_path, hdr_.file_bytes, 0, err)) {
    fail(err);
    return finish(false);
  }
  if (!out_.create(out_tmp_, &err)) {
    fail(err);
    return finish(false);
  }
  next_in_level_.assign(levels_.size(), 0);
  if (!pass_write() || !seal()) {
    out_.close();
    return finish(false);
  }
  spill_.file.close();
  if (!staged.commit(&err)) {
    fail(err);
    return finish(false);
  }
  report_progress(progress_, 1.0f, "Ingest done");
  return finish(true);
}

} // namespace

CnoriIngestResult ingest_cnori(PointBatchReader& reader, size_t scan, const std::string& out_path,
                               const CnoriIngestOptions& opts, const CancellationToken* cancel,
                               ProgressReporter* progress) {
  Ingest ing(reader, scan, opts, cancel, progress);
  return ing.run(out_path);
}

uint64_t ingest_disk_bytes(uint64_t points, uint32_t row_bytes) noexcept {
  const uint64_t copy = points * row_bytes;
  return 2 * copy + copy / 32 + (uint64_t{64} << 20);
}

uint32_t ingest_row_bytes(const PointBatchSchema& schema) {
  uint32_t b = 0;
  for (const ColSpec& c : columns_of(schema)) b += c.elem;
  return b;
}

PointFileProbe probe_point_file(const std::string& path, const LoadOptions& load_opts) {
  PointFileProbe p;
  PointCloudFormat fmt = load_opts.format;
  if (fmt == PointCloudFormat::Auto) fmt = detect_format_from_path(path);
  if (fmt != PointCloudFormat::Las && fmt != PointCloudFormat::Laz && fmt != PointCloudFormat::Ply &&
      fmt != PointCloudFormat::E57) {
    p.ok = true;
    return p;
  }
  std::string err;
  auto rd = open_point_batch_reader(path, load_opts, &err);
  if (!rd) {
    p.error = err;
    return p;
  }
  p.ok = true;
  p.streamable = true;
  for (size_t s = 0; s < rd->scan_count(); ++s) {
    const uint64_t records = rd->record_count(s);
    const uint32_t row = ingest_row_bytes(rd->schema(s));
    p.scan_records.push_back(records);
    p.scan_row_bytes.push_back(row);
    p.estimated_bytes += records * row;
  }
  return p;
}

CnoriIngestResult ingest_file_to_cnori(const std::string& in_path, const LoadOptions& load_opts, size_t scan,
                                       const std::string& out_path, const CnoriIngestOptions& opts,
                                       const CancellationToken* cancel, ProgressReporter* progress) {
  std::string err;
  auto rd = open_point_batch_reader(in_path, load_opts, &err);
  if (!rd) {
    CnoriIngestResult res;
    res.error = err;
    return res;
  }
  return ingest_cnori(*rd, scan, out_path, opts, cancel, progress);
}

} // namespace cnori
