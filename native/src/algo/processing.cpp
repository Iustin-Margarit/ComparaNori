#include "cnori/processing.hpp"
#include "cnori/kdtree.hpp"
#include "cnori/platform.hpp"
#include "cnori/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <unordered_map>

namespace cnori {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct VoxelKey {
  int64_t gx, gy, gz;
  bool operator==(const VoxelKey& o) const noexcept {
    return gx == o.gx && gy == o.gy && gz == o.gz;
  }
};

struct VoxelKeyHash {
  size_t operator()(const VoxelKey& k) const noexcept {
    uint64_t h = static_cast<uint64_t>(k.gx) * 73856093ULL ^
                 static_cast<uint64_t>(k.gy) * 19349663ULL ^
                 static_cast<uint64_t>(k.gz) * 83492791ULL;
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33);
    return static_cast<size_t>(h);
  }
};

inline void hsv_to_rgb_u8(float h_deg, float s, float v, uint8_t& r, uint8_t& g, uint8_t& b) noexcept {
  float h = std::fmod(h_deg, 360.0f);
  if (h < 0.0f) h += 360.0f;
  const float c = v * s;
  const float x = c * (1.0f - std::fabs(std::fmod(h / 60.0f, 2.0f) - 1.0f));
  const float m = v - c;
  float rf = 0, gf = 0, bf = 0;
  if (h < 60.0f) { rf = c; gf = x; bf = 0; }
  else if (h < 120.0f) { rf = x; gf = c; bf = 0; }
  else if (h < 180.0f) { rf = 0; gf = c; bf = x; }
  else if (h < 240.0f) { rf = 0; gf = x; bf = c; }
  else if (h < 300.0f) { rf = x; gf = 0; bf = c; }
  else { rf = c; gf = 0; bf = x; }
  r = static_cast<uint8_t>(std::clamp((rf + m) * 255.0f, 0.0f, 255.0f));
  g = static_cast<uint8_t>(std::clamp((gf + m) * 255.0f, 0.0f, 255.0f));
  b = static_cast<uint8_t>(std::clamp((bf + m) * 255.0f, 0.0f, 255.0f));
}

/// Solves a 6x6 symmetric positive-definite linear system Ax = b via Gaussian elimination with partial pivoting.
bool solve_linear_6x6(double A[6][6], double b[6], double x[6]) noexcept {
  double M[6][7];
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) M[r][c] = A[r][c];
    M[r][6] = b[r];
  }
  for (int col = 0; col < 6; ++col) {
    int piv = col;
    double max_v = std::fabs(M[col][col]);
    for (int r = col + 1; r < 6; ++r) {
      const double v = std::fabs(M[r][col]);
      if (v > max_v) { max_v = v; piv = r; }
    }
    if (max_v < 1e-12) return false;
    if (piv != col) {
      for (int c = col; c < 7; ++c) std::swap(M[col][c], M[piv][c]);
    }
    const double inv_p = 1.0 / M[col][col];
    for (int r = col + 1; r < 6; ++r) {
      const double f = M[r][col] * inv_p;
      for (int c = col; c < 7; ++c) M[r][c] -= f * M[col][c];
    }
  }
  for (int r = 5; r >= 0; --r) {
    double s = M[r][6];
    for (int c = r + 1; c < 6; ++c) s -= M[r][c] * x[c];
    x[r] = s / M[r][r];
  }
  return true;
}

/// Fits local quadric z(u,v) = c0 + c1*u + c2*v + c3*u^2 + c4*u*v + c5*v^2 in tangent frame (u,v,n)
/// around point `center`. Returns true on success with refined unit normal & mean/Gaussian curvature.
bool fit_local_quadric(
    const PointCloud& cloud,
    const uint32_t* nb_idx,
    uint32_t nb_count,
    const float center[3],
    const float init_n[3],
    float out_normal[3],
    float& out_residual,
    float& out_mean_curv,
    float& out_gauss_curv) noexcept {
  if (nb_count < 6) return false;

  // Orthonormal tangent basis (u, v, n)
  const double nx = init_n[0], ny = init_n[1], nz = init_n[2];
  double ux = 0, uy = 0, uz = 0;
  if (std::fabs(nz) < 0.9) {
    ux = -ny; uy = nx; uz = 0.0;
  } else {
    ux = 0.0; uy = -nz; uz = ny;
  }
  const double ul = std::sqrt(ux * ux + uy * uy + uz * uz);
  if (ul < 1e-12) return false;
  ux /= ul; uy /= ul; uz /= ul;
  const double vx = ny * uz - nz * uy;
  const double vy = nz * ux - nx * uz;
  const double vz = nx * uy - ny * ux;

  double ATA[6][6] = {};
  double ATb[6] = {};
  for (uint32_t k = 0; k < nb_count; ++k) {
    const uint32_t j = nb_idx[k];
    const double dx = static_cast<double>(cloud.x[j] - center[0]);
    const double dy = static_cast<double>(cloud.y[j] - center[1]);
    const double dz = static_cast<double>(cloud.z[j] - center[2]);
    const double u = dx * ux + dy * uy + dz * uz;
    const double v = dx * vx + dy * vy + dz * vz;
    const double h = dx * nx + dy * ny + dz * nz;
    const double row[6] = {1.0, u, v, u * u, u * v, v * v};
    for (int r = 0; r < 6; ++r) {
      ATb[r] += row[r] * h;
      for (int c = r; c < 6; ++c) ATA[r][c] += row[r] * row[c];
    }
  }
  for (int r = 0; r < 6; ++r) {
    ATA[r][r] += 1e-9; // tiny Tikhonov ridge for stability
    for (int c = 0; c < r; ++c) ATA[r][c] = ATA[c][r];
  }

  double coeff[6] = {};
  if (!solve_linear_6x6(ATA, ATb, coeff)) return false;

  // At (u=0, v=0): h(0,0) = c0, dh/du = c1, dh/dv = c2, d2h/du2 = 2*c3, d2h/dudv = c4, d2h/dv2 = 2*c5
  out_residual = static_cast<float>(std::fabs(coeff[0]));

  // Surface normal of z = h(u,v) is (-c1, -c2, 1) in (u, v, n) frame
  const double gx = -coeff[1] * ux - coeff[2] * vx + nx;
  const double gy = -coeff[1] * uy - coeff[2] * vy + ny;
  const double gz = -coeff[1] * uz - coeff[2] * vz + nz;
  const double gl = std::sqrt(gx * gx + gy * gy + gz * gz);
  if (gl > 1e-12) {
    out_normal[0] = static_cast<float>(gx / gl);
    out_normal[1] = static_cast<float>(gy / gl);
    out_normal[2] = static_cast<float>(gz / gl);
  } else {
    out_normal[0] = init_n[0]; out_normal[1] = init_n[1]; out_normal[2] = init_n[2];
  }

  // First & Second Fundamental Form exact differential curvatures at (0,0)
  const double E = 1.0 + coeff[1] * coeff[1];
  const double F = coeff[1] * coeff[2];
  const double G = 1.0 + coeff[2] * coeff[2];
  const double denom1 = E * G - F * F;
  const double inv_sqrt = 1.0 / std::sqrt(std::max(denom1, 1e-12));
  const double L = 2.0 * coeff[3] * inv_sqrt;
  const double M = coeff[4] * inv_sqrt;
  const double N = 2.0 * coeff[5] * inv_sqrt;

  out_mean_curv = static_cast<float>(0.5 * (E * N - 2.0 * F * M + G * L) / std::max(denom1, 1e-12));
  out_gauss_curv = static_cast<float>((L * N - M * M) / std::max(denom1, 1e-12));
  return true;
}

} // namespace

// =============================================================================
// 5.1 Fast Subsampling Suite
// =============================================================================

SubsampleResult subsample_random(
    const PointCloud& src,
    size_t target_count,
    uint32_t seed,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  SubsampleResult res{};

  const size_t n = src.size();
  if (n == 0 || target_count == 0) {
    res.ok = true;
    res.cloud.name = src.name + ".sub_rand";
    res.cloud.global_shift = src.global_shift;
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  }

  const size_t k = std::min(target_count, n);
  std::vector<uint32_t> indices(n);
  std::iota(indices.begin(), indices.end(), 0u);

  // Partial Fisher-Yates shuffle (O(k) swaps!)
  StageProgress pick(progress, "Picking random points", k, 0.0f, 0.4f);
  pick.begin();
  std::mt19937_64 rng(seed);
  for (size_t i = 0; i < k; ++i) {
    if ((i & 65535u) == 0) {
      if (cancel && cancel->is_cancelled()) {
        res.cancelled = true;
        res.error = "Random subsampling cancelled";
        return res;
      }
      pick.set(i);
    }
    const size_t j = i + (rng() % (n - i));
    std::swap(indices[i], indices[j]);
  }
  // Ascending order (cache locality on copy) by marking instead of sorting: O(n), same result.
  std::vector<uint8_t> chosen(n, 0u);
  for (size_t i = 0; i < k; ++i) chosen[indices[i]] = 1u;
  indices.clear();
  indices.reserve(k);
  for (size_t i = 0; i < n; ++i) {
    if (chosen[i]) indices.push_back(static_cast<uint32_t>(i));
  }

  StageProgress gather(progress, "Copying points", k, 0.4f, 1.0f);
  res.cloud.name = src.name + ".sub_rand";
  copy_cloud_subset(src, indices, res.cloud, cancel, &gather);
  if (cancel && cancel->is_cancelled()) {
    res = SubsampleResult{};
    res.cancelled = true;
    res.error = "Random subsampling cancelled";
    return res;
  }
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

SubsampleResult subsample_spatial(
    const PointCloud& src,
    float min_distance,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  SubsampleResult res{};

  const size_t n = src.size();
  if (n == 0) {
    res.ok = true;
    res.cloud.name = src.name + ".sub_spatial";
    res.cloud.global_shift = src.global_shift;
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  }
  if (min_distance <= 1e-7f) {
    res.cloud = clone_cloud(src, src.name + ".sub_spatial");
    res.ok = true;
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  }

  // Two-stage exact spatial minimum-distance subsampling:
  // Cell size = min_distance / sqrt(3) guarantees cell diagonal == min_distance, so at most ONE
  // kept point can ever occupy a cell.
  // Stage 1: Single flat-hash probe per point collapses 10M points to unique occupied cells (fast!).
  // Stage 2: Exact [-2..+2]^3 neighbor check ONLY over unique cell representatives!
  const double cell_size = static_cast<double>(min_distance) * 0.5773502691896257;
  const double inv_cell = 1.0 / cell_size;
  const float min_d2 = min_distance * min_distance;

  const float* px = src.x.data();
  const float* py = src.y.data();
  const float* pz = src.z.data();

  // Compute packed 63-bit cell key relative to bounds origin (safe for +/- 1M cells per axis)
  const double ox = src.bounds.valid ? static_cast<double>(src.bounds.min_x) : 0.0;
  const double oy = src.bounds.valid ? static_cast<double>(src.bounds.min_y) : 0.0;
  const double oz = src.bounds.valid ? static_cast<double>(src.bounds.min_z) : 0.0;

  // Check if extent fits cleanly in 21-bit signed cell indices (covers > 2 million cells per axis!)
  const double max_span = src.bounds.valid
      ? std::max({static_cast<double>(src.bounds.max_x - src.bounds.min_x),
                  static_cast<double>(src.bounds.max_y - src.bounds.min_y),
                  static_cast<double>(src.bounds.max_z - src.bounds.min_z)}) * inv_cell
      : 0.0;

  std::vector<uint32_t> kept;

  if (max_span < 1'000'000.0) {
    constexpr uint64_t kEmpty = 0xFFFFFFFFFFFFFFFFULL;
    auto pack_key = [](int64_t gx, int64_t gy, int64_t gz) noexcept -> uint64_t {
      return (static_cast<uint64_t>(gx + 1048576) & 0x1FFFFFULL) |
             ((static_cast<uint64_t>(gy + 1048576) & 0x1FFFFFULL) << 21) |
             ((static_cast<uint64_t>(gz + 1048576) & 0x1FFFFFULL) << 42);
    };
    auto mix64 = [](uint64_t h) noexcept -> uint64_t {
      h ^= (h >> 33);
      h *= 0xff51afd7ed558ccdULL;
      h ^= (h >> 33);
      return h;
    };

    struct FlatSlot {
      uint64_t key = kEmpty;
      uint32_t pt_idx = 0;
    };

    // Stage 1: Fast unique-cell reduction using open-addressed flat hash table (grows dynamically)
    size_t cap = 65536;
    while (cap < std::min<size_t>(n * 2, 1u << 22)) cap <<= 1;
    std::vector<FlatSlot> table(cap);
    size_t mask = cap - 1;
    size_t used = 0;

    auto grow_table = [&]() {
      const size_t next_cap = cap << 1;
      std::vector<FlatSlot> next_tbl(next_cap);
      const size_t next_mask = next_cap - 1;
      for (const auto& sl : table) {
        if (sl.key == kEmpty) continue;
        size_t pos = static_cast<size_t>(mix64(sl.key)) & next_mask;
        while (next_tbl[pos].key != kEmpty) pos = (pos + 1) & next_mask;
        next_tbl[pos] = sl;
      }
      table.swap(next_tbl);
      cap = next_cap;
      mask = next_mask;
    };

    struct CellCand {
      int64_t gx, gy, gz;
      uint32_t pt_idx;
    };
    std::vector<CellCand> candidates;
    candidates.reserve(std::min<size_t>(n, 1'000'000));

    StageProgress cells(progress, "Hashing cells", n, 0.0f, 0.45f);
    cells.begin();
    for (size_t i = 0; i < n; ++i) {
      if ((i & 65535u) == 0) {
        if (cancel && cancel->is_cancelled()) {
          res.cancelled = true;
          res.error = "Spatial subsampling cancelled";
          return res;
        }
        cells.set(i);
      }
      const int64_t gx = static_cast<int64_t>(std::floor((static_cast<double>(px[i]) - ox) * inv_cell));
      const int64_t gy = static_cast<int64_t>(std::floor((static_cast<double>(py[i]) - oy) * inv_cell));
      const int64_t gz = static_cast<int64_t>(std::floor((static_cast<double>(pz[i]) - oz) * inv_cell));
      const uint64_t key = pack_key(gx, gy, gz);

      if (used * 10 >= cap * 7) grow_table();
      size_t pos = static_cast<size_t>(mix64(key)) & mask;
      bool exists = false;
      while (table[pos].key != kEmpty) {
        if (table[pos].key == key) { exists = true; break; }
        pos = (pos + 1) & mask;
      }
      if (!exists) {
        table[pos] = FlatSlot{key, static_cast<uint32_t>(i)};
        ++used;
        candidates.push_back(CellCand{gx, gy, gz, static_cast<uint32_t>(i)});
      }
    }

    // Stage 2 (11.0): exact minimum-distance enforcement on the unique-cell candidates, against
    // the points kept so far, bucketed in cells of edge `min_distance`: a conflicting kept point
    // can only sit in the 27 cells around the candidate's. The previous 5x5x5 probe of the small
    // cells cost 125 random hash probes per candidate, which dominated dense outputs (Autzen 0.5 m:
    // 10.6M -> 9.6M points took 22.7 s against CloudCompare's 5.8 s).
    // A big cell can hold several kept points: they are chained through `next_kept`.
    const double inv_big = 1.0 / static_cast<double>(min_distance);
    size_t kcap = 16384;
    while (kcap < candidates.size() * 2) kcap <<= 1;
    std::vector<FlatSlot> kept_tbl(kcap);  // big-cell key -> index (into `kept`) of its newest point
    const size_t kmask = kcap - 1;
    kept.reserve(candidates.size());
    std::vector<uint32_t> next_kept;  // per kept point: previous kept point of the same big cell
    next_kept.reserve(candidates.size());
    constexpr uint32_t kNone = 0xFFFFFFFFu;

    // Keeps point `pi` unless a kept point lies closer than min_distance.
    std::vector<uint8_t> is_kept(n, 0);
    auto try_keep = [&](uint32_t pi) {
      const float x = px[pi], y = py[pi], z = pz[pi];
      const int64_t bx = static_cast<int64_t>(std::floor((static_cast<double>(x) - ox) * inv_big));
      const int64_t by = static_cast<int64_t>(std::floor((static_cast<double>(y) - oy) * inv_big));
      const int64_t bz = static_cast<int64_t>(std::floor((static_cast<double>(z) - oz) * inv_big));
      for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            const uint64_t nkey = pack_key(bx + dx, by + dy, bz + dz);
            size_t pos = static_cast<size_t>(mix64(nkey)) & kmask;
            while (kept_tbl[pos].key != kEmpty && kept_tbl[pos].key != nkey) pos = (pos + 1) & kmask;
            if (kept_tbl[pos].key == kEmpty) continue;
            for (uint32_t k = kept_tbl[pos].pt_idx; k != kNone; k = next_kept[k]) {
              const uint32_t o = kept[k];
              const float ddx = x - px[o];
              const float ddy = y - py[o];
              const float ddz = z - pz[o];
              if (ddx * ddx + ddy * ddy + ddz * ddz < min_d2) return;
            }
          }
        }
      }
      const uint64_t key = pack_key(bx, by, bz);
      size_t pos = static_cast<size_t>(mix64(key)) & kmask;
      while (kept_tbl[pos].key != kEmpty && kept_tbl[pos].key != key) pos = (pos + 1) & kmask;
      const auto ki = static_cast<uint32_t>(kept.size());
      if (kept_tbl[pos].key == kEmpty) {
        kept_tbl[pos] = FlatSlot{key, ki};
        next_kept.push_back(kNone);
      } else {
        next_kept.push_back(kept_tbl[pos].pt_idx);
        kept_tbl[pos].pt_idx = ki;
      }
      kept.push_back(pi);
      is_kept[pi] = 1;
    };

    StageProgress enforce(progress, "Enforcing minimum distance", candidates.size(), 0.45f, 0.55f);
    for (size_t ci = 0; ci < candidates.size(); ++ci) {
      if ((ci & 65535u) == 0) {
        if (cancel && cancel->is_cancelled()) {
          res.cancelled = true;
          res.error = "Spatial subsampling cancelled";
          return res;
        }
        enforce.set(ci);
      }
      try_keep(candidates[ci].pt_idx);
    }

    // Coverage (11.0): stage 1 dropped every other point of a cell in favour of its first point.
    // When stage 2 then rejected that first point, its cell mates lost their cover (a dropped point
    // could end up to 2x min_distance from any kept point). Re-check those orphans greedily, so
    // every dropped point is within min_distance of a kept one, as CloudCompare's result is.
    StageProgress orphans(progress, "Covering gaps", n, 0.55f, 0.6f);
    for (size_t i = 0; i < n; ++i) {
      if ((i & 65535u) == 0) {
        if (cancel && cancel->is_cancelled()) {
          res.cancelled = true;
          res.error = "Spatial subsampling cancelled";
          return res;
        }
        orphans.set(i);
      }
      if (is_kept[i]) continue;
      const int64_t gx = static_cast<int64_t>(std::floor((static_cast<double>(px[i]) - ox) * inv_cell));
      const int64_t gy = static_cast<int64_t>(std::floor((static_cast<double>(py[i]) - oy) * inv_cell));
      const int64_t gz = static_cast<int64_t>(std::floor((static_cast<double>(pz[i]) - oz) * inv_cell));
      const uint64_t key = pack_key(gx, gy, gz);
      size_t pos = static_cast<size_t>(mix64(key)) & mask;
      while (table[pos].key != key) pos = (pos + 1) & mask;  // every point's cell is in the table
      const uint32_t rep = table[pos].pt_idx;
      if (rep == i || is_kept[rep]) continue;  // a rejected representative was checked already
      try_keep(static_cast<uint32_t>(i));
    }
  } else {
    // Fallback for extreme >1M-cell spans (tiny epsilon deduplication on huge scenes)
    std::unordered_map<VoxelKey, uint32_t, VoxelKeyHash> grid;
    grid.reserve(std::min<size_t>(n, 1'000'000));
    kept.reserve(n / 2);
    StageProgress cells(progress, "Hashing cells", n, 0.0f, 0.6f);
    cells.begin();
    for (size_t i = 0; i < n; ++i) {
      if ((i & 65535u) == 0) {
        if (cancel && cancel->is_cancelled()) {
          res.cancelled = true;
          res.error = "Spatial subsampling cancelled";
          return res;
        }
        cells.set(i);
      }
      const float x = px[i], y = py[i], z = pz[i];
      const int64_t gx = static_cast<int64_t>(std::floor(static_cast<double>(x) * inv_cell));
      const int64_t gy = static_cast<int64_t>(std::floor(static_cast<double>(y) * inv_cell));
      const int64_t gz = static_cast<int64_t>(std::floor(static_cast<double>(z) * inv_cell));
      if (grid.find(VoxelKey{gx, gy, gz}) != grid.end()) continue;
      bool too_close = false;
      for (int dz = -2; dz <= 2 && !too_close; ++dz) {
        for (int dy = -2; dy <= 2 && !too_close; ++dy) {
          for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            const auto it = grid.find(VoxelKey{gx + dx, gy + dy, gz + dz});
            if (it != grid.end()) {
              const uint32_t o = it->second;
              const float ddx = x - px[o], ddy = y - py[o], ddz = z - pz[o];
              if (ddx * ddx + ddy * ddy + ddz * ddz < min_d2) { too_close = true; break; }
            }
          }
        }
      }
      if (!too_close) {
        grid.emplace(VoxelKey{gx, gy, gz}, static_cast<uint32_t>(i));
        kept.push_back(static_cast<uint32_t>(i));
      }
    }
  }

  StageProgress gather(progress, "Copying points", kept.size(), 0.6f, 1.0f);
  res.cloud.name = src.name + ".sub_spatial";
  copy_cloud_subset(src, kept, res.cloud, cancel, &gather);
  if (cancel && cancel->is_cancelled()) {
    res = SubsampleResult{};
    res.cancelled = true;
    res.error = "Spatial subsampling cancelled";
    return res;
  }
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

namespace {

/// True when `cloud` holds the very points `octree` indexes: same count, same coordinate columns
/// (versions share a column until one of them writes it, ADR-0002).
bool octree_indexes_cloud(const OctreeIndex& octree, const PointCloud& cloud) noexcept {
  if (!octree.source || octree.is_mmap_backed) return false;
  const PointCloud& s = *octree.source;
  return s.size() == cloud.size() && s.x.data() == cloud.x.data() && s.y.data() == cloud.y.data() &&
         s.z.data() == cloud.z.data();
}

std::string damaged_node_error(size_t nid) {
  return "Octree subsampling: node " + std::to_string(nid) + " could not be read (damaged file)";
}

}  // namespace

SubsampleResult subsample_octree_level(
    const OctreeIndex& octree,
    uint32_t max_level,
    const CancellationToken* cancel,
    ProgressReporter* progress,
    const PointCloud* cloud) {
  const double t0 = now_seconds();
  SubsampleResult res{};
  const auto cancelled = []() {
    SubsampleResult r{};
    r.cancelled = true;
    r.error = "Octree subsampling cancelled";
    return r;
  };

  size_t total = 0;
  for (const auto& n : octree.nodes) {
    if (n.level <= max_level) total += n.point_count;
  }

  if (cloud && total > 0 && octree_indexes_cloud(octree, *cloud)) {
    // BL-052: gather from the cloud itself, so no attribute is lost.
    std::vector<uint32_t> ids;
    ids.reserve(total);
    for (size_t nid = 0; nid < octree.nodes.size(); ++nid) {
      if (cancel && cancel->is_cancelled()) return cancelled();
      const auto& node = octree.nodes[nid];
      if (node.level > max_level || node.point_count == 0) continue;
      const uint32_t cnt = octree.node_point_count(static_cast<uint32_t>(nid));
      if (cnt != node.point_count || !octree.node_intact(static_cast<uint32_t>(nid))) {
        res.error = damaged_node_error(nid);  // BL-076
        return res;
      }
      const uint64_t first = node.payload_byte_offset / sizeof(GpuPoint20);
      for (uint32_t i = 0; i < cnt; ++i) ids.push_back(octree.order_at(first + i));
    }
    StageProgress gather(progress, "Copying octree levels", ids.size(), 0.0f, 1.0f);
    res.cloud.name = octree.name + ".octree_L" + std::to_string(max_level);
    copy_cloud_subset(*cloud, ids, res.cloud, cancel, &gather);
    if (cancel && cancel->is_cancelled()) return cancelled();
    res.ok = true;
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  }

  res.cloud.name = octree.name + ".octree_L" + std::to_string(max_level);
  res.cloud.global_shift = octree.global_shift;
  if (total == 0) {
    res.ok = true;
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  }

  res.cloud.resize_xyz_uninitialized(total);
  if (octree.has_rgb) res.cloud.enable_rgb_uninitialized(total);
  // 11.0 review U-01: tiles carrying another field's values (a scalar field or a built-in LAS one)
  // would write it in as intensity.
  const bool tiles_hold_intensity =
      octree.has_intensity && octree.scalar_field_index < 0 && octree.scalar_builtin == BuiltinScalarKind::None;
  if (tiles_hold_intensity) res.cloud.enable_intensity_uninitialized(total);

  StageProgress copy(progress, "Copying octree levels", total, 0.0f, 1.0f);
  std::vector<GpuPoint20> scratch;  // H-08: in-memory octrees pack node points on demand
  copy.begin();
  size_t off = 0;
  for (size_t nid = 0; nid < octree.nodes.size(); ++nid) {
    if (cancel && cancel->is_cancelled()) return cancelled();
    copy.set(off);
    const auto& node = octree.nodes[nid];
    if (node.level > max_level || node.point_count == 0) continue;
    uint32_t cnt = 0;
    const GpuPoint20* pts = octree.node_points(static_cast<uint32_t>(nid), cnt, scratch);
    if (!pts || cnt != node.point_count) {
      // BL-076: a node that fails its checksum reads as empty; the output was sized for it.
      res = SubsampleResult{};
      res.error = damaged_node_error(nid);
      return res;
    }
    for (uint32_t i = 0; i < cnt; ++i) {
      res.cloud.x[off] = pts[i].x;
      res.cloud.y[off] = pts[i].y;
      res.cloud.z[off] = pts[i].z;
      if (octree.has_rgb) {
        res.cloud.r[off] = static_cast<uint8_t>(pts[i].rgba_u32 & 0xFFu);
        res.cloud.g[off] = static_cast<uint8_t>((pts[i].rgba_u32 >> 8u) & 0xFFu);
        res.cloud.b[off] = static_cast<uint8_t>((pts[i].rgba_u32 >> 16u) & 0xFFu);
      }
      if (tiles_hold_intensity) res.cloud.intensity[off] = pts[i].scalar;
      ++off;
    }
  }

  res.cloud.recompute_bounds();
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

// =============================================================================
// 5.2 Outlier & Noise Filtering Suite (SOR, ROR, Plane/Quadric Noise, Duplicates)
// =============================================================================

FilterStatsResult filter_sor(
    const PointCloud& src,
    uint32_t k_neighbors,
    double n_sigma,
    bool split_outliers,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  FilterStatsResult res{};

  const size_t n = src.size();
  if (n == 0) {
    res.ok = true;
    res.inliers.name = src.name + ".sor";
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  }

  const uint32_t k = std::clamp<uint32_t>(k_neighbors, 1u, 128u);
  const uint32_t k_query = std::min<uint32_t>(k + 1u, static_cast<uint32_t>(n));

  StageProgress kd(progress, "Building KD-tree", n, 0.0f, 0.3f);
  const auto tree_ptr = shared_kdtree(src, cancel, &kd);  // H-14: reused per version
  const KdTree3f& tree = *tree_ptr;
  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "SOR cancelled";
    return res;
  }

  std::vector<double> mean_dists(n, 0.0);
  StageProgress knn(progress, "Neighbour distances", n, 0.3f, 0.8f);
  ThreadPool::global().parallel_for(
      n,
      4096,
      [&](size_t b, size_t e, uint32_t) {
        uint32_t idx_buf[132];
        float d2_buf[132];
        for (size_t i = b; i < e; ++i) {
          if ((i & 4095u) == 0) {
            if (cancel && cancel->is_cancelled()) return;
            knn.add(4096);
          }
          const uint32_t found = tree.knn_search(src.x[i], src.y[i], src.z[i], k_query, idx_buf, d2_buf);
          double s = 0.0;
          uint32_t cnt = 0;
          for (uint32_t j = 0; j < found; ++j) {
            if (idx_buf[j] == i) continue;
            s += std::sqrt(static_cast<double>(std::max(0.0f, d2_buf[j])));
            if (++cnt == k) break;
          }
          mean_dists[i] = (cnt > 0) ? (s / static_cast<double>(cnt)) : 0.0;
        }
      },
      cancel);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "SOR cancelled";
    return res;
  }

  double sum = 0.0, sq = 0.0;
  for (size_t i = 0; i < n; ++i) {
    sum += mean_dists[i];
    sq += mean_dists[i] * mean_dists[i];
  }
  const double mean = sum / static_cast<double>(n);
  const double var = std::max(0.0, (sq / static_cast<double>(n)) - mean * mean);
  const double stddev = std::sqrt(var);
  const double threshold = mean + n_sigma * stddev;
  res.threshold_used = threshold;

  std::vector<uint32_t> idx_in, idx_out;
  idx_in.reserve(n);
  if (split_outliers) idx_out.reserve(n / 10);
  for (size_t i = 0; i < n; ++i) {
    if (mean_dists[i] <= threshold) {
      idx_in.push_back(static_cast<uint32_t>(i));
    } else {
      ++res.removed_count;
      if (split_outliers) idx_out.push_back(static_cast<uint32_t>(i));
    }
  }

  StageProgress gather(progress, "Copying points", idx_in.size() + idx_out.size(), 0.8f, 1.0f);
  res.inliers.name = src.name + ".sor";
  copy_cloud_subset(src, idx_in, res.inliers, cancel, &gather);
  if (split_outliers) {
    res.outliers.name = src.name + ".sor.outliers";
    copy_cloud_subset(src, idx_out, res.outliers, cancel, &gather);
    res.has_outliers = true;
  }
  if (cancel && cancel->is_cancelled()) {
    res = FilterStatsResult{};
    res.cancelled = true;
    res.error = "SOR cancelled";
    return res;
  }

  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

FilterStatsResult filter_ror(
    const PointCloud& src,
    float radius,
    uint32_t min_neighbors,
    bool split_outliers,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  FilterStatsResult res{};

  const size_t n = src.size();
  if (n == 0) {
    res.ok = true;
    res.inliers.name = src.name + ".ror";
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  }

  StageProgress kd(progress, "Building KD-tree", n, 0.0f, 0.3f);
  const auto tree_ptr = shared_kdtree(src, cancel, &kd);  // H-14: reused per version
  const KdTree3f& tree = *tree_ptr;
  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "ROR cancelled";
    return res;
  }
  StageProgress count(progress, "Counting neighbours", n, 0.3f, 0.8f);

  const float r2 = std::max(0.0f, radius) * std::max(0.0f, radius);
  const uint32_t target_with_self = min_neighbors + 1u; // includes query point itself
  std::vector<uint8_t> keep(n, 0u);

  ThreadPool::global().parallel_for(
      n,
      4096,
      [&](size_t b, size_t e, uint32_t) {
        for (size_t i = b; i < e; ++i) {
          if ((i & 4095u) == 0) {
            if (cancel && cancel->is_cancelled()) return;
            count.add(4096);
          }
          const uint32_t cnt = tree.radius_count(src.x[i], src.y[i], src.z[i], r2, target_with_self);
          keep[i] = (cnt >= target_with_self) ? 1u : 0u;
        }
      },
      cancel);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "ROR cancelled";
    return res;
  }

  std::vector<uint32_t> idx_in, idx_out;
  idx_in.reserve(n);
  if (split_outliers) idx_out.reserve(n / 10);
  for (size_t i = 0; i < n; ++i) {
    if (keep[i]) idx_in.push_back(static_cast<uint32_t>(i));
    else {
      ++res.removed_count;
      if (split_outliers) idx_out.push_back(static_cast<uint32_t>(i));
    }
  }

  res.threshold_used = static_cast<double>(min_neighbors);
  StageProgress gather(progress, "Copying points", idx_in.size() + idx_out.size(), 0.8f, 1.0f);
  res.inliers.name = src.name + ".ror";
  copy_cloud_subset(src, idx_in, res.inliers, cancel, &gather);
  if (split_outliers) {
    res.outliers.name = src.name + ".ror.outliers";
    copy_cloud_subset(src, idx_out, res.outliers, cancel, &gather);
    res.has_outliers = true;
  }
  if (cancel && cancel->is_cancelled()) {
    res = FilterStatsResult{};
    res.cancelled = true;
    res.error = "ROR cancelled";
    return res;
  }
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

FilterStatsResult filter_noise_plane(
    const PointCloud& src,
    const NoiseFilterOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  FilterStatsResult res{};

  const size_t n = src.size();
  if (n < 4) {
    res.inliers = clone_cloud(src, src.name + ".clean");
    res.ok = true;
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  }

  StageProgress kd(progress, "Building KD-tree", n, 0.0f, 0.2f);
  const auto tree_ptr = shared_kdtree(src, cancel, &kd);  // H-14: reused per version
  const KdTree3f& tree = *tree_ptr;
  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Noise filter cancelled";
    return res;
  }
  StageProgress fit(progress, "Fitting local planes", n, 0.2f, 0.55f);

  // Parallel covariance assembly -> AVX2+FMA3 batched 3x3 eigensolver -> plane/quadric residual
  AlignedBuffer<float, 64> c00, c01, c02, c11, c12, c22;
  AlignedBuffer<float, 64> mx, my, mz;
  c00.resize_uninitialized(n); c01.resize_uninitialized(n); c02.resize_uninitialized(n);
  c11.resize_uninitialized(n); c12.resize_uninitialized(n); c22.resize_uninitialized(n);
  mx.resize_uninitialized(n);  my.resize_uninitialized(n);  mz.resize_uninitialized(n);
  std::vector<uint8_t> valid_nb(n, 0u);

  const uint32_t k = std::clamp<uint32_t>(opts.k_neighbors, 4u, 64u);
  const float r2 = std::max(1e-6f, opts.radius) * std::max(1e-6f, opts.radius);

  ThreadPool::global().parallel_for(
      n,
      2048,
      [&](size_t b, size_t e, uint32_t) {
        std::vector<uint32_t> nb;
        nb.reserve(64);
        uint32_t k_idx[68];
        float k_d2[68];

        for (size_t i = b; i < e; ++i) {
          if ((i & 2047u) == 0) {
            if (cancel && cancel->is_cancelled()) return;
            fit.add(2048);
          }
          uint32_t cnt = 0;
          const uint32_t* ptr = nullptr;
          if (opts.use_knn) {
            cnt = tree.knn_search(src.x[i], src.y[i], src.z[i], k, k_idx, k_d2);
            ptr = k_idx;
          } else {
            cnt = tree.radius_search(src.x[i], src.y[i], src.z[i], r2, nb, nullptr);
            ptr = nb.data();
          }
          if (cnt < 4) {
            c00[i] = c01[i] = c02[i] = c11[i] = c12[i] = c22[i] = 0.0f;
            mx[i] = src.x[i]; my[i] = src.y[i]; mz[i] = src.z[i];
            continue;
          }
          double sx = 0, sy = 0, sz = 0;
          for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t p = ptr[j];
            sx += src.x[p]; sy += src.y[p]; sz += src.z[p];
          }
          const double inv = 1.0 / static_cast<double>(cnt);
          const double mean_x = sx * inv, mean_y = sy * inv, mean_z = sz * inv;
          double a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0;
          for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t p = ptr[j];
            const double dx = src.x[p] - mean_x;
            const double dy = src.y[p] - mean_y;
            const double dz = src.z[p] - mean_z;
            a00 += dx * dx; a01 += dx * dy; a02 += dx * dz;
            a11 += dy * dy; a12 += dy * dz; a22 += dz * dz;
          }
          c00[i] = static_cast<float>(a00 * inv);
          c01[i] = static_cast<float>(a01 * inv);
          c02[i] = static_cast<float>(a02 * inv);
          c11[i] = static_cast<float>(a11 * inv);
          c12[i] = static_cast<float>(a12 * inv);
          c22[i] = static_cast<float>(a22 * inv);
          mx[i] = static_cast<float>(mean_x);
          my[i] = static_cast<float>(mean_y);
          mz[i] = static_cast<float>(mean_z);
          valid_nb[i] = 1u;
        }
      },
      cancel);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Noise filter cancelled";
    return res;
  }

  // Batched SIMD 3x3 eigensolver across all N points
  AlignedBuffer<float, 64> nx, ny, nz;
  nx.resize_uninitialized(n); ny.resize_uninitialized(n); nz.resize_uninitialized(n);
  ThreadPool::global().parallel_for(n, 32768, [&](size_t b, size_t e, uint32_t) {
    solve_sym3x3_eigen_batch_soa(
        c00.data() + b, c01.data() + b, c02.data() + b,
        c11.data() + b, c12.data() + b, c22.data() + b,
        e - b, nullptr, nullptr, nullptr,
        nx.data() + b, ny.data() + b, nz.data() + b);
  });

  std::vector<float> errors(n, 0.0f);
  StageProgress resid(progress, "Measuring residuals", n, 0.55f, 0.8f);
  ThreadPool::global().parallel_for(n, 4096, [&](size_t b, size_t e, uint32_t) {
    std::vector<uint32_t> nb;
    nb.reserve(64);
    uint32_t k_idx[68];
    float k_d2[68];

    for (size_t i = b; i < e; ++i) {
      if ((i & 4095u) == 0) {
        if (cancel && cancel->is_cancelled()) return;
        resid.add(4096);
      }
      if (!valid_nb[i]) {
        errors[i] = std::numeric_limits<float>::infinity();
        continue;
      }
      if (opts.use_quadric) {
        uint32_t cnt = 0;
        const uint32_t* ptr = nullptr;
        if (opts.use_knn) {
          cnt = tree.knn_search(src.x[i], src.y[i], src.z[i], k, k_idx, k_d2);
          ptr = k_idx;
        } else {
          cnt = tree.radius_search(src.x[i], src.y[i], src.z[i], r2, nb, nullptr);
          ptr = nb.data();
        }
        const float ctr[3] = {src.x[i], src.y[i], src.z[i]};
        const float init_n[3] = {nx[i], ny[i], nz[i]};
        float rn[3], qres = 0.0f, mc = 0.0f, gc = 0.0f;
        if (fit_local_quadric(src, ptr, cnt, ctr, init_n, rn, qres, mc, gc)) {
          errors[i] = qres;
          continue;
        }
      }
      const float dx = src.x[i] - mx[i];
      const float dy = src.y[i] - my[i];
      const float dz = src.z[i] - mz[i];
      errors[i] = std::fabs(dx * nx[i] + dy * ny[i] + dz * nz[i]);
    }
  }, cancel);
  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Noise filter cancelled";
    return res;
  }

  double threshold = opts.max_error;
  if (opts.relative_error) {
    double sum = 0.0, sq = 0.0;
    uint64_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
      if (std::isfinite(errors[i])) {
        sum += errors[i];
        sq += static_cast<double>(errors[i]) * static_cast<double>(errors[i]);
        ++cnt;
      }
    }
    if (cnt > 0) {
      const double mean = sum / static_cast<double>(cnt);
      const double sd = std::sqrt(std::max(0.0, (sq / static_cast<double>(cnt)) - mean * mean));
      threshold = mean + opts.max_error * sd;
    }
  }
  res.threshold_used = threshold;

  std::vector<uint32_t> idx_in, idx_out;
  idx_in.reserve(n);
  if (opts.split_outliers) idx_out.reserve(n / 10);
  for (size_t i = 0; i < n; ++i) {
    const bool keep = valid_nb[i]
        ? (std::isfinite(errors[i]) && static_cast<double>(errors[i]) <= threshold)
        : !opts.remove_isolated;
    if (keep) {
      idx_in.push_back(static_cast<uint32_t>(i));
    } else {
      ++res.removed_count;
      if (opts.split_outliers) idx_out.push_back(static_cast<uint32_t>(i));
    }
  }

  StageProgress gather(progress, "Copying points", idx_in.size() + idx_out.size(), 0.8f, 1.0f);
  res.inliers.name = src.name + ".noise_clean";
  copy_cloud_subset(src, idx_in, res.inliers, cancel, &gather);
  if (opts.split_outliers) {
    res.outliers.name = src.name + ".noise_outliers";
    copy_cloud_subset(src, idx_out, res.outliers, cancel, &gather);
    res.has_outliers = true;
  }
  if (cancel && cancel->is_cancelled()) {
    res = FilterStatsResult{};
    res.cancelled = true;
    res.error = "Noise filter cancelled";
    return res;
  }
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

FilterStatsResult remove_duplicate_points(
    const PointCloud& src,
    float min_epsilon,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  FilterStatsResult res{};
  const float eps = std::max(min_epsilon, 1e-7f);
  auto sub = subsample_spatial(src, eps, cancel, progress);
  res.ok = sub.ok;
  res.cancelled = sub.cancelled;
  res.error = sub.error;
  res.inliers = std::move(sub.cloud);
  res.inliers.name = src.name + ".dedup";
  res.removed_count = (src.size() >= res.inliers.size()) ? (src.size() - res.inliers.size()) : 0;
  res.threshold_used = eps;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

// =============================================================================
// 5.3 High-Speed Normals Estimation & Orientation + Dip / Dip-Direction HSV
// =============================================================================

NormalEstimationResult estimate_normals(
    PointCloud& cloud,
    const NormalEstimationOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  NormalEstimationResult res{};
  // Read positions through a const view: a non-const `src.x[i]` would clone the x/y/z columns
  // that this version shares with its snapshot (ADR-0002) although only normals are written.
  const PointCloud& src = cloud;
  auto cancelled = [&]() {
    res = NormalEstimationResult{};
    res.cancelled = true;
    res.error = "Normal estimation cancelled";
    return res;
  };

  const size_t n = cloud.size();
  if (n < 3) {
    res.error = "At least 3 points are required for normal estimation";
    return res;
  }

  StageProgress kd(progress, "Building KD-tree", n, 0.0f, 0.2f);
  const auto tree_ptr = shared_kdtree(src, cancel, &kd);  // H-14: reused per version
  const KdTree3f& tree = *tree_ptr;
  if (cancel && cancel->is_cancelled()) return cancelled();
  StageProgress fit(progress, "Fitting local planes", n, 0.2f, 0.55f);

  AlignedBuffer<float, 64> c00, c01, c02, c11, c12, c22;
  c00.resize_uninitialized(n); c01.resize_uninitialized(n); c02.resize_uninitialized(n);
  c11.resize_uninitialized(n); c12.resize_uninitialized(n); c22.resize_uninitialized(n);

  const uint32_t k = std::clamp<uint32_t>(opts.k_neighbors, 3u, 64u);
  const float r2 = std::max(1e-6f, opts.radius) * std::max(1e-6f, opts.radius);

  ThreadPool::global().parallel_for(
      n,
      2048,
      [&](size_t b, size_t e, uint32_t) {
        std::vector<uint32_t> nb;
        nb.reserve(64);
        uint32_t k_idx[68];
        float k_d2[68];

        for (size_t i = b; i < e; ++i) {
          if ((i & 2047u) == 0) {
            if (cancel && cancel->is_cancelled()) return;
            fit.add(2048);
          }
          uint32_t cnt = 0;
          const uint32_t* ptr = nullptr;
          if (opts.use_knn) {
            cnt = tree.knn_search(src.x[i], src.y[i], src.z[i], k, k_idx, k_d2);
            ptr = k_idx;
          } else {
            cnt = tree.radius_search(src.x[i], src.y[i], src.z[i], r2, nb, nullptr);
            if (cnt < 3) {
              // Fallback to kNN if sparse region has < 3 points within radius
              cnt = tree.knn_search(src.x[i], src.y[i], src.z[i], std::min<uint32_t>(k, 8u), k_idx, k_d2);
              ptr = k_idx;
            } else {
              ptr = nb.data();
            }
          }

          double sx = 0, sy = 0, sz = 0;
          for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t p = ptr[j];
            sx += src.x[p]; sy += src.y[p]; sz += src.z[p];
          }
          const double inv = 1.0 / static_cast<double>(std::max<uint32_t>(cnt, 1u));
          const double mean_x = sx * inv, mean_y = sy * inv, mean_z = sz * inv;
          double a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0;
          for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t p = ptr[j];
            const double dx = src.x[p] - mean_x;
            const double dy = src.y[p] - mean_y;
            const double dz = src.z[p] - mean_z;
            a00 += dx * dx; a01 += dx * dy; a02 += dx * dz;
            a11 += dy * dy; a12 += dy * dz; a22 += dz * dz;
          }
          c00[i] = static_cast<float>(a00 * inv);
          c01[i] = static_cast<float>(a01 * inv);
          c02[i] = static_cast<float>(a02 * inv);
          c11[i] = static_cast<float>(a11 * inv);
          c12[i] = static_cast<float>(a12 * inv);
          c22[i] = static_cast<float>(a22 * inv);
        }
      },
      cancel);

  if (cancel && cancel->is_cancelled()) return cancelled();

  cloud.enable_normals_uninitialized(n);
  ThreadPool::global().parallel_for(n, 32768, [&](size_t b, size_t e, uint32_t) {
    solve_sym3x3_eigen_batch_soa(
        c00.data() + b, c01.data() + b, c02.data() + b,
        c11.data() + b, c12.data() + b, c22.data() + b,
        e - b, nullptr, nullptr, nullptr,
        cloud.nx.data() + b, cloud.ny.data() + b, cloud.nz.data() + b);
  });

  // Optional Quadric or Local Triangulation normal refinement
  if (opts.model == NormalModel::Quadric || opts.model == NormalModel::Triangulation) {
    StageProgress refine(progress, "Refining normals", n, 0.55f, 0.7f);
    ThreadPool::global().parallel_for(
        n,
        2048,
        [&](size_t b, size_t e, uint32_t) {
          std::vector<uint32_t> nb;
          nb.reserve(64);
          uint32_t k_idx[68];
          float k_d2[68];

          for (size_t i = b; i < e; ++i) {
            if ((i & 2047u) == 0) {
              if (cancel && cancel->is_cancelled()) return;
              refine.add(2048);
            }
            uint32_t cnt = 0;
            const uint32_t* ptr = nullptr;
            if (opts.use_knn) {
              cnt = tree.knn_search(src.x[i], src.y[i], src.z[i], k, k_idx, k_d2);
              ptr = k_idx;
            } else {
              cnt = tree.radius_search(src.x[i], src.y[i], src.z[i], r2, nb, nullptr);
              ptr = nb.data();
            }

            if (opts.model == NormalModel::Quadric && cnt >= 6) {
              const float ctr[3] = {src.x[i], src.y[i], src.z[i]};
              const float init_n[3] = {cloud.nx[i], cloud.ny[i], cloud.nz[i]};
              float rn[3], qres = 0, mc = 0, gc = 0;
              if (fit_local_quadric(cloud, ptr, cnt, ctr, init_n, rn, qres, mc, gc)) {
                cloud.nx[i] = rn[0];
                cloud.ny[i] = rn[1];
                cloud.nz[i] = rn[2];
              }
            } else if (opts.model == NormalModel::Triangulation && cnt >= 4) {
              // 2D polar-sorted triangle fan around query point in local tangent plane
              const double nx = cloud.nx[i], ny = cloud.ny[i], nz = cloud.nz[i];
              double ux = (std::fabs(nz) < 0.9) ? -ny : 0.0;
              double uy = (std::fabs(nz) < 0.9) ? nx : -nz;
              double uz = (std::fabs(nz) < 0.9) ? 0.0 : ny;
              const double ul = std::sqrt(ux * ux + uy * uy + uz * uz);
              if (ul > 1e-12) {
                ux /= ul; uy /= ul; uz /= ul;
                const double vx = ny * uz - nz * uy;
                const double vy = nz * ux - nx * uz;
                const double vz = nx * uy - ny * ux;

                struct AngPt { double ang; double dx, dy, dz; };
                std::vector<AngPt> ring;
                ring.reserve(cnt);
                for (uint32_t j = 0; j < cnt; ++j) {
                  const uint32_t p = ptr[j];
                  if (p == i) continue;
                  const double dx = src.x[p] - src.x[i];
                  const double dy = src.y[p] - src.y[i];
                  const double dz = src.z[p] - src.z[i];
                  const double u = dx * ux + dy * uy + dz * uz;
                  const double v = dx * vx + dy * vy + dz * vz;
                  if (u * u + v * v > 1e-12) {
                    ring.push_back(AngPt{std::atan2(v, u), dx, dy, dz});
                  }
                }
                if (ring.size() >= 3) {
                  std::sort(ring.begin(), ring.end(), [](const AngPt& a, const AngPt& b) {
                    return a.ang < b.ang;
                  });
                  double snx = 0, sny = 0, snz = 0;
                  for (size_t r = 0; r < ring.size(); ++r) {
                    const auto& p0 = ring[r];
                    const auto& p1 = ring[(r + 1) % ring.size()];
                    snx += p0.dy * p1.dz - p0.dz * p1.dy;
                    sny += p0.dz * p1.dx - p0.dx * p1.dz;
                    snz += p0.dx * p1.dy - p0.dy * p1.dx;
                  }
                  const double sl = std::sqrt(snx * snx + sny * sny + snz * snz);
                  if (sl > 1e-12) {
                    cloud.nx[i] = static_cast<float>(snx / sl);
                    cloud.ny[i] = static_cast<float>(sny / sl);
                    cloud.nz[i] = static_cast<float>(snz / sl);
                  }
                }
              }
            }
          }
        },
        cancel);
    if (cancel && cancel->is_cancelled()) return cancelled();
  }
  report_progress(progress, 0.7f, "Orienting normals");

  // Consistent Normal Orientation
  if (opts.orient == NormalOrientMode::PlusZ || opts.orient == NormalOrientMode::MinusZ ||
      opts.orient == NormalOrientMode::PlusX || opts.orient == NormalOrientMode::MinusX ||
      opts.orient == NormalOrientMode::PlusY || opts.orient == NormalOrientMode::MinusY) {
    float rx = 0, ry = 0, rz = 0;
    if (opts.orient == NormalOrientMode::PlusZ) rz = 1.0f;
    else if (opts.orient == NormalOrientMode::MinusZ) rz = -1.0f;
    else if (opts.orient == NormalOrientMode::PlusX) rx = 1.0f;
    else if (opts.orient == NormalOrientMode::MinusX) rx = -1.0f;
    else if (opts.orient == NormalOrientMode::PlusY) ry = 1.0f;
    else if (opts.orient == NormalOrientMode::MinusY) ry = -1.0f;

    ThreadPool::global().parallel_for(n, 65536, [&](size_t b, size_t e, uint32_t) {
      for (size_t i = b; i < e; ++i) {
        if (cloud.nx[i] * rx + cloud.ny[i] * ry + cloud.nz[i] * rz < 0.0f) {
          cloud.nx[i] = -cloud.nx[i];
          cloud.ny[i] = -cloud.ny[i];
          cloud.nz[i] = -cloud.nz[i];
        }
      }
    });
  } else if (opts.orient == NormalOrientMode::SensorOrigin) {
    double vx = 0, vy = 0, vz = 0;
    if (opts.use_custom_viewpoint) {
      vx = opts.custom_viewpoint[0] - cloud.global_shift[0];
      vy = opts.custom_viewpoint[1] - cloud.global_shift[1];
      vz = opts.custom_viewpoint[2] - cloud.global_shift[2];
    } else if (cloud.sensor.has_pose) {
      vx = cloud.sensor.origin[0] - cloud.global_shift[0];
      vy = cloud.sensor.origin[1] - cloud.global_shift[1];
      vz = cloud.sensor.origin[2] - cloud.global_shift[2];
    }
    ThreadPool::global().parallel_for(n, 65536, [&](size_t b, size_t e, uint32_t) {
      for (size_t i = b; i < e; ++i) {
        const double dx = vx - src.x[i];
        const double dy = vy - src.y[i];
        const double dz = vz - src.z[i];
        if (cloud.nx[i] * dx + cloud.ny[i] * dy + cloud.nz[i] * dz < 0.0) {
          cloud.nx[i] = -cloud.nx[i];
          cloud.ny[i] = -cloud.ny[i];
          cloud.nz[i] = -cloud.nz[i];
        }
      }
    });
  } else if (opts.orient == NormalOrientMode::MinimumSpanningTree) {
    // Prim's MST normal propagation on k=6 Riemannian kNN graph maximizing |n_i . n_j|
    constexpr uint32_t kMst = 7;
    std::vector<uint8_t> visited(n, 0u);
    size_t visited_count = 0;
    StageProgress orient(progress, "Orienting normals (MST)", n, 0.7f, 0.95f);
    struct Edge {
      float weight; // 1 - |dot|
      uint32_t u;
      uint32_t v;
      bool operator>(const Edge& o) const noexcept { return weight > o.weight; }
    };

    uint32_t nb_idx[kMst];
    float nb_d2[kMst];

    for (size_t start = 0; start < n; ++start) {
      if (visited[start]) continue;
      if (cancel && cancel->is_cancelled()) return cancelled();

      // Seed root: point with highest Z in component oriented toward +Z (or existing sign)
      visited[start] = 1u;
      ++visited_count;
      if (cloud.nz[start] < 0.0f) {
        cloud.nx[start] = -cloud.nx[start];
        cloud.ny[start] = -cloud.ny[start];
        cloud.nz[start] = -cloud.nz[start];
      }

      std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>> pq;
      auto push_neighbors = [&](uint32_t u) {
        const uint32_t found = tree.knn_search(src.x[u], src.y[u], src.z[u], kMst, nb_idx, nb_d2);
        for (uint32_t j = 0; j < found; ++j) {
          const uint32_t v = nb_idx[j];
          if (v == u || visited[v]) continue;
          const float d = std::fabs(cloud.nx[u] * cloud.nx[v] + cloud.ny[u] * cloud.ny[v] + cloud.nz[u] * cloud.nz[v]);
          pq.push(Edge{1.0f - d, u, v});
        }
      };

      push_neighbors(static_cast<uint32_t>(start));
      while (!pq.empty()) {
        const Edge e = pq.top();
        pq.pop();
        if (visited[e.v]) continue;
        visited[e.v] = 1u;
        // One component is usually the whole cloud: poll inside the propagation, not between components.
        if ((++visited_count & 4095u) == 0) {
          if (cancel && cancel->is_cancelled()) return cancelled();
          orient.set(visited_count);
        }
        const float dot = cloud.nx[e.u] * cloud.nx[e.v] + cloud.ny[e.u] * cloud.ny[e.v] + cloud.nz[e.u] * cloud.nz[e.v];
        if (dot < 0.0f) {
          cloud.nx[e.v] = -cloud.nx[e.v];
          cloud.ny[e.v] = -cloud.ny[e.v];
          cloud.nz[e.v] = -cloud.nz[e.v];
        }
        push_neighbors(e.v);
      }
    }
  }

  if (cancel && cancel->is_cancelled()) return cancelled();

  // Optional Dip / Dip-Direction scalar fields & HSV RGB color mapping
  report_progress(progress, 0.95f, "Dip / dip direction");
  if (opts.convert_to_dip_hsv) {
    cloud.scalar_fields.reserve(cloud.scalar_fields.size() + 2);  // keeps both references valid
    auto& sf_dip = cloud.replace_scalar_field("Dip (deg)", n);
    auto& sf_dir = cloud.replace_scalar_field("DipDir (deg)", n);
    if (!cloud.has_rgb()) cloud.enable_rgb_uninitialized(n);

    ThreadPool::global().parallel_for(n, 32768, [&](size_t b, size_t e, uint32_t) {
      for (size_t i = b; i < e; ++i) {
        // Flip normal into upper hemisphere for standard geological Dip [0..90] & DipDir [0..360)
        float nx = cloud.nx[i], ny = cloud.ny[i], nz = cloud.nz[i];
        if (nz < 0.0f) { nx = -nx; ny = -ny; nz = -nz; }
        const float dip_rad = std::acos(std::clamp(nz, 0.0f, 1.0f));
        const float dip_deg = dip_rad * static_cast<float>(180.0 / kPi);
        float dir_deg = std::atan2(nx, ny) * static_cast<float>(180.0 / kPi);
        if (dir_deg < 0.0f) dir_deg += 360.0f;

        sf_dip.values[i] = dip_deg;
        sf_dir.values[i] = dir_deg;

        uint8_t r, g, bl;
        hsv_to_rgb_u8(dir_deg, std::clamp(dip_deg / 90.0f, 0.0f, 1.0f), 1.0f, r, g, bl);
        cloud.r[i] = r;
        cloud.g[i] = g;
        cloud.b[i] = bl;
      }
    });
    sf_dip.recompute_stats();
    sf_dir.recompute_stats();
  }

  if (cancel && cancel->is_cancelled()) return cancelled();
  res.oriented_count = n;
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

// =============================================================================
// 5.4 Multi-Scale Geometric Features Suite (All 17 Features)
// =============================================================================

GeometricFeaturesResult compute_geometric_features(
    PointCloud& cloud,
    float radius,
    uint32_t mask,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  GeometricFeaturesResult res{};
  // Const view for reads: only scalar fields are written (see estimate_normals).
  const PointCloud& src = cloud;
  auto cancelled = [&]() {
    res = GeometricFeaturesResult{};
    res.cancelled = true;
    res.error = "Geometric features cancelled";
    return res;
  };

  const size_t n = cloud.size();
  if (n == 0 || mask == 0 || radius <= 1e-6f) {
    res.error = "Invalid cloud, radius, or empty feature mask";
    return res;
  }

  StageProgress kd(progress, "Building KD-tree", n, 0.0f, 0.2f);
  const auto tree_ptr = shared_kdtree(src, cancel, &kd);  // H-14: reused per version
  const KdTree3f& tree = *tree_ptr;
  if (cancel && cancel->is_cancelled()) return cancelled();

  const float r2 = radius * radius;
  const float area_disk = static_cast<float>(kPi) * r2;
  const float vol_sphere = static_cast<float>((4.0 / 3.0) * kPi) * r2 * radius;

  // Reserve vector capacity upfront so adding up to 17 fields never reallocates or invalidates pointers!
  cloud.scalar_fields.reserve(cloud.scalar_fields.size() + 17);
  auto alloc_sf = [&](uint32_t flag, const char* name) -> float* {
    if ((mask & flag) == 0) return nullptr;
    res.created_fields.emplace_back(name);
    return cloud.replace_scalar_field(name, n).values.data();
  };

  float* f_nb_cnt   = alloc_sf(GF_NeighborCount, "NumberOfNeighbors");
  float* f_s_dens   = alloc_sf(GF_SurfaceDensity, "SurfaceDensity");
  float* f_v_dens   = alloc_sf(GF_VolumeDensity, "VolumeDensity");
  float* f_rough    = alloc_sf(GF_Roughness, "Roughness");
  float* f_mcurv    = alloc_sf(GF_MeanCurvature, "MeanCurvature");
  float* f_gcurv    = alloc_sf(GF_GaussianCurv, "GaussianCurvature");
  float* f_esum     = alloc_sf(GF_EigenSum, "EigenSum");
  float* f_omni     = alloc_sf(GF_Omnivariance, "Omnivariance");
  float* f_ent      = alloc_sf(GF_Eigenentropy, "Eigenentropy");
  float* f_aniso    = alloc_sf(GF_Anisotropy, "Anisotropy");
  float* f_planar   = alloc_sf(GF_Planarity, "Planarity");
  float* f_linear   = alloc_sf(GF_Linearity, "Linearity");
  float* f_pca1     = alloc_sf(GF_PCA1, "PCA1");
  float* f_pca2     = alloc_sf(GF_PCA2, "PCA2");
  float* f_svar     = alloc_sf(GF_SurfaceVariation, "SurfaceVariation");
  float* f_spher    = alloc_sf(GF_Sphericity, "Sphericity");
  float* f_vert     = alloc_sf(GF_Verticality, "Verticality");

  const bool need_eigen =
      (mask & ~(GF_NeighborCount | GF_SurfaceDensity | GF_VolumeDensity)) != 0;
  const bool need_curv = (mask & (GF_MeanCurvature | GF_GaussianCurv)) != 0;

  AlignedBuffer<float, 64> c00, c01, c02, c11, c12, c22, mx, my, mz;
  std::vector<uint32_t> nb_counts(n, 0u);
  if (need_eigen) {
    c00.resize_uninitialized(n); c01.resize_uninitialized(n); c02.resize_uninitialized(n);
    c11.resize_uninitialized(n); c12.resize_uninitialized(n); c22.resize_uninitialized(n);
    mx.resize_uninitialized(n);  my.resize_uninitialized(n);  mz.resize_uninitialized(n);
  }

  StageProgress neigh(progress, "Neighbourhoods", n, 0.2f, 0.6f);
  ThreadPool::global().parallel_for(
      n,
      2048,
      [&](size_t b, size_t e, uint32_t) {
        std::vector<uint32_t> nb;
        nb.reserve(128);
        for (size_t i = b; i < e; ++i) {
          if ((i & 2047u) == 0) {
            if (cancel && cancel->is_cancelled()) return;
            neigh.add(2048);
          }
          const uint32_t cnt = tree.radius_search(src.x[i], src.y[i], src.z[i], r2, nb, nullptr);
          nb_counts[i] = cnt;
          if (f_nb_cnt) f_nb_cnt[i] = static_cast<float>(cnt);
          if (f_s_dens) f_s_dens[i] = static_cast<float>(cnt) / area_disk;
          if (f_v_dens) f_v_dens[i] = static_cast<float>(cnt) / vol_sphere;

          if (!need_eigen) continue;
          if (cnt < 3) {
            c00[i] = c01[i] = c02[i] = c11[i] = c12[i] = c22[i] = 0.0f;
            mx[i] = src.x[i]; my[i] = src.y[i]; mz[i] = src.z[i];
            continue;
          }
          double sx = 0, sy = 0, sz = 0;
          for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t p = nb[j];
            sx += src.x[p]; sy += src.y[p]; sz += src.z[p];
          }
          const double inv = 1.0 / static_cast<double>(cnt);
          const double mean_x = sx * inv, mean_y = sy * inv, mean_z = sz * inv;
          double a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0;
          for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t p = nb[j];
            const double dx = src.x[p] - mean_x;
            const double dy = src.y[p] - mean_y;
            const double dz = src.z[p] - mean_z;
            a00 += dx * dx; a01 += dx * dy; a02 += dx * dz;
            a11 += dy * dy; a12 += dy * dz; a22 += dz * dz;
          }
          c00[i] = static_cast<float>(a00 * inv);
          c01[i] = static_cast<float>(a01 * inv);
          c02[i] = static_cast<float>(a02 * inv);
          c11[i] = static_cast<float>(a11 * inv);
          c12[i] = static_cast<float>(a12 * inv);
          c22[i] = static_cast<float>(a22 * inv);
          mx[i] = static_cast<float>(mean_x);
          my[i] = static_cast<float>(mean_y);
          mz[i] = static_cast<float>(mean_z);
        }
      },
      cancel);

  if (cancel && cancel->is_cancelled()) return cancelled();

  if (need_eigen) {
    StageProgress feat(progress, "Eigen features", n, 0.6f, 1.0f);
    AlignedBuffer<float, 64> l0, l1, l2, nx, ny, nz;
    l0.resize_uninitialized(n); l1.resize_uninitialized(n); l2.resize_uninitialized(n);
    nx.resize_uninitialized(n); ny.resize_uninitialized(n); nz.resize_uninitialized(n);

    // Batched AVX2+FMA3 3x3 symmetric eigensolver across all points!
    ThreadPool::global().parallel_for(n, 32768, [&](size_t b, size_t e, uint32_t) {
      solve_sym3x3_eigen_batch_soa(
          c00.data() + b, c01.data() + b, c02.data() + b,
          c11.data() + b, c12.data() + b, c22.data() + b,
          e - b,
          l0.data() + b, l1.data() + b, l2.data() + b,
          nx.data() + b, ny.data() + b, nz.data() + b);
    });

    ThreadPool::global().parallel_for(
        n,
        4096,
        [&](size_t b, size_t e, uint32_t) {
          std::vector<uint32_t> nb;
          if (need_curv) nb.reserve(128);

          for (size_t i = b; i < e; ++i) {
            if ((i & 4095u) == 0) {
              if (cancel && cancel->is_cancelled()) return;
              feat.add(4096);
            }
            // Convention: e1 >= e2 >= e3 >= 0 (descending) matching CloudCompare / Weinmann et al.
            const float e3 = std::max(0.0f, l0[i]);
            const float e2 = std::max(e3, l1[i]);
            const float e1 = std::max(e2, l2[i]);
            const float sum = e1 + e2 + e3;
            const float inv_e1 = (e1 > 1e-12f) ? (1.0f / e1) : 0.0f;
            const float inv_sum = (sum > 1e-12f) ? (1.0f / sum) : 0.0f;

            if (f_rough) {
              const float dx = src.x[i] - mx[i];
              const float dy = src.y[i] - my[i];
              const float dz = src.z[i] - mz[i];
              f_rough[i] = std::fabs(dx * nx[i] + dy * ny[i] + dz * nz[i]);
            }
            if (f_esum) f_esum[i] = sum;
            if (f_omni) f_omni[i] = std::cbrt(std::max(0.0f, e1 * e2 * e3));
            if (f_ent) {
              float ent = 0.0f;
              const float pe[3] = {e1 * inv_sum, e2 * inv_sum, e3 * inv_sum};
              for (float p : pe) {
                if (p > 1e-12f) ent -= p * std::log(p);
              }
              f_ent[i] = ent;
            }
            if (f_aniso) f_aniso[i] = (e1 - e3) * inv_e1;
            if (f_planar) f_planar[i] = (e2 - e3) * inv_e1;
            if (f_linear) f_linear[i] = (e1 - e2) * inv_e1;
            if (f_pca1) f_pca1[i] = e1 * inv_sum;
            if (f_pca2) f_pca2[i] = e2 * inv_sum;
            if (f_svar) f_svar[i] = e3 * inv_sum;
            if (f_spher) f_spher[i] = e3 * inv_e1;
            if (f_vert) f_vert[i] = 1.0f - std::fabs(nz[i]);

            if (need_curv) {
              float mc = 0.0f, gc = 0.0f;
              if (nb_counts[i] >= 6) {
                const uint32_t cnt = tree.radius_search(src.x[i], src.y[i], src.z[i], r2, nb, nullptr);
                const float ctr[3] = {src.x[i], src.y[i], src.z[i]};
                const float init_n[3] = {nx[i], ny[i], nz[i]};
                float rn[3], qres = 0.0f;
                fit_local_quadric(cloud, nb.data(), cnt, ctr, init_n, rn, qres, mc, gc);
              }
              if (f_mcurv) f_mcurv[i] = mc;
              if (f_gcurv) f_gcurv[i] = gc;
            }
          }
        },
        cancel);
    if (cancel && cancel->is_cancelled()) return cancelled();
  }

  for (auto& sf : cloud.scalar_fields) sf.recompute_stats();
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

// =============================================================================
// 5.6 Smart Parameter Auto-Tuner ("Cloud DNA" — 100% Local C++20)
// =============================================================================

CloudDnaReport compute_cloud_dna(
    const PointCloud& cloud,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  CloudDnaReport rep{};
  auto cancelled = [&]() {
    rep = CloudDnaReport{};
    rep.cancelled = true;
    return rep;
  };
  report_progress(progress, 0.0f, "Sampling");
  rep.point_count = cloud.size();
  if (cloud.size() < 4) {
    rep.warnings.push_back("Cloud has fewer than 4 points; statistical auto-tuning unavailable.");
    rep.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return rep;
  }

  const auto& b = cloud.bounds;
  rep.bbox_diagonal = std::sqrt(
      static_cast<double>(b.max_x - b.min_x) * (b.max_x - b.min_x) +
      static_cast<double>(b.max_y - b.min_y) * (b.max_y - b.min_y) +
      static_cast<double>(b.max_z - b.min_z) * (b.max_z - b.min_z));

  // Stratified sample up to 25,000 points for instant (< 15 ms) DNA profiling even on 100M clouds!
  const size_t n = cloud.size();
  const size_t max_sample = 25'000;
  const size_t stride = std::max<size_t>(1, n / max_sample);
  std::vector<float> sx, sy, sz;
  sx.reserve(std::min(n, max_sample + 16));
  sy.reserve(std::min(n, max_sample + 16));
  sz.reserve(std::min(n, max_sample + 16));
  for (size_t i = 0; i < n; i += stride) {
    sx.push_back(cloud.x[i]);
    sy.push_back(cloud.y[i]);
    sz.push_back(cloud.z[i]);
  }
  const size_t m = sx.size();

  KdTree3f tree;
  StageProgress kd(progress, "Building KD-tree", m, 0.1f, 0.3f);
  tree.build(sx.data(), sy.data(), sz.data(), m, cancel, &kd);
  if (cancel && cancel->is_cancelled()) return cancelled();
  StageProgress spacing(progress, "Measuring spacing", m, 0.3f, 0.9f);

  // Adjust spacing estimate by sqrt(stride) when subsampling a 2D surface so full-cloud spacing is accurate
  const double density_corr = 1.0 / std::sqrt(static_cast<double>(stride));

  std::vector<double> nn1(m, 0.0);
  std::vector<double> rough(m, 0.0);

  ThreadPool::global().parallel_for(m, 1024, [&](size_t beg, size_t end, uint32_t) {
    uint32_t idx[10];
    float d2[10];
    for (size_t i = beg; i < end; ++i) {
      if ((i & 1023u) == 0) {
        if (cancel && cancel->is_cancelled()) return;
        spacing.add(1024);
      }
      const uint32_t found = tree.knn_search(sx[i], sy[i], sz[i], 9, idx, d2);
      if (found >= 2) {
        nn1[i] = std::sqrt(static_cast<double>(std::max(0.0f, d2[1]))) * density_corr;
      }
      if (found >= 5) {
        double cx = 0, cy = 0, cz = 0;
        for (uint32_t j = 0; j < found; ++j) {
          cx += sx[idx[j]]; cy += sy[idx[j]]; cz += sz[idx[j]];
        }
        const double inv = 1.0 / found;
        cx *= inv; cy *= inv; cz *= inv;
        float a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0;
        for (uint32_t j = 0; j < found; ++j) {
          const float dx = sx[idx[j]] - static_cast<float>(cx);
          const float dy = sy[idx[j]] - static_cast<float>(cy);
          const float dz = sz[idx[j]] - static_cast<float>(cz);
          a00 += dx * dx; a01 += dx * dy; a02 += dx * dz;
          a11 += dy * dy; a12 += dy * dz; a22 += dz * dz;
        }
        a00 *= static_cast<float>(inv); a01 *= static_cast<float>(inv); a02 *= static_cast<float>(inv);
        a11 *= static_cast<float>(inv); a12 *= static_cast<float>(inv); a22 *= static_cast<float>(inv);
        float l0 = 0, l1 = 0, l2 = 0, nx = 0, ny = 0, nz = 1;
        solve_sym3x3_eigen_batch_soa_scalar(&a00, &a01, &a02, &a11, &a12, &a22, 1, &l0, &l1, &l2, &nx, &ny, &nz);
        rough[i] = std::sqrt(std::max(0.0f, l0));
      }
    }
  }, cancel);
  if (cancel && cancel->is_cancelled()) return cancelled();
  report_progress(progress, 0.9f, "Intensity statistics");

  std::sort(nn1.begin(), nn1.end());
  std::sort(rough.begin(), rough.end());

  auto pct = [](const std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    const size_t idx = std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size() - 1)));
    return v[idx];
  };

  rep.spacing_p10 = pct(nn1, 0.10);
  rep.spacing_p50 = std::max(pct(nn1, 0.50), 1e-5);
  rep.spacing_p90 = pct(nn1, 0.90);
  rep.spacing_p99 = pct(nn1, 0.99);
  rep.median_roughness = pct(rough, 0.50);
  rep.surface_density_pts_m2 = 1.0 / std::max(rep.spacing_p50 * rep.spacing_p50, 1e-8);

  // Check Intensity histogram bimodality via Otsu
  if (cloud.has_intensity()) {
    const auto hist = compute_scalar_histogram(cloud, "Intensity", 128);
    if (hist.valid && hist.max_val > hist.min_val + 1e-6f) {
      rep.intensity_otsu_cutoff = hist.otsu_threshold;
      // Check if variance is substantial relative to range -> likely bimodal (e.g. TLS vegetation vs facade)
      rep.has_bimodal_intensity = (hist.std_dev > 0.12 * (hist.max_val - hist.min_val));
    }
    // The histogram is one parallel O(n) pass with no token; check right after it.
    if (cancel && cancel->is_cancelled()) return cancelled();
  }

  // Derive optimal engineering parameters from measured point spacing & noise
  rep.rec_sor_k = (n > 200'000) ? 8u : 6u;
  const double tail_ratio = rep.spacing_p99 / rep.spacing_p50;
  rep.rec_sor_sigma = (tail_ratio > 5.0) ? 1.0 : 1.5;
  rep.rec_ror_radius = std::max(rep.spacing_p90 * 2.5, rep.spacing_p50 * 3.5);
  rep.rec_ror_min_neighbors = 4u;
  rep.rec_noise_radius = std::max(rep.spacing_p50 * 4.5, rep.median_roughness * 3.0);
  rep.rec_noise_max_error = std::max(rep.median_roughness * 2.5, rep.spacing_p50 * 0.75);
  rep.rec_subsample_min_dist = rep.spacing_p50 * 2.0;
  rep.rec_normal_radius = std::max(rep.spacing_p50 * 5.0, rep.spacing_p90 * 2.5);
  rep.rec_cc_voxel_size = std::max(rep.spacing_p90 * 3.0, rep.spacing_p50 * 4.0);

  // Actionable diagnostic safety warnings
  if (rep.spacing_p10 < rep.spacing_p50 * 0.05) {
    rep.warnings.push_back("Dense near-duplicate points detected (p10 << p50): run Remove Duplicates before normals/meshing.");
  }
  if (tail_ratio > 6.0) {
    rep.warnings.push_back("Heavy sparse outliers detected (p99/p50 > 6x): SOR with k=" +
                           std::to_string(rep.rec_sor_k) + ", nSigma=1.0 strongly recommended.");
  }
  if (rep.has_bimodal_intensity) {
    rep.warnings.push_back("Bimodal Intensity distribution detected: Otsu split at " +
                           std::to_string(rep.intensity_otsu_cutoff) + " can separate materials/vegetation.");
  }

  if (cancel && cancel->is_cancelled()) return cancelled();
  rep.ok = true;
  rep.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return rep;
}

} // namespace cnori
