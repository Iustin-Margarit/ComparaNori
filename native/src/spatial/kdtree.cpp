#include "cnori/kdtree.hpp"
#include "cnori/cache_budget.hpp"
#include "cnori/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>

namespace cnori {

void KdTree3f::build(const PointCloud& cloud, const CancellationToken* cancel, StageProgress* progress) {
  build(cloud.x.data(), cloud.y.data(), cloud.z.data(), cloud.size(), cancel, progress);
}

void KdTree3f::build(
    const float* x, const float* y, const float* z, size_t count,
    const CancellationToken* cancel, StageProgress* progress) {
  nodes_.clear();
  perm_.clear();
  px_.clear();
  py_.clear();
  pz_.clear();
  skipped_nonfinite_ = 0;

  if (!x || !y || !z || count == 0) return;
  if (cancel && cancel->is_cancelled()) return;
  if (progress) progress->begin();

  // H-14: only finite points are indexed. A NaN breaks nth_element's strict weak ordering (UB),
  // and an Inf would stretch every bounding box it falls into.
  perm_.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    if (std::isfinite(x[i]) && std::isfinite(y[i]) && std::isfinite(z[i])) perm_.push_back(static_cast<uint32_t>(i));
  }
  skipped_nonfinite_ = count - perm_.size();
  const size_t n = perm_.size();
  if (n == 0) {
    if (progress) progress->finish();
    return;
  }
  nodes_.reserve((n / kLeafSize) * 2 + 16);

  build_cancel_ = cancel;
  build_progress_ = progress;
  if (!force_sequential_build && n >= 4 * static_cast<size_t>(kPollChunk) && ThreadPool::global().thread_count() > 1) {
    build_parallel(x, y, z);
  } else {
    uint64_t pending = 0;
    build_recursive(nodes_, 0u, static_cast<uint32_t>(n), x, y, z, pending);
    if (progress && pending) progress->add(pending);
  }
  build_cancel_ = nullptr;
  build_progress_ = nullptr;

  if (cancel && cancel->is_cancelled()) {
    nodes_.clear();
    perm_.clear();
    return;
  }

  // Reorder coordinates into cache-friendly contiguous SoA arrays matching perm_
  px_.resize_uninitialized(n);
  py_.resize_uninitialized(n);
  pz_.resize_uninitialized(n);

  ThreadPool::global().parallel_for(
      n, 65536,
      [&](size_t b, size_t e, uint32_t) {
        for (size_t i = b; i < e; ++i) {
          const uint32_t idx = perm_[i];
          px_[i] = x[idx];
          py_[i] = y[idx];
          pz_[i] = z[idx];
        }
      },
      cancel);
  // Review (H-14): a cancel during the reorder leaves skipped blocks unwritten: drop the tree.
  if (cancel && cancel->is_cancelled()) {
    nodes_.clear();
    perm_.clear();
    px_.clear();
    py_.clear();
    pz_.clear();
    return;
  }
  const AABB3f root_b = compute_bounds_soa(px_.data(), py_.data(), pz_.data(), n);
  if (root_b.valid) {
    root_min_[0] = root_b.min_x; root_min_[1] = root_b.min_y; root_min_[2] = root_b.min_z;
    root_max_[0] = root_b.max_x; root_max_[1] = root_b.max_y; root_max_[2] = root_b.max_z;
  } else {
    root_min_[0] = root_min_[1] = root_min_[2] = 0.0f;
    root_max_[0] = root_max_[1] = root_max_[2] = 0.0f;
  }
  if (progress) progress->finish();
}

KdTree3f::Split KdTree3f::split_range(
    uint32_t start, uint32_t count, const float* src_x, const float* src_y, const float* src_z) {
  Split sp;
  if (count <= kLeafSize) return sp;

  // Compute tight AABB of this range to select longest split axis
  float min_x = std::numeric_limits<float>::infinity();
  float min_y = min_x, min_z = min_x;
  float max_x = -min_x, max_y = -min_x, max_z = -min_x;

  // Sample stride for very large ranges so split selection stays O(1) at top levels
  const uint32_t stride = (count > 4096u) ? (count / 2048u) : 1u;
  for (uint32_t i = start; i < start + count; i += stride) {
    const uint32_t p = perm_[i];
    const float vx = src_x[p], vy = src_y[p], vz = src_z[p];
    if (vx < min_x) min_x = vx;
    if (vx > max_x) max_x = vx;
    if (vy < min_y) min_y = vy;
    if (vy > max_y) max_y = vy;
    if (vz < min_z) min_z = vz;
    if (vz > max_z) max_z = vz;
  }

  const float ex = max_x - min_x;
  const float ey = max_y - min_y;
  const float ez = max_z - min_z;
  uint8_t axis = 0;
  float max_e = ex;
  if (ey > max_e) { axis = 1; max_e = ey; }
  if (ez > max_e) { axis = 2; max_e = ez; }
  if (max_e <= 1e-12f) return sp;

  const float* coord = (axis == 0) ? src_x : (axis == 1 ? src_y : src_z);
  const uint32_t mid = start + count / 2u;
  std::nth_element(
      perm_.begin() + start,
      perm_.begin() + mid,
      perm_.begin() + start + count,
      [coord](uint32_t a, uint32_t b) { return coord[a] < coord[b]; });

  sp.leaf = false;
  sp.axis = axis;
  sp.value = coord[perm_[mid]];
  sp.mid = mid;
  return sp;
}

uint32_t KdTree3f::build_recursive(
    std::vector<Node>& out,
    uint32_t start,
    uint32_t count,
    const float* src_x,
    const float* src_y,
    const float* src_z,
    uint64_t& pending) {
  const uint32_t node_idx = static_cast<uint32_t>(out.size());
  out.emplace_back();

  // A cancelled build unwinds quickly: large subtrees collapse into (never used) leaves.
  const bool stop = count >= kPollChunk && build_cancel_ && build_cancel_->is_cancelled();
  const Split sp = stop ? Split{} : split_range(start, count, src_x, src_y, src_z);
  if (sp.leaf) {
    auto& leaf = out[node_idx];
    leaf.left_or_start = start;
    leaf.right_or_count = count;
    leaf.is_leaf = 1;
    pending += count;
    if (build_progress_ && pending >= kPollChunk) {
      build_progress_->add(pending);
      pending = 0;
    }
    return node_idx;
  }

  const uint32_t left_count = sp.mid - start;
  const uint32_t left_id = build_recursive(out, start, left_count, src_x, src_y, src_z, pending);
  const uint32_t right_id = build_recursive(out, sp.mid, count - left_count, src_x, src_y, src_z, pending);

  auto& n = out[node_idx];
  n.left_or_start = left_id;
  n.right_or_count = right_id;
  n.split_val = sp.value;
  n.axis = sp.axis;
  n.is_leaf = 0;
  return node_idx;
}

void KdTree3f::build_parallel(const float* x, const float* y, const float* z) {
  // Breadth-first skeleton: each level's ranges are split in parallel (one flat parallel_for per
  // level, never nested), until every range is small enough to be one task; the tasks are then
  // built into private node arrays in parallel and appended. The split decisions are the
  // sequential builder's, so the tree has the same shape (node numbering differs).
  struct Range {
    uint32_t node, start, count;
  };
  auto& pool = ThreadPool::global();
  const size_t n = perm_.size();
  const uint32_t task_size = static_cast<uint32_t>(
      std::max<size_t>(kPollChunk, n / (static_cast<size_t>(pool.thread_count()) * 4)));

  nodes_.emplace_back();
  std::vector<Range> frontier{{0u, 0u, static_cast<uint32_t>(n)}};
  std::vector<Range> tasks;
  while (!frontier.empty()) {
    std::vector<Range> splitting;
    for (const Range& r : frontier) (r.count <= task_size ? tasks : splitting).push_back(r);
    if (splitting.empty()) break;
    std::vector<Split> splits(splitting.size());
    pool.parallel_for(splitting.size(), 1, [&](size_t b, size_t e, uint32_t) {
      for (size_t i = b; i < e; ++i) splits[i] = split_range(splitting[i].start, splitting[i].count, x, y, z);
    }, build_cancel_);
    if (build_cancel_ && build_cancel_->is_cancelled()) return;

    std::vector<Range> next;
    next.reserve(splitting.size() * 2);
    for (size_t i = 0; i < splitting.size(); ++i) {
      const Range& r = splitting[i];
      const Split& sp = splits[i];
      if (sp.leaf) {  // degenerate (all points coincide): one big leaf, as the sequential builder
        nodes_[r.node] = Node{r.start, r.count, 0.0f, 0, 1, 0};
        if (build_progress_) build_progress_->add(r.count);
        continue;
      }
      const uint32_t left = static_cast<uint32_t>(nodes_.size());
      nodes_.emplace_back();
      const uint32_t right = static_cast<uint32_t>(nodes_.size());
      nodes_.emplace_back();
      nodes_[r.node] = Node{left, right, sp.value, sp.axis, 0, 0};
      next.push_back({left, r.start, sp.mid - r.start});
      next.push_back({right, sp.mid, r.start + r.count - sp.mid});
    }
    frontier = std::move(next);
  }

  std::vector<std::vector<Node>> local(tasks.size());
  pool.parallel_for(tasks.size(), 1, [&](size_t b, size_t e, uint32_t) {
    for (size_t i = b; i < e; ++i) {
      local[i].reserve(tasks[i].count / kLeafSize * 2 + 4);
      uint64_t pending = 0;
      build_recursive(local[i], tasks[i].start, tasks[i].count, x, y, z, pending);
      if (build_progress_ && pending) build_progress_->add(pending);
    }
  }, build_cancel_);
  if (build_cancel_ && build_cancel_->is_cancelled()) return;

  // Append each subtree: its root replaces the placeholder, the rest follow (children re-based).
  for (size_t i = 0; i < tasks.size(); ++i) {
    const std::vector<Node>& sub = local[i];
    const uint32_t base = static_cast<uint32_t>(nodes_.size());
    auto rebase = [base](Node nd) {
      if (!nd.is_leaf) {
        nd.left_or_start = base + nd.left_or_start - 1u;
        nd.right_or_count = base + nd.right_or_count - 1u;
      }
      return nd;
    };
    nodes_[tasks[i].node] = rebase(sub[0]);
    for (size_t j = 1; j < sub.size(); ++j) nodes_.push_back(rebase(sub[j]));
  }
}

uint32_t KdTree3f::knn_search(
    float qx, float qy, float qz,
    uint32_t k,
    uint32_t* out_idx,
    float* out_dist2) const noexcept {
  if (nodes_.empty() || k == 0 || !out_idx || !out_dist2) return 0;

  const float q[3] = {qx, qy, qz};
  const float* px = px_.data();
  const float* py = py_.data();
  const float* pz = pz_.data();
  const uint32_t* perm = perm_.data();

  uint32_t found = 0;
  float worst_d2 = std::numeric_limits<float>::infinity();

  struct StackEntry {
    uint32_t node;
    float min_d2;
  };
  StackEntry stack[64];
  int sp = 0;
  stack[sp++] = StackEntry{0u, 0.0f};

  while (sp > 0) {
    const StackEntry cur = stack[--sp];
    if (cur.min_d2 >= worst_d2 && found == k) continue;

    const Node& n = nodes_[cur.node];
    if (n.is_leaf) {
      const uint32_t end = n.left_or_start + n.right_or_count;
      for (uint32_t i = n.left_or_start; i < end; ++i) {
        const float dx = px[i] - qx;
        const float dy = py[i] - qy;
        const float dz = pz[i] - qz;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (found < k || d2 < worst_d2) {
          // Insertion into sorted ascending array (fast for typical k <= 64)
          uint32_t pos = (found < k) ? found++ : (k - 1);
          while (pos > 0 && d2 < out_dist2[pos - 1]) {
            out_dist2[pos] = out_dist2[pos - 1];
            out_idx[pos] = out_idx[pos - 1];
            --pos;
          }
          out_dist2[pos] = d2;
          out_idx[pos] = perm[i];
          if (found == k) worst_d2 = out_dist2[k - 1];
        }
      }
    } else {
      const float diff = q[n.axis] - n.split_val;
      const uint32_t near_child = (diff < 0.0f) ? n.left_or_start : n.right_or_count;
      const uint32_t far_child = (diff < 0.0f) ? n.right_or_count : n.left_or_start;
      const float plane_d2 = diff * diff;
      if ((found < k || plane_d2 < worst_d2) && sp < 62) {
        stack[sp++] = StackEntry{far_child, plane_d2};
      }
      if (sp < 63) {
        stack[sp++] = StackEntry{near_child, cur.min_d2};
      }
    }
  }
  return found;
}

uint32_t KdTree3f::radius_search(
    float qx, float qy, float qz,
    float r2,
    std::vector<uint32_t>& out_idx,
    std::vector<float>* out_dist2,
    uint32_t max_out) const {
  out_idx.clear();
  if (out_dist2) out_dist2->clear();
  if (nodes_.empty() || r2 < 0.0f) return 0;

  const float q[3] = {qx, qy, qz};
  const float* px = px_.data();
  const float* py = py_.data();
  const float* pz = pz_.data();
  const uint32_t* perm = perm_.data();

  uint32_t stack[64];
  int sp = 0;
  stack[sp++] = 0u;

  while (sp > 0) {
    const Node& n = nodes_[stack[--sp]];
    if (n.is_leaf) {
      const uint32_t end = n.left_or_start + n.right_or_count;
      for (uint32_t i = n.left_or_start; i < end; ++i) {
        const float dx = px[i] - qx;
        const float dy = py[i] - qy;
        const float dz = pz[i] - qz;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 <= r2) {
          out_idx.push_back(perm[i]);
          if (out_dist2) out_dist2->push_back(d2);
          if (max_out > 0 && out_idx.size() >= max_out) {
            return static_cast<uint32_t>(out_idx.size());
          }
        }
      }
    } else {
      const float diff = q[n.axis] - n.split_val;
      const uint32_t near_child = (diff < 0.0f) ? n.left_or_start : n.right_or_count;
      const uint32_t far_child = (diff < 0.0f) ? n.right_or_count : n.left_or_start;
      if (diff * diff <= r2 && sp < 62) {
        stack[sp++] = far_child;
      }
      if (sp < 63) {
        stack[sp++] = near_child;
      }
    }
  }
  return static_cast<uint32_t>(out_idx.size());
}

uint32_t KdTree3f::radius_count(
    float qx, float qy, float qz,
    float r2,
    uint32_t early_stop) const noexcept {
  if (nodes_.empty() || r2 < 0.0f || early_stop == 0) return 0;

  const float q[3] = {qx, qy, qz};
  const float* px = px_.data();
  const float* py = py_.data();
  const float* pz = pz_.data();

  uint32_t count = 0;
  uint32_t stack[64];
  int sp = 0;
  stack[sp++] = 0u;

  while (sp > 0) {
    const Node& n = nodes_[stack[--sp]];
    if (n.is_leaf) {
      const uint32_t end = n.left_or_start + n.right_or_count;
      for (uint32_t i = n.left_or_start; i < end; ++i) {
        const float dx = px[i] - qx;
        const float dy = py[i] - qy;
        const float dz = pz[i] - qz;
        if (dx * dx + dy * dy + dz * dz <= r2) {
          if (++count >= early_stop) return count;
        }
      }
    } else {
      const float diff = q[n.axis] - n.split_val;
      const uint32_t near_child = (diff < 0.0f) ? n.left_or_start : n.right_or_count;
      const uint32_t far_child = (diff < 0.0f) ? n.right_or_count : n.left_or_start;
      if (diff * diff <= r2 && sp < 62) {
        stack[sp++] = far_child;
      }
      if (sp < 63) {
        stack[sp++] = near_child;
      }
    }
  }
  return count;
}

KdTree3f::CylinderProjectionStats KdTree3f::cylinder_projection_stats(
    double qx, double qy, double qz,
    double nx, double ny, double nz,
    double r_proj, double max_depth) const noexcept {
  CylinderProjectionStats out{};
  if (nodes_.empty() || r_proj < 0.0 || max_depth < 0.0) return out;

  // Orthonormal tangent basis (u, v) perpendicular to unit axis n
  double ux, uy, uz;
  if (std::abs(nz) < 0.9) {
    ux = -ny;
    uy = nx;
    uz = 0.0;
  } else {
    ux = 0.0;
    uy = -nz;
    uz = ny;
  }
  const double ulen = std::sqrt(ux * ux + uy * uy + uz * uz);
  if (ulen > 1e-12) {
    const double inv_u = 1.0 / ulen;
    ux *= inv_u; uy *= inv_u; uz *= inv_u;
  } else {
    ux = 1.0; uy = 0.0; uz = 0.0;
  }
  const double vx = ny * uz - nz * uy;
  const double vy = nz * ux - nx * uz;
  const double vz = nx * uy - ny * ux;

  const double anx = std::abs(nx), any = std::abs(ny), anz = std::abs(nz);
  const double aux = std::abs(ux), auy = std::abs(uy), auz = std::abs(uz);
  const double avx = std::abs(vx), avy = std::abs(vy), avz = std::abs(vz);

  // Exact tight axis-aligned bounding box of the oriented cylinder
  constexpr double kPad = 1e-4;
  const double hx = max_depth * anx + r_proj * std::sqrt(std::max(0.0, 1.0 - nx * nx)) + kPad;
  const double hy = max_depth * any + r_proj * std::sqrt(std::max(0.0, 1.0 - ny * ny)) + kPad;
  const double hz = max_depth * anz + r_proj * std::sqrt(std::max(0.0, 1.0 - nz * nz)) + kPad;
  const double qmin[3] = {qx - hx, qy - hy, qz - hz};
  const double qmax[3] = {qx + hx, qy + hy, qz + hz};

  if (root_max_[0] < qmin[0] || root_min_[0] > qmax[0] ||
      root_max_[1] < qmin[1] || root_min_[1] > qmax[1] ||
      root_max_[2] < qmin[2] || root_min_[2] > qmax[2]) {
    return out;
  }

  const double r_proj2 = r_proj * r_proj;
  const float* px = px_.data();
  const float* py = py_.data();
  const float* pz = pz_.data();

  struct Frame {
    uint32_t node;
    float bmin[3];
    float bmax[3];
  };
  Frame stack[64];
  int sp = 0;
  stack[sp++] = Frame{
      0u,
      {root_min_[0], root_min_[1], root_min_[2]},
      {root_max_[0], root_max_[1], root_max_[2]}};

  uint32_t count = 0;
  double mean = 0.0;
  double m2 = 0.0;

  while (sp > 0) {
    const Frame f = stack[--sp];
    // 3-axis OBB SAT test against node AABB (exact conservative culling for narrow cylinders)
    const double bcx = 0.5 * (static_cast<double>(f.bmin[0]) + f.bmax[0]) - qx;
    const double bcy = 0.5 * (static_cast<double>(f.bmin[1]) + f.bmax[1]) - qy;
    const double bcz = 0.5 * (static_cast<double>(f.bmin[2]) + f.bmax[2]) - qz;
    const double bhx = 0.5 * (static_cast<double>(f.bmax[0]) - f.bmin[0]);
    const double bhy = 0.5 * (static_cast<double>(f.bmax[1]) - f.bmin[1]);
    const double bhz = 0.5 * (static_cast<double>(f.bmax[2]) - f.bmin[2]);

    if (std::abs(bcx * nx + bcy * ny + bcz * nz) > max_depth + bhx * anx + bhy * any + bhz * anz + kPad) continue;
    if (std::abs(bcx * ux + bcy * uy + bcz * uz) > r_proj + bhx * aux + bhy * auy + bhz * auz + kPad) continue;
    if (std::abs(bcx * vx + bcy * vy + bcz * vz) > r_proj + bhx * avx + bhy * avy + bhz * avz + kPad) continue;

    const Node& n = nodes_[f.node];
    if (n.is_leaf) {
      const uint32_t end = n.left_or_start + n.right_or_count;
      for (uint32_t i = n.left_or_start; i < end; ++i) {
        const double rx = static_cast<double>(px[i]) - qx;
        const double ry = static_cast<double>(py[i]) - qy;
        const double rz = static_cast<double>(pz[i]) - qz;
        const double t = rx * nx + ry * ny + rz * nz;
        if (std::abs(t) > max_depth) continue;
        const double ppx = rx - t * nx;
        const double ppy = ry - t * ny;
        const double ppz = rz - t * nz;
        if (ppx * ppx + ppy * ppy + ppz * ppz > r_proj2) continue;
        ++count;
        const double delta = t - mean;
        mean += delta / static_cast<double>(count);
        m2 += delta * (t - mean);
      }
    } else {
      const uint8_t axis = n.axis;
      const float sv = n.split_val;
      if (qmax[axis] >= static_cast<double>(sv) && sp < 64) {
        Frame rf = f;
        rf.node = n.right_or_count;
        if (sv > rf.bmin[axis]) rf.bmin[axis] = sv;
        stack[sp++] = rf;
      }
      if (qmin[axis] <= static_cast<double>(sv) && sp < 64) {
        Frame lf = f;
        lf.node = n.left_or_start;
        if (sv < lf.bmax[axis]) lf.bmax[axis] = sv;
        stack[sp++] = lf;
      }
    }
  }

  out.count = count;
  out.mean = mean;
  out.m2 = m2;
  return out;
}

uint32_t KdTree3f::radius_covariance(
    float qx, float qy, float qz,
    float r2,
    double out_cov[3][3]) const noexcept {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) out_cov[r][c] = 0.0;
  if (nodes_.empty() || r2 < 0.0f) return 0;

  const float q[3] = {qx, qy, qz};
  const float* px = px_.data();
  const float* py = py_.data();
  const float* pz = pz_.data();

  uint32_t count = 0;
  double sx = 0.0, sy = 0.0, sz = 0.0;
  double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;

  uint32_t stack[64];
  int sp = 0;
  stack[sp++] = 0u;

  while (sp > 0) {
    const Node& n = nodes_[stack[--sp]];
    if (n.is_leaf) {
      const uint32_t end = n.left_or_start + n.right_or_count;
      for (uint32_t i = n.left_or_start; i < end; ++i) {
        const float fx = px[i] - qx;
        const float fy = py[i] - qy;
        const float fz = pz[i] - qz;
        if (fx * fx + fy * fy + fz * fz <= r2) {
          const double dx = static_cast<double>(fx);
          const double dy = static_cast<double>(fy);
          const double dz = static_cast<double>(fz);
          sx += dx; sy += dy; sz += dz;
          sxx += dx * dx; sxy += dx * dy; sxz += dx * dz;
          syy += dy * dy; syz += dy * dz; szz += dz * dz;
          ++count;
        }
      }
    } else {
      const float diff = q[n.axis] - n.split_val;
      const uint32_t near_child = (diff < 0.0f) ? n.left_or_start : n.right_or_count;
      const uint32_t far_child = (diff < 0.0f) ? n.right_or_count : n.left_or_start;
      if (diff * diff <= r2 && sp < 62) {
        stack[sp++] = far_child;
      }
      if (sp < 63) {
        stack[sp++] = near_child;
      }
    }
  }

  if (count >= 3) {
    const double inv = 1.0 / static_cast<double>(count);
    const double mx = sx * inv, my = sy * inv, mz = sz * inv;
    out_cov[0][0] = sxx - static_cast<double>(count) * mx * mx;
    out_cov[0][1] = out_cov[1][0] = sxy - static_cast<double>(count) * mx * my;
    out_cov[0][2] = out_cov[2][0] = sxz - static_cast<double>(count) * mx * mz;
    out_cov[1][1] = syy - static_cast<double>(count) * my * my;
    out_cov[1][2] = out_cov[2][1] = syz - static_cast<double>(count) * my * mz;
    out_cov[2][2] = szz - static_cast<double>(count) * mz * mz;
  }
  return count;
}

// -----------------------------------------------------------------------------
// H-14: shared KD-tree cache (see kdtree.hpp)
// -----------------------------------------------------------------------------
namespace {

// An owned buffer or (H-27c) a mapped column's keep-alive; `get()` identifies the storage.
using CoordStorage = std::shared_ptr<const void>;

struct CacheEntry {
  CoordStorage x, y, z;  // held: keeps use_count > 1, so nobody can rewrite them in place
  std::shared_ptr<const KdTree3f> tree;
  uint64_t last_use = 0;
};

constexpr size_t kMaxEntries = 8;

// H-09: tree bytes count against the global CacheBudget (the held coordinates are shared with
// their cloud and are not counted); LRU eviction across caches happens there.
struct KdTreeCache final : BudgetedCache {
  mutable std::mutex mtx;
  std::vector<CacheEntry> entries;
  uint64_t hits = 0;
  uint64_t builds = 0;

  KdTreeCache() { CacheBudget::global().add(this); }
  ~KdTreeCache() override { CacheBudget::global().remove(this); }

  size_t cached_bytes() const override {
    std::lock_guard<std::mutex> lock(mtx);
    size_t b = 0;
    for (const CacheEntry& e : entries) b += e.tree->memory_bytes();
    return b;
  }
  uint64_t oldest_use() const override {
    std::lock_guard<std::mutex> lock(mtx);
    uint64_t u = UINT64_MAX;
    for (const CacheEntry& e : entries) u = std::min(u, e.last_use);
    return u;
  }
  size_t evict_oldest() override {
    CacheEntry dropped;  // freed after unlocking
    {
      std::lock_guard<std::mutex> lock(mtx);
      if (entries.empty()) return 0;
      auto lru = std::min_element(entries.begin(), entries.end(),
                                  [](const CacheEntry& a, const CacheEntry& b) { return a.last_use < b.last_use; });
      dropped = std::move(*lru);
      entries.erase(lru);
    }
    return dropped.tree ? dropped.tree->memory_bytes() : 0;
  }

  // Entries whose coordinates only the cache still holds: no cloud can ask for them again.
  // Called under `mtx`; the dropped trees are moved to `dropped` and freed after unlocking.
  void purge_locked(std::vector<CacheEntry>& dropped) {
    for (size_t i = 0; i < entries.size();) {
      const CacheEntry& e = entries[i];
      if (e.x.use_count() == 1 || e.y.use_count() == 1 || e.z.use_count() == 1) {
        dropped.push_back(std::move(entries[i]));
        entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(i));
      } else {
        ++i;
      }
    }
  }
};

KdTreeCache& cache() {
  static KdTreeCache c;
  return c;
}

}  // namespace

std::shared_ptr<const KdTree3f> shared_kdtree(
    const PointCloud& cloud, const CancellationToken* cancel, StageProgress* progress) {
  const bool cacheable = cloud.x.frozen() && cloud.y.frozen() && cloud.z.frozen();
  if (!cacheable) {
    auto t = std::make_shared<KdTree3f>();
    t->build(cloud, cancel, progress);
    return t;
  }
  CoordStorage x = cloud.x.storage(), y = cloud.y.storage(), z = cloud.z.storage();
  auto& c = cache();
  {
    std::vector<CacheEntry> dropped;
    std::lock_guard<std::mutex> lock(c.mtx);
    c.purge_locked(dropped);
    for (CacheEntry& e : c.entries) {
      if (e.x == x && e.y == y && e.z == z) {
        e.last_use = CacheBudget::global().tick();
        ++c.hits;
        if (progress) {
          progress->begin();
          progress->finish();
        }
        return e.tree;
      }
    }
  }

  // Build outside the lock (two concurrent misses may both build; the first insert wins).
  auto built = std::make_shared<KdTree3f>();
  built->build(cloud, cancel, progress);
  if (cancel && cancel->is_cancelled()) return built;
  std::shared_ptr<const KdTree3f> tree = std::move(built);

  {
    std::vector<CacheEntry> dropped;  // freed after unlocking
    std::lock_guard<std::mutex> lock(c.mtx);
    ++c.builds;
    for (CacheEntry& e : c.entries) {
      if (e.x == x && e.y == y && e.z == z) return e.tree;
    }
    c.entries.push_back(CacheEntry{std::move(x), std::move(y), std::move(z), tree, CacheBudget::global().tick()});
    // Bound by count here; bytes are bounded by the global budget below.
    while (c.entries.size() > kMaxEntries) {
      auto lru = std::min_element(c.entries.begin(), c.entries.end() - 1,
                                  [](const CacheEntry& a, const CacheEntry& b) { return a.last_use < b.last_use; });
      dropped.push_back(std::move(*lru));
      c.entries.erase(lru);
    }
  }
  // A tree larger than the whole budget is still returned to the caller; it is just not kept.
  CacheBudget::global().enforce();
  return tree;
}

KdTreeCacheStats kdtree_cache_stats() {
  auto& c = cache();
  std::lock_guard<std::mutex> lock(c.mtx);
  KdTreeCacheStats st;
  st.entries = c.entries.size();
  for (const CacheEntry& e : c.entries) st.bytes += e.tree->memory_bytes();
  st.hits = c.hits;
  st.builds = c.builds;
  return st;
}

void purge_kdtree_cache() {
  std::vector<CacheEntry> dropped;  // freed after unlocking
  auto& c = cache();
  std::lock_guard<std::mutex> lock(c.mtx);
  c.purge_locked(dropped);
}

void clear_kdtree_cache() {
  std::vector<CacheEntry> dropped;
  auto& c = cache();
  std::lock_guard<std::mutex> lock(c.mtx);
  dropped.swap(c.entries);
}

} // namespace cnori
