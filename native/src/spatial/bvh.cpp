#include "cnori/bvh.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cnori {

namespace {

inline float point_aabb_dist2(
    float qx, float qy, float qz,
    const MeshBvh::Node& n) noexcept {
  const float dx = std::max({n.min_x - qx, 0.0f, qx - n.max_x});
  const float dy = std::max({n.min_y - qy, 0.0f, qy - n.max_y});
  const float dz = std::max({n.min_z - qz, 0.0f, qz - n.max_z});
  return dx * dx + dy * dy + dz * dz;
}

inline bool ray_aabb_intersect(
    float ox, float oy, float oz,
    float inv_dx, float inv_dy, float inv_dz,
    float t_min, float t_max,
    const MeshBvh::Node& n,
    float& out_t_near) noexcept {
  const float tx1 = (n.min_x - ox) * inv_dx;
  const float tx2 = (n.max_x - ox) * inv_dx;
  float tmin = std::max(t_min, std::min(tx1, tx2));
  float tmax = std::min(t_max, std::max(tx1, tx2));

  const float ty1 = (n.min_y - oy) * inv_dy;
  const float ty2 = (n.max_y - oy) * inv_dy;
  tmin = std::max(tmin, std::min(ty1, ty2));
  tmax = std::min(tmax, std::max(ty1, ty2));

  const float tz1 = (n.min_z - oz) * inv_dz;
  const float tz2 = (n.max_z - oz) * inv_dz;
  tmin = std::max(tmin, std::min(tz1, tz2));
  tmax = std::min(tmax, std::max(tz1, tz2));

  out_t_near = tmin;
  return tmax >= tmin;
}

enum class TriFeature : uint8_t {
  VertexA = 0,
  VertexB = 1,
  VertexC = 2,
  EdgeAB  = 3,
  EdgeBC  = 4,
  EdgeCA  = 5,
  Face    = 6,
};

inline float closest_point_on_tri_feature(
    float qx, float qy, float qz,
    float ax, float ay, float az,
    float e0x, float e0y, float e0z,
    float e1x, float e1y, float e1z,
    float& cx, float& cy, float& cz,
    TriFeature& feat) noexcept {
  const float pax = qx - ax, pay = qy - ay, paz = qz - az;
  const float d1 = e0x * pax + e0y * pay + e0z * paz;
  const float d2 = e1x * pax + e1y * pay + e1z * paz;
  if (d1 <= 0.0f && d2 <= 0.0f) {
    cx = ax; cy = ay; cz = az;
    feat = TriFeature::VertexA;
    return pax * pax + pay * pay + paz * paz;
  }

  const float pbx = pax - e0x, pby = pay - e0y, pbz = paz - e0z;
  const float d3 = e0x * pbx + e0y * pby + e0z * pbz;
  const float d4 = e1x * pbx + e1y * pby + e1z * pbz;
  if (d3 >= 0.0f && d4 <= d3) {
    cx = ax + e0x; cy = ay + e0y; cz = az + e0z;
    feat = TriFeature::VertexB;
    return pbx * pbx + pby * pby + pbz * pbz;
  }

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(d1 - d3, 1e-30f);
    cx = ax + v * e0x; cy = ay + v * e0y; cz = az + v * e0z;
    feat = TriFeature::EdgeAB;
    const float dx = qx - cx, dy = qy - cy, dz = qz - cz;
    return dx * dx + dy * dy + dz * dz;
  }

  const float pcx = pax - e1x, pcy = pay - e1y, pcz = paz - e1z;
  const float d5 = e0x * pcx + e0y * pcy + e0z * pcz;
  const float d6 = e1x * pcx + e1y * pcy + e1z * pcz;
  if (d6 >= 0.0f && d5 <= d6) {
    cx = ax + e1x; cy = ay + e1y; cz = az + e1z;
    feat = TriFeature::VertexC;
    return pcx * pcx + pcy * pcy + pcz * pcz;
  }

  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(d2 - d6, 1e-30f);
    cx = ax + w * e1x; cy = ay + w * e1y; cz = az + w * e1z;
    feat = TriFeature::EdgeCA;
    const float dx = qx - cx, dy = qy - cy, dz = qz - cz;
    return dx * dx + dy * dy + dz * dz;
  }

  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max((d4 - d3) + (d5 - d6), 1e-30f);
    cx = (ax + e0x) + w * (e1x - e0x);
    cy = (ay + e0y) + w * (e1y - e0y);
    cz = (az + e0z) + w * (e1z - e0z);
    feat = TriFeature::EdgeBC;
    const float dx = qx - cx, dy = qy - cy, dz = qz - cz;
    return dx * dx + dy * dy + dz * dz;
  }

  const float denom = 1.0f / std::max(va + vb + vc, 1e-30f);
  const float v = vb * denom;
  const float w = vc * denom;
  cx = ax + v * e0x + w * e1x;
  cy = ay + v * e0y + w * e1y;
  cz = az + v * e0z + w * e1z;
  feat = TriFeature::Face;
  const float dx = qx - cx, dy = qy - cy, dz = qz - cz;
  return dx * dx + dy * dy + dz * dz;
}

} // namespace

void MeshBvh::build(const TriangleMesh& mesh, const CancellationToken* cancel) {
  nodes_.clear();
  tri_order_.clear();
  packed_tris_.clear();

  const size_t nt = mesh.triangle_count();
  const size_t nv = mesh.vertex_count();
  if (nt == 0 || nv == 0) return;

  std::vector<BuildTri> tris;
  tris.reserve(nt);
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3 + 0];
    const uint32_t i1 = mesh.indices[t * 3 + 1];
    const uint32_t i2 = mesh.indices[t * 3 + 2];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;

    const float ax = mesh.vx[i0], ay = mesh.vy[i0], az = mesh.vz[i0];
    const float bx = mesh.vx[i1], by = mesh.vy[i1], bz = mesh.vz[i1];
    const float cx = mesh.vx[i2], cy = mesh.vy[i2], cz = mesh.vz[i2];

    BuildTri bt{};
    bt.min_x = std::min({ax, bx, cx});
    bt.min_y = std::min({ay, by, cy});
    bt.min_z = std::min({az, bz, cz});
    bt.max_x = std::max({ax, bx, cx});
    bt.max_y = std::max({ay, by, cy});
    bt.max_z = std::max({az, bz, cz});
    bt.cx = (ax + bx + cx) * (1.0f / 3.0f);
    bt.cy = (ay + by + cy) * (1.0f / 3.0f);
    bt.cz = (az + bz + cz) * (1.0f / 3.0f);
    bt.idx = static_cast<uint32_t>(t);
    tris.push_back(bt);
  }
  if (tris.empty() || (cancel && cancel->is_cancelled())) return;

  nodes_.reserve(tris.size() * 2 + 1);
  nodes_.emplace_back();
  build_into_node(0u, tris, 0u, static_cast<uint32_t>(tris.size()), 0u);

  tri_order_.resize(tris.size());
  packed_tris_.resize(tris.size());
  for (size_t i = 0; i < tris.size(); ++i) {
    const uint32_t orig = tris[i].idx;
    tri_order_[i] = orig;
    const uint32_t i0 = mesh.indices[orig * 3 + 0];
    const uint32_t i1 = mesh.indices[orig * 3 + 1];
    const uint32_t i2 = mesh.indices[orig * 3 + 2];
    const float ax = mesh.vx[i0], ay = mesh.vy[i0], az = mesh.vz[i0];
    packed_tris_[i] = TriPacked{
        ax, ay, az,
        mesh.vx[i1] - ax, mesh.vy[i1] - ay, mesh.vz[i1] - az,
        mesh.vx[i2] - ax, mesh.vy[i2] - ay, mesh.vz[i2] - az,
        orig};
  }
}

void MeshBvh::build_into_node(
    uint32_t nid, std::vector<BuildTri>& tris, uint32_t start, uint32_t count, uint32_t depth) {

  float bmin_x = std::numeric_limits<float>::infinity(), bmin_y = bmin_x, bmin_z = bmin_x;
  float bmax_x = -bmin_x, bmax_y = -bmin_x, bmax_z = -bmin_x;
  float cmin_x = bmin_x, cmin_y = bmin_x, cmin_z = bmin_x;
  float cmax_x = bmax_x, cmax_y = bmax_x, cmax_z = bmax_x;

  for (uint32_t i = start; i < start + count; ++i) {
    const auto& t = tris[i];
    if (t.min_x < bmin_x) bmin_x = t.min_x;
    if (t.min_y < bmin_y) bmin_y = t.min_y;
    if (t.min_z < bmin_z) bmin_z = t.min_z;
    if (t.max_x > bmax_x) bmax_x = t.max_x;
    if (t.max_y > bmax_y) bmax_y = t.max_y;
    if (t.max_z > bmax_z) bmax_z = t.max_z;
    if (t.cx < cmin_x) cmin_x = t.cx;
    if (t.cy < cmin_y) cmin_y = t.cy;
    if (t.cz < cmin_z) cmin_z = t.cz;
    if (t.cx > cmax_x) cmax_x = t.cx;
    if (t.cy > cmax_y) cmax_y = t.cy;
    if (t.cz > cmax_z) cmax_z = t.cz;
  }

  auto make_leaf = [&]() {
    auto& n = nodes_[nid];
    n.min_x = bmin_x; n.min_y = bmin_y; n.min_z = bmin_z;
    n.max_x = bmax_x; n.max_y = bmax_y; n.max_z = bmax_z;
    n.left_or_first = start;
    n.count = count;
  };

  if (count <= kLeafMaxTris || depth >= 56u) {
    make_leaf();
    return;
  }

  // Binned SAH (12 bins across X/Y/Z)
  constexpr int kBins = 12;
  struct Bin {
    float min_x = std::numeric_limits<float>::infinity();
    float min_y = std::numeric_limits<float>::infinity();
    float min_z = std::numeric_limits<float>::infinity();
    float max_x = -std::numeric_limits<float>::infinity();
    float max_y = -std::numeric_limits<float>::infinity();
    float max_z = -std::numeric_limits<float>::infinity();
    uint32_t count = 0;
    void add(const BuildTri& t) noexcept {
      if (t.min_x < min_x) min_x = t.min_x;
      if (t.min_y < min_y) min_y = t.min_y;
      if (t.min_z < min_z) min_z = t.min_z;
      if (t.max_x > max_x) max_x = t.max_x;
      if (t.max_y > max_y) max_y = t.max_y;
      if (t.max_z > max_z) max_z = t.max_z;
      ++count;
    }
    void merge(const Bin& o) noexcept {
      if (o.count == 0) return;
      if (o.min_x < min_x) min_x = o.min_x;
      if (o.min_y < min_y) min_y = o.min_y;
      if (o.min_z < min_z) min_z = o.min_z;
      if (o.max_x > max_x) max_x = o.max_x;
      if (o.max_y > max_y) max_y = o.max_y;
      if (o.max_z > max_z) max_z = o.max_z;
      count += o.count;
    }
    float area() const noexcept {
      if (count == 0) return 0.0f;
      const float dx = std::max(0.0f, max_x - min_x);
      const float dy = std::max(0.0f, max_y - min_y);
      const float dz = std::max(0.0f, max_z - min_z);
      return 2.0f * (dx * dy + dy * dz + dz * dx);
    }
  };

  int best_axis = -1;
  float best_split = 0.0f;
  float best_cost = std::numeric_limits<float>::infinity();

  const float cmin[3] = {cmin_x, cmin_y, cmin_z};
  const float cmax[3] = {cmax_x, cmax_y, cmax_z};

  for (int axis = 0; axis < 3; ++axis) {
    const float ext = cmax[axis] - cmin[axis];
    if (ext <= 1e-7f) continue;

    Bin bins[kBins];
    const float scale = static_cast<float>(kBins) / ext;
    for (uint32_t i = start; i < start + count; ++i) {
      const float c = (axis == 0) ? tris[i].cx : (axis == 1 ? tris[i].cy : tris[i].cz);
      const int bi = std::clamp(static_cast<int>((c - cmin[axis]) * scale), 0, kBins - 1);
      bins[bi].add(tris[i]);
    }

    float left_area[kBins - 1];
    uint32_t left_cnt[kBins - 1];
    Bin acc_l;
    for (int b = 0; b < kBins - 1; ++b) {
      acc_l.merge(bins[b]);
      left_area[b] = acc_l.area();
      left_cnt[b] = acc_l.count;
    }

    Bin acc_r;
    for (int b = kBins - 1; b >= 1; --b) {
      acc_r.merge(bins[b]);
      const float cost = left_area[b - 1] * static_cast<float>(left_cnt[b - 1]) +
                         acc_r.area() * static_cast<float>(acc_r.count);
      if (left_cnt[b - 1] > 0 && acc_r.count > 0 && cost < best_cost) {
        best_cost = cost;
        best_axis = axis;
        best_split = cmin[axis] + (static_cast<float>(b) / static_cast<float>(kBins)) * ext;
      }
    }
  }

  uint32_t mid = start + count / 2u;
  if (best_axis >= 0) {
    auto it = std::partition(
        tris.begin() + start,
        tris.begin() + start + count,
        [best_axis, best_split](const BuildTri& t) {
          const float c = (best_axis == 0) ? t.cx : (best_axis == 1 ? t.cy : t.cz);
          return c < best_split;
        });
    mid = static_cast<uint32_t>(it - tris.begin());
    if (mid == start || mid == start + count) {
      mid = start + count / 2u;
    }
  }

  const uint32_t lc = static_cast<uint32_t>(nodes_.size());
  nodes_.emplace_back();
  nodes_.emplace_back();

  {
    auto& n = nodes_[nid];
    n.min_x = bmin_x; n.min_y = bmin_y; n.min_z = bmin_z;
    n.max_x = bmax_x; n.max_y = bmax_y; n.max_z = bmax_z;
    n.left_or_first = lc;
    n.count = 0u;
  }

  build_into_node(lc, tris, start, mid - start, depth + 1u);
  build_into_node(lc + 1u, tris, mid, start + count - mid, depth + 1u);
}

MeshClosestHit MeshBvh::closest_point(
    const TriangleMesh& mesh,
    float qx, float qy, float qz,
    float max_dist2) const noexcept {
  MeshClosestHit best{};
  if (nodes_.empty()) return best;

  float best_d2 = max_dist2;
  TriFeature best_feat = TriFeature::Face;

  struct StackItem {
    uint32_t node;
    float d2;
  };
  StackItem stack[64];
  int sp = 0;
  const float root_d2 = point_aabb_dist2(qx, qy, qz, nodes_[0]);
  if (root_d2 <= best_d2) {
    stack[sp++] = StackItem{0u, root_d2};
  }

  while (sp > 0) {
    const StackItem cur = stack[--sp];
    if (cur.d2 > best_d2) continue;
    const Node& n = nodes_[cur.node];
    if (n.count > 0) {
      const uint32_t end = n.left_or_first + n.count;
      for (uint32_t i = n.left_or_first; i < end; ++i) {
        const auto& tr = packed_tris_[i];
        float cx = 0, cy = 0, cz = 0;
        TriFeature feat = TriFeature::Face;
        const float d2 = closest_point_on_tri_feature(
            qx, qy, qz, tr.ax, tr.ay, tr.az, tr.abx, tr.aby, tr.abz, tr.acx, tr.acy, tr.acz,
            cx, cy, cz, feat);
        if (d2 < best_d2) {
          best_d2 = d2;
          best.hit = true;
          best.triangle_index = tr.orig_tri_idx;
          best.dist2 = d2;
          best.closest_x = cx;
          best.closest_y = cy;
          best.closest_z = cz;
          best_feat = feat;
        }
      }
    } else {
      const uint32_t lc = n.left_or_first;
      const uint32_t rc = lc + 1u;
      const float dl = point_aabb_dist2(qx, qy, qz, nodes_[lc]);
      const float dr = point_aabb_dist2(qx, qy, qz, nodes_[rc]);
      if (dl < dr) {
        if (dr <= best_d2 && sp < 62) stack[sp++] = StackItem{rc, dr};
        if (dl <= best_d2 && sp < 63) stack[sp++] = StackItem{lc, dl};
      } else {
        if (dl <= best_d2 && sp < 62) stack[sp++] = StackItem{lc, dl};
        if (dr <= best_d2 && sp < 63) stack[sp++] = StackItem{rc, dr};
      }
    }
  }

  if (best.hit) {
    // Exact Baerentzen & Aanaes (2005) angle-weighted pseudonormal sign classification
    const uint32_t t = best.triangle_index;
    const uint32_t i0 = mesh.indices[t * 3 + 0];
    const uint32_t i1 = mesh.indices[t * 3 + 1];
    const uint32_t i2 = mesh.indices[t * 3 + 2];

    float pnx = 0.0f, pny = 0.0f, pnz = 1.0f;
    const bool has_pn = mesh.has_normals() &&
                        mesh.face_normals.size() >= (t + 1) * 3 &&
                        mesh.edge_pseudonormals.size() >= (t + 1) * 9;
    if (has_pn) {
      switch (best_feat) {
        case TriFeature::VertexA: pnx = mesh.vnx[i0]; pny = mesh.vny[i0]; pnz = mesh.vnz[i0]; break;
        case TriFeature::VertexB: pnx = mesh.vnx[i1]; pny = mesh.vny[i1]; pnz = mesh.vnz[i1]; break;
        case TriFeature::VertexC: pnx = mesh.vnx[i2]; pny = mesh.vny[i2]; pnz = mesh.vnz[i2]; break;
        case TriFeature::EdgeAB:
          pnx = mesh.edge_pseudonormals[t * 9 + 0];
          pny = mesh.edge_pseudonormals[t * 9 + 1];
          pnz = mesh.edge_pseudonormals[t * 9 + 2];
          break;
        case TriFeature::EdgeBC:
          pnx = mesh.edge_pseudonormals[t * 9 + 3];
          pny = mesh.edge_pseudonormals[t * 9 + 4];
          pnz = mesh.edge_pseudonormals[t * 9 + 5];
          break;
        case TriFeature::EdgeCA:
          pnx = mesh.edge_pseudonormals[t * 9 + 6];
          pny = mesh.edge_pseudonormals[t * 9 + 7];
          pnz = mesh.edge_pseudonormals[t * 9 + 8];
          break;
        case TriFeature::Face:
        default:
          pnx = mesh.face_normals[t * 3 + 0];
          pny = mesh.face_normals[t * 3 + 1];
          pnz = mesh.face_normals[t * 3 + 2];
          break;
      }
    }
    best.normal_x = pnx;
    best.normal_y = pny;
    best.normal_z = pnz;

    const float dx = qx - best.closest_x;
    const float dy = qy - best.closest_y;
    const float dz = qz - best.closest_z;
    const float dot = dx * pnx + dy * pny + dz * pnz;
    const float dist = std::sqrt(std::max(0.0f, best.dist2));
    best.signed_distance = (dot < 0.0f) ? -dist : dist;
  }
  return best;
}

MeshRayHit MeshBvh::intersect_ray(
    const TriangleMesh& /*mesh*/,
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float t_min, float t_max) const noexcept {
  MeshRayHit best{};
  if (nodes_.empty()) return best;

  const float inv_dx = (std::fabs(dx) > 1e-12f) ? (1.0f / dx) : 1e30f;
  const float inv_dy = (std::fabs(dy) > 1e-12f) ? (1.0f / dy) : 1e30f;
  const float inv_dz = (std::fabs(dz) > 1e-12f) ? (1.0f / dz) : 1e30f;

  float best_t = t_max;
  struct StackItem { uint32_t node; float t_near; };
  StackItem stack[64];
  int sp = 0;
  float t0 = 0.0f;
  if (ray_aabb_intersect(ox, oy, oz, inv_dx, inv_dy, inv_dz, t_min, best_t, nodes_[0], t0)) {
    stack[sp++] = StackItem{0u, t0};
  }

  while (sp > 0) {
    const StackItem cur = stack[--sp];
    if (cur.t_near > best_t) continue;
    const Node& n = nodes_[cur.node];
    if (n.count > 0) {
      const uint32_t end = n.left_or_first + n.count;
      for (uint32_t i = n.left_or_first; i < end; ++i) {
        const auto& tr = packed_tris_[i];
        // Möller-Trumbore ray-triangle intersection
        const float px = dy * tr.acz - dz * tr.acy;
        const float py = dz * tr.acx - dx * tr.acz;
        const float pz = dx * tr.acy - dy * tr.acx;
        const float det = tr.abx * px + tr.aby * py + tr.abz * pz;
        if (std::fabs(det) < 1e-12f) continue;
        const float inv_det = 1.0f / det;
        const float tx = ox - tr.ax, ty = oy - tr.ay, tz = oz - tr.az;
        const float u = (tx * px + ty * py + tz * pz) * inv_det;
        if (u < 0.0f || u > 1.0f) continue;
        const float qx = ty * tr.abz - tz * tr.aby;
        const float qy = tz * tr.abx - tx * tr.abz;
        const float qz = tx * tr.aby - ty * tr.abx;
        const float v = (dx * qx + dy * qy + dz * qz) * inv_det;
        if (v < 0.0f || u + v > 1.0f) continue;
        const float t = (tr.acx * qx + tr.acy * qy + tr.acz * qz) * inv_det;
        if (t >= t_min && t < best_t) {
          best_t = t;
          best.hit = true;
          best.triangle_index = tr.orig_tri_idx;
          best.t = t;
          best.u = u;
          best.v = v;
          best.hit_x = ox + t * dx;
          best.hit_y = oy + t * dy;
          best.hit_z = oz + t * dz;
        }
      }
    } else {
      const uint32_t lc = n.left_or_first;
      const uint32_t rc = lc + 1u;
      float tl = 0.0f, tr_near = 0.0f;
      const bool hl = ray_aabb_intersect(ox, oy, oz, inv_dx, inv_dy, inv_dz, t_min, best_t, nodes_[lc], tl);
      const bool hr = ray_aabb_intersect(ox, oy, oz, inv_dx, inv_dy, inv_dz, t_min, best_t, nodes_[rc], tr_near);
      if (hl && hr) {
        if (tl < tr_near) {
          if (sp < 62) stack[sp++] = StackItem{rc, tr_near};
          if (sp < 63) stack[sp++] = StackItem{lc, tl};
        } else {
          if (sp < 62) stack[sp++] = StackItem{lc, tl};
          if (sp < 63) stack[sp++] = StackItem{rc, tr_near};
        }
      } else if (hl && sp < 63) {
        stack[sp++] = StackItem{lc, tl};
      } else if (hr && sp < 63) {
        stack[sp++] = StackItem{rc, tr_near};
      }
    }
  }
  return best;
}

} // namespace cnori
