#include "cnori/reconstruction.hpp"
#include "cnori/kdtree.hpp"
#include "cnori/platform.hpp"
#include "cnori/processing.hpp"
#include "cnori/robust_predicates.hpp"
#include "cnori/simd_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace cnori {

namespace {

// =============================================================================
// 2D Delaunay Triangulation (Radial Sweep-Hull + Lawson Legalization, O(N log N))
// =============================================================================

constexpr uint32_t kInvalidIdx = std::numeric_limits<uint32_t>::max();

// H-15: exact-sign predicates (Shewchuk). Floating-point orient/incircle can return inconsistent
// signs on regular grids, cocircular points and large coordinates, which flipped or overlapped
// triangles and could make legalization flip the same edge back and forth.
inline double orient2d_d(double ax, double ay, double bx, double by, double cx, double cy) {
  // Positive if (a, b, c) is counter-clockwise
  return robust::orient2d(ax, ay, bx, by, cx, cy);
}

// True if p lies strictly inside the circumcircle of the counter-clockwise (a, b, c).
inline bool in_circle_d(
    double ax, double ay,
    double bx, double by,
    double cx, double cy,
    double px, double py) {
  return robust::incircle(ax, ay, bx, by, cx, cy, px, py) > 0.0;
}

inline double circumradius2_d(
    double ax, double ay,
    double bx, double by,
    double cx, double cy,
    double& out_ux, double& out_uy) noexcept {
  const double dx = bx - ax, dy = by - ay;
  const double ex = cx - ax, ey = cy - ay;
  const double bl = dx * dx + dy * dy;
  const double cl = ex * ex + ey * ey;
  const double d = 2.0 * (dx * ey - dy * ex);
  if (d == 0.0 || orient2d_d(ax, ay, bx, by, cx, cy) == 0.0) {  // exactly collinear: no circle
    out_ux = ax;
    out_uy = ay;
    return std::numeric_limits<double>::infinity();
  }
  const double x = (ey * bl - dy * cl) / d;
  const double y = (dx * cl - ex * bl) / d;
  out_ux = ax + x;
  out_uy = ay + y;
  return x * x + y * y;
}

} // namespace

namespace detail {

// Clean Delaunator-style sweep-hull 2D Delaunay triangulation (CCW triangles).
std::vector<uint32_t> triangulate_delaunay_2d(
    const std::vector<double>& ux,
    const std::vector<double>& uy,
    const CancellationToken* cancel,
    StageProgress* progress) {
  const size_t n = ux.size();
  std::vector<uint32_t> triangles;
  if (n < 3) return triangles;

  // 1. Compute bounding box center
  double min_x = ux[0], max_x = ux[0], min_y = uy[0], max_y = uy[0];
  for (size_t i = 1; i < n; ++i) {
    min_x = std::min(min_x, ux[i]); max_x = std::max(max_x, ux[i]);
    min_y = std::min(min_y, uy[i]); max_y = std::max(max_y, uy[i]);
  }
  const double cx = 0.5 * (min_x + max_x);
  const double cy = 0.5 * (min_y + max_y);

  // Pick seed i0 closest to center
  uint32_t i0 = 0;
  double best_d = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < n; ++i) {
    const double d = (ux[i] - cx) * (ux[i] - cx) + (uy[i] - cy) * (uy[i] - cy);
    if (d < best_d) { best_d = d; i0 = static_cast<uint32_t>(i); }
  }

  // Pick seed i1 closest to i0
  uint32_t i1 = kInvalidIdx;
  best_d = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < n; ++i) {
    if (i == i0) continue;
    const double d = (ux[i] - ux[i0]) * (ux[i] - ux[i0]) + (uy[i] - uy[i0]) * (uy[i] - uy[i0]);
    if (d < best_d && d > 0.0) { best_d = d; i1 = static_cast<uint32_t>(i); }
  }
  if (i1 == kInvalidIdx) return triangles;

  // Pick seed i2 forming smallest circumcircle with (i0, i1)
  uint32_t i2 = kInvalidIdx;
  double min_r2 = std::numeric_limits<double>::infinity();
  double ccx = 0.0, ccy = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (i == i0 || i == i1) continue;
    double tx = 0.0, ty = 0.0;
    const double r2 = circumradius2_d(ux[i0], uy[i0], ux[i1], uy[i1], ux[i], uy[i], tx, ty);
    if (r2 < min_r2) {
      min_r2 = r2;
      i2 = static_cast<uint32_t>(i);
      ccx = tx;
      ccy = ty;
    }
  }
  if (i2 == kInvalidIdx || !std::isfinite(min_r2)) return triangles;

  // Ensure (i0, i1, i2) is CCW
  if (orient2d_d(ux[i0], uy[i0], ux[i1], uy[i1], ux[i2], uy[i2]) < 0.0) {
    std::swap(i1, i2);
  }

  // Sort all points by squared distance from seed circumcenter
  std::vector<uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0u);
  std::vector<double> dists(n);
  for (size_t i = 0; i < n; ++i) {
    const double dx = ux[i] - ccx, dy = uy[i] - ccy;
    dists[i] = dx * dx + dy * dy;
  }
  // Ties broken by coordinates so exact duplicates are adjacent and the duplicate skip below sees them.
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    if (dists[a] != dists[b]) return dists[a] < dists[b];
    if (ux[a] != ux[b]) return ux[a] < ux[b];
    return uy[a] < uy[b];
  });

  // Half-edge data structures (Delaunator convention: CCW triangles)
  const size_t max_tris = 2 * n - 5;
  triangles.reserve(max_tris * 3);
  std::vector<uint32_t> halfedges;
  halfedges.reserve(max_tris * 3);

  // Convex hull doubly linked list indexed by point ID
  std::vector<uint32_t> hull_prev(n, 0u);
  std::vector<uint32_t> hull_next(n, 0u);
  std::vector<uint32_t> hull_tri(n, 0u);

  const uint32_t hash_size = static_cast<uint32_t>(
      std::max<size_t>(16u, static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(n))))));
  std::vector<uint32_t> hull_hash(hash_size, kInvalidIdx);

  auto pseudo_angle = [](double dx, double dy) noexcept -> double {
    const double p = dx / (std::fabs(dx) + std::fabs(dy) + 1e-30);
    return ((dy > 0.0) ? (3.0 - p) : (1.0 + p)) * 0.25; // [0, 1)
  };
  auto hash_key = [&](double x, double y) noexcept -> uint32_t {
    const double a = pseudo_angle(x - ccx, y - ccy);
    return static_cast<uint32_t>(std::floor(a * static_cast<double>(hash_size))) % hash_size;
  };

  auto link = [&](uint32_t a, uint32_t b) {
    halfedges[a] = b;
    if (b != kInvalidIdx) halfedges[b] = a;
  };

  auto add_triangle = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t ha, uint32_t hb, uint32_t hc) -> uint32_t {
    const uint32_t t = static_cast<uint32_t>(triangles.size());
    triangles.push_back(a);
    triangles.push_back(b);
    triangles.push_back(c);
    halfedges.push_back(kInvalidIdx);
    halfedges.push_back(kInvalidIdx);
    halfedges.push_back(kInvalidIdx);
    link(t, ha);
    link(t + 1, hb);
    link(t + 2, hc);
    return t;
  };

  uint32_t hull_start = i0;
  std::vector<uint32_t> edge_stack;
  edge_stack.reserve(512);

  auto legalize = [&](uint32_t a) -> uint32_t {
    uint32_t ar = 0;
    edge_stack.clear();
    for (;;) {
      const uint32_t b = halfedges[a];
      const uint32_t a0 = a - (a % 3);
      ar = a0 + ((a + 2) % 3);

      if (b == kInvalidIdx) {
        if (edge_stack.empty()) break;
        a = edge_stack.back();
        edge_stack.pop_back();
        continue;
      }

      const uint32_t b0 = b - (b % 3);
      const uint32_t al = a0 + ((a + 1) % 3);
      const uint32_t bl = b0 + ((b + 2) % 3);

      const uint32_t p0 = triangles[ar];
      const uint32_t pr = triangles[a];
      const uint32_t pl = triangles[al];
      const uint32_t p1 = triangles[bl];

      // Note: triangles are CCW (p0, pr, pl) -> test if p1 is inside circumcircle
      const bool illegal = in_circle_d(ux[p0], uy[p0], ux[pr], uy[pr], ux[pl], uy[pl], ux[p1], uy[p1]);
      if (illegal) {
        triangles[a] = p1;
        triangles[b] = p0;

        const uint32_t hbl = halfedges[bl];
        if (hbl == kInvalidIdx) {
          uint32_t e = hull_start;
          do {
            if (hull_tri[e] == bl) {
              hull_tri[e] = a;
              break;
            }
            e = hull_prev[e];
          } while (e != hull_start);
        }
        link(a, hbl);
        link(b, halfedges[ar]);
        link(ar, bl);

        const uint32_t br = b0 + ((b + 1) % 3);
        edge_stack.push_back(br);
      } else {
        if (edge_stack.empty()) break;
        a = edge_stack.back();
        edge_stack.pop_back();
      }
    }
    return ar;
  };

  // H-15: a point the sweep reaches when it is already inside (or on) the current hull. The sweep
  // order comes from rounded distances to a rounded circumcentre, so this happens on near-degenerate
  // input; it used to be dropped silently, leaving an unused vertex. Insert it into the triangle or
  // edge that contains it (exact predicates) and legalize the edges opposite it.
  auto insert_inside = [&](uint32_t p) {
    const double x = ux[p], y = uy[p];
    const size_t nt = triangles.size();
    for (size_t t = 0; t < nt; t += 3) {
      const uint32_t v[3] = {triangles[t], triangles[t + 1], triangles[t + 2]};
      double o[3];
      bool outside = false;
      for (int k = 0; k < 3 && !outside; ++k) {
        o[k] = orient2d_d(ux[v[k]], uy[v[k]], ux[v[(k + 1) % 3]], uy[v[(k + 1) % 3]], x, y);
        outside = o[k] < 0.0;
      }
      if (outside) continue;
      const int zeros = (o[0] == 0.0) + (o[1] == 0.0) + (o[2] == 0.0);
      if (zeros >= 2) return;  // coincides with a vertex: an exact duplicate
      const uint32_t t0 = static_cast<uint32_t>(t);
      if (zeros == 0) {
        // Strictly inside (v0, v1, v2): t -> (v0, v1, p), new (v1, v2, p) and (v2, v0, p).
        const uint32_t o1 = halfedges[t0 + 1], o2 = halfedges[t0 + 2];
        triangles[t0 + 2] = p;
        const uint32_t t1 = add_triangle(v[1], v[2], p, o1, kInvalidIdx, kInvalidIdx);
        const uint32_t t2 = add_triangle(v[2], v[0], p, o2, kInvalidIdx, kInvalidIdx);
        link(t0 + 1, t1 + 2);
        link(t1 + 1, t2 + 2);
        link(t2 + 1, t0 + 2);
        if (o1 == kInvalidIdx) hull_tri[v[1]] = t1;
        if (o2 == kInvalidIdx) hull_tri[v[2]] = t2;
        legalize(t0);
        legalize(t1);
        legalize(t2);
        return;
      }
      // On edge h = (a -> b) of this triangle (a, b, c).
      const int k = o[0] == 0.0 ? 0 : (o[1] == 0.0 ? 1 : 2);
      const uint32_t h = t0 + static_cast<uint32_t>(k);
      const uint32_t hn = t0 + static_cast<uint32_t>((k + 1) % 3);
      const uint32_t hp = t0 + static_cast<uint32_t>((k + 2) % 3);
      const uint32_t a = triangles[h], b = triangles[hn], c = triangles[hp];
      const uint32_t g = halfedges[h];
      const uint32_t ob = halfedges[hn];
      triangles[hn] = p;  // t -> (a, p, c)
      const uint32_t t1 = add_triangle(p, b, c, kInvalidIdx, ob, hn);
      if (ob == kInvalidIdx) hull_tri[b] = t1 + 1;
      if (g == kInvalidIdx) {
        // On the hull edge a -> b: p becomes a hull vertex between them.
        hull_next[a] = p;
        hull_prev[p] = a;
        hull_next[p] = b;
        hull_prev[b] = p;
        hull_tri[a] = h;
        hull_tri[p] = t1;
        hull_hash[hash_key(x, y)] = p;
        legalize(hp);
        legalize(t1 + 1);
        return;
      }
      // The neighbour (b, a, d) across the edge: -> (b, p, d), new (p, a, d).
      const uint32_t g0 = g - (g % 3);
      const uint32_t gn = g0 + ((g + 1) % 3);
      const uint32_t gp = g0 + ((g + 2) % 3);
      const uint32_t d = triangles[gp];
      const uint32_t oa = halfedges[gn];
      triangles[gn] = p;
      const uint32_t u1 = add_triangle(p, a, d, h, oa, gn);
      link(g, t1);
      if (oa == kInvalidIdx) hull_tri[a] = u1 + 1;
      legalize(hp);
      legalize(t1 + 1);
      legalize(gp);
      legalize(u1 + 1);
      return;
    }
  };

  // Seed hull with CCW triangle (i0, i1, i2)
  hull_next[i0] = hull_prev[i2] = i1;
  hull_next[i1] = hull_prev[i0] = i2;
  hull_next[i2] = hull_prev[i1] = i0;
  hull_tri[i0] = 0;
  hull_tri[i1] = 1;
  hull_tri[i2] = 2;
  hull_hash[hash_key(ux[i0], uy[i0])] = i0;
  hull_hash[hash_key(ux[i1], uy[i1])] = i1;
  hull_hash[hash_key(ux[i2], uy[i2])] = i2;

  add_triangle(i0, i1, i2, kInvalidIdx, kInvalidIdx, kInvalidIdx);

  double xp = std::numeric_limits<double>::quiet_NaN();
  double yp = std::numeric_limits<double>::quiet_NaN();

  if (progress) progress->begin();
  for (size_t k = 0; k < n; ++k) {
    if ((k & 4095u) == 0) {
      // A cancelled triangulation returns no triangles; the caller reports the cancel.
      if (cancel && cancel->is_cancelled()) return {};
      if (progress) progress->set(k);
    }
    const uint32_t i = order[k];
    const double x = ux[i], y = uy[i];

    // Exact duplicates only (they are adjacent in `order`). Near-duplicates are distinct points:
    // with exact predicates they triangulate correctly, and skipping them left vertices unused.
    if (k > 0 && x == xp && y == yp) continue;
    xp = x; yp = y;

    if (i == i0 || i == i1 || i == i2) continue;

    // Find a visible edge on the convex hull using angular hash
    uint32_t start = kInvalidIdx;
    const uint32_t key = hash_key(x, y);
    for (uint32_t j = 0; j < hash_size; ++j) {
      start = hull_hash[(key + j) % hash_size];
      if (start != kInvalidIdx && start != hull_next[start]) break;
    }
    if (start == kInvalidIdx) start = hull_start;
    start = hull_prev[start];

    uint32_t e = start;
    uint32_t q = hull_next[e];
    // For CCW hull, edge (e -> q) is visible from exterior point (x, y) iff orient2d(x, y, e, q) < 0
    while (orient2d_d(x, y, ux[e], uy[e], ux[q], uy[q]) >= 0.0) {
      e = q;
      if (e == start) {
        e = kInvalidIdx;
        break;
      }
      q = hull_next[e];
    }
    if (e == kInvalidIdx) {
      insert_inside(i);  // no hull edge sees it: it is inside or on the hull already
      continue;
    }

    // Add first triangle (e, i, hull_next[e]) — wait: orient(x,y, e, q) < 0 => orient(e, x, q) > 0 => CCW = (e, i, q)
    uint32_t t = add_triangle(e, i, hull_next[e], kInvalidIdx, kInvalidIdx, hull_tri[e]);
    hull_tri[i] = legalize(t + 2);
    hull_tri[e] = t;

    // Walk forward along hull adding visible triangles
    uint32_t next_v = hull_next[e];
    while (orient2d_d(x, y, ux[next_v], uy[next_v], ux[hull_next[next_v]], uy[hull_next[next_v]]) < 0.0) {
      q = hull_next[next_v];
      t = add_triangle(next_v, i, q, hull_tri[i], kInvalidIdx, hull_tri[next_v]);
      hull_tri[i] = legalize(t + 2);
      hull_next[next_v] = next_v; // mark removed
      next_v = q;
    }

    // Walk backward along hull adding visible triangles
    if (e == start) {
      uint32_t prev_v = hull_prev[e];
      while (orient2d_d(x, y, ux[prev_v], uy[prev_v], ux[e], uy[e]) < 0.0) {
        t = add_triangle(prev_v, i, e, kInvalidIdx, hull_tri[e], hull_tri[prev_v]);
        legalize(t + 2);
        hull_tri[prev_v] = t;
        hull_next[e] = e; // mark removed
        e = prev_v;
        prev_v = hull_prev[e];
      }
    }

    // Update hull links & hash
    hull_start = hull_prev[i] = e;
    hull_next[e] = hull_prev[next_v] = i;
    hull_next[i] = next_v;
    hull_hash[hash_key(x, y)] = i;
    hull_hash[hash_key(ux[e], uy[e])] = e;
  }

  return triangles;
}

}  // namespace detail

namespace {

// =============================================================================
// Standard 256-Case Marching Cubes Tables (Paul Bourke / Lorensen & Cline 1987)
// =============================================================================

static constexpr int kMcEdgeTable[256] = {
    0x0,   0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c, 0x80c, 0x905, 0xa0f, 0xb06, 0xc0a, 0xd03, 0xe09, 0xf00,
    0x190, 0x99,  0x393, 0x29a, 0x596, 0x49f, 0x795, 0x69c, 0x99c, 0x895, 0xb9f, 0xa96, 0xd9a, 0xc93, 0xf99, 0xe90,
    0x230, 0x339, 0x33,  0x13a, 0x636, 0x73f, 0x435, 0x53c, 0xa3c, 0xb35, 0x83f, 0x936, 0xe3a, 0xf33, 0xc39, 0xd30,
    0x3a0, 0x2a9, 0x1a3, 0xaa,  0x7a6, 0x6af, 0x5a5, 0x4ac, 0xbac, 0xaa5, 0x9af, 0x8a6, 0xfaa, 0xea3, 0xda9, 0xca0,
    0x460, 0x569, 0x663, 0x76a, 0x66,  0x16f, 0x265, 0x36c, 0xc6c, 0xd65, 0xe6f, 0xf66, 0x86a, 0x963, 0xa69, 0xb60,
    0x5f0, 0x4f9, 0x7f3, 0x6fa, 0x1f6, 0xff,  0x3f5, 0x2fc, 0xdfc, 0xcf5, 0xfff, 0xef6, 0x9fa, 0x8f3, 0xbf9, 0xaf0,
    0x650, 0x759, 0x453, 0x55a, 0x256, 0x35f, 0x55,  0x15c, 0xe5c, 0xf55, 0xc5f, 0xd56, 0xa5a, 0xb53, 0x859, 0x950,
    0x7c0, 0x6c9, 0x5c3, 0x4ca, 0x3c6, 0x2cf, 0x1c5, 0xcc,  0xfcc, 0xec5, 0xdcf, 0xcc6, 0xbca, 0xac3, 0x9c9, 0x8c0,
    0x8c0, 0x9c9, 0xac3, 0xbca, 0xcc6, 0xdcf, 0xec5, 0xfcc, 0xcc,  0x1c5, 0x2cf, 0x3c6, 0x4ca, 0x5c3, 0x6c9, 0x7c0,
    0x950, 0x859, 0xb53, 0xa5a, 0xd56, 0xc5f, 0xf55, 0xe5c, 0x15c, 0x55,  0x35f, 0x256, 0x55a, 0x453, 0x759, 0x650,
    0xaf0, 0xbf9, 0x8f3, 0x9fa, 0xef6, 0xfff, 0xcf5, 0xdfc, 0x2fc, 0x3f5, 0xff,  0x1f6, 0x6fa, 0x7f3, 0x4f9, 0x5f0,
    0xb60, 0xa69, 0x963, 0x86a, 0xf66, 0xe6f, 0xd65, 0xc6c, 0x36c, 0x265, 0x16f, 0x66,  0x76a, 0x663, 0x569, 0x460,
    0xca0, 0xda9, 0xea3, 0xfaa, 0x8a6, 0x9af, 0xaa5, 0xbac, 0x4ac, 0x5a5, 0x6af, 0x7a6, 0xaa,  0x1a3, 0x2a9, 0x3a0,
    0xd30, 0xc39, 0xf33, 0xe3a, 0x936, 0x83f, 0xb35, 0xa3c, 0x53c, 0x435, 0x73f, 0x636, 0x13a, 0x33,  0x339, 0x230,
    0xe90, 0xf99, 0xc93, 0xd9a, 0xa96, 0xb9f, 0x895, 0x99c, 0x69c, 0x795, 0x49f, 0x596, 0x29a, 0x393, 0x99,  0x190,
    0xf00, 0xe09, 0xd03, 0xc0a, 0xb06, 0xa0f, 0x905, 0x80c, 0x70c, 0x605, 0x50f, 0x406, 0x30a, 0x203, 0x109, 0x0
};

static constexpr int8_t kMcTriTable[256][16] = {
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,8,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,1,9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,8,3,9,8,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,2,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,8,3,1,2,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {9,2,10,0,2,9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {2,8,3,2,10,8,10,9,8,-1,-1,-1,-1,-1,-1,-1},
    {3,11,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,11,2,8,11,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,9,0,2,3,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,11,2,1,9,11,9,8,11,-1,-1,-1,-1,-1,-1,-1},
    {3,10,1,11,10,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,10,1,0,8,10,8,11,10,-1,-1,-1,-1,-1,-1,-1},
    {3,9,0,3,11,9,11,10,9,-1,-1,-1,-1,-1,-1,-1},
    {9,8,10,10,8,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,7,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,3,0,7,3,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,1,9,8,4,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,1,9,4,7,1,7,3,1,-1,-1,-1,-1,-1,-1,-1},
    {1,2,10,8,4,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {3,4,7,3,0,4,1,2,10,-1,-1,-1,-1,-1,-1,-1},
    {9,2,10,9,0,2,8,4,7,-1,-1,-1,-1,-1,-1,-1},
    {2,10,9,2,9,7,2,7,3,7,9,4,-1,-1,-1,-1},
    {8,4,7,3,11,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11,4,7,11,2,4,2,0,4,-1,-1,-1,-1,-1,-1,-1},
    {9,0,1,8,4,7,2,3,11,-1,-1,-1,-1,-1,-1,-1},
    {4,7,11,9,4,11,9,11,2,9,2,1,-1,-1,-1,-1},
    {3,10,1,3,11,10,7,8,4,-1,-1,-1,-1,-1,-1,-1},
    {1,11,10,1,4,11,1,0,4,7,11,4,-1,-1,-1,-1},
    {4,7,8,9,0,11,9,11,10,11,0,3,-1,-1,-1,-1},
    {4,7,11,4,11,9,9,11,10,-1,-1,-1,-1,-1,-1,-1},
    {9,5,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {9,5,4,0,8,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,5,4,1,5,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {8,5,4,8,3,5,3,1,5,-1,-1,-1,-1,-1,-1,-1},
    {1,2,10,9,5,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {3,0,8,1,2,10,4,9,5,-1,-1,-1,-1,-1,-1,-1},
    {5,2,10,5,4,2,4,0,2,-1,-1,-1,-1,-1,-1,-1},
    {2,10,5,3,2,5,3,5,4,3,4,8,-1,-1,-1,-1},
    {9,5,4,2,3,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,11,2,0,8,11,4,9,5,-1,-1,-1,-1,-1,-1,-1},
    {0,5,4,0,1,5,2,3,11,-1,-1,-1,-1,-1,-1,-1},
    {2,1,5,2,5,8,2,8,11,4,8,5,-1,-1,-1,-1},
    {10,3,11,10,1,3,9,5,4,-1,-1,-1,-1,-1,-1,-1},
    {4,9,5,0,8,1,8,10,1,8,11,10,-1,-1,-1,-1},
    {5,4,0,5,0,11,5,11,10,11,0,3,-1,-1,-1,-1},
    {5,4,8,5,8,10,10,8,11,-1,-1,-1,-1,-1,-1,-1},
    {9,7,8,5,7,9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {9,3,0,9,5,3,5,7,3,-1,-1,-1,-1,-1,-1,-1},
    {0,7,8,0,1,7,1,5,7,-1,-1,-1,-1,-1,-1,-1},
    {1,5,3,3,5,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {9,7,8,9,5,7,10,1,2,-1,-1,-1,-1,-1,-1,-1},
    {10,1,2,9,5,0,5,3,0,5,7,3,-1,-1,-1,-1},
    {8,0,2,8,2,5,8,5,7,10,5,2,-1,-1,-1,-1},
    {2,10,5,2,5,3,3,5,7,-1,-1,-1,-1,-1,-1,-1},
    {7,9,5,7,8,9,3,11,2,-1,-1,-1,-1,-1,-1,-1},
    {9,5,7,9,7,2,9,2,0,2,7,11,-1,-1,-1,-1},
    {2,3,11,0,1,8,1,7,8,1,5,7,-1,-1,-1,-1},
    {11,2,1,11,1,7,7,1,5,-1,-1,-1,-1,-1,-1,-1},
    {9,5,8,8,5,7,10,1,3,10,3,11,-1,-1,-1,-1},
    {5,7,0,5,0,9,7,11,0,1,0,10,11,10,0,-1},
    {11,10,0,11,0,3,10,5,0,8,0,7,5,7,0,-1},
    {11,10,5,7,11,5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {10,6,5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,8,3,5,10,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {9,0,1,5,10,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,8,3,1,9,8,5,10,6,-1,-1,-1,-1,-1,-1,-1},
    {1,6,5,2,6,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,6,5,1,2,6,3,0,8,-1,-1,-1,-1,-1,-1,-1},
    {9,6,5,9,0,6,0,2,6,-1,-1,-1,-1,-1,-1,-1},
    {5,9,8,5,8,2,5,2,6,3,2,8,-1,-1,-1,-1},
    {2,3,11,10,6,5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11,0,8,11,2,0,10,6,5,-1,-1,-1,-1,-1,-1,-1},
    {0,1,9,2,3,11,5,10,6,-1,-1,-1,-1,-1,-1,-1},
    {5,10,6,1,9,2,9,11,2,9,8,11,-1,-1,-1,-1},
    {6,3,11,6,5,3,5,1,3,-1,-1,-1,-1,-1,-1,-1},
    {0,8,11,0,11,5,0,5,1,5,11,6,-1,-1,-1,-1},
    {3,11,6,0,3,6,0,6,5,0,5,9,-1,-1,-1,-1},
    {6,5,9,6,9,11,11,9,8,-1,-1,-1,-1,-1,-1,-1},
    {5,10,6,4,7,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,3,0,4,7,3,6,5,10,-1,-1,-1,-1,-1,-1,-1},
    {1,9,0,5,10,6,8,4,7,-1,-1,-1,-1,-1,-1,-1},
    {10,6,5,1,9,7,1,7,3,7,9,4,-1,-1,-1,-1},
    {6,1,2,6,5,1,4,7,8,-1,-1,-1,-1,-1,-1,-1},
    {1,2,5,5,2,6,3,0,4,3,4,7,-1,-1,-1,-1},
    {8,4,7,9,0,5,0,6,5,0,2,6,-1,-1,-1,-1},
    {7,3,9,7,9,4,3,2,9,5,9,6,2,6,9,-1},
    {3,11,2,7,8,4,10,6,5,-1,-1,-1,-1,-1,-1,-1},
    {5,10,6,4,7,2,4,2,0,2,7,11,-1,-1,-1,-1},
    {0,1,9,4,7,8,2,3,11,5,10,6,-1,-1,-1,-1},
    {9,2,1,9,11,2,9,4,11,7,11,4,5,10,6,-1},
    {8,4,7,3,11,5,3,5,1,5,11,6,-1,-1,-1,-1},
    {5,1,11,5,11,6,1,0,11,7,11,4,0,4,11,-1},
    {0,5,9,0,6,5,0,3,6,11,6,3,8,4,7,-1},
    {6,5,9,6,9,11,4,7,9,7,11,9,-1,-1,-1,-1},
    {10,4,9,6,4,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,10,6,4,9,10,0,8,3,-1,-1,-1,-1,-1,-1,-1},
    {10,0,1,10,6,0,6,4,0,-1,-1,-1,-1,-1,-1,-1},
    {8,3,1,8,1,6,8,6,4,6,1,10,-1,-1,-1,-1},
    {1,4,9,1,2,4,2,6,4,-1,-1,-1,-1,-1,-1,-1},
    {3,0,8,1,2,9,2,4,9,2,6,4,-1,-1,-1,-1},
    {0,2,4,4,2,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {8,3,2,8,2,4,4,2,6,-1,-1,-1,-1,-1,-1,-1},
    {10,4,9,10,6,4,11,2,3,-1,-1,-1,-1,-1,-1,-1},
    {0,8,2,2,8,11,4,9,10,4,10,6,-1,-1,-1,-1},
    {3,11,2,0,1,6,0,6,4,6,1,10,-1,-1,-1,-1},
    {6,4,1,6,1,10,4,8,1,2,1,11,8,11,1,-1},
    {9,6,4,9,3,6,9,1,3,11,6,3,-1,-1,-1,-1},
    {8,11,1,8,1,0,11,6,1,9,1,4,6,4,1,-1},
    {3,11,6,3,6,0,0,6,4,-1,-1,-1,-1,-1,-1,-1},
    {6,4,8,11,6,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {7,10,6,7,8,10,8,9,10,-1,-1,-1,-1,-1,-1,-1},
    {0,7,3,0,10,7,0,9,10,6,7,10,-1,-1,-1,-1},
    {10,6,7,1,10,7,1,7,8,1,8,0,-1,-1,-1,-1},
    {10,6,7,10,7,1,1,7,3,-1,-1,-1,-1,-1,-1,-1},
    {1,2,6,1,6,8,1,8,9,8,6,7,-1,-1,-1,-1},
    {2,6,9,2,9,1,6,7,9,0,9,3,7,3,9,-1},
    {7,8,0,7,0,6,6,0,2,-1,-1,-1,-1,-1,-1,-1},
    {7,3,2,6,7,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {2,3,11,10,6,8,10,8,9,8,6,7,-1,-1,-1,-1},
    {2,0,7,2,7,11,0,9,7,6,7,10,9,10,7,-1},
    {1,8,0,1,7,8,1,10,7,6,7,10,2,3,11,-1},
    {11,2,1,11,1,7,10,6,1,6,7,1,-1,-1,-1,-1},
    {8,9,6,8,6,7,9,1,6,11,6,3,1,3,6,-1},
    {0,9,1,11,6,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {7,8,0,7,0,6,3,11,0,11,6,0,-1,-1,-1,-1},
    {7,11,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {7,6,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {3,0,8,11,7,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,1,9,11,7,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {8,1,9,8,3,1,11,7,6,-1,-1,-1,-1,-1,-1,-1},
    {10,1,2,6,11,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,2,10,3,0,8,6,11,7,-1,-1,-1,-1,-1,-1,-1},
    {2,9,0,2,10,9,6,11,7,-1,-1,-1,-1,-1,-1,-1},
    {6,11,7,2,10,3,10,8,3,10,9,8,-1,-1,-1,-1},
    {7,2,3,6,2,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {7,0,8,7,6,0,6,2,0,-1,-1,-1,-1,-1,-1,-1},
    {2,7,6,2,3,7,0,1,9,-1,-1,-1,-1,-1,-1,-1},
    {1,6,2,1,8,6,1,9,8,8,7,6,-1,-1,-1,-1},
    {10,7,6,10,1,7,1,3,7,-1,-1,-1,-1,-1,-1,-1},
    {10,7,6,1,7,10,1,8,7,1,0,8,-1,-1,-1,-1},
    {0,3,7,0,7,10,0,10,9,6,10,7,-1,-1,-1,-1},
    {7,6,10,7,10,8,8,10,9,-1,-1,-1,-1,-1,-1,-1},
    {6,8,4,11,8,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {3,6,11,3,0,6,0,4,6,-1,-1,-1,-1,-1,-1,-1},
    {8,6,11,8,4,6,9,0,1,-1,-1,-1,-1,-1,-1,-1},
    {9,4,6,9,6,3,9,3,1,11,3,6,-1,-1,-1,-1},
    {6,8,4,6,11,8,2,10,1,-1,-1,-1,-1,-1,-1,-1},
    {1,2,10,3,0,11,0,6,11,0,4,6,-1,-1,-1,-1},
    {4,11,8,4,6,11,0,2,9,2,10,9,-1,-1,-1,-1},
    {10,9,3,10,3,2,9,4,3,11,3,6,4,6,3,-1},
    {8,2,3,8,4,2,4,6,2,-1,-1,-1,-1,-1,-1,-1},
    {0,4,2,4,6,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,9,0,2,3,4,2,4,6,4,3,8,-1,-1,-1,-1},
    {1,9,4,1,4,2,2,4,6,-1,-1,-1,-1,-1,-1,-1},
    {8,1,3,8,6,1,8,4,6,6,10,1,-1,-1,-1,-1},
    {10,1,0,10,0,6,6,0,4,-1,-1,-1,-1,-1,-1,-1},
    {4,6,3,4,3,8,6,10,3,0,3,9,10,9,3,-1},
    {10,9,4,6,10,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,9,5,7,6,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,8,3,4,9,5,11,7,6,-1,-1,-1,-1,-1,-1,-1},
    {5,0,1,5,4,0,7,6,11,-1,-1,-1,-1,-1,-1,-1},
    {11,7,6,8,3,4,3,5,4,3,1,5,-1,-1,-1,-1},
    {9,5,4,10,1,2,7,6,11,-1,-1,-1,-1,-1,-1,-1},
    {6,11,7,1,2,10,0,8,3,4,9,5,-1,-1,-1,-1},
    {7,6,11,5,4,10,4,2,10,4,0,2,-1,-1,-1,-1},
    {3,4,8,3,5,4,3,2,5,10,5,2,11,7,6,-1},
    {7,2,3,7,6,2,5,4,9,-1,-1,-1,-1,-1,-1,-1},
    {9,5,4,0,8,6,0,6,2,6,8,7,-1,-1,-1,-1},
    {3,6,2,3,7,6,1,5,0,5,4,0,-1,-1,-1,-1},
    {6,2,8,6,8,7,2,1,8,4,8,5,1,5,8,-1},
    {9,5,4,10,1,6,1,7,6,1,3,7,-1,-1,-1,-1},
    {1,6,10,1,7,6,1,0,7,8,7,0,9,5,4,-1},
    {4,0,10,4,10,5,0,3,10,6,10,7,3,7,10,-1},
    {7,6,10,7,10,8,5,4,10,4,8,10,-1,-1,-1,-1},
    {6,9,5,6,11,9,11,8,9,-1,-1,-1,-1,-1,-1,-1},
    {3,6,11,0,6,3,0,5,6,0,9,5,-1,-1,-1,-1},
    {0,11,8,0,5,11,0,1,5,5,6,11,-1,-1,-1,-1},
    {6,11,3,6,3,5,5,3,1,-1,-1,-1,-1,-1,-1,-1},
    {1,2,10,9,5,11,9,11,8,11,5,6,-1,-1,-1,-1},
    {0,11,3,0,6,11,0,9,6,5,6,9,1,2,10,-1},
    {11,8,5,11,5,6,8,0,5,10,5,2,0,2,5,-1},
    {6,11,3,6,3,5,2,10,3,10,5,3,-1,-1,-1,-1},
    {5,8,9,5,2,8,5,6,2,3,8,2,-1,-1,-1,-1},
    {9,5,6,9,6,0,0,6,2,-1,-1,-1,-1,-1,-1,-1},
    {1,5,8,1,8,0,5,6,8,3,8,2,6,2,8,-1},
    {1,5,6,2,1,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,3,6,1,6,10,3,8,6,5,6,9,8,9,6,-1},
    {10,1,0,10,0,6,9,5,0,5,6,0,-1,-1,-1,-1},
    {0,3,8,5,6,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {10,5,6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11,5,10,7,5,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {11,5,10,11,7,5,8,3,0,-1,-1,-1,-1,-1,-1,-1},
    {5,11,7,5,10,11,1,9,0,-1,-1,-1,-1,-1,-1,-1},
    {10,7,5,10,11,7,9,8,1,8,3,1,-1,-1,-1,-1},
    {11,1,2,11,7,1,7,5,1,-1,-1,-1,-1,-1,-1,-1},
    {0,8,3,1,2,7,1,7,5,7,2,11,-1,-1,-1,-1},
    {9,7,5,9,2,7,9,0,2,2,11,7,-1,-1,-1,-1},
    {7,5,2,7,2,11,5,9,2,3,2,8,9,8,2,-1},
    {2,5,10,2,3,5,3,7,5,-1,-1,-1,-1,-1,-1,-1},
    {8,2,0,8,5,2,8,7,5,10,2,5,-1,-1,-1,-1},
    {9,0,1,5,10,3,5,3,7,3,10,2,-1,-1,-1,-1},
    {9,8,2,9,2,1,8,7,2,10,2,5,7,5,2,-1},
    {1,3,5,3,7,5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,8,7,0,7,1,1,7,5,-1,-1,-1,-1,-1,-1,-1},
    {9,0,3,9,3,5,5,3,7,-1,-1,-1,-1,-1,-1,-1},
    {9,8,7,5,9,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {5,8,4,5,10,8,10,11,8,-1,-1,-1,-1,-1,-1,-1},
    {5,0,4,5,11,0,5,10,11,11,3,0,-1,-1,-1,-1},
    {0,1,9,8,4,10,8,10,11,10,4,5,-1,-1,-1,-1},
    {10,11,4,10,4,5,11,3,4,9,4,1,3,1,4,-1},
    {2,5,1,2,8,5,2,11,8,4,5,8,-1,-1,-1,-1},
    {0,4,11,0,11,3,4,5,11,2,11,1,5,1,11,-1},
    {0,2,5,0,5,9,2,11,5,4,5,8,11,8,5,-1},
    {9,4,5,2,11,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {2,5,10,3,5,2,3,4,5,3,8,4,-1,-1,-1,-1},
    {5,10,2,5,2,4,4,2,0,-1,-1,-1,-1,-1,-1,-1},
    {3,10,2,3,5,10,3,8,5,4,5,8,0,1,9,-1},
    {5,10,2,5,2,4,1,9,2,9,4,2,-1,-1,-1,-1},
    {8,4,5,8,5,3,3,5,1,-1,-1,-1,-1,-1,-1,-1},
    {0,4,5,1,0,5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {8,4,5,8,5,3,9,0,5,0,3,5,-1,-1,-1,-1},
    {9,4,5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,11,7,4,9,11,9,10,11,-1,-1,-1,-1,-1,-1,-1},
    {0,8,3,4,9,7,9,11,7,9,10,11,-1,-1,-1,-1},
    {1,10,11,1,11,4,1,4,0,7,4,11,-1,-1,-1,-1},
    {3,1,4,3,4,8,1,10,4,7,4,11,10,11,4,-1},
    {4,11,7,9,11,4,9,2,11,9,1,2,-1,-1,-1,-1},
    {9,7,4,9,11,7,9,1,11,2,11,1,0,8,3,-1},
    {11,7,4,11,4,2,2,4,0,-1,-1,-1,-1,-1,-1,-1},
    {11,7,4,11,4,2,8,3,4,3,2,4,-1,-1,-1,-1},
    {2,9,10,2,7,9,2,3,7,7,4,9,-1,-1,-1,-1},
    {9,10,7,9,7,4,10,2,7,8,7,0,2,0,7,-1},
    {3,7,10,3,10,2,7,4,10,1,10,0,4,0,10,-1},
    {1,10,2,8,7,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,9,1,4,1,7,7,1,3,-1,-1,-1,-1,-1,-1,-1},
    {4,9,1,4,1,7,0,8,1,8,7,1,-1,-1,-1,-1},
    {4,0,3,7,4,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {4,8,7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {9,10,8,10,11,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {3,0,9,3,9,11,11,9,10,-1,-1,-1,-1,-1,-1,-1},
    {0,1,10,0,10,8,8,10,11,-1,-1,-1,-1,-1,-1,-1},
    {3,1,10,11,3,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,2,11,1,11,9,9,11,8,-1,-1,-1,-1,-1,-1,-1},
    {3,0,9,3,9,11,1,2,9,2,11,9,-1,-1,-1,-1},
    {0,2,11,8,0,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {3,2,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {2,3,8,2,8,10,10,8,9,-1,-1,-1,-1,-1,-1,-1},
    {9,10,2,0,9,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {2,3,8,2,8,10,0,1,8,1,10,8,-1,-1,-1,-1},
    {1,10,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,3,8,9,1,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,9,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {0,3,8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1}
};

// Corner offsets (dx, dy, dz) for cube corners 0..7 matching standard Marching Cubes indexing
static constexpr int kMcCornerOff[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}
};
// Edge endpoints (cornerA, cornerB) for edges 0..11
static constexpr int kMcEdgeCorners[12][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0},
    {4, 5}, {5, 6}, {6, 7}, {7, 4},
    {0, 4}, {1, 5}, {2, 6}, {3, 7}
};

// =============================================================================
// Full Multigrid Screened Poisson Solver on 3D Regular Grid
// Solves: (-Laplacian + diag_weight) * u = rhs  with Dirichlet boundary u = 0
// =============================================================================

struct MgLevel {
  int n = 0; // grid points per axis (n x n x n)
  float h = 1.0f;
  std::vector<float> u;
  std::vector<float> rhs;
  std::vector<float> diag_w; // screening weight per node
  std::vector<float> res;
};

inline size_t gidx(int x, int y, int z, int n) noexcept {
  return (static_cast<size_t>(z) * static_cast<size_t>(n) + static_cast<size_t>(y)) * static_cast<size_t>(n) +
         static_cast<size_t>(x);
}

void smooth_rb_gauss_seidel(MgLevel& lv, int sweeps) {
  const int n = lv.n;
  const float inv_h2 = 1.0f / (lv.h * lv.h);
  const float six_inv_h2 = 6.0f * inv_h2;
  const size_t n2 = static_cast<size_t>(n) * static_cast<size_t>(n);

  for (int s = 0; s < sweeps; ++s) {
    for (int color = 0; color < 2; ++color) {
      ThreadPool::global().parallel_for(static_cast<size_t>(n - 2), 2, [&](size_t z0, size_t z1, uint32_t) {
        for (size_t z = z0 + 1; z < z1 + 1; ++z) {
          for (int y = 1; y < n - 1; ++y) {
            const int x_start = 1 + ((static_cast<int>(z) + y + color + 1) & 1);
            const size_t row_off = z * n2 + static_cast<size_t>(y) * static_cast<size_t>(n);
            for (int x = x_start; x < n - 1; x += 2) {
              const size_t i = row_off + static_cast<size_t>(x);
              const float nb = lv.u[i - 1] + lv.u[i + 1] +
                               lv.u[i - n] + lv.u[i + n] +
                               lv.u[i - n2] + lv.u[i + n2];
              const float denom = six_inv_h2 + lv.diag_w[i];
              lv.u[i] = (lv.rhs[i] + nb * inv_h2) / denom;
            }
          }
        }
      });
    }
  }
}

void compute_residual(MgLevel& lv) {
  const int n = lv.n;
  const float inv_h2 = 1.0f / (lv.h * lv.h);
  const float six_inv_h2 = 6.0f * inv_h2;
  const size_t n2 = static_cast<size_t>(n) * static_cast<size_t>(n);
  lv.res.assign(lv.u.size(), 0.0f);

  ThreadPool::global().parallel_for(static_cast<size_t>(n - 2), 2, [&](size_t z0, size_t z1, uint32_t) {
    for (size_t z = z0 + 1; z < z1 + 1; ++z) {
      for (int y = 1; y < n - 1; ++y) {
        const size_t row_off = z * n2 + static_cast<size_t>(y) * static_cast<size_t>(n);
        for (int x = 1; x < n - 1; ++x) {
          const size_t i = row_off + static_cast<size_t>(x);
          const float nb = lv.u[i - 1] + lv.u[i + 1] +
                           lv.u[i - n] + lv.u[i + n] +
                           lv.u[i - n2] + lv.u[i + n2];
          const float au = (six_inv_h2 + lv.diag_w[i]) * lv.u[i] - nb * inv_h2;
          lv.res[i] = lv.rhs[i] - au;
        }
      }
    }
  });
}

void restrict_field(const std::vector<float>& fine, int nf, std::vector<float>& coarse, int nc) {
  coarse.assign(static_cast<size_t>(nc) * nc * nc, 0.0f);
  for (int z = 1; z < nc - 1; ++z) {
    const int fz = 2 * z;
    for (int y = 1; y < nc - 1; ++y) {
      const int fy = 2 * y;
      for (int x = 1; x < nc - 1; ++x) {
        const int fx = 2 * x;
        // 27-point full-weighting restriction stencil
        float sum = 0.0f;
        for (int dz = -1; dz <= 1; ++dz) {
          const float wz = (dz == 0) ? 0.5f : 0.25f;
          for (int dy = -1; dy <= 1; ++dy) {
            const float wy = (dy == 0) ? 0.5f : 0.25f;
            for (int dx = -1; dx <= 1; ++dx) {
              const float wx = (dx == 0) ? 0.5f : 0.25f;
              sum += wz * wy * wx * fine[gidx(fx + dx, fy + dy, fz + dz, nf)];
            }
          }
        }
        coarse[gidx(x, y, z, nc)] = sum;
      }
    }
  }
}

void prolongate_add(const std::vector<float>& coarse, int nc, std::vector<float>& fine, int nf) {
  for (int z = 0; z < nc - 1; ++z) {
    for (int y = 0; y < nc - 1; ++y) {
      for (int x = 0; x < nc - 1; ++x) {
        const float c000 = coarse[gidx(x, y, z, nc)];
        const float c100 = coarse[gidx(x + 1, y, z, nc)];
        const float c010 = coarse[gidx(x, y + 1, z, nc)];
        const float c110 = coarse[gidx(x + 1, y + 1, z, nc)];
        const float c001 = coarse[gidx(x, y, z + 1, nc)];
        const float c101 = coarse[gidx(x + 1, y, z + 1, nc)];
        const float c011 = coarse[gidx(x, y + 1, z + 1, nc)];
        const float c111 = coarse[gidx(x + 1, y + 1, z + 1, nc)];

        const int fx = 2 * x, fy = 2 * y, fz = 2 * z;
        fine[gidx(fx, fy, fz, nf)] += c000;
        if (fx + 1 < nf - 1) fine[gidx(fx + 1, fy, fz, nf)] += 0.5f * (c000 + c100);
        if (fy + 1 < nf - 1) fine[gidx(fx, fy + 1, fz, nf)] += 0.5f * (c000 + c010);
        if (fz + 1 < nf - 1) fine[gidx(fx, fy, fz + 1, nf)] += 0.5f * (c000 + c001);
        if (fx + 1 < nf - 1 && fy + 1 < nf - 1) fine[gidx(fx + 1, fy + 1, fz, nf)] += 0.25f * (c000 + c100 + c010 + c110);
        if (fx + 1 < nf - 1 && fz + 1 < nf - 1) fine[gidx(fx + 1, fy, fz + 1, nf)] += 0.25f * (c000 + c100 + c001 + c101);
        if (fy + 1 < nf - 1 && fz + 1 < nf - 1) fine[gidx(fx, fy + 1, fz + 1, nf)] += 0.25f * (c000 + c010 + c001 + c011);
        if (fx + 1 < nf - 1 && fy + 1 < nf - 1 && fz + 1 < nf - 1) {
          fine[gidx(fx + 1, fy + 1, fz + 1, nf)] += 0.125f * (c000 + c100 + c010 + c110 + c001 + c101 + c011 + c111);
        }
      }
    }
  }
}

void v_cycle(std::vector<MgLevel>& levels, size_t lv_idx) {
  if (lv_idx + 1 >= levels.size()) {
    smooth_rb_gauss_seidel(levels[lv_idx], 40);
    return;
  }
  smooth_rb_gauss_seidel(levels[lv_idx], 3);
  compute_residual(levels[lv_idx]);

  MgLevel& coarse = levels[lv_idx + 1];
  restrict_field(levels[lv_idx].res, levels[lv_idx].n, coarse.rhs, coarse.n);
  coarse.u.assign(coarse.u.size(), 0.0f);

  v_cycle(levels, lv_idx + 1);

  prolongate_add(coarse.u, coarse.n, levels[lv_idx].u, levels[lv_idx].n);
  smooth_rb_gauss_seidel(levels[lv_idx], 3);
}

float sample_trilinear(const std::vector<float>& f, int n, float gx, float gy, float gz) noexcept {
  const float fx = std::clamp(gx, 0.0f, static_cast<float>(n - 1) - 1e-4f);
  const float fy = std::clamp(gy, 0.0f, static_cast<float>(n - 1) - 1e-4f);
  const float fz = std::clamp(gz, 0.0f, static_cast<float>(n - 1) - 1e-4f);
  const int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy), z0 = static_cast<int>(fz);
  const float tx = fx - x0, ty = fy - y0, tz = fz - z0;
  const float c000 = f[gidx(x0, y0, z0, n)];
  const float c100 = f[gidx(x0 + 1, y0, z0, n)];
  const float c010 = f[gidx(x0, y0 + 1, z0, n)];
  const float c110 = f[gidx(x0 + 1, y0 + 1, z0, n)];
  const float c001 = f[gidx(x0, y0, z0 + 1, n)];
  const float c101 = f[gidx(x0 + 1, y0, z0 + 1, n)];
  const float c011 = f[gidx(x0, y0 + 1, z0 + 1, n)];
  const float c111 = f[gidx(x0 + 1, y0 + 1, z0 + 1, n)];
  const float c00 = c000 + (c100 - c000) * tx;
  const float c10 = c010 + (c110 - c010) * tx;
  const float c01 = c001 + (c101 - c001) * tx;
  const float c11 = c011 + (c111 - c011) * tx;
  const float c0 = c00 + (c10 - c00) * ty;
  const float c1 = c01 + (c11 - c01) * ty;
  return c0 + (c1 - c0) * tz;
}

} // namespace

namespace {

struct WeldCell {
  long long qx, qy;
  bool operator==(const WeldCell& o) const noexcept { return qx == o.qx && qy == o.qy; }
};
struct WeldCellHash {
  size_t operator()(const WeldCell& c) const noexcept {
    uint64_t h = static_cast<uint64_t>(c.qx) * 0x9E3779B97F4A7C15ull;
    h ^= static_cast<uint64_t>(c.qy) + 0x632BE59BD9B4E019ull + (h << 6) + (h >> 2);
    return static_cast<size_t>(h);
  }
};

}  // namespace

// =============================================================================
// 7.5a 2.5D Delaunay Triangulation
// =============================================================================

ReconstructionResult reconstruct_delaunay_2d5(
    const PointCloud& cloud,
    const Delaunay2d5Params& params,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  ReconstructionResult res;

  const size_t n = cloud.size();
  if (n < 3) {
    res.error = "2.5D Delaunay requires at least 3 points";
    return res;
  }

  if (progress) progress->report(0.10f, "Delaunay 2.5D: Projecting points...");

  // Build projection basis (u_axis, v_axis)
  std::array<double, 3> origin = {0.0, 0.0, 0.0};
  std::array<double, 3> u_axis = {1.0, 0.0, 0.0};
  std::array<double, 3> v_axis = {0.0, 1.0, 0.0};

  if (params.use_best_fit_plane) {
    double mx = 0.0, my = 0.0, mz = 0.0;
    for (size_t i = 0; i < n; ++i) {
      mx += cloud.x[i]; my += cloud.y[i]; mz += cloud.z[i];
    }
    mx /= n; my /= n; mz /= n;
    origin = {mx, my, mz};

    double c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
    for (size_t i = 0; i < n; ++i) {
      const double dx = cloud.x[i] - mx, dy = cloud.y[i] - my, dz = cloud.z[i] - mz;
      c00 += dx * dx; c01 += dx * dy; c02 += dx * dz;
      c11 += dy * dy; c12 += dy * dz; c22 += dz * dz;
    }
    const float fc00 = static_cast<float>(c00 / n), fc01 = static_cast<float>(c01 / n), fc02 = static_cast<float>(c02 / n);
    const float fc11 = static_cast<float>(c11 / n), fc12 = static_cast<float>(c12 / n), fc22 = static_cast<float>(c22 / n);
    float l0 = 0, l1 = 0, l2 = 0, nx = 0, ny = 0, nz = 1;
    solve_sym3x3_eigen_batch_soa(&fc00, &fc01, &fc02, &fc11, &fc12, &fc22, 1, &l0, &l1, &l2, &nx, &ny, &nz);

    std::array<double, 3> nrm = {nx, ny, nz};
    const double nlen = std::sqrt(nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]);
    if (nlen > 1e-12) { nrm[0] /= nlen; nrm[1] /= nlen; nrm[2] /= nlen; }
    if (nrm[2] < 0.0) { nrm[0] = -nrm[0]; nrm[1] = -nrm[1]; nrm[2] = -nrm[2]; }

    // Construct orthonormal tangent frame (u_axis, v_axis)
    const std::array<double, 3> ref = (std::fabs(nrm[2]) < 0.9) ? std::array<double, 3>{0.0, 0.0, 1.0}
                                                                : std::array<double, 3>{1.0, 0.0, 0.0};
    u_axis = {
        ref[1] * nrm[2] - ref[2] * nrm[1],
        ref[2] * nrm[0] - ref[0] * nrm[2],
        ref[0] * nrm[1] - ref[1] * nrm[0]};
    const double ul = std::sqrt(u_axis[0] * u_axis[0] + u_axis[1] * u_axis[1] + u_axis[2] * u_axis[2]);
    u_axis[0] /= ul; u_axis[1] /= ul; u_axis[2] /= ul;
    v_axis = {
        nrm[1] * u_axis[2] - nrm[2] * u_axis[1],
        nrm[2] * u_axis[0] - nrm[0] * u_axis[2],
        nrm[0] * u_axis[1] - nrm[1] * u_axis[0]};
  }

  // Deduplicate nearly-identical 2D projections via spatial hash
  const double eps = std::max(static_cast<double>(params.xy_weld_epsilon), 1e-7);
  const double inv_eps = 1.0 / eps;
  std::unordered_map<WeldCell, uint32_t, WeldCellHash> seen;
  seen.reserve(n);

  std::vector<double> ux, uy;
  std::vector<size_t> orig_indices;
  ux.reserve(n);
  uy.reserve(n);
  orig_indices.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    if ((i & 0xFFFFu) == 0 && cancel && cancel->is_cancelled()) {
      res.cancelled = true;
      res.error = "Delaunay 2.5D cancelled";
      return res;
    }
    const double dx = static_cast<double>(cloud.x[i]) - origin[0];
    const double dy = static_cast<double>(cloud.y[i]) - origin[1];
    const double dz = static_cast<double>(cloud.z[i]) - origin[2];
    const double u = dx * u_axis[0] + dy * u_axis[1] + dz * u_axis[2];
    const double v = dx * v_axis[0] + dy * v_axis[1] + dz * v_axis[2];
    if (!std::isfinite(u) || !std::isfinite(v)) continue;

    // H-15: the full 64-bit cell coordinates are the key. Packing two truncated 32-bit cells
    // aliased points 2^32 cells apart (about 43 km at the default 1e-5 epsilon) and dropped them.
    const WeldCell cell{std::llround(u * inv_eps), std::llround(v * inv_eps)};
    if (seen.emplace(cell, static_cast<uint32_t>(orig_indices.size())).second) {
      ux.push_back(u);
      uy.push_back(v);
      orig_indices.push_back(i);
    }
  }

  if (orig_indices.size() < 3) {
    res.error = "Delaunay 2.5D: fewer than 3 unique projected points";
    return res;
  }
  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Delaunay 2.5D cancelled";
    return res;
  }

  StageProgress sweep(progress, "Delaunay 2.5D: Running sweep-hull triangulation...", orig_indices.size(), 0.35f, 0.8f);
  std::vector<uint32_t> tris = detail::triangulate_delaunay_2d(ux, uy, cancel, &sweep);
  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Delaunay 2.5D cancelled";
    return res;
  }
  if (tris.empty()) {
    res.error = "Delaunay 2.5D produced 0 triangles (points may be collinear)";
    return res;
  }

  if (progress) progress->report(0.80f, "Delaunay 2.5D: Building 3D triangle mesh...");
  TriangleMesh mesh;
  mesh.name = cloud.name + (params.use_best_fit_plane ? "_DelaunayBestFit" : "_DelaunayXY");
  mesh.global_shift = cloud.global_shift;
  const size_t nv = orig_indices.size();
  mesh.resize_vertices(nv);
  const bool has_rgb = cloud.has_rgb();
  if (has_rgb) mesh.enable_rgb(nv);

  for (size_t i = 0; i < nv; ++i) {
    const size_t src = orig_indices[i];
    mesh.vx[i] = cloud.x[src];
    mesh.vy[i] = cloud.y[src];
    mesh.vz[i] = cloud.z[src];
    if (has_rgb) {
      mesh.vr[i] = cloud.r[src];
      mesh.vg[i] = cloud.g[src];
      mesh.vb[i] = cloud.b[src];
    }
  }

  const bool filter_edges = params.max_edge_length > 0.0f;
  const float max_e2 = params.max_edge_length * params.max_edge_length;
  size_t trimmed = 0;
  mesh.indices.reserve(tris.size());

  for (size_t t = 0; t + 2 < tris.size(); t += 3) {
    const uint32_t a = tris[t];
    const uint32_t b = tris[t + 1];
    const uint32_t c = tris[t + 2];
    if (filter_edges) {
      auto d2 = [&](uint32_t p, uint32_t q) noexcept {
        const float dx = mesh.vx[p] - mesh.vx[q];
        const float dy = mesh.vy[p] - mesh.vy[q];
        const float dz = mesh.vz[p] - mesh.vz[q];
        return dx * dx + dy * dy + dz * dz;
      };
      if (d2(a, b) > max_e2 || d2(b, c) > max_e2 || d2(c, a) > max_e2) {
        ++trimmed;
        continue;
      }
    }
    mesh.indices.push_back(a);
    mesh.indices.push_back(b);
    mesh.indices.push_back(c);
  }

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Delaunay 2.5D cancelled";
    return res;
  }
  if (progress) progress->report(0.95f, "Delaunay 2.5D: Computing mesh normals...");
  mesh.recompute_bounds();
  mesh.compute_normals_and_pseudonormals();
  if (cancel && cancel->is_cancelled()) {  // normals build an edge map over 3 * triangles
    res.cancelled = true;
    res.error = "Delaunay 2.5D cancelled";
    return res;
  }

  res.mesh = std::move(mesh);
  res.trimmed_triangles = trimmed;
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

// =============================================================================
// 7.5b Screened Poisson Surface Reconstruction (Kazhdan & Hoppe 2013)
// =============================================================================

ReconstructionResult reconstruct_screened_poisson(
    const PointCloud& cloud,
    const ScreenedPoissonParams& params,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  ReconstructionResult res;

  const size_t n = cloud.size();
  if (n < 10) {
    res.error = "Screened Poisson requires at least 10 points";
    return res;
  }

  // Ensure oriented normals exist
  PointCloud temp_with_normals;
  const PointCloud* src = &cloud;
  if (!cloud.has_normals()) {
    if (!params.auto_estimate_normals) {
      res.error = "Screened Poisson requires oriented point normals";
      return res;
    }
    if (progress) progress->report(0.05f, "Poisson: Estimating & orienting normals...");
    temp_with_normals = cloud;
    NormalEstimationOptions np;
    np.model = NormalModel::Plane;
    np.use_knn = true;
    np.k_neighbors = 12;
    np.orient = NormalOrientMode::MinimumSpanningTree;
    auto normals_progress = sub_progress(progress, 0.05f, 0.18f);
    const auto nres = estimate_normals(temp_with_normals, np, cancel, &normals_progress);
    if (nres.cancelled || (cancel && cancel->is_cancelled())) {
      res.cancelled = true;
      res.error = "Screened Poisson cancelled";
      return res;
    }
    if (!nres.ok) {
      res.error = "Poisson normal estimation failed: " + nres.error;
      return res;
    }
    src = &temp_with_normals;
  }

  const int depth = std::clamp(params.octree_depth, 4, 8);
  const int N = (1 << depth) + 1; // 17, 33, 65, 129, 257 (power-of-2 + 1 for exact MG coarsening!)
  const size_t total = static_cast<size_t>(N) * N * N;

  AABB3f b = src->bounds;
  if (!b.valid) b = compute_bounds_soa(src->x.data(), src->y.data(), src->z.data(), n);
  const float cx = 0.5f * (b.min_x + b.max_x);
  const float cy = 0.5f * (b.min_y + b.max_y);
  const float cz = 0.5f * (b.min_z + b.max_z);
  const float max_span = std::max({b.max_x - b.min_x, b.max_y - b.min_y, b.max_z - b.min_z, 1e-4f});
  // Pad bounding cube by 1.35x so closed surfaces stay well inside Dirichlet zero boundaries
  const float cube_size = max_span * 1.35f;
  const float ox = cx - 0.5f * cube_size;
  const float oy = cy - 0.5f * cube_size;
  const float oz = cz - 0.5f * cube_size;
  const float h = 1.0f / static_cast<float>(N - 1); // normalized [0,1] cell spacing
  const float world_step = cube_size * h;

  if (progress) progress->report(0.18f, "Poisson: Splatting oriented normals & sample density...");

  std::vector<float> vx(total, 0.0f);
  std::vector<float> vy(total, 0.0f);
  std::vector<float> vz(total, 0.0f);
  std::vector<float> density(total, 0.0f);

  const float inv_step = 1.0f / world_step;
  for (size_t i = 0; i < n; ++i) {
    const float gx = (src->x[i] - ox) * inv_step;
    const float gy = (src->y[i] - oy) * inv_step;
    const float gz = (src->z[i] - oz) * inv_step;
    if (gx < 1.0f || gy < 1.0f || gz < 1.0f ||
        gx >= static_cast<float>(N - 2) || gy >= static_cast<float>(N - 2) || gz >= static_cast<float>(N - 2)) {
      continue;
    }
    const int x0 = static_cast<int>(gx), y0 = static_cast<int>(gy), z0 = static_cast<int>(gz);
    const float tx = gx - x0, ty = gy - y0, tz = gz - z0;
    const float wx[2] = {1.0f - tx, tx};
    const float wy[2] = {1.0f - ty, ty};
    const float wz[2] = {1.0f - tz, tz};

    const float pnx = src->nx[i], pny = src->ny[i], pnz = src->nz[i];
    for (int dz = 0; dz < 2; ++dz) {
      for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
          const float w = wx[dx] * wy[dy] * wz[dz];
          const size_t idx = gidx(x0 + dx, y0 + dy, z0 + dz, N);
          vx[idx] += w * pnx;
          vy[idx] += w * pny;
          vz[idx] += w * pnz;
          density[idx] += w;
        }
      }
    }
  }

  // Normalize vector field per occupied voxel by local density^(1/3) to handle non-uniform sampling
  for (size_t i = 0; i < total; ++i) {
    if (density[i] > 1e-6f) {
      const float inv = 1.0f / std::max(density[i], params.samples_per_node);
      vx[i] *= inv;
      vy[i] *= inv;
      vz[i] *= inv;
    }
  }

  // Compute RHS = -div(V) so indicator function chi is POSITIVE INSIDE and NEGATIVE OUTSIDE
  // (for outward-pointing normals: V points outward -> div(V) > 0 on boundary -> -Lap(chi) = -div(V) => Lap(chi) = div(V)!)
  // Wait: if chi = +1 inside and 0 outside, grad(chi) points INWARD (-n), so Lap(chi) = div(-n) = -div(V) => -Lap(chi) = +div(V)!
  // Let's verify on a 1D interval [-1, 1]: chi=1 inside, 0 outside. At x=+1, n=+1 (outward).
  // grad(chi) = -delta(x-1) = -n. So Lap(chi) = -div(V) -> -Lap(chi) = +div(V)!
  // Exact! Let's compute rhs = +div(V) via central differences!
  std::vector<MgLevel> levels;
  for (int cur_n = N; cur_n >= 5; cur_n = (cur_n - 1) / 2 + 1) {
    MgLevel lv;
    lv.n = cur_n;
    lv.h = 1.0f / static_cast<float>(cur_n - 1);
    const size_t sz = static_cast<size_t>(cur_n) * cur_n * cur_n;
    lv.u.assign(sz, 0.0f);
    lv.rhs.assign(sz, 0.0f);
    lv.diag_w.assign(sz, 0.0f);
    levels.push_back(std::move(lv));
    if (cur_n == 5) break;
  }

  {
    MgLevel& fine = levels[0];
    const float inv_2h = 0.5f / fine.h;
    const float screen_scale = std::max(params.point_weight, 0.0f) * 4.0f;
    const size_t n2 = static_cast<size_t>(N) * N;

    ThreadPool::global().parallel_for(static_cast<size_t>(N - 2), 2, [&](size_t z0, size_t z1, uint32_t) {
      for (size_t z = z0 + 1; z < z1 + 1; ++z) {
        for (int y = 1; y < N - 1; ++y) {
          const size_t row_off = z * n2 + static_cast<size_t>(y) * N;
          for (int x = 1; x < N - 1; ++x) {
            const size_t i = row_off + x;
            const float div_v =
                (vx[i + 1] - vx[i - 1]) * inv_2h +
                (vy[i + N] - vy[i - N]) * inv_2h +
                (vz[i + n2] - vz[i - n2]) * inv_2h;
            fine.rhs[i] = div_v;
            // Screening weight keeps chi anchored near 0 at sample points while preserving sharp gradient
            fine.diag_w[i] = screen_scale * std::min(density[i], 4.0f);
          }
        }
      }
    });

    // Restrict screening weights to coarser multigrid levels
    for (size_t l = 0; l + 1 < levels.size(); ++l) {
      restrict_field(levels[l].diag_w, levels[l].n, levels[l + 1].diag_w, levels[l + 1].n);
    }
  }

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Screened Poisson cancelled";
    return res;
  }

  if (progress) progress->report(0.35f, "Poisson: Solving 3D Screened Poisson multigrid...");

  // Run 6 Multigrid V-cycles -> converges indicator field rapidly at O(N^3) cost
  for (int cyc = 0; cyc < 6; ++cyc) {
    if (cancel && cancel->is_cancelled()) {
      res.cancelled = true;
      res.error = "Screened Poisson cancelled";
      return res;
    }
    v_cycle(levels, 0);
    if (progress) {
      progress->report(0.35f + 0.35f * static_cast<float>(cyc + 1) / 6.0f, "Poisson: Solving multigrid...");
    }
  }

  const std::vector<float>& chi = levels[0].u;

  // Smooth density field slightly for clean density-based extrapolation trimming
  std::vector<float> smooth_dens = density;
  {
    std::vector<float> tmp(total, 0.0f);
    const size_t n2 = static_cast<size_t>(N) * N;
    for (int pass = 0; pass < 2; ++pass) {
      ThreadPool::global().parallel_for(static_cast<size_t>(N - 2), 2, [&](size_t z0, size_t z1, uint32_t) {
        for (size_t z = z0 + 1; z < z1 + 1; ++z) {
          for (int y = 1; y < N - 1; ++y) {
            const size_t row_off = z * n2 + static_cast<size_t>(y) * N;
            for (int x = 1; x < N - 1; ++x) {
              const size_t i = row_off + x;
              tmp[i] = 0.5f * smooth_dens[i] +
                       (1.0f / 12.0f) * (smooth_dens[i - 1] + smooth_dens[i + 1] +
                                         smooth_dens[i - N] + smooth_dens[i + N] +
                                         smooth_dens[i - n2] + smooth_dens[i + n2]);
            }
          }
        }
      });
      smooth_dens.swap(tmp);
    }
  }

  // Compute exact Kazhdan isovalue = mean of chi evaluated at all input sample points
  double iso_sum = 0.0;
  size_t iso_cnt = 0;
  for (size_t i = 0; i < n; ++i) {
    const float gx = (src->x[i] - ox) * inv_step;
    const float gy = (src->y[i] - oy) * inv_step;
    const float gz = (src->z[i] - oz) * inv_step;
    if (gx >= 1.0f && gy >= 1.0f && gz >= 1.0f &&
        gx < static_cast<float>(N - 2) && gy < static_cast<float>(N - 2) && gz < static_cast<float>(N - 2)) {
      iso_sum += static_cast<double>(sample_trilinear(chi, N, gx, gy, gz));
      ++iso_cnt;
    }
  }
  const float isovalue = (iso_cnt > 0) ? static_cast<float>(iso_sum / static_cast<double>(iso_cnt)) : 0.0f;

  if (progress) progress->report(0.75f, "Poisson: Extracting isosurface via Marching Cubes...");

  // Marching Cubes with global edge-key vertex deduplication
  std::unordered_map<uint64_t, uint32_t> edge_vert_map;
  std::vector<float> mvx, mvy, mvz, mdens;
  std::vector<uint32_t> raw_indices;

  auto get_or_create_edge_vert = [&](int x, int y, int z, int edge_id, const float val[8]) -> uint32_t {
    const int c0 = kMcEdgeCorners[edge_id][0];
    const int c1 = kMcEdgeCorners[edge_id][1];
    const int ax = x + kMcCornerOff[c0][0], ay = y + kMcCornerOff[c0][1], az = z + kMcCornerOff[c0][2];
    const int bx = x + kMcCornerOff[c1][0], by = y + kMcCornerOff[c1][1], bz = z + kMcCornerOff[c1][2];

    // Canonical edge key: (min_x, min_y, min_z, axis 0/1/2)
    const int mx = std::min(ax, bx), my = std::min(ay, by), mz = std::min(az, bz);
    const int axis = (ax != bx) ? 0 : ((ay != by) ? 1 : 2);
    const uint64_t key =
        (static_cast<uint64_t>(mz) << 34) |
        (static_cast<uint64_t>(my) << 18) |
        (static_cast<uint64_t>(mx) << 2) |
        static_cast<uint64_t>(axis);

    auto it = edge_vert_map.find(key);
    if (it != edge_vert_map.end()) return it->second;

    const float v0 = val[c0], v1 = val[c1];
    const float denom = v1 - v0;
    const float t = (std::fabs(denom) > 1e-12f) ? std::clamp((isovalue - v0) / denom, 0.0f, 1.0f) : 0.5f;

    const float px = ox + (static_cast<float>(ax) + t * static_cast<float>(bx - ax)) * world_step;
    const float py = oy + (static_cast<float>(ay) + t * static_cast<float>(by - ay)) * world_step;
    const float pz = oz + (static_cast<float>(az) + t * static_cast<float>(bz - az)) * world_step;
    const float d0 = smooth_dens[gidx(ax, ay, az, N)];
    const float d1 = smooth_dens[gidx(bx, by, bz, N)];

    const uint32_t vid = static_cast<uint32_t>(mvx.size());
    mvx.push_back(px);
    mvy.push_back(py);
    mvz.push_back(pz);
    mdens.push_back(d0 + t * (d1 - d0));
    edge_vert_map.emplace(key, vid);
    return vid;
  };

  StageProgress mc_stage(progress, "Poisson: Extracting isosurface via Marching Cubes...",
                         static_cast<uint64_t>(std::max(N - 3, 1)), 0.75f, 0.88f);
  for (int z = 1; z < N - 2; ++z) {
    // One z slice is at most 255 x 255 cells: poll per slice.
    if (cancel && cancel->is_cancelled()) {
      res.cancelled = true;
      res.error = "Screened Poisson cancelled";
      return res;
    }
    mc_stage.set(static_cast<uint64_t>(z - 1));
    for (int y = 1; y < N - 2; ++y) {
      for (int x = 1; x < N - 2; ++x) {
        float val[8];
        int cube_idx = 0;
        for (int c = 0; c < 8; ++c) {
          val[c] = chi[gidx(x + kMcCornerOff[c][0], y + kMcCornerOff[c][1], z + kMcCornerOff[c][2], N)];
          if (val[c] >= isovalue) cube_idx |= (1 << c);
        }
        const int edges = kMcEdgeTable[cube_idx];
        if (edges == 0) continue;

        uint32_t ev[12]{};
        for (int e = 0; e < 12; ++e) {
          if (edges & (1 << e)) {
            ev[e] = get_or_create_edge_vert(x, y, z, e, val);
          }
        }
        for (int ti = 0; kMcTriTable[cube_idx][ti] != -1; ti += 3) {
          const uint32_t a = ev[kMcTriTable[cube_idx][ti]];
          const uint32_t b_i = ev[kMcTriTable[cube_idx][ti + 1]];
          const uint32_t c_i = ev[kMcTriTable[cube_idx][ti + 2]];
          if (a != b_i && b_i != c_i && c_i != a) {
            // Winding for outward normal when inside >= isovalue
            raw_indices.push_back(a);
            raw_indices.push_back(c_i);
            raw_indices.push_back(b_i);
          }
        }
      }
    }
  }

  if (raw_indices.empty()) {
    res.error = "Screened Poisson extracted 0 triangles (try checking normal orientation or depth)";
    return res;
  }

  // Optional density quantile trimming
  size_t trimmed = 0;
  std::vector<uint32_t> final_indices;
  if (params.density_trim_quantile > 0.0f && params.density_trim_quantile < 0.99f) {
    std::vector<float> sorted_d = mdens;
    const size_t q_idx = static_cast<size_t>(params.density_trim_quantile * static_cast<float>(sorted_d.size() - 1));
    std::nth_element(sorted_d.begin(), sorted_d.begin() + q_idx, sorted_d.end());
    const float dens_thresh = sorted_d[q_idx];
    final_indices.reserve(raw_indices.size());
    for (size_t t = 0; t + 2 < raw_indices.size(); t += 3) {
      const float avg_d = (mdens[raw_indices[t]] + mdens[raw_indices[t + 1]] + mdens[raw_indices[t + 2]]) / 3.0f;
      if (avg_d >= dens_thresh) {
        final_indices.push_back(raw_indices[t]);
        final_indices.push_back(raw_indices[t + 1]);
        final_indices.push_back(raw_indices[t + 2]);
      } else {
        ++trimmed;
      }
    }
  } else {
    final_indices = std::move(raw_indices);
  }

  TriangleMesh mesh;
  mesh.name = cloud.name + "_Poisson_d" + std::to_string(depth);
  mesh.global_shift = cloud.global_shift;
  const size_t nv = mvx.size();
  mesh.resize_vertices(nv);
  for (size_t i = 0; i < nv; ++i) {
    mesh.vx[i] = mvx[i];
    mesh.vy[i] = mvy[i];
    mesh.vz[i] = mvz[i];
  }
  mesh.indices = std::move(final_indices);

  ScalarField sf_dens;
  sf_dens.name = "Poisson_Density";
  sf_dens.values.resize_uninitialized(nv);
  for (size_t i = 0; i < nv; ++i) sf_dens.values[i] = mdens[i];
  sf_dens.recompute_stats();
  mesh.scalar_fields.push_back(std::move(sf_dens));

  // Transfer nearest-neighbor RGB colors from input cloud if available
  if (cloud.has_rgb() && nv > 0) {
    if (progress) progress->report(0.90f, "Poisson: Transferring vertex colors...");
    KdTree3f kd;
    kd.build(cloud.x.data(), cloud.y.data(), cloud.z.data(), n, cancel);
    if (cancel && cancel->is_cancelled()) {
      res.cancelled = true;
      res.error = "Screened Poisson cancelled";
      return res;
    }
    mesh.enable_rgb(nv);
    ThreadPool::global().parallel_for(nv, 2048, [&](size_t b0, size_t b1, uint32_t) {
      if (cancel && cancel->is_cancelled()) return;
      uint32_t nn_idx = 0;
      float nn_d2 = 0.0f;
      for (size_t i = b0; i < b1; ++i) {
        if (kd.knn_search(mesh.vx[i], mesh.vy[i], mesh.vz[i], 1, &nn_idx, &nn_d2) > 0) {
          mesh.vr[i] = cloud.r[nn_idx];
          mesh.vg[i] = cloud.g[nn_idx];
          mesh.vb[i] = cloud.b[nn_idx];
        } else {
          mesh.vr[i] = mesh.vg[i] = mesh.vb[i] = 200;
        }
      }
    });
  }

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Screened Poisson cancelled";
    return res;
  }
  if (progress) progress->report(0.95f, "Poisson: Computing mesh normals...");
  mesh.recompute_bounds();
  mesh.compute_normals_and_pseudonormals();
  if (cancel && cancel->is_cancelled()) {  // normals build an edge map over 3 * triangles
    res.cancelled = true;
    res.error = "Screened Poisson cancelled";
    return res;
  }

  res.mesh = std::move(mesh);
  res.trimmed_triangles = trimmed;
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

} // namespace cnori
