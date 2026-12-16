// H-15: robust orient2d / incircle and a valid 2.5D Delaunay on degenerate input.
//
// The predicates are checked against an independent exact reference: every double is a dyadic
// rational, so scaling all inputs by a common power of two turns them into integers and the
// determinants can be evaluated with a small big-integer type.

#include <catch2/catch_test_macros.hpp>

#include "cnori/point_cloud.hpp"
#include "cnori/reconstruction.hpp"
#include "cnori/robust_predicates.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <utility>
#include <vector>

namespace {

// ---- Exact reference: signed big integers over 32-bit limbs ---------------------------------

struct Big {
  bool neg = false;
  std::vector<uint32_t> mag;  // little endian, no high zero limbs; empty == 0
};

void trim(std::vector<uint32_t>& m) {
  while (!m.empty() && m.back() == 0) m.pop_back();
}

int mag_cmp(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
  for (size_t i = a.size(); i-- > 0;) {
    if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
  }
  return 0;
}

std::vector<uint32_t> mag_add(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  std::vector<uint32_t> r(std::max(a.size(), b.size()) + 1, 0);
  uint64_t carry = 0;
  for (size_t i = 0; i < r.size(); ++i) {
    const uint64_t s = carry + (i < a.size() ? a[i] : 0u) + (i < b.size() ? b[i] : 0u);
    r[i] = static_cast<uint32_t>(s);
    carry = s >> 32;
  }
  trim(r);
  return r;
}

std::vector<uint32_t> mag_sub(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {  // a >= b
  std::vector<uint32_t> r(a.size(), 0);
  int64_t borrow = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    int64_t d = static_cast<int64_t>(a[i]) - (i < b.size() ? b[i] : 0u) - borrow;
    borrow = d < 0 ? 1 : 0;
    if (d < 0) d += (int64_t{1} << 32);
    r[i] = static_cast<uint32_t>(d);
  }
  trim(r);
  return r;
}

Big add(const Big& a, const Big& b) {
  Big r;
  if (a.neg == b.neg) {
    r.mag = mag_add(a.mag, b.mag);
    r.neg = a.neg;
  } else if (mag_cmp(a.mag, b.mag) >= 0) {
    r.mag = mag_sub(a.mag, b.mag);
    r.neg = a.neg;
  } else {
    r.mag = mag_sub(b.mag, a.mag);
    r.neg = b.neg;
  }
  if (r.mag.empty()) r.neg = false;
  return r;
}

Big sub(const Big& a, Big b) {
  if (!b.mag.empty()) b.neg = !b.neg;
  return add(a, b);
}

Big mul(const Big& a, const Big& b) {
  Big r;
  if (a.mag.empty() || b.mag.empty()) return r;
  r.mag.assign(a.mag.size() + b.mag.size(), 0);
  for (size_t i = 0; i < a.mag.size(); ++i) {
    uint64_t carry = 0;
    for (size_t j = 0; j < b.mag.size(); ++j) {
      const uint64_t cur = static_cast<uint64_t>(a.mag[i]) * b.mag[j] + r.mag[i + j] + carry;
      r.mag[i + j] = static_cast<uint32_t>(cur);
      carry = cur >> 32;
    }
    size_t k = i + b.mag.size();
    while (carry != 0) {
      const uint64_t cur = static_cast<uint64_t>(r.mag[k]) + carry;
      r.mag[k++] = static_cast<uint32_t>(cur);
      carry = cur >> 32;
    }
  }
  trim(r.mag);
  r.neg = a.neg != b.neg;
  return r;
}

int sign(const Big& a) { return a.mag.empty() ? 0 : (a.neg ? -1 : 1); }

/// The doubles in `v` as integers, all scaled by the same power of two (exact).
std::vector<Big> to_scaled_ints(const std::vector<double>& v) {
  int emin = 1 << 20;
  std::vector<std::pair<int64_t, int>> parts;
  for (const double d : v) {
    int e = 0;
    const double m = std::frexp(d, &e);
    const auto mant = static_cast<int64_t>(std::ldexp(m, 53));  // exact
    parts.emplace_back(mant, e - 53);
    if (mant != 0) emin = std::min(emin, e - 53);
  }
  std::vector<Big> out;
  for (const auto& [mant, e] : parts) {
    Big b;
    uint64_t a = static_cast<uint64_t>(mant < 0 ? -mant : mant);
    b.neg = mant < 0;
    if (a != 0) {
      const int shift = e - emin;
      std::vector<uint32_t> m(static_cast<size_t>(shift / 32) + 3, 0);
      const int limb = shift / 32, bit = shift % 32;
      const uint64_t lo = a << bit;  // bit < 32 and a < 2^53: split over three limbs
      const uint64_t hi = bit == 0 ? 0 : (a >> (64 - bit));
      m[static_cast<size_t>(limb)] = static_cast<uint32_t>(lo);
      m[static_cast<size_t>(limb) + 1] = static_cast<uint32_t>(lo >> 32);
      m[static_cast<size_t>(limb) + 2] = static_cast<uint32_t>(hi);
      trim(m);
      b.mag = std::move(m);
    }
    if (b.mag.empty()) b.neg = false;
    out.push_back(std::move(b));
  }
  return out;
}

int exact_orient(double ax, double ay, double bx, double by, double cx, double cy) {
  const auto v = to_scaled_ints({ax, ay, bx, by, cx, cy});
  return sign(sub(mul(sub(v[0], v[4]), sub(v[3], v[5])), mul(sub(v[1], v[5]), sub(v[2], v[4]))));
}

int exact_incircle(double ax, double ay, double bx, double by, double cx, double cy, double dx, double dy) {
  const auto v = to_scaled_ints({ax, ay, bx, by, cx, cy, dx, dy});
  const Big adx = sub(v[0], v[6]), ady = sub(v[1], v[7]);
  const Big bdx = sub(v[2], v[6]), bdy = sub(v[3], v[7]);
  const Big cdx = sub(v[4], v[6]), cdy = sub(v[5], v[7]);
  const Big alift = add(mul(adx, adx), mul(ady, ady));
  const Big blift = add(mul(bdx, bdx), mul(bdy, bdy));
  const Big clift = add(mul(cdx, cdx), mul(cdy, cdy));
  const Big t1 = mul(alift, sub(mul(bdx, cdy), mul(cdx, bdy)));
  const Big t2 = mul(blift, sub(mul(cdx, ady), mul(adx, cdy)));
  const Big t3 = mul(clift, sub(mul(adx, bdy), mul(bdx, ady)));
  return sign(add(add(t1, t2), t3));
}

int sgn(double v) { return v > 0.0 ? 1 : (v < 0.0 ? -1 : 0); }

// The predicates the triangulation used before H-15.
double naive_orient(double ax, double ay, double bx, double by, double cx, double cy) {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}
double naive_incircle(double ax, double ay, double bx, double by, double cx, double cy, double px, double py) {
  const double dx = ax - px, dy = ay - py, ex = bx - px, ey = by - py, fx = cx - px, fy = cy - py;
  const double ap = dx * dx + dy * dy, bp = ex * ex + ey * ey, cp = fx * fx + fy * fy;
  return dx * (ey * cp - bp * fy) - dy * (ex * cp - bp * fx) + ap * (ex * fy - ey * fx);
}

// ---- Triangulation validity -------------------------------------------------------------------

struct TriCheck {
  size_t unreferenced = 0;
  size_t non_ccw = 0;             // orient <= 0: flipped or zero-area
  size_t duplicate_directed = 0;  // a directed edge used twice (overlap, or an edge in 3+ triangles)
  size_t non_delaunay = 0;        // interior edge whose opposite vertex is strictly inside
  size_t boundary_edges = 0;
  size_t boundary_loops = 0;      // must be exactly 1 (a disk)
  size_t outside_hull = 0;        // a point strictly right of a boundary edge: boundary not convex
  long long euler = 0;            // V - E + F, 1 for a disk
};

TriCheck check_triangulation(const std::vector<double>& X, const std::vector<double>& Y, const std::vector<uint32_t>& idx) {
  TriCheck c;
  const size_t nv = X.size();
  std::vector<uint8_t> used(nv, 0);
  std::map<std::pair<uint32_t, uint32_t>, uint32_t> directed;  // edge -> opposite vertex
  for (size_t t = 0; t + 2 < idx.size(); t += 3) {
    const uint32_t v[3] = {idx[t], idx[t + 1], idx[t + 2]};
    for (const uint32_t i : v) used[i] = 1;
    if (cnori::robust::orient2d(X[v[0]], Y[v[0]], X[v[1]], Y[v[1]], X[v[2]], Y[v[2]]) <= 0.0) ++c.non_ccw;
    for (int k = 0; k < 3; ++k) {
      if (!directed.emplace(std::make_pair(v[k], v[(k + 1) % 3]), v[(k + 2) % 3]).second) ++c.duplicate_directed;
    }
  }
  for (size_t i = 0; i < nv; ++i) c.unreferenced += used[i] ? 0 : 1;

  std::map<uint32_t, uint32_t> boundary_next;
  size_t undirected = 0;
  for (const auto& [e, opp] : directed) {
    const auto twin = directed.find({e.second, e.first});
    if (twin == directed.end()) {
      ++c.boundary_edges;
      ++undirected;
      boundary_next[e.first] = e.second;
      continue;
    }
    if (e.first < e.second) ++undirected;
    // Triangle (a, b, opp) is CCW; the twin's opposite vertex must not be strictly inside.
    const uint32_t a = e.first, b = e.second, q = twin->second;
    if (cnori::robust::incircle(X[a], Y[a], X[b], Y[b], X[opp], Y[opp], X[q], Y[q]) > 0.0) ++c.non_delaunay;
  }
  c.euler = static_cast<long long>(nv - c.unreferenced) - static_cast<long long>(undirected) +
            static_cast<long long>(idx.size() / 3);

  // Boundary: one loop, and every point on or left of every boundary edge (convex hull).
  std::map<uint32_t, uint8_t> seen;
  for (const auto& [start, unused] : boundary_next) {
    (void)unused;
    if (seen.count(start)) continue;
    ++c.boundary_loops;
    uint32_t v = start;
    for (size_t guard = 0; guard <= boundary_next.size() && !seen.count(v); ++guard) {
      seen[v] = 1;
      const auto it = boundary_next.find(v);
      if (it == boundary_next.end()) break;
      v = it->second;
    }
  }
  for (const auto& [a, b] : boundary_next) {
    for (size_t p = 0; p < nv; ++p) {
      if (cnori::robust::orient2d(X[a], Y[a], X[b], Y[b], X[p], Y[p]) < 0.0) {
        ++c.outside_hull;
        break;
      }
    }
  }
  return c;
}

/// Valid Delaunay triangulation of all the points; returns the boundary (hull) vertex count.
size_t require_valid(const std::vector<double>& X, const std::vector<double>& Y, const std::vector<uint32_t>& idx) {
  const TriCheck c = check_triangulation(X, Y, idx);
  const size_t nt = idx.size() / 3;
  CAPTURE(X.size(), nt, c.unreferenced, c.non_ccw, c.duplicate_directed, c.non_delaunay, c.boundary_edges,
          c.boundary_loops, c.outside_hull, c.euler);
  REQUIRE(nt > 0);
  REQUIRE(c.unreferenced == 0);
  REQUIRE(c.non_ccw == 0);
  REQUIRE(c.duplicate_directed == 0);
  REQUIRE(c.boundary_loops == 1);
  REQUIRE(c.outside_hull == 0);
  REQUIRE(c.euler == 1);
  REQUIRE(c.non_delaunay == 0);
  // Planar triangulation of n points with h on the convex-hull boundary: 2n - 2 - h triangles.
  REQUIRE(nt == 2 * X.size() - 2 - c.boundary_edges);
  return c.boundary_edges;
}

size_t require_valid(const cnori::TriangleMesh& m) {
  std::vector<double> X(m.vertex_count()), Y(m.vertex_count());
  for (size_t i = 0; i < X.size(); ++i) {
    X[i] = m.vx[i];
    Y[i] = m.vy[i];
  }
  return require_valid(X, Y, m.indices);
}

double mesh_xy_area(const cnori::TriangleMesh& m) {
  double area = 0.0;
  for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
    const double ax = m.vx[m.indices[t]], ay = m.vy[m.indices[t]];
    const double bx = m.vx[m.indices[t + 1]], by = m.vy[m.indices[t + 1]];
    const double cx = m.vx[m.indices[t + 2]], cy = m.vy[m.indices[t + 2]];
    area += 0.5 * ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax));
  }
  return area;
}

cnori::PointCloud cloud_from(const std::vector<std::pair<float, float>>& pts) {
  cnori::PointCloud c;
  c.name = "h15";
  c.resize_xyz_uninitialized(pts.size());
  for (size_t i = 0; i < pts.size(); ++i) {
    c.x[i] = pts[i].first;
    c.y[i] = pts[i].second;
    c.z[i] = 0.25f * static_cast<float>(i % 7);
  }
  c.recompute_bounds();
  return c;
}

}  // namespace

TEST_CASE("H-15 robust orient2d matches exact arithmetic where the plain formula does not", "[h15][delaunay][predicates]") {
  // Shewchuk's near-collinear stress: a tiny grid of ulp-sized steps around (0.5, 0.5) against
  // (12, 12) and (24, 24). Many of these points are exactly collinear with the other two.
  const double u = std::ldexp(1.0, -53);
  size_t naive_wrong = 0, robust_wrong = 0, collinear = 0;
  for (int i = 0; i < 256; ++i) {
    for (int j = 0; j < 256; ++j) {
      const double px = 0.5 + i * u, py = 0.5 + j * u;
      const int ex = exact_orient(px, py, 12.0, 12.0, 24.0, 24.0);
      collinear += ex == 0 ? 1 : 0;
      robust_wrong += sgn(cnori::robust::orient2d(px, py, 12.0, 12.0, 24.0, 24.0)) != ex ? 1 : 0;
      naive_wrong += sgn(naive_orient(px, py, 12.0, 12.0, 24.0, 24.0)) != ex ? 1 : 0;
    }
  }
  CAPTURE(naive_wrong, collinear);
  REQUIRE(collinear > 0);
  REQUIRE(naive_wrong > 0);  // the old predicate really fails here
  REQUIRE(robust_wrong == 0);

  // Exact zero, translation by large (UTM-sized) offsets, and the fast path.
  REQUIRE(cnori::robust::orient2d(0, 0, 1, 1, 2, 2) == 0.0);
  REQUIRE(cnori::robust::orient2d(0, 0, 0, 0, 0, 0) == 0.0);
  REQUIRE(cnori::robust::orient2d(0, 0, 1, 0, 0, 1) > 0.0);
  REQUIRE(cnori::robust::orient2d(0, 0, 0, 1, 1, 0) < 0.0);
  std::mt19937_64 rng(15);
  std::uniform_real_distribution<double> jitter(-1e-9, 1e-9);
  for (int k = 0; k < 20000; ++k) {
    const double ox = 450000.0 + k, oy = 5400000.0 - k;
    const double t = static_cast<double>(k % 97) / 7.0;
    const double ax = ox, ay = oy, bx = ox + 3.1, by = oy + 1.7;
    const double cx = ox + 3.1 * t + jitter(rng), cy = oy + 1.7 * t + jitter(rng);
    REQUIRE(sgn(cnori::robust::orient2d(ax, ay, bx, by, cx, cy)) == exact_orient(ax, ay, bx, by, cx, cy));
  }
}

TEST_CASE("H-15 robust incircle matches exact arithmetic on near-cocircular points", "[h15][delaunay][predicates]") {
  // Exactly cocircular: integer points of x^2 + y^2 = 65^2, also shifted far from the origin.
  const int pts[][2] = {{65, 0}, {63, 16}, {60, 25}, {56, 33}, {52, 39}, {39, 52}, {33, 56}, {25, 60}, {16, 63}, {0, 65},
                        {-16, 63}, {-25, 60}, {-33, 56}, {-39, 52}, {-52, 39}, {-56, 33}, {-60, 25}, {-63, 16}, {-65, 0}};
  for (const double off : {0.0, 1e6, 3.3e7}) {
    for (size_t i = 0; i + 3 < std::size(pts); ++i) {
      const double r = cnori::robust::incircle(pts[i][0] + off, pts[i][1] + off, pts[i + 1][0] + off, pts[i + 1][1] + off,
                                               pts[i + 2][0] + off, pts[i + 2][1] + off, pts[i + 3][0] + off, pts[i + 3][1] + off);
      REQUIRE(r == 0.0);
    }
  }

  // Shewchuk-style stress: the circle centred at (12.5, 0.5) with radius 12 passes through
  // (24.5, 0.5), (12.5, 12.5), (12.5, -11.5) (counter-clockwise) and (0.5, 0.5). Query points on a
  // grid of ulp-sized steps around (0.5, 0.5) are within rounding of the circle.
  const double u = std::ldexp(1.0, -53);
  size_t naive_wrong = 0, robust_wrong = 0, cocircular = 0;
  for (int i = -32; i < 32; ++i) {
    for (int j = -32; j < 32; ++j) {
      const double px = 0.5 + i * u, py = 0.5 + j * u;
      const int ex = exact_incircle(24.5, 0.5, 12.5, 12.5, 12.5, -11.5, px, py);
      cocircular += ex == 0 ? 1 : 0;
      robust_wrong += sgn(cnori::robust::incircle(24.5, 0.5, 12.5, 12.5, 12.5, -11.5, px, py)) != ex ? 1 : 0;
      naive_wrong += sgn(naive_incircle(24.5, 0.5, 12.5, 12.5, 12.5, -11.5, px, py)) != ex ? 1 : 0;
    }
  }
  CAPTURE(naive_wrong, cocircular);
  REQUIRE(cocircular > 0);
  REQUIRE(naive_wrong > 0);  // the old predicate really fails here
  REQUIRE(robust_wrong == 0);

  // Random near-cocircular lattice squares at UTM-sized coordinates, nudged by a few ulps.
  std::mt19937_64 rng(1515);
  std::uniform_int_distribution<int> cell(-2000, 2000);
  std::uniform_int_distribution<int> nudge(-3, 3);
  for (int k = 0; k < 20000; ++k) {
    const double ox = 512345.0 + 0.1 * cell(rng), oy = 5312345.0 + 0.1 * cell(rng);
    const double s = 0.1 * (1 + k % 5);
    const double ax = ox, ay = oy, bx = ox + s, by = oy, cx = ox + s, cy = oy + s;
    double dx = ox, dy = oy + s;
    for (int n = nudge(rng); n != 0; n += n > 0 ? -1 : 1) dx = std::nextafter(dx, n > 0 ? 1e9 : -1e9);
    REQUIRE(sgn(cnori::robust::incircle(ax, ay, bx, by, cx, cy, dx, dy)) == exact_incircle(ax, ay, bx, by, cx, cy, dx, dy));
  }
}

TEST_CASE("H-15 2.5D Delaunay is valid on degenerate grids and cocircular sets", "[h15][delaunay]") {
  cnori::Delaunay2d5Params dp;  // XY projection, no edge trimming

  SECTION("exact dyadic grid: every lattice square is cocircular") {
    const int m = 64;
    std::vector<std::pair<float, float>> p;
    for (int j = 0; j < m; ++j) {
      for (int i = 0; i < m; ++i) p.emplace_back(0.25f * i, 0.25f * j);
    }
    const auto res = cnori::reconstruct_delaunay_2d5(cloud_from(p), dp);
    REQUIRE(res.ok);
    REQUIRE(res.mesh.vertex_count() == static_cast<size_t>(m) * m);
    REQUIRE(require_valid(res.mesh) == static_cast<size_t>(4 * (m - 1)));
    REQUIRE(std::abs(mesh_xy_area(res.mesh) - (0.25 * (m - 1)) * (0.25 * (m - 1))) < 1e-9);
  }

  SECTION("decimal grid at large local coordinates (float rounding makes it nearly degenerate)") {
    const int m = 80;
    std::vector<std::pair<float, float>> p;
    for (int j = 0; j < m; ++j) {
      for (int i = 0; i < m; ++i) p.emplace_back(9000.0f + 0.1f * i, -7000.0f + 0.1f * j);
    }
    const auto res = cnori::reconstruct_delaunay_2d5(cloud_from(p), dp);
    REQUIRE(res.ok);
    require_valid(res.mesh);
    REQUIRE(res.mesh.vertex_count() == static_cast<size_t>(m) * m);
  }

  SECTION("cocircular ring with its centre, and exact duplicates") {
    std::vector<std::pair<float, float>> p;
    const int ring[][2] = {{65, 0}, {63, 16}, {60, 25}, {56, 33}, {52, 39}, {39, 52}, {33, 56}, {25, 60}, {16, 63}};
    for (const auto& q : ring) {
      for (const int sx : {1, -1}) {
        for (const int sy : {1, -1}) {
          p.emplace_back(static_cast<float>(sx * q[0]), static_cast<float>(sy * q[1]));
          p.emplace_back(static_cast<float>(sx * q[1]), static_cast<float>(sy * q[0]));
        }
      }
    }
    std::sort(p.begin(), p.end());
    p.erase(std::unique(p.begin(), p.end()), p.end());
    const size_t ring_n = p.size();
    p.emplace_back(0.0f, 0.0f);
    const auto copy = p;
    p.insert(p.end(), copy.begin(), copy.end());  // every point twice
    const auto res = cnori::reconstruct_delaunay_2d5(cloud_from(p), dp);
    REQUIRE(res.ok);
    REQUIRE(res.mesh.vertex_count() == ring_n + 1);  // duplicates welded
    REQUIRE(require_valid(res.mesh) == ring_n);
  }

  SECTION("collinear points on the hull and inside") {
    std::vector<std::pair<float, float>> p;
    for (int i = 0; i <= 40; ++i) {
      p.emplace_back(static_cast<float>(i), 0.0f);
      p.emplace_back(static_cast<float>(i), 40.0f);
      p.emplace_back(0.0f, static_cast<float>(i));
      p.emplace_back(40.0f, static_cast<float>(i));
      p.emplace_back(static_cast<float>(i), static_cast<float>(i));  // the diagonal
    }
    const auto res = cnori::reconstruct_delaunay_2d5(cloud_from(p), dp);
    REQUIRE(res.ok);
    REQUIRE(require_valid(res.mesh) == 160u);
  }

  SECTION("all points collinear: a clean error, not a crash or a degenerate mesh") {
    std::vector<std::pair<float, float>> p;
    for (int i = 0; i < 100; ++i) p.emplace_back(0.5f * i, 0.25f * i);
    const auto res = cnori::reconstruct_delaunay_2d5(cloud_from(p), dp);
    REQUIRE_FALSE(res.ok);
    REQUIRE(res.mesh.triangle_count() == 0);
  }
}

TEST_CASE("H-15 2.5D Delaunay weld keeps points whose 32-bit cell indices alias", "[h15][delaunay]") {
  // The weld cell index is llround(u / eps). Before H-15 the key kept only the low 32 bits of each
  // axis, so two columns 2^32 cells apart (about 43 km at eps = 1e-5) became one.
  cnori::Delaunay2d5Params dp;
  const double eps = std::max(static_cast<double>(dp.xy_weld_epsilon), 1e-7);
  const double inv_eps = 1.0 / eps;
  const float bx = 42950.0f;
  const long long qb = std::llround(static_cast<double>(bx) * inv_eps);
  const long long qa = qb - (1LL << 32);
  float ax = static_cast<float>(static_cast<double>(qa) / inv_eps);
  for (int tries = 0; tries < 64 && std::llround(static_cast<double>(ax) * inv_eps) != qa; ++tries) {
    ax = std::nextafter(ax, std::llround(static_cast<double>(ax) * inv_eps) < qa ? 1e9f : -1e9f);
  }
  REQUIRE(std::llround(static_cast<double>(ax) * inv_eps) == qa);  // the two columns alias in 32 bits

  std::vector<std::pair<float, float>> p;
  for (const float y : {0.0f, 1.0f, 2.0f}) {
    p.emplace_back(ax, y);
    p.emplace_back(bx, y);
  }
  const auto res = cnori::reconstruct_delaunay_2d5(cloud_from(p), dp);
  REQUIRE(res.ok);
  REQUIRE(res.mesh.vertex_count() == 6);
  REQUIRE(require_valid(res.mesh) == 6u);
}

TEST_CASE("H-15 sweep-hull triangulation is valid on full-precision near-degenerate input", "[h15][delaunay]") {
  std::vector<double> X, Y;

  SECTION("rotated lattice at UTM-like coordinates (best-fit-plane projections look like this)") {
    const double c = std::cos(0.3), s = std::sin(0.3);
    for (int j = 0; j < 90; ++j) {
      for (int i = 0; i < 90; ++i) {
        X.push_back(512345.678 + 0.1 * (i * c - j * s));
        Y.push_back(5312345.678 + 0.1 * (i * s + j * c));
      }
    }
  }
  SECTION("ulp-sized cluster plus far points on the same line (Shewchuk's orient stress)") {
    const double u = std::ldexp(1.0, -53);
    for (int j = 0; j < 24; ++j) {
      for (int i = 0; i < 24; ++i) {
        X.push_back(0.5 + i * u);
        Y.push_back(0.5 + j * u);
      }
    }
    for (const double t : {12.0, 24.0, -11.0, 7.25}) {
      X.push_back(t);
      Y.push_back(t);
    }
    X.push_back(3.0);
    Y.push_back(-5.0);
  }
  SECTION("ulp-sized cluster on a circle through far points (incircle stress)") {
    const double u = std::ldexp(1.0, -53);
    for (int j = -12; j < 12; ++j) {
      for (int i = -12; i < 12; ++i) {
        X.push_back(0.5 + i * u);
        Y.push_back(0.5 + j * u);
      }
    }
    const double far[][2] = {{24.5, 0.5}, {12.5, 12.5}, {12.5, -11.5}, {20.9, 9.1}};
    for (const auto& f : far) {
      X.push_back(f[0]);
      Y.push_back(f[1]);
    }
  }
  SECTION("ulp-spaced collinear row on the hull, far points on one side (inserts onto hull edges)") {
    const double u = std::ldexp(1.0, -53);
    for (int i = 0; i < 64; ++i) {
      X.push_back(0.5 + i * u);
      Y.push_back(0.5);
    }
    // The seed triangle is among the far points, so the sweep centre lies to the right of the row:
    // rounded distances tie in groups, and a group is swept left to right, reaching points that
    // already lie on the hull edge the group's first point created.
    const double far[][2] = {{8.0, 6.0}, {9.0, 5.5}, {7.0, 7.2}, {0.0, 4.0}};
    for (const auto& f : far) {
      X.push_back(f[0]);
      Y.push_back(f[1]);
    }
  }
  SECTION("points along a line with sub-ulp-scale scatter, plus two off the line") {
    std::mt19937_64 rng(77);
    std::uniform_int_distribution<int> nudge(-2, 2);
    for (int i = 0; i < 2000; ++i) {
      const double x = 1000.0 + 0.37 * i;
      double y = 2000.0 + 0.61 * i;
      for (int n = nudge(rng); n != 0; n += n > 0 ? -1 : 1) y = std::nextafter(y, n > 0 ? 1e9 : -1e9);
      X.push_back(x);
      Y.push_back(y);
    }
    X.push_back(1300.0);
    Y.push_back(2200.0);
    X.push_back(1100.0);
    Y.push_back(2900.0);
  }
  SECTION("many points on one circle at UTM-like coordinates") {
    for (int k = 0; k < 720; ++k) {
      const double a = 2.0 * 3.14159265358979323846 * k / 720.0;
      X.push_back(512000.0 + 250.0 * std::cos(a));
      Y.push_back(5312000.0 + 250.0 * std::sin(a));
    }
    X.push_back(512000.0);
    Y.push_back(5312000.0);
  }

  const auto tris = cnori::detail::triangulate_delaunay_2d(X, Y);
  require_valid(X, Y, tris);
}

TEST_CASE("H-15 review: Dekker and fma Two-Product agree exactly (both error-free)", "[h15][predicates][review]") {
  // Each variant returns x = fl(a * b) and y = a * b - x exactly, so two correct implementations
  // must agree bit for bit; a contracted Dekker (FMA fused into its error terms) would not.
  std::mt19937_64 rng(4242);
  std::uniform_real_distribution<double> mant(-1.0, 1.0);
  std::uniform_int_distribution<int> ex(-40, 40);
  for (int k = 0; k < 200000; ++k) {
    const double a = std::ldexp(mant(rng), ex(rng));
    const double b = std::ldexp(mant(rng), ex(rng));
    double x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    cnori::robust::detail::two_product_dekker(a, b, x1, y1);
    cnori::robust::detail::two_product_fma(a, b, x2, y2);
    REQUIRE(x1 == x2);
    REQUIRE(y1 == y2);
  }
}
