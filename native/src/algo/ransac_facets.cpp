#include "cnori/reconstruction.hpp"
#include "cnori/kdtree.hpp"
#include "cnori/platform.hpp"
#include "cnori/processing.hpp"
#include "cnori/simd_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cnori {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Vec3d {
  double x = 0.0, y = 0.0, z = 0.0;
};

inline Vec3d operator+(const Vec3d& a, const Vec3d& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3d operator-(const Vec3d& a, const Vec3d& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3d operator*(const Vec3d& a, double s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline double dot3(const Vec3d& a, const Vec3d& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3d cross3(const Vec3d& a, const Vec3d& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm3(const Vec3d& a) noexcept { return std::sqrt(dot3(a, a)); }
inline Vec3d normalize3(const Vec3d& a) noexcept {
  const double l = norm3(a);
  return (l > 1e-12) ? Vec3d{a.x / l, a.y / l, a.z / l} : Vec3d{0.0, 0.0, 1.0};
}

void make_ortho_basis(const Vec3d& n, Vec3d& u, Vec3d& v) noexcept {
  const Vec3d ref = (std::fabs(n.z) < 0.9) ? Vec3d{0.0, 0.0, 1.0} : Vec3d{1.0, 0.0, 0.0};
  u = normalize3(cross3(ref, n));
  v = cross3(n, u);
}

std::array<uint8_t, 3> palette_color(size_t idx) noexcept {
  static constexpr std::array<uint8_t, 3> kPal[16] = {
      {230, 97, 74},  {76, 175, 224}, {118, 206, 108}, {242, 189, 73},
      {183, 120, 232},{79, 209, 189}, {240, 122, 178}, {168, 212, 74},
      {250, 148, 82}, {102, 140, 240},{96, 212, 148},  {224, 102, 134},
      {198, 168, 104},{132, 188, 245},{214, 138, 214}, {140, 224, 214},
  };
  return kPal[idx % 16];
}

// Solve 3x3 linear system A * x = b using Gaussian elimination with partial pivoting
bool solve_3x3(double A[3][3], double b[3], Vec3d& out) noexcept {
  double M[3][4];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) M[r][c] = A[r][c];
    M[r][3] = b[r];
  }
  for (int col = 0; col < 3; ++col) {
    int piv = col;
    double best = std::fabs(M[col][col]);
    for (int r = col + 1; r < 3; ++r) {
      if (std::fabs(M[r][col]) > best) {
        best = std::fabs(M[r][col]);
        piv = r;
      }
    }
    if (best < 1e-11) return false;
    if (piv != col) {
      for (int c = col; c < 4; ++c) std::swap(M[col][c], M[piv][c]);
    }
    const double inv = 1.0 / M[col][col];
    for (int c = col; c < 4; ++c) M[col][c] *= inv;
    for (int r = 0; r < 3; ++r) {
      if (r == col) continue;
      const double f = M[r][col];
      for (int c = col; c < 4; ++c) M[r][c] -= f * M[col][c];
    }
  }
  out = {M[0][3], M[1][3], M[2][3]};
  return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z);
}

// Closest midpoint between two 3D rays (p1 + t1*d1) and (p2 + t2*d2)
bool ray_ray_closest_midpoint(
    const Vec3d& p1, const Vec3d& d1,
    const Vec3d& p2, const Vec3d& d2,
    Vec3d& out_mid) noexcept {
  const Vec3d w0 = p1 - p2;
  const double a = dot3(d1, d1);
  const double b = dot3(d1, d2);
  const double c = dot3(d2, d2);
  const double d = dot3(d1, w0);
  const double e = dot3(d2, w0);
  const double denom = a * c - b * b;
  if (std::fabs(denom) < 1e-9) return false;
  const double t1 = (b * e - c * d) / denom;
  const double t2 = (a * e - b * d) / denom;
  const Vec3d q1 = p1 + d1 * t1;
  const Vec3d q2 = p2 + d2 * t2;
  out_mid = (q1 + q2) * 0.5;
  return std::isfinite(out_mid.x) && std::isfinite(out_mid.y) && std::isfinite(out_mid.z);
}

// =============================================================================
// Primitive Geometry Evaluation & Mesh Generation
// =============================================================================

struct CandidatePrimitive {
  PrimitiveType type = PrimitiveType::Plane;
  Vec3d center;      // Point on plane / sphere center / cyl axis point / cone apex / torus center
  Vec3d axis;        // Unit normal (plane) or symmetry axis
  double d_plane = 0.0; // -dot(axis, center)
  double radius = 0.0;  // Sphere R, Cylinder R, Torus major R
  double minor_r = 0.0; // Torus minor r
  double half_angle = 0.0; // Cone half-angle (rad)
  double score = 0.0;
};

inline void eval_primitive_dist_normal(
    const CandidatePrimitive& prim,
    const Vec3d& p,
    double& out_dist,
    Vec3d& out_normal) noexcept {
  switch (prim.type) {
    case PrimitiveType::Plane: {
      out_dist = std::fabs(dot3(prim.axis, p) + prim.d_plane);
      out_normal = prim.axis;
      return;
    }
    case PrimitiveType::Sphere: {
      const Vec3d diff = p - prim.center;
      const double r = norm3(diff);
      out_dist = std::fabs(r - prim.radius);
      out_normal = (r > 1e-9) ? (diff * (1.0 / r)) : Vec3d{0, 0, 1};
      return;
    }
    case PrimitiveType::Cylinder: {
      const Vec3d rel = p - prim.center;
      const double h = dot3(rel, prim.axis);
      const Vec3d rad = rel - prim.axis * h;
      const double r = norm3(rad);
      out_dist = std::fabs(r - prim.radius);
      out_normal = (r > 1e-9) ? (rad * (1.0 / r)) : Vec3d{1, 0, 0};
      return;
    }
    case PrimitiveType::Cone: {
      const Vec3d rel = p - prim.center;
      const double h = dot3(rel, prim.axis);
      if (h < -1e-6) {
        out_dist = 1e9;
        out_normal = prim.axis;
        return;
      }
      const Vec3d rad = rel - prim.axis * h;
      const double r = norm3(rad);
      const double ca = std::cos(prim.half_angle);
      const double sa = std::sin(prim.half_angle);
      // Signed perpendicular distance to cone mantle
      out_dist = std::fabs(r * ca - h * sa);
      const Vec3d ur = (r > 1e-9) ? (rad * (1.0 / r)) : Vec3d{1, 0, 0};
      out_normal = normalize3(ur * ca - prim.axis * sa);
      return;
    }
    case PrimitiveType::Torus: {
      const Vec3d rel = p - prim.center;
      const double h = dot3(rel, prim.axis);
      const Vec3d rad = rel - prim.axis * h;
      const double r = norm3(rad);
      const Vec3d ur = (r > 1e-9) ? (rad * (1.0 / r)) : Vec3d{1, 0, 0};
      const Vec3d tube_center = prim.center + ur * prim.radius;
      const Vec3d to_p = p - tube_center;
      const double tr = norm3(to_p);
      out_dist = std::fabs(tr - prim.minor_r);
      out_normal = (tr > 1e-9) ? (to_p * (1.0 / tr)) : prim.axis;
      return;
    }
  }
}

// 2D Parametric Bitmap Connected-Component Filter (Schnabel et al. 2007)
std::vector<size_t> filter_bitmap_largest_component(
    const CandidatePrimitive& prim,
    const std::vector<size_t>& inliers,
    const PointCloud& cloud,
    float bitmap_eps) {
  if (inliers.size() < 4 || bitmap_eps <= 0.0f) return inliers;

  Vec3d u_ax, v_ax;
  make_ortho_basis(prim.axis, u_ax, v_ax);
  const double inv_b = 1.0 / std::max(static_cast<double>(bitmap_eps), 1e-4);

  auto project_uv = [&](const Vec3d& p) noexcept -> std::pair<int64_t, int64_t> {
    const Vec3d rel = p - prim.center;
    if (prim.type == PrimitiveType::Plane) {
      return {static_cast<int64_t>(std::floor(dot3(rel, u_ax) * inv_b)),
              static_cast<int64_t>(std::floor(dot3(rel, v_ax) * inv_b))};
    }
    if (prim.type == PrimitiveType::Sphere) {
      const double x = dot3(rel, u_ax), y = dot3(rel, v_ax), z = dot3(rel, prim.axis);
      const double r = std::max(norm3(rel), 1e-6);
      const double theta = std::atan2(y, x) * prim.radius;
      const double phi = std::acos(std::clamp(z / r, -1.0, 1.0)) * prim.radius;
      return {static_cast<int64_t>(std::floor(theta * inv_b)),
              static_cast<int64_t>(std::floor(phi * inv_b))};
    }
    // Cylinder / Cone / Torus: (arc_angle * R, axial_z)
    const double h = dot3(rel, prim.axis);
    const double x = dot3(rel, u_ax), y = dot3(rel, v_ax);
    const double ang_scale = (prim.radius > 1e-3) ? prim.radius : std::max(std::sqrt(x * x + y * y), 0.1);
    const double arc = std::atan2(y, x) * ang_scale;
    return {static_cast<int64_t>(std::floor(arc * inv_b)),
            static_cast<int64_t>(std::floor(h * inv_b))};
  };

  auto pack_key = [](int64_t a, int64_t b) noexcept -> uint64_t {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
  };

  std::unordered_map<uint64_t, std::vector<size_t>> cells;
  cells.reserve(inliers.size() / 2 + 16);
  std::unordered_map<uint64_t, std::pair<int64_t, int64_t>> cell_coords;

  for (size_t idx : inliers) {
    const Vec3d p{cloud.x[idx], cloud.y[idx], cloud.z[idx]};
    const auto [gu, gv] = project_uv(p);
    const uint64_t key = pack_key(gu, gv);
    cells[key].push_back(idx);
    cell_coords[key] = {gu, gv};
  }

  std::unordered_set<uint64_t> visited;
  visited.reserve(cells.size());
  std::vector<size_t> best_comp;

  for (const auto& [start_key, _] : cells) {
    if (visited.count(start_key)) continue;
    std::vector<size_t> comp;
    std::queue<uint64_t> q;
    q.push(start_key);
    visited.insert(start_key);
    while (!q.empty()) {
      const uint64_t ck = q.front();
      q.pop();
      const auto& pts = cells[ck];
      comp.insert(comp.end(), pts.begin(), pts.end());
      const auto [cu, cv] = cell_coords[ck];
      for (int du = -1; du <= 1; ++du) {
        for (int dv = -1; dv <= 1; ++dv) {
          if (du == 0 && dv == 0) continue;
          const uint64_t nk = pack_key(cu + du, cv + dv);
          if (cells.count(nk) && !visited.count(nk)) {
            visited.insert(nk);
            q.push(nk);
          }
        }
      }
    }
    if (comp.size() > best_comp.size()) {
      best_comp = std::move(comp);
    }
  }
  return best_comp;
}

// Least-squares refinement of detected primitive parameters
// -----------------------------------------------------------------------------
// H-33: cones and tori are surfaces of revolution. Every normal line of such a surface crosses
// its axis, so the axis is the line that meets the sample normal lines; the meridian profile
// (radius rho against axial height h) is then a line (cone) or a circle (torus). Candidates
// from a few samples are refined by Levenberg-Marquardt on the geometric distance.
// -----------------------------------------------------------------------------

using Mat6 = std::array<std::array<double, 6>, 6>;

/// Eigenvector of the smallest eigenvalue of a symmetric 6x6 matrix (cyclic Jacobi rotations).
std::array<double, 6> smallest_eigenvector6(Mat6 a) noexcept {
  Mat6 v{};
  for (int i = 0; i < 6; ++i) v[i][i] = 1.0;
  for (int sweep = 0; sweep < 60; ++sweep) {
    double off = 0.0, diag = 0.0;
    for (int p = 0; p < 6; ++p) {
      diag += a[p][p] * a[p][p];
      for (int q = p + 1; q < 6; ++q) off += a[p][q] * a[p][q];
    }
    if (off <= 1e-30 * std::max(diag, 1e-300)) break;
    for (int p = 0; p < 6; ++p) {
      for (int q = p + 1; q < 6; ++q) {
        if (a[p][q] == 0.0) continue;
        const double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0);
        const double s = t * c;
        for (int k = 0; k < 6; ++k) {
          const double akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 6; ++k) {
          const double apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 6; ++k) {
          const double vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  int best = 0;
  for (int i = 1; i < 6; ++i) {
    if (a[i][i] < a[best][best]) best = i;
  }
  std::array<double, 6> out{};
  for (int k = 0; k < 6; ++k) out[static_cast<size_t>(k)] = v[k][best];
  return out;
}

/// Least-squares line meeting every normal line (p_i, n_i). In Pluecker coordinates a line (d, m)
/// meets the normal line (n, p x n) iff d . (p x n) + m . n = 0: one homogeneous linear equation
/// per sample. Coordinates are centred first for conditioning.
bool axis_from_normal_lines(const Vec3d* p, const Vec3d* nrm, size_t k, Vec3d& point, Vec3d& axis) noexcept {
  if (k < 5) return false;
  Vec3d c{};
  for (size_t i = 0; i < k; ++i) c = c + p[i];
  c = c * (1.0 / static_cast<double>(k));
  Mat6 a{};
  for (size_t i = 0; i < k; ++i) {
    const Vec3d n = normalize3(nrm[i]);
    const Vec3d mo = cross3(p[i] - c, n);
    const double r[6] = {mo.x, mo.y, mo.z, n.x, n.y, n.z};
    for (int u = 0; u < 6; ++u) {
      for (int w = 0; w < 6; ++w) a[u][w] += r[u] * r[w];
    }
  }
  const auto x = smallest_eigenvector6(a);
  Vec3d d{x[0], x[1], x[2]};
  Vec3d m{x[3], x[4], x[5]};
  const double dl2 = dot3(d, d);
  // |x| = 1: a tiny direction part is a line at infinity (parallel normals), not an axis.
  if (dl2 < 0.04) return false;
  m = m - d * (dot3(d, m) / dl2);  // enforce the Pluecker constraint d . m = 0
  axis = d * (1.0 / std::sqrt(dl2));
  point = c + cross3(d, m) * (1.0 / dl2);
  return std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z);
}

/// Radius from the axis and height along it of each sample.
void meridian_coords(const Vec3d* p, size_t k, const Vec3d& point, const Vec3d& axis, double* rho, double* h) noexcept {
  for (size_t i = 0; i < k; ++i) {
    const Vec3d rel = p[i] - point;
    h[i] = dot3(rel, axis);
    rho[i] = norm3(rel - axis * h[i]);
  }
}

/// Cone candidate from >= 5 samples with normals: axis from the normal lines, then the profile line
/// rho = k h + b. Every sample must lie within `tol` of the cone.
bool cone_from_samples(const Vec3d* p, const Vec3d* n, size_t k, double tol, double max_size,
                       CandidatePrimitive& out) noexcept {
  Vec3d q, a;
  if (k > 16 || !axis_from_normal_lines(p, n, k, q, a)) return false;
  double rho[16], h[16];
  meridian_coords(p, k, q, a, rho, h);
  double sh = 0, sr = 0, shh = 0, shr = 0;
  for (size_t i = 0; i < k; ++i) {
    sh += h[i]; sr += rho[i]; shh += h[i] * h[i]; shr += h[i] * rho[i];
  }
  const double kk = static_cast<double>(k);
  const double den = kk * shh - sh * sh;
  if (std::fabs(den) < 1e-12) return false;
  double slope = (kk * shr - sh * sr) / den;
  const double icpt = (sr - slope * sh) / kk;
  if (slope < 0.0) {  // point the axis into the cone
    a = a * -1.0;
    slope = -slope;
  }
  if (slope < std::tan(3.0 * kPi / 180.0) || slope > std::tan(80.0 * kPi / 180.0)) return false;
  // rho = slope * h + icpt (h along the possibly flipped axis) is 0 at the apex.
  const Vec3d apex = q + a * (-icpt / slope);
  const double ha = std::atan(slope);
  const double ca = std::cos(ha), sa = std::sin(ha);
  for (size_t i = 0; i < k; ++i) {
    const Vec3d rel = p[i] - apex;
    const double hh = dot3(rel, a);
    const double rr = norm3(rel - a * hh);
    if (hh < -tol || std::fabs(rr * ca - hh * sa) > tol) return false;
  }
  if (norm3(p[0] - apex) > max_size) return false;
  out.type = PrimitiveType::Cone;
  out.center = apex;
  out.axis = a;
  out.half_angle = ha;
  return true;
}

/// Torus candidate from >= 5 samples with normals: axis from the normal lines, then the tube circle
/// in the meridian plane (algebraic circle fit). Every sample must lie within `tol` of the torus.
bool torus_from_samples(const Vec3d* p, const Vec3d* n, size_t k, double tol, double max_size,
                        CandidatePrimitive& out) noexcept {
  Vec3d q, a;
  if (k > 16 || !axis_from_normal_lines(p, n, k, q, a)) return false;
  double rho[16], h[16];
  meridian_coords(p, k, q, a, rho, h);
  // rho^2 + h^2 = 2 rc rho + 2 hc h + (r^2 - rc^2 - hc^2)
  double A[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  double b[3] = {0, 0, 0};
  for (size_t i = 0; i < k; ++i) {
    const double row[3] = {2.0 * rho[i], 2.0 * h[i], 1.0};
    const double rhs = rho[i] * rho[i] + h[i] * h[i];
    for (int u = 0; u < 3; ++u) {
      for (int w = 0; w < 3; ++w) A[u][w] += row[u] * row[w];
      b[u] += row[u] * rhs;
    }
  }
  Vec3d sol;
  if (!solve_3x3(A, b, sol)) return false;
  const double rc = sol.x, hc = sol.y;
  const double r2 = sol.z + rc * rc + hc * hc;
  if (!(r2 > 0.0)) return false;
  const double r = std::sqrt(r2);
  if (r < tol || rc <= r || rc > max_size) return false;
  for (size_t i = 0; i < k; ++i) {
    const double dr = rho[i] - rc, dh = h[i] - hc;
    if (std::fabs(std::sqrt(dr * dr + dh * dh) - r) > tol) return false;
  }
  out.type = PrimitiveType::Torus;
  out.center = q + a * hc;
  out.axis = a;
  out.radius = rc;
  out.minor_r = r;
  return true;
}

/// Solves the n x n system M x = b (n <= 8) by Gaussian elimination with partial pivoting.
bool solve_small(std::array<std::array<double, 9>, 8>& M, int n, double* x) noexcept {
  for (int col = 0; col < n; ++col) {
    int piv = col;
    for (int r = col + 1; r < n; ++r) {
      if (std::fabs(M[r][col]) > std::fabs(M[piv][col])) piv = r;
    }
    if (std::fabs(M[piv][col]) < 1e-300) return false;
    std::swap(M[col], M[piv]);
    for (int r = col + 1; r < n; ++r) {
      const double f = M[r][col] / M[col][col];
      for (int c = col; c <= n; ++c) M[r][c] -= f * M[col][c];
    }
  }
  for (int r = n - 1; r >= 0; --r) {
    double s = M[r][n];
    for (int c = r + 1; c < n; ++c) s -= M[r][c] * x[c];
    x[r] = s / M[r][r];
    if (!std::isfinite(x[r])) return false;
  }
  return true;
}

/// Signed geometric distance of p to a cylinder (axis point c, axis a, radius s1), a cone (apex c,
/// axis a, half angle s1) or a torus (centre c, axis a, radii s1 / s2).
double revolution_distance(PrimitiveType type, const Vec3d& c, const Vec3d& a, double s1, double s2,
                           const Vec3d& p) noexcept {
  const Vec3d rel = p - c;
  const double h = dot3(rel, a);
  const double rho = norm3(rel - a * h);
  if (type == PrimitiveType::Cylinder) return rho - s1;
  if (type == PrimitiveType::Cone) return rho * std::cos(s1) - h * std::sin(s1);
  const double dr = rho - s1;
  return std::sqrt(dr * dr + h * h) - s2;
}

/// Levenberg-Marquardt fit of a cylinder, cone or torus to its inliers (at most 20k, evenly
/// spaced). Parameters: axis point / apex / centre (3), axis tilt in the current axis's tangent
/// plane (2), radius / half angle / both radii. (A cylinder's axis point can slide along the axis;
/// the damping keeps that direction bounded.) Numeric Jacobian; a step is kept only when it lowers the squared distance sum.
void refine_revolution(CandidatePrimitive& prim, const std::vector<size_t>& inliers, const PointCloud& cloud) {
  const bool torus = prim.type == PrimitiveType::Torus;
  const bool cylinder = prim.type == PrimitiveType::Cylinder;
  const int np = torus ? 7 : 6;
  const size_t stride = std::max<size_t>(1, inliers.size() / 20000);
  std::vector<Vec3d> pts;
  pts.reserve(inliers.size() / stride + 1);
  for (size_t i = 0; i < inliers.size(); i += stride) {
    const size_t o = inliers[i];
    pts.push_back({cloud.x[o], cloud.y[o], cloud.z[o]});
  }
  const size_t k = pts.size();
  if (k < static_cast<size_t>(np) * 2) return;

  Vec3d c = prim.center, a = normalize3(prim.axis);
  double s1 = (torus || cylinder) ? prim.radius : prim.half_angle;
  double s2 = prim.minor_r;
  const auto shape_at = [&](const double* x, Vec3d& cc, Vec3d& aa, double& t1, double& t2, const Vec3d& u,
                            const Vec3d& v) {
    cc = c + Vec3d{x[0], x[1], x[2]};
    aa = normalize3(a + u * x[3] + v * x[4]);
    t1 = s1 + x[5];
    t2 = torus ? s2 + x[6] : 0.0;
  };
  const auto cost_of = [&](const Vec3d& cc, const Vec3d& aa, double t1, double t2) {
    double sum = 0.0;
    for (const Vec3d& p : pts) {
      const double d = revolution_distance(prim.type, cc, aa, t1, t2, p);
      sum += d * d;
    }
    return sum;
  };

  double cost = cost_of(c, a, s1, s2);
  double lambda = 1e-3;
  bool converged = false;
  std::vector<double> res(k), jac(k * static_cast<size_t>(np));
  for (int it = 0; it < 30 && !converged; ++it) {
    Vec3d u, v;
    make_ortho_basis(a, u, v);
    const double zero[7] = {0, 0, 0, 0, 0, 0, 0};
    for (size_t i = 0; i < k; ++i) res[i] = revolution_distance(prim.type, c, a, s1, s2, pts[i]);
    for (int j = 0; j < np; ++j) {
      double x[7];
      std::copy(zero, zero + 7, x);
      const double step = 1e-7 * ((j < 3 || ((torus || cylinder) && j >= 5)) ? std::max(1.0, norm3(c) + s1) : 1.0);
      x[j] = step;
      Vec3d cc, aa;
      double t1, t2;
      shape_at(x, cc, aa, t1, t2, u, v);
      for (size_t i = 0; i < k; ++i) {
        jac[i * static_cast<size_t>(np) + static_cast<size_t>(j)] =
            (revolution_distance(prim.type, cc, aa, t1, t2, pts[i]) - res[i]) / step;
      }
    }
    double jtj[7][7] = {};
    double jtr[7] = {};
    for (size_t i = 0; i < k; ++i) {
      const double* row = &jac[i * static_cast<size_t>(np)];
      for (int r = 0; r < np; ++r) {
        jtr[r] += row[r] * res[i];
        for (int q = r; q < np; ++q) jtj[r][q] += row[r] * row[q];
      }
    }
    for (int r = 0; r < np; ++r) {
      for (int q = 0; q < r; ++q) jtj[r][q] = jtj[q][r];
    }
    bool improved = false;
    for (int tries = 0; tries < 8 && !improved; ++tries) {
      std::array<std::array<double, 9>, 8> M{};
      for (int r = 0; r < np; ++r) {
        for (int q = 0; q < np; ++q) M[r][q] = jtj[r][q];
        M[r][r] += lambda * std::max(jtj[r][r], 1e-12);
        M[r][np] = -jtr[r];
      }
      double x[7] = {0, 0, 0, 0, 0, 0, 0};
      if (!solve_small(M, np, x)) {
        lambda *= 10.0;
        continue;
      }
      Vec3d cc, aa;
      double t1, t2;
      shape_at(x, cc, aa, t1, t2, u, v);
      const bool valid = torus ? (t2 > 0.0 && t1 > t2) : cylinder ? t1 > 0.0 : (t1 > 0.0 && t1 < 0.5 * kPi);
      const double nc = valid ? cost_of(cc, aa, t1, t2) : std::numeric_limits<double>::infinity();
      if (nc < cost) {
        const double gain = (cost - nc) / std::max(cost, 1e-300);
        c = cc; a = aa; s1 = t1; s2 = t2;
        cost = nc;
        lambda = std::max(lambda * 0.3, 1e-9);
        improved = true;
        converged = gain < 1e-10;
      } else {
        lambda *= 10.0;
      }
    }
    if (!improved) break;
  }
  prim.center = c;
  prim.axis = a;
  if (torus) {
    prim.radius = s1;
    prim.minor_r = s2;
  } else if (cylinder) {
    prim.radius = s1;
  } else {
    prim.half_angle = s1;
  }
}

void refine_primitive(CandidatePrimitive& prim, const std::vector<size_t>& inliers, const PointCloud& cloud) {
  if (inliers.size() < 4) return;
  const size_t m = inliers.size();

  if (prim.type == PrimitiveType::Cylinder || prim.type == PrimitiveType::Cone || prim.type == PrimitiveType::Torus) {
    refine_revolution(prim, inliers, cloud);
    return;
  }

  if (prim.type == PrimitiveType::Plane) {
    Vec3d mean{};
    for (size_t i : inliers) {
      mean.x += cloud.x[i]; mean.y += cloud.y[i]; mean.z += cloud.z[i];
    }
    mean = mean * (1.0 / static_cast<double>(m));
    double c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
    for (size_t i : inliers) {
      const double dx = cloud.x[i] - mean.x, dy = cloud.y[i] - mean.y, dz = cloud.z[i] - mean.z;
      c00 += dx * dx; c01 += dx * dy; c02 += dx * dz;
      c11 += dy * dy; c12 += dy * dz; c22 += dz * dz;
    }
    const float fc00 = static_cast<float>(c00 / m), fc01 = static_cast<float>(c01 / m), fc02 = static_cast<float>(c02 / m);
    const float fc11 = static_cast<float>(c11 / m), fc12 = static_cast<float>(c12 / m), fc22 = static_cast<float>(c22 / m);
    float l0 = 0, l1 = 0, l2 = 0, nx = 0, ny = 0, nz = 1;
    solve_sym3x3_eigen_batch_soa(&fc00, &fc01, &fc02, &fc11, &fc12, &fc22, 1, &l0, &l1, &l2, &nx, &ny, &nz);
    prim.center = mean;
    prim.axis = normalize3({nx, ny, nz});
    prim.d_plane = -dot3(prim.axis, prim.center);
    return;
  }

  if (prim.type == PrimitiveType::Sphere) {
    // 5 Gauss-Newton iterations on geometric sphere distance
    for (int it = 0; it < 5; ++it) {
      Vec3d avg_dir{};
      double avg_r = 0.0;
      for (size_t i : inliers) {
        const Vec3d diff{cloud.x[i] - prim.center.x, cloud.y[i] - prim.center.y, cloud.z[i] - prim.center.z};
        const double r = std::max(norm3(diff), 1e-9);
        avg_r += r;
        avg_dir = avg_dir + diff * (1.0 / r);
      }
      avg_r /= static_cast<double>(m);
      avg_dir = avg_dir * (1.0 / static_cast<double>(m));
      Vec3d mean_p{};
      for (size_t i : inliers) {
        mean_p.x += cloud.x[i]; mean_p.y += cloud.y[i]; mean_p.z += cloud.z[i];
      }
      mean_p = mean_p * (1.0 / static_cast<double>(m));
      prim.center = mean_p - avg_dir * avg_r;
      prim.radius = avg_r;
    }
    return;
  }

}

TriangleMesh build_primitive_mesh(
    const DetectedPrimitive& dp,
    const std::vector<size_t>& inliers,
    const PointCloud& cloud) {
  TriangleMesh mesh;
  mesh.name = dp.name;
  mesh.global_shift = cloud.global_shift;

  const Vec3d c{dp.center[0], dp.center[1], dp.center[2]};
  const Vec3d a = normalize3({dp.axis[0], dp.axis[1], dp.axis[2]});
  Vec3d u, v;
  make_ortho_basis(a, u, v);

  auto set_uniform_rgb = [&]() {
    mesh.enable_rgb(mesh.vertex_count());
    for (size_t i = 0; i < mesh.vertex_count(); ++i) {
      mesh.vr[i] = dp.color[0];
      mesh.vg[i] = dp.color[1];
      mesh.vb[i] = dp.color[2];
    }
  };

  if (dp.type == PrimitiveType::Plane) {
    double umin = 1e9, umax = -1e9, vmin = 1e9, vmax = -1e9;
    for (size_t idx : inliers) {
      const Vec3d rel{cloud.x[idx] - c.x, cloud.y[idx] - c.y, cloud.z[idx] - c.z};
      const double pu = dot3(rel, u), pv = dot3(rel, v);
      umin = std::min(umin, pu); umax = std::max(umax, pu);
      vmin = std::min(vmin, pv); vmax = std::max(vmax, pv);
    }
    mesh.resize_vertices(4);
    const Vec3d corners[4] = {
        c + u * umin + v * vmin,
        c + u * umax + v * vmin,
        c + u * umax + v * vmax,
        c + u * umin + v * vmax};
    for (int i = 0; i < 4; ++i) {
      mesh.vx[i] = static_cast<float>(corners[i].x);
      mesh.vy[i] = static_cast<float>(corners[i].y);
      mesh.vz[i] = static_cast<float>(corners[i].z);
    }
    mesh.indices = {0, 1, 2, 0, 2, 3};
    set_uniform_rgb();
  } else if (dp.type == PrimitiveType::Sphere) {
    mesh = make_icosphere_mesh(static_cast<float>(std::max(dp.radius, 0.01)), 3, cloud.global_shift);
    mesh.name = dp.name;
    for (size_t i = 0; i < mesh.vertex_count(); ++i) {
      mesh.vx[i] += static_cast<float>(c.x);
      mesh.vy[i] += static_cast<float>(c.y);
      mesh.vz[i] += static_cast<float>(c.z);
    }
    set_uniform_rgb();
  } else if (dp.type == PrimitiveType::Cylinder) {
    constexpr int kSegs = 32;
    const double h0 = dp.extent_min;
    const double h1 = (dp.extent_max > h0 + 1e-4) ? dp.extent_max : (h0 + 1.0);
    mesh.resize_vertices(kSegs * 2);
    for (int s = 0; s < kSegs; ++s) {
      const double ang = 2.0 * kPi * s / kSegs;
      const Vec3d dir = u * std::cos(ang) + v * std::sin(ang);
      const Vec3d p0 = c + a * h0 + dir * dp.radius;
      const Vec3d p1 = c + a * h1 + dir * dp.radius;
      mesh.vx[s] = static_cast<float>(p0.x); mesh.vy[s] = static_cast<float>(p0.y); mesh.vz[s] = static_cast<float>(p0.z);
      mesh.vx[kSegs + s] = static_cast<float>(p1.x); mesh.vy[kSegs + s] = static_cast<float>(p1.y); mesh.vz[kSegs + s] = static_cast<float>(p1.z);
    }
    for (int s = 0; s < kSegs; ++s) {
      const uint32_t s1 = static_cast<uint32_t>((s + 1) % kSegs);
      const uint32_t b0 = static_cast<uint32_t>(s), b1 = s1;
      const uint32_t t0 = static_cast<uint32_t>(kSegs + s), t1 = static_cast<uint32_t>(kSegs) + s1;
      mesh.indices.insert(mesh.indices.end(), {b0, b1, t1, b0, t1, t0});
    }
    set_uniform_rgb();
  } else if (dp.type == PrimitiveType::Cone) {
    constexpr int kSegs = 32;
    const double h0 = std::max(0.0, dp.extent_min);
    const double h1 = std::max(h0 + 0.1, dp.extent_max);
    const double tan_a = std::tan(dp.half_angle_deg * kPi / 180.0);
    mesh.resize_vertices(kSegs * 2);
    for (int s = 0; s < kSegs; ++s) {
      const double ang = 2.0 * kPi * s / kSegs;
      const Vec3d dir = u * std::cos(ang) + v * std::sin(ang);
      const Vec3d p0 = c + a * h0 + dir * (h0 * tan_a);
      const Vec3d p1 = c + a * h1 + dir * (h1 * tan_a);
      mesh.vx[s] = static_cast<float>(p0.x); mesh.vy[s] = static_cast<float>(p0.y); mesh.vz[s] = static_cast<float>(p0.z);
      mesh.vx[kSegs + s] = static_cast<float>(p1.x); mesh.vy[kSegs + s] = static_cast<float>(p1.y); mesh.vz[kSegs + s] = static_cast<float>(p1.z);
    }
    for (int s = 0; s < kSegs; ++s) {
      const uint32_t s1 = static_cast<uint32_t>((s + 1) % kSegs);
      const uint32_t b0 = static_cast<uint32_t>(s), b1 = s1;
      const uint32_t t0 = static_cast<uint32_t>(kSegs + s), t1 = static_cast<uint32_t>(kSegs) + s1;
      mesh.indices.insert(mesh.indices.end(), {b0, b1, t1, b0, t1, t0});
    }
    set_uniform_rgb();
  } else {
    // Torus mesh (32 major x 16 minor)
    constexpr int kMaj = 32, kMin = 16;
    mesh.resize_vertices(kMaj * kMin);
    for (int i = 0; i < kMaj; ++i) {
      const double th = 2.0 * kPi * i / kMaj;
      const Vec3d rad = u * std::cos(th) + v * std::sin(th);
      const Vec3d ring_c = c + rad * dp.radius;
      for (int j = 0; j < kMin; ++j) {
        const double ph = 2.0 * kPi * j / kMin;
        const Vec3d p = ring_c + (rad * std::cos(ph) + a * std::sin(ph)) * dp.minor_radius;
        const size_t vi = static_cast<size_t>(i) * kMin + j;
        mesh.vx[vi] = static_cast<float>(p.x);
        mesh.vy[vi] = static_cast<float>(p.y);
        mesh.vz[vi] = static_cast<float>(p.z);
      }
    }
    for (int i = 0; i < kMaj; ++i) {
      const int i1 = (i + 1) % kMaj;
      for (int j = 0; j < kMin; ++j) {
        const int j1 = (j + 1) % kMin;
        const uint32_t v00 = static_cast<uint32_t>(i * kMin + j);
        const uint32_t v10 = static_cast<uint32_t>(i1 * kMin + j);
        const uint32_t v11 = static_cast<uint32_t>(i1 * kMin + j1);
        const uint32_t v01 = static_cast<uint32_t>(i * kMin + j1);
        mesh.indices.insert(mesh.indices.end(), {v00, v10, v11, v00, v11, v01});
      }
    }
    set_uniform_rgb();
  }

  mesh.recompute_bounds();
  mesh.compute_normals_and_pseudonormals();
  return mesh;
}

PointCloud extract_subset_simple(const PointCloud& src, const std::vector<size_t>& idx, const std::string& name) {
  PointCloud out;
  out.name = name;
  out.global_shift = src.global_shift;
  out.crs_wkt = src.crs_wkt;
  out.las_meta = src.las_meta;
  const size_t m = idx.size();
  out.resize_xyz_uninitialized(m);
  const bool has_rgb = src.has_rgb();
  const bool has_nrm = src.has_normals();
  const bool has_int = src.has_intensity();
  if (has_rgb) out.enable_rgb_uninitialized(m);
  if (has_nrm) out.enable_normals_uninitialized(m);
  if (has_int) out.enable_intensity_uninitialized(m);
  for (size_t i = 0; i < m; ++i) {
    const size_t s = idx[i];
    out.x[i] = src.x[s]; out.y[i] = src.y[s]; out.z[i] = src.z[s];
    if (has_rgb) { out.r[i] = src.r[s]; out.g[i] = src.g[s]; out.b[i] = src.b[s]; }
    if (has_nrm) { out.nx[i] = src.nx[s]; out.ny[i] = src.ny[s]; out.nz[i] = src.nz[s]; }
    if (has_int) out.intensity[i] = src.intensity[s];
  }
  // H-12: facets keep classification and the LAS attributes of their points.
  if (src.has_classification()) {
    out.enable_classification_uninitialized(m);
    for (size_t i = 0; i < m; ++i) out.classification[i] = src.classification[idx[i]];
  }
  if (src.has_las_info()) {
    out.las_info.resize_uninitialized(m);
    for (size_t i = 0; i < m; ++i) out.las_info[i] = src.las_info[idx[i]];
  }
  if (src.has_gps_time()) {
    out.gps_time.resize_uninitialized(m);
    for (size_t i = 0; i < m; ++i) out.gps_time[i] = src.gps_time[idx[i]];
  }
  out.recompute_bounds();
  return out;
}

// 2D Monotone Chain Convex Hull (Andrew's algorithm)
std::vector<std::array<double, 2>> convex_hull_2d(std::vector<std::array<double, 2>> pts) {
  if (pts.size() <= 3) return pts;
  std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) {
    return (a[0] < b[0]) || (a[0] == b[0] && a[1] < b[1]);
  });
  auto cross = [](const std::array<double, 2>& O, const std::array<double, 2>& A, const std::array<double, 2>& B) noexcept {
    return (A[0] - O[0]) * (B[1] - O[1]) - (A[1] - O[1]) * (B[0] - O[0]);
  };
  std::vector<std::array<double, 2>> h;
  h.reserve(pts.size() * 2);
  for (const auto& p : pts) {
    while (h.size() >= 2 && cross(h[h.size() - 2], h.back(), p) <= 0.0) h.pop_back();
    h.push_back(p);
  }
  const size_t lower_sz = h.size() + 1;
  for (auto it = pts.rbegin(); it != pts.rend(); ++it) {
    while (h.size() >= lower_sz && cross(h[h.size() - 2], h.back(), *it) <= 0.0) h.pop_back();
    h.push_back(*it);
  }
  if (!h.empty()) h.pop_back();
  return h;
}

} // namespace

// =============================================================================
// 7.6 RANSAC Primitive Shape Detection (Planes, Spheres, Cylinders, Cones, Tori)
// =============================================================================

RansacResult detect_ransac_primitives(
    const PointCloud& cloud,
    const RansacParams& params,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  RansacResult res;

  const size_t n = cloud.size();
  if (n < 10) {
    res.error = "RANSAC requires at least 10 points";
    return res;
  }

  std::vector<PrimitiveType> enabled_types;
  if (params.detect_planes) enabled_types.push_back(PrimitiveType::Plane);
  if (params.detect_spheres) enabled_types.push_back(PrimitiveType::Sphere);
  if (params.detect_cylinders) enabled_types.push_back(PrimitiveType::Cylinder);
  if (params.detect_cones) enabled_types.push_back(PrimitiveType::Cone);
  if (params.detect_tori) enabled_types.push_back(PrimitiveType::Torus);
  if (enabled_types.empty()) {
    res.error = "At least one RANSAC primitive type must be enabled";
    return res;
  }

  // Ensure normals exist (required for accurate Sphere/Cylinder/Cone/Torus minimal sampling)
  const auto cancelled = [&]() {
    if (!cancel || !cancel->is_cancelled()) return false;
    res = RansacResult{};
    res.cancelled = true;
    res.error = "RANSAC cancelled";
    return true;
  };

  // `working` shares the source columns (ADR-0002); reads go through the const view `w` so they
  // never detach x/y/z. Only the normals estimate writes (new nx/ny/nz columns).
  PointCloud working = cloud;
  const PointCloud& w = working;
  if (!working.has_normals()) {
    NormalEstimationOptions np;
    np.model = NormalModel::Plane;
    np.use_knn = true;
    np.k_neighbors = 12;
    np.orient = NormalOrientMode::None;
    ProgressReporter normals_progress = sub_progress(progress, 0.0f, 0.1f);
    const NormalEstimationResult nr = estimate_normals(working, np, cancel, &normals_progress);
    if (cancelled()) return res;
    if (!nr.ok) {
      res.error = "RANSAC: normal estimation failed: " + nr.error;
      return res;
    }
  }

  const float eps = std::max(params.epsilon, 1e-4f);
  const float cos_thresh = static_cast<float>(std::cos(std::clamp(params.normal_threshold_deg, 1.0f, 89.0f) * kPi / 180.0));
  const size_t min_sup = std::max<size_t>(params.min_support_points, 10);

  // Maintain active SoA buffers of remaining unassigned points for AVX2 plane scoring!
  std::vector<size_t> rem_orig(n);
  std::iota(rem_orig.begin(), rem_orig.end(), 0u);
  std::vector<int32_t> point_prim_id(n, -1);
  std::vector<float> point_prim_dist(n, -1.0f);

  std::mt19937 rng(params.seed);

  // Build compact SoA cache of remaining points
  AlignedBuffer<float> rx, ry, rz, rnx, rny, rnz;
  auto rebuild_remaining_soa = [&]() {
    const size_t m = rem_orig.size();
    rx.resize_uninitialized(m);
    ry.resize_uninitialized(m);
    rz.resize_uninitialized(m);
    rnx.resize_uninitialized(m);
    rny.resize_uninitialized(m);
    rnz.resize_uninitialized(m);
    for (size_t i = 0; i < m; ++i) {
      const size_t o = rem_orig[i];
      rx[i] = w.x[o]; ry[i] = w.y[o]; rz[i] = w.z[o];
      rnx[i] = w.nx[o]; rny[i] = w.ny[o]; rnz[i] = w.nz[o];
    }
  };
  rebuild_remaining_soa();

  AABB3f b = w.bounds;
  if (!b.valid) b = compute_bounds_soa(w.x.data(), w.y.data(), w.z.data(), n);
  const double bbox_diag = std::max(
      std::sqrt(double(b.max_x - b.min_x) * (b.max_x - b.min_x) +
                double(b.max_y - b.min_y) * (b.max_y - b.min_y) +
                double(b.max_z - b.min_z) * (b.max_z - b.min_z)),
      1.0);

  for (size_t p_iter = 0; p_iter < params.max_primitives && rem_orig.size() >= min_sup; ++p_iter) {
    if (cancelled()) return res;
    if (progress) {
      progress->report(0.10f + 0.80f * static_cast<float>(p_iter) / static_cast<float>(params.max_primitives),
                       "RANSAC: Detecting primitives...");
    }

    const size_t m = rem_orig.size();
    // Subsample scoring set for fast candidate evaluation when m > 12000
    const size_t eval_stride = std::max<size_t>(1, m / 12000);
    std::uniform_int_distribution<size_t> dist_idx(0, m - 1);

    // Build a small KD-tree on remaining points (or local neighborhood sampling) so minimal samples
    // come from spatially coherent neighborhoods -> massively higher hit probability on multi-shape scenes!
    KdTree3f kd;
    kd.build(rx.data(), ry.data(), rz.data(), m, cancel);
    if (cancelled()) return res;

    CandidatePrimitive best_cand;
    size_t best_est_inliers = 0;
    const size_t num_trials = std::clamp<size_t>(260 + enabled_types.size() * 140, 260, 1200);

    // Local neighborhood scratch
    std::vector<uint32_t> knn_buf(64);
    std::vector<float> knn_d2(64);

    auto score_candidate = [&](const CandidatePrimitive& cand) -> size_t {
      if (cand.type == PrimitiveType::Plane && eval_stride == 1) {
        return ransac_plane_inliers_soa(
            rx.data(), ry.data(), rz.data(),
            rnx.data(), rny.data(), rnz.data(),
            m,
            static_cast<float>(cand.axis.x), static_cast<float>(cand.axis.y),
            static_cast<float>(cand.axis.z), static_cast<float>(cand.d_plane),
            eps, cos_thresh, nullptr);
      }
      size_t cnt = 0;
      for (size_t i = 0; i < m; i += eval_stride) {
        double dist = 0.0;
        Vec3d pn{};
        eval_primitive_dist_normal(cand, {rx[i], ry[i], rz[i]}, dist, pn);
        if (dist <= eps) {
          const double nd = std::fabs(pn.x * rnx[i] + pn.y * rny[i] + pn.z * rnz[i]);
          if (nd >= cos_thresh) ++cnt;
        }
      }
      return cnt * eval_stride;
    };

    // Samples for surface-of-revolution candidates: the seed and 5 random remaining points.
    constexpr size_t kRevSamples = 6;
    Vec3d rev_p[kRevSamples], rev_n[kRevSamples];
    const auto sample_revolution = [&](size_t seed) {
      for (size_t j = 0; j < kRevSamples; ++j) {
        const size_t i = (j == 0) ? seed : dist_idx(rng);
        rev_p[j] = {rx[i], ry[i], rz[i]};
        rev_n[j] = {rnx[i], rny[i], rnz[i]};
      }
      return m >= kRevSamples;
    };

    for (size_t tr = 0; tr < num_trials; ++tr) {
      // Each trial scores up to ~12k sampled points; poll every 32 trials.
      if ((tr & 31u) == 0 && cancel && cancel->is_cancelled()) break;
      const size_t s0 = dist_idx(rng);
      const size_t kfound = kd.knn_search(rx[s0], ry[s0], rz[s0], static_cast<uint32_t>(std::min<size_t>(48, m)), knn_buf.data(), knn_d2.data());
      if (kfound < 4) continue;

      const size_t s1 = knn_buf[1 + (rng() % (kfound - 1))];
      const size_t s2 = knn_buf[1 + (rng() % (kfound - 1))];
      if (s1 == s2) continue;

      const Vec3d p0{rx[s0], ry[s0], rz[s0]}, n0{rnx[s0], rny[s0], rnz[s0]};
      const Vec3d p1{rx[s1], ry[s1], rz[s1]}, n1{rnx[s1], rny[s1], rnz[s1]};
      const Vec3d p2{rx[s2], ry[s2], rz[s2]}, n2{rnx[s2], rny[s2], rnz[s2]};

      const PrimitiveType pt = enabled_types[tr % enabled_types.size()];
      CandidatePrimitive cand;
      cand.type = pt;
      bool valid = false;

      if (pt == PrimitiveType::Plane) {
        const Vec3d cr = cross3(p1 - p0, p2 - p0);
        if (norm3(cr) > 1e-6) {
          cand.axis = normalize3(cr);
          cand.center = p0;
          cand.d_plane = -dot3(cand.axis, cand.center);
          if (std::fabs(dot3(cand.axis, n0)) >= cos_thresh &&
              std::fabs(dot3(cand.axis, n1)) >= cos_thresh &&
              std::fabs(dot3(cand.axis, n2)) >= cos_thresh) {
            valid = true;
          }
        }
      } else if (pt == PrimitiveType::Sphere) {
        // Use wider pair from neighborhood for better normal baseline
        const size_t far_i = knn_buf[kfound - 1];
        const Vec3d pf{rx[far_i], ry[far_i], rz[far_i]}, nf{rnx[far_i], rny[far_i], rnz[far_i]};
        Vec3d sc{};
        if (ray_ray_closest_midpoint(p0, n0, pf, nf, sc)) {
          const double r0 = norm3(p0 - sc);
          const double r1 = norm3(pf - sc);
          if (r0 > eps * 2.0 && r0 < bbox_diag * 2.0 && std::fabs(r0 - r1) <= eps * 2.0) {
            cand.center = sc;
            cand.radius = 0.5 * (r0 + r1);
            cand.axis = {0, 0, 1};
            valid = true;
          }
        }
      } else if (pt == PrimitiveType::Cylinder) {
        const size_t far_i = knn_buf[kfound - 1];
        const Vec3d pf{rx[far_i], ry[far_i], rz[far_i]}, nf{rnx[far_i], rny[far_i], rnz[far_i]};
        const Vec3d ax = cross3(n0, nf);
        if (norm3(ax) > 0.1) {
          cand.axis = normalize3(ax);
          const Vec3d p0_p = p0 - cand.axis * dot3(p0, cand.axis);
          const Vec3d pf_p = pf - cand.axis * dot3(pf, cand.axis);
          const Vec3d n0_p = normalize3(n0 - cand.axis * dot3(n0, cand.axis));
          const Vec3d nf_p = normalize3(nf - cand.axis * dot3(nf, cand.axis));
          Vec3d cc{};
          if (ray_ray_closest_midpoint(p0_p, n0_p, pf_p, nf_p, cc)) {
            const double r0 = norm3(p0_p - cc);
            const double r1 = norm3(pf_p - cc);
            if (r0 > eps * 2.0 && r0 < bbox_diag * 2.0 && std::fabs(r0 - r1) <= eps * 2.0) {
              cand.center = cc;
              cand.radius = 0.5 * (r0 + r1);
              valid = true;
            }
          }
        }
      } else if (pt == PrimitiveType::Cone && (tr / enabled_types.size()) % 2 == 1) {
        // H-33: every other cone trial uses the axis of revolution of 6 spread samples; the
        // tangent-plane apex below needs accurate local normals.
        valid = sample_revolution(s0) && cone_from_samples(rev_p, rev_n, kRevSamples, 3.0 * eps, bbox_diag * 5.0, cand);
      } else if (pt == PrimitiveType::Cone) {
        // Intersect 3 tangent planes n_i . x = n_i . p_i to locate apex
        const size_t f1 = knn_buf[kfound / 2];
        const size_t f2 = knn_buf[kfound - 1];
        const Vec3d q1{rx[f1], ry[f1], rz[f1]}, m1{rnx[f1], rny[f1], rnz[f1]};
        const Vec3d q2{rx[f2], ry[f2], rz[f2]}, m2{rnx[f2], rny[f2], rnz[f2]};
        double A[3][3] = {
            {n0.x, n0.y, n0.z},
            {m1.x, m1.y, m1.z},
            {m2.x, m2.y, m2.z}};
        double rhs[3] = {dot3(n0, p0), dot3(m1, q1), dot3(m2, q2)};
        Vec3d apex{};
        if (solve_3x3(A, rhs, apex)) {
          const Vec3d u0 = normalize3(p0 - apex);
          const Vec3d u1 = normalize3(q1 - apex);
          const Vec3d u2 = normalize3(q2 - apex);
          const Vec3d ax = cross3(u1 - u0, u2 - u0);
          if (norm3(ax) > 1e-4) {
            cand.axis = normalize3(ax);
            if (dot3(cand.axis, u0) < 0.0) cand.axis = cand.axis * -1.0;
            const double ca = std::clamp(dot3(cand.axis, u0), 0.05, 0.995);
            const double ha = std::acos(ca);
            if (ha > 0.05 && ha < 1.45 && norm3(p0 - apex) < bbox_diag * 5.0) {
              cand.center = apex;
              cand.half_angle = ha;
              valid = true;
            }
          }
        }
      } else if (pt == PrimitiveType::Torus) {
        // H-33: the axis meets every normal line; the tube is a circle in the meridian plane.
        // (The old guess took the plane through three surface points as perpendicular to the
        // axis, which it is not in general.)
        valid = sample_revolution(s0) && torus_from_samples(rev_p, rev_n, kRevSamples, 3.0 * eps, bbox_diag, cand);
      }

      if (!valid) continue;
      const size_t est = score_candidate(cand);
      // Slight preference bias for higher-order curved primitives over accidental tangent planes
      const size_t weighted = (cand.type == PrimitiveType::Plane) ? est : (est + est / 20);
      if (weighted > best_est_inliers) {
        best_est_inliers = weighted;
        best_cand = cand;
      }
    }

    if (best_est_inliers < min_sup / 2) break;

    // Exact inliers among the remaining points (`raw` = their count), reduced to the largest
    // 2D-bitmap component. With `min_raw`, a set no larger than that skips the bitmap and comes
    // back empty: the caller only wants it if it grew.
    const auto collect_inliers = [&](const CandidatePrimitive& cand, size_t& raw, size_t min_raw) {
      std::vector<size_t> out;
      if (cand.type == PrimitiveType::Plane) {
        std::vector<uint8_t> mask(m, 0u);
        ransac_plane_inliers_soa(
            rx.data(), ry.data(), rz.data(),
            rnx.data(), rny.data(), rnz.data(),
            m,
            static_cast<float>(cand.axis.x), static_cast<float>(cand.axis.y),
            static_cast<float>(cand.axis.z), static_cast<float>(cand.d_plane),
            eps, cos_thresh, mask.data());
        for (size_t i = 0; i < m; ++i) {
          if (mask[i]) out.push_back(rem_orig[i]);
        }
      } else {
        for (size_t i = 0; i < m; ++i) {
          double dist = 0.0;
          Vec3d pn{};
          eval_primitive_dist_normal(cand, {rx[i], ry[i], rz[i]}, dist, pn);
          if (dist <= eps) {
            const double nd = std::fabs(pn.x * rnx[i] + pn.y * rny[i] + pn.z * rnz[i]);
            if (nd >= cos_thresh) out.push_back(rem_orig[i]);
          }
        }
      }
      raw = out.size();
      if (raw <= min_raw) return std::vector<size_t>{};
      if (params.bitmap_epsilon > 0.0f && out.size() >= min_sup) {
        out = filter_bitmap_largest_component(cand, out, w, params.bitmap_epsilon);
      }
      return out;
    };

    size_t raw_count = 0;
    std::vector<size_t> exact_inliers_orig = collect_inliers(best_cand, raw_count, 0);
    (void)raw_count;
    if (cancelled()) return res;
    if (exact_inliers_orig.size() < min_sup) break;

    // Refine primitive geometry on connected inliers
    refine_primitive(best_cand, exact_inliers_orig, w);

    // H-33: a candidate comes from a few samples, so its first inlier set can be a fraction of the
    // shape (a slightly tilted plane or cylinder axis keeps only a band within epsilon; the rest
    // later became a second, duplicate primitive). Re-collect with the refined shape and refit
    // while the set grows. (A first set that was already whole costs one pass without the bitmap.)
    for (int round = 0; round < 6; ++round) {
      if (cancelled()) return res;
      size_t grown_raw = 0;
      // Skip only when the raw set is no larger than the current (post-bitmap) set: the bitmap can
      // only shrink it, so it cannot have grown. The previous raw count included stray components
      // the refit may have dropped (review F-02).
      std::vector<size_t> grown = collect_inliers(best_cand, grown_raw, exact_inliers_orig.size());
      if (grown.size() <= exact_inliers_orig.size()) break;
      exact_inliers_orig = std::move(grown);
      refine_primitive(best_cand, exact_inliers_orig, w);
    }

    // Compute final RMS & axial extents
    double sum_d2 = 0.0;
    double ext_min = std::numeric_limits<double>::infinity();
    double ext_max = -std::numeric_limits<double>::infinity();
    const int32_t pid = static_cast<int32_t>(res.primitives.size());
    std::vector<uint8_t> taken(n, 0u);

    for (size_t oi : exact_inliers_orig) {
      double dist = 0.0;
      Vec3d pn{};
      eval_primitive_dist_normal(best_cand, {w.x[oi], w.y[oi], w.z[oi]}, dist, pn);
      sum_d2 += dist * dist;
      const double proj_h = dot3(Vec3d{w.x[oi], w.y[oi], w.z[oi]} - best_cand.center, best_cand.axis);
      ext_min = std::min(ext_min, proj_h);
      ext_max = std::max(ext_max, proj_h);
      point_prim_id[oi] = pid;
      point_prim_dist[oi] = static_cast<float>(dist);
      taken[oi] = 1u;
    }

    DetectedPrimitive dp;
    dp.type = best_cand.type;
    const char* tname = "Plane";
    if (dp.type == PrimitiveType::Sphere) tname = "Sphere";
    else if (dp.type == PrimitiveType::Cylinder) tname = "Cylinder";
    else if (dp.type == PrimitiveType::Cone) tname = "Cone";
    else if (dp.type == PrimitiveType::Torus) tname = "Torus";
    dp.name = std::string(tname) + "_" + std::to_string(pid + 1);
    dp.inlier_count = exact_inliers_orig.size();
    dp.rms_error = static_cast<float>(std::sqrt(sum_d2 / static_cast<double>(exact_inliers_orig.size())));
    dp.center = {best_cand.center.x, best_cand.center.y, best_cand.center.z};
    dp.axis = {best_cand.axis.x, best_cand.axis.y, best_cand.axis.z};
    dp.radius = best_cand.radius;
    dp.minor_radius = best_cand.minor_r;
    dp.half_angle_deg = best_cand.half_angle * 180.0 / kPi;
    dp.extent_min = std::isfinite(ext_min) ? ext_min : 0.0;
    dp.extent_max = std::isfinite(ext_max) ? ext_max : 1.0;
    dp.color = palette_color(static_cast<size_t>(pid));

    if (params.spawn_primitive_meshes) {
      res.primitive_meshes.push_back(build_primitive_mesh(dp, exact_inliers_orig, w));
    }
    if (params.split_point_subsets) {
      res.subset_clouds.push_back(extract_subset_simple(w, exact_inliers_orig, cloud.name + "_" + dp.name));
    }
    res.primitives.push_back(std::move(dp));

    // Remove assigned points from rem_orig
    std::vector<size_t> next_rem;
    next_rem.reserve(rem_orig.size() - exact_inliers_orig.size());
    for (size_t oi : rem_orig) {
      if (!taken[oi]) next_rem.push_back(oi);
    }
    rem_orig.swap(next_rem);
    rebuild_remaining_soa();
  }

  if (cancelled()) return res;
  report_progress(progress, 0.9f, "RANSAC: Labelling points...");
  // Build labeled output cloud with PrimitiveID, PrimitiveDist & color coding
  res.labeled_cloud = working;
  res.labeled_cloud.name = cloud.name + "_RANSAC";
  res.labeled_cloud.enable_rgb_uninitialized(n);
  res.labeled_cloud.replace_scalar_field("PrimitiveID", n);
  res.labeled_cloud.replace_scalar_field("PrimitiveDist", n);
  auto& sf_id = *res.labeled_cloud.find_scalar_field("PrimitiveID");
  auto& sf_dist = *res.labeled_cloud.find_scalar_field("PrimitiveDist");

  size_t assigned = 0;
  for (size_t i = 0; i < n; ++i) {
    sf_id.values[i] = static_cast<float>(point_prim_id[i]);
    sf_dist.values[i] = point_prim_dist[i];
    if (point_prim_id[i] >= 0) {
      ++assigned;
      const auto col = res.primitives[static_cast<size_t>(point_prim_id[i])].color;
      res.labeled_cloud.r[i] = col[0];
      res.labeled_cloud.g[i] = col[1];
      res.labeled_cloud.b[i] = col[2];
    } else {
      res.labeled_cloud.r[i] = 90;
      res.labeled_cloud.g[i] = 96;
      res.labeled_cloud.b[i] = 108;
    }
  }
  sf_id.recompute_stats();
  sf_dist.recompute_stats();
  res.labeled_cloud.recompute_bounds();

  res.assigned_points = assigned;
  res.unassigned_points = n - assigned;
  if (cancelled()) return res;
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

// =============================================================================
// 7.7a 3D Facets Extraction (KD-Tree Planar Subdivision + Coplanar Merge + Dip/DipDir)
// =============================================================================

namespace {

struct ElementaryPatch {
  std::vector<size_t> pts;
  Vec3d centroid;
  Vec3d normal;
  float rms = 0.0f;
  AABB3f bounds;
};

void fit_patch_plane(const PointCloud& c, const std::vector<size_t>& pts, Vec3d& out_mean, Vec3d& out_nrm, float& out_rms) {
  const size_t m = pts.size();
  out_mean = {};
  for (size_t i : pts) {
    out_mean.x += c.x[i]; out_mean.y += c.y[i]; out_mean.z += c.z[i];
  }
  out_mean = out_mean * (1.0 / static_cast<double>(m));

  double c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
  for (size_t i : pts) {
    const double dx = c.x[i] - out_mean.x, dy = c.y[i] - out_mean.y, dz = c.z[i] - out_mean.z;
    c00 += dx * dx; c01 += dx * dy; c02 += dx * dz;
    c11 += dy * dy; c12 += dy * dz; c22 += dz * dz;
  }
  const float fc00 = static_cast<float>(c00 / m), fc01 = static_cast<float>(c01 / m), fc02 = static_cast<float>(c02 / m);
  const float fc11 = static_cast<float>(c11 / m), fc12 = static_cast<float>(c12 / m), fc22 = static_cast<float>(c22 / m);
  float l0 = 0, l1 = 0, l2 = 0, nx = 0, ny = 0, nz = 1;
  solve_sym3x3_eigen_batch_soa(&fc00, &fc01, &fc02, &fc11, &fc12, &fc22, 1, &l0, &l1, &l2, &nx, &ny, &nz);
  out_nrm = normalize3({nx, ny, nz});
  if (out_nrm.z < 0.0) out_nrm = out_nrm * -1.0;

  double sum2 = 0.0;
  for (size_t i : pts) {
    const double d = (c.x[i] - out_mean.x) * out_nrm.x +
                     (c.y[i] - out_mean.y) * out_nrm.y +
                     (c.z[i] - out_mean.z) * out_nrm.z;
    sum2 += d * d;
  }
  out_rms = static_cast<float>(std::sqrt(sum2 / static_cast<double>(m)));
}

void kd_subdivide_facets(
    const PointCloud& c,
    std::vector<size_t>&& pts,
    const FacetsParams& params,
    int depth,
    std::vector<ElementaryPatch>& out_patches,
    const CancellationToken* cancel) {
  if (pts.size() < std::max<size_t>(6, params.min_points / 4)) return;
  // Every level touches each point a few times; polling per node (depth <= 12) is cheap.
  if (cancel && cancel->is_cancelled()) return;

  AABB3f b;
  for (size_t i : pts) b.expand(c.x[i], c.y[i], c.z[i]);
  const float sx = b.max_x - b.min_x;
  const float sy = b.max_y - b.min_y;
  const float sz = b.max_z - b.min_z;
  const float max_s = std::max({sx, sy, sz});

  Vec3d mean{}, nrm{};
  float rms = 0.0f;
  fit_patch_plane(c, pts, mean, nrm, rms);

  if ((rms <= params.max_distance && (params.max_edge_length <= 0.0f || max_s <= params.max_edge_length)) ||
      depth >= 12 || pts.size() < params.min_points) {
    if (rms <= params.max_distance * 1.5f) {
      out_patches.push_back({std::move(pts), mean, nrm, rms, b});
    }
    return;
  }

  // Split along longest bounding box axis at median
  const int split_axis = (sx >= sy && sx >= sz) ? 0 : ((sy >= sz) ? 1 : 2);
  const float* coord = (split_axis == 0) ? c.x.data() : ((split_axis == 1) ? c.y.data() : c.z.data());
  const size_t mid = pts.size() / 2;
  std::nth_element(pts.begin(), pts.begin() + mid, pts.end(), [&](size_t a, size_t b_i) {
    return coord[a] < coord[b_i];
  });

  std::vector<size_t> left(pts.begin(), pts.begin() + mid);
  std::vector<size_t> right(pts.begin() + mid, pts.end());
  kd_subdivide_facets(c, std::move(left), params, depth + 1, out_patches, cancel);
  kd_subdivide_facets(c, std::move(right), params, depth + 1, out_patches, cancel);
}

} // namespace

FacetsResult extract_facets(
    const PointCloud& cloud,
    const FacetsParams& params,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  FacetsResult res;

  const size_t n = cloud.size();
  if (n < 6) {
    res.error = "3D Facets requires at least 6 points";
    return res;
  }

  if (progress) progress->report(0.15f, "Facets: KD-tree planar subdivision...");
  std::vector<size_t> all_idx(n);
  std::iota(all_idx.begin(), all_idx.end(), 0u);

  std::vector<ElementaryPatch> patches;
  const auto cancelled = [&]() {
    if (!cancel || !cancel->is_cancelled()) return false;
    res = FacetsResult{};
    res.cancelled = true;
    res.error = "Facets cancelled";
    return true;
  };
  kd_subdivide_facets(cloud, std::move(all_idx), params, 0, patches, cancel);
  if (cancelled()) return res;

  // Merge adjacent coplanar patches (normal angle <= max_angle_deg & centroid-to-plane <= max_distance & touching AABBs)
  const double cos_ang = std::cos(std::clamp(params.max_angle_deg, 1.0f, 89.0f) * kPi / 180.0);
  const float pad = std::max(params.max_distance * 4.0f, 0.25f);
  const size_t np = patches.size();
  std::vector<uint8_t> merged(np, 0u);

  // The merge is O(patches^2) per grow round and refits the plane per merge: poll every patch
  // test round and report per seed patch.
  StageProgress merge(progress, "Facets: Merging coplanar adjacent patches...", np, 0.5f, 0.85f);
  merge.begin();
  std::vector<ElementaryPatch> merged_facets;
  for (size_t i = 0; i < np; ++i) {
    if (cancelled()) return res;
    merge.set(i);
    if (merged[i]) continue;
    merged[i] = 1u;
    ElementaryPatch cur = patches[i];

    // Region-grow across elementary patches
    bool grew = true;
    while (grew) {
      grew = false;
      if (cancelled()) return res;
      for (size_t j = 0; j < np; ++j) {
        if (merged[j]) continue;
        // Fast AABB proximity test
        if (patches[j].bounds.max_x + pad < cur.bounds.min_x || cur.bounds.max_x + pad < patches[j].bounds.min_x ||
            patches[j].bounds.max_y + pad < cur.bounds.min_y || cur.bounds.max_y + pad < patches[j].bounds.min_y ||
            patches[j].bounds.max_z + pad < cur.bounds.min_z || cur.bounds.max_z + pad < patches[j].bounds.min_z) {
          continue;
        }
        if (std::fabs(dot3(cur.normal, patches[j].normal)) < cos_ang) continue;
        const double pdist = std::fabs(dot3(patches[j].centroid - cur.centroid, cur.normal));
        if (pdist > params.max_distance * 2.0) continue;

        merged[j] = 1u;
        cur.pts.insert(cur.pts.end(), patches[j].pts.begin(), patches[j].pts.end());
        cur.bounds.merge(patches[j].bounds);
        fit_patch_plane(cloud, cur.pts, cur.centroid, cur.normal, cur.rms);
        grew = true;
      }
    }

    if (cur.pts.size() >= params.min_points) {
      merged_facets.push_back(std::move(cur));
    }
  }

  merge.finish();
  if (cancelled()) return res;

  // Sort facets largest-first
  std::sort(merged_facets.begin(), merged_facets.end(), [](const auto& a, const auto& b) {
    return a.pts.size() > b.pts.size();
  });

  res.labeled_cloud = cloud;
  res.labeled_cloud.name = cloud.name + "_Facets";
  res.labeled_cloud.enable_rgb_uninitialized(n);
  res.labeled_cloud.replace_scalar_field("FacetID", n);
  res.labeled_cloud.replace_scalar_field("Dip_Deg", n);
  res.labeled_cloud.replace_scalar_field("DipDir_Deg", n);
  auto& sf_fid = *res.labeled_cloud.find_scalar_field("FacetID");
  auto& sf_dip = *res.labeled_cloud.find_scalar_field("Dip_Deg");
  auto& sf_dir = *res.labeled_cloud.find_scalar_field("DipDir_Deg");
  for (size_t i = 0; i < n; ++i) {
    sf_fid.values[i] = -1.0f;
    sf_dip.values[i] = 0.0f;
    sf_dir.values[i] = 0.0f;
    res.labeled_cloud.r[i] = 85;
    res.labeled_cloud.g[i] = 90;
    res.labeled_cloud.b[i] = 100;
  }

  std::vector<float> fvx, fvy, fvz;
  std::vector<uint8_t> fvr, fvg, fvb;
  std::vector<uint32_t> fidx;

  std::ostringstream csv;
  csv << std::fixed << std::setprecision(4);
  csv << "facet_id,point_count,dip_deg,dip_dir_deg,area_" << params.unit << "2,rms_" << params.unit << ",cx,cy,cz,nx,ny,nz\n";

  for (size_t fi = 0; fi < merged_facets.size(); ++fi) {
    const auto& mf = merged_facets[fi];
    // Upward normal (nz >= 0) -> Dip = acos(nz), DipDirection = atan2(nx, ny) wrapped [0, 360)
    Vec3d nrm = mf.normal;
    if (nrm.z < 0.0) nrm = nrm * -1.0;
    const double dip = std::acos(std::clamp(nrm.z, 0.0, 1.0)) * 180.0 / kPi;
    double dip_dir = std::atan2(nrm.x, nrm.y) * 180.0 / kPi;
    if (dip_dir < 0.0) dip_dir += 360.0;

    // Project onto facet plane -> 2D convex hull polygon -> exact area & fan triangulation
    Vec3d u, v;
    make_ortho_basis(nrm, u, v);
    std::vector<std::array<double, 2>> uv_pts;
    uv_pts.reserve(mf.pts.size());
    for (size_t pi : mf.pts) {
      const Vec3d rel{cloud.x[pi] - mf.centroid.x, cloud.y[pi] - mf.centroid.y, cloud.z[pi] - mf.centroid.z};
      uv_pts.push_back({dot3(rel, u), dot3(rel, v)});
    }
    const auto hull = convex_hull_2d(std::move(uv_pts));
    double area = 0.0;
    for (size_t k = 0; k < hull.size(); ++k) {
      const auto& p0 = hull[k];
      const auto& p1 = hull[(k + 1) % hull.size()];
      area += (p0[0] * p1[1] - p1[0] * p0[1]);
    }
    area = 0.5 * std::fabs(area);

    // Color by dip direction HSV / palette
    const auto col = palette_color(fi);

    FacetInfo info;
    info.id = static_cast<uint32_t>(fi + 1);
    info.point_count = mf.pts.size();
    info.centroid = {mf.centroid.x, mf.centroid.y, mf.centroid.z};
    info.normal = {nrm.x, nrm.y, nrm.z};
    info.dip_deg = dip;
    info.dip_dir_deg = dip_dir;
    info.area = area;
    info.rms = mf.rms;
    info.color = col;

    for (size_t pi : mf.pts) {
      sf_fid.values[pi] = static_cast<float>(info.id);
      sf_dip.values[pi] = static_cast<float>(dip);
      sf_dir.values[pi] = static_cast<float>(dip_dir);
      res.labeled_cloud.r[pi] = col[0];
      res.labeled_cloud.g[pi] = col[1];
      res.labeled_cloud.b[pi] = col[2];
    }

    if (params.generate_mesh && hull.size() >= 3) {
      const uint32_t base_v = static_cast<uint32_t>(fvx.size());
      for (const auto& hp : hull) {
        const Vec3d wp = mf.centroid + u * hp[0] + v * hp[1];
        fvx.push_back(static_cast<float>(wp.x));
        fvy.push_back(static_cast<float>(wp.y));
        fvz.push_back(static_cast<float>(wp.z));
        fvr.push_back(col[0]);
        fvg.push_back(col[1]);
        fvb.push_back(col[2]);
      }
      for (size_t k = 1; k + 1 < hull.size(); ++k) {
        fidx.push_back(base_v);
        fidx.push_back(base_v + static_cast<uint32_t>(k));
        fidx.push_back(base_v + static_cast<uint32_t>(k + 1));
      }
    }

    csv << info.id << ',' << info.point_count << ',' << dip << ',' << dip_dir << ','
        << area << ',' << mf.rms << ','
        << (mf.centroid.x + cloud.global_shift[0]) << ','
        << (mf.centroid.y + cloud.global_shift[1]) << ','
        << (mf.centroid.z + cloud.global_shift[2]) << ','
        << nrm.x << ',' << nrm.y << ',' << nrm.z << '\n';

    res.facets.push_back(std::move(info));
  }

  sf_fid.recompute_stats();
  sf_dip.recompute_stats();
  sf_dir.recompute_stats();
  res.labeled_cloud.recompute_bounds();
  res.csv_report = csv.str();

  if (params.generate_mesh && !fidx.empty()) {
    TriangleMesh fm;
    fm.name = cloud.name + "_FacetsMesh";
    fm.global_shift = cloud.global_shift;
    const size_t nv = fvx.size();
    fm.resize_vertices(nv);
    fm.enable_rgb(nv);
    for (size_t i = 0; i < nv; ++i) {
      fm.vx[i] = fvx[i]; fm.vy[i] = fvy[i]; fm.vz[i] = fvz[i];
      fm.vr[i] = fvr[i]; fm.vg[i] = fvg[i]; fm.vb[i] = fvb[i];
    }
    fm.indices = std::move(fidx);
    fm.recompute_bounds();
    fm.compute_normals_and_pseudonormals();
    res.facets_mesh = std::move(fm);
    res.has_mesh = true;
  }

  if (cancelled()) return res;
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

// =============================================================================
// 7.7b Virtual Broom (Corridor/Axis Sweeping Surface Cleaner)
// =============================================================================

VirtualBroomResult run_virtual_broom(
    const PointCloud& cloud,
    const VirtualBroomParams& params,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  VirtualBroomResult res;

  const size_t n = cloud.size();
  if (n < 3) {
    res.error = "Virtual Broom requires at least 3 points";
    return res;
  }

  AABB3f b = cloud.bounds;
  if (!b.valid) b = compute_bounds_soa(cloud.x.data(), cloud.y.data(), cloud.z.data(), n);

  // Build sweep segments (either from user polyline or auto-axis sweep)
  std::vector<std::pair<Vec3d, Vec3d>> segments;
  if (params.path_points.size() >= 2) {
    for (size_t i = 0; i + 1 < params.path_points.size(); ++i) {
      segments.push_back({
          {params.path_points[i][0], params.path_points[i][1], params.path_points[i][2]},
          {params.path_points[i + 1][0], params.path_points[i + 1][1], params.path_points[i + 1][2]}});
    }
  } else {
    const double mid_x = 0.5 * (b.min_x + b.max_x);
    const double mid_y = 0.5 * (b.min_y + b.max_y);
    const double mid_z = 0.5 * (b.min_z + b.max_z);
    if (params.auto_axis_x) {
      segments.push_back({{b.min_x, mid_y, mid_z}, {b.max_x, mid_y, mid_z}});
    } else {
      segments.push_back({{mid_x, b.min_y, mid_z}, {mid_x, b.max_y, mid_z}});
    }
  }

  const double half_w = std::max<double>(params.broom_width, 0.1);
  const double step_len = std::max<double>(params.step_length, 0.2);
  const double above_t = std::max<double>(params.above_thickness, 1e-4);
  const double below_t = std::max<double>(params.below_thickness, 1e-4);

  std::vector<uint8_t> is_clean(n, 0u);
  std::vector<float> best_dist(n, std::numeric_limits<float>::infinity());
  size_t total_windows = 0;
  std::mt19937 rng(1337u);

  const auto is_cancelled = [cancel]() noexcept { return cancel && cancel->is_cancelled(); };
  const auto cancelled_result = []() {
    VirtualBroomResult r;
    r.cancelled = true;
    r.error = "Virtual Broom cancelled";
    return r;
  };
  const float seg_span = 0.75f / static_cast<float>(std::max<size_t>(segments.size(), 1));
  for (size_t si = 0; si < segments.size(); ++si) {
    const auto& [p0, p1] = segments[si];
    const Vec3d dir_xy{p1.x - p0.x, p1.y - p0.y, 0.0};
    const double seg_len = norm3(dir_xy);
    if (seg_len < 1e-6) continue;
    const Vec3d fwd = dir_xy * (1.0 / seg_len);
    const Vec3d lat{-fwd.y, fwd.x, 0.0};

    const size_t n_win = std::max<size_t>(1, static_cast<size_t>(std::ceil(seg_len / step_len)));
    // Partition points into longitudinal broom windows along this segment
    std::vector<std::vector<size_t>> win_pts(n_win);
    for (size_t i = 0; i < n; ++i) {
      if ((i & 0x3FFFFu) == 0 && is_cancelled()) return cancelled_result();
      const double dx = cloud.x[i] - p0.x;
      const double dy = cloud.y[i] - p0.y;
      const double along = dx * fwd.x + dy * fwd.y;
      const double across = std::fabs(dx * lat.x + dy * lat.y);
      if (along < -step_len * 0.25 || along > seg_len + step_len * 0.25 || across > half_w) continue;
      const size_t wi = std::min(n_win - 1, static_cast<size_t>(std::max(0.0, along / step_len)));
      win_pts[wi].push_back(i);
    }

    StageProgress windows(progress, "Virtual Broom: Fitting local surface windows...", n_win,
                          seg_span * static_cast<float>(si), seg_span * static_cast<float>(si + 1));
    windows.begin();
    for (size_t wi = 0; wi < n_win; ++wi) {
      if (is_cancelled()) return cancelled_result();
      windows.set(wi);
      const auto& pts = win_pts[wi];
      if (pts.size() < 3) continue;
      ++total_windows;

      // Robust RANSAC local plane fit inside broom window (favors dominant flat road/floor surface)
      Vec3d best_n{0.0, 0.0, 1.0};
      Vec3d best_c{cloud.x[pts[0]], cloud.y[pts[0]], cloud.z[pts[0]]};
      size_t best_inliers = 0;
      const size_t m = pts.size();
      const size_t eval_step = std::max<size_t>(1, m / 1000);
      std::uniform_int_distribution<size_t> di(0, m - 1);

      for (int tr = 0; tr < 40; ++tr) {
        const size_t a = pts[di(rng)], b_i = pts[di(rng)], c_i = pts[di(rng)];
        const Vec3d pa{cloud.x[a], cloud.y[a], cloud.z[a]};
        const Vec3d pb{cloud.x[b_i], cloud.y[b_i], cloud.z[b_i]};
        const Vec3d pc{cloud.x[c_i], cloud.y[c_i], cloud.z[c_i]};
        const Vec3d cr = cross3(pb - pa, pc - pa);
        if (norm3(cr) < 1e-6) continue;
        Vec3d nrm = normalize3(cr);
        if (nrm.z < 0.0) nrm = nrm * -1.0;

        size_t cnt = 0;
        for (size_t k = 0; k < m; k += eval_step) {
          const size_t pi = pts[k];
          const double sd = (cloud.x[pi] - pa.x) * nrm.x +
                            (cloud.y[pi] - pa.y) * nrm.y +
                            (cloud.z[pi] - pa.z) * nrm.z;
          if (sd >= -below_t && sd <= above_t) ++cnt;
        }
        if (cnt > best_inliers) {
          best_inliers = cnt;
          best_n = nrm;
          best_c = pa;
        }
      }

      // Refine plane on inliers via PCA
      std::vector<size_t> inl;
      inl.reserve(m);
      for (size_t pi : pts) {
        const double sd = (cloud.x[pi] - best_c.x) * best_n.x +
                          (cloud.y[pi] - best_c.y) * best_n.y +
                          (cloud.z[pi] - best_c.z) * best_n.z;
        if (sd >= -below_t && sd <= above_t) inl.push_back(pi);
      }
      if (inl.size() >= 3) {
        float dummy_rms = 0.0f;
        fit_patch_plane(cloud, inl, best_c, best_n, dummy_rms);
      }

      for (size_t pi : pts) {
        const double sd = (cloud.x[pi] - best_c.x) * best_n.x +
                          (cloud.y[pi] - best_c.y) * best_n.y +
                          (cloud.z[pi] - best_c.z) * best_n.z;
        if (std::fabs(sd) < std::fabs(best_dist[pi])) {
          best_dist[pi] = static_cast<float>(sd);
        }
        if (sd >= -below_t && sd <= above_t) {
          is_clean[pi] = 1u;
        }
      }
    }
  }
  if (is_cancelled()) return cancelled_result();
  if (progress) progress->report(0.75f, "Virtual Broom: Separating clean surface & clutter...");

  std::vector<size_t> clean_idx, rem_idx;
  clean_idx.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (is_clean[i]) clean_idx.push_back(i);
    else rem_idx.push_back(i);
  }

  res.clean_cloud = extract_subset_simple(cloud, clean_idx, cloud.name + "_BroomClean");
  if (is_cancelled()) return cancelled_result();
  if (progress) progress->report(0.87f, "Virtual Broom: Separating clean surface & clutter...");
  res.removed_cloud = extract_subset_simple(cloud, rem_idx, cloud.name + "_BroomClutter");
  if (is_cancelled()) return cancelled_result();

  auto& sf_c = res.clean_cloud.replace_scalar_field("BroomDist", clean_idx.size());
  for (size_t i = 0; i < clean_idx.size(); ++i) {
    const float d = best_dist[clean_idx[i]];
    sf_c.values[i] = std::isfinite(d) ? d : 0.0f;
  }
  sf_c.recompute_stats();

  auto& sf_r = res.removed_cloud.replace_scalar_field("BroomDist", rem_idx.size());
  for (size_t i = 0; i < rem_idx.size(); ++i) {
    const float d = best_dist[rem_idx[i]];
    sf_r.values[i] = std::isfinite(d) ? d : 0.0f;
  }
  sf_r.recompute_stats();

  res.clean_count = clean_idx.size();
  res.removed_count = rem_idx.size();
  res.windows_swept = total_windows;
  if (is_cancelled()) return cancelled_result();
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

// =============================================================================
// 7.7c Label Connected Surfaces (Proximity + Normal Similarity + Optional Color)
// =============================================================================

LabelConnectedSurfacesResult label_connected_surfaces(
    const PointCloud& cloud,
    const LabelConnectedSurfacesParams& params,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  LabelConnectedSurfacesResult res;

  const size_t n = cloud.size();
  if (n == 0) {
    res.error = "Label Connected Surfaces requires a non-empty cloud";
    return res;
  }

  const auto cancelled = [&]() {
    if (!cancel || !cancel->is_cancelled()) return false;
    res = LabelConnectedSurfacesResult{};
    res.cancelled = true;
    res.error = "Label Connected Surfaces cancelled";
    return true;
  };

  // `working` shares the source columns (ADR-0002); reads go through the const view `w` so
  // they never detach x/y/z. Only the normals estimate writes (new nx/ny/nz columns).
  PointCloud working = cloud;
  const PointCloud& w = working;
  if (!working.has_normals()) {
    NormalEstimationOptions np;
    np.model = NormalModel::Plane;
    np.use_knn = true;
    np.k_neighbors = 12;
    np.orient = NormalOrientMode::None;
    ProgressReporter normals_progress = sub_progress(progress, 0.0f, 0.3f);
    const NormalEstimationResult nr = estimate_normals(working, np, cancel, &normals_progress);
    if (cancelled()) return res;
    if (!nr.ok) {
      res.error = "Label Connected Surfaces: normal estimation failed: " + nr.error;
      return res;
    }
  }

  StageProgress kd_progress(progress, "Connected Surfaces: Building KD-Tree...", n, 0.3f, 0.4f);
  KdTree3f kd;
  kd.build(w.x.data(), w.y.data(), w.z.data(), n, cancel, &kd_progress);
  if (cancelled()) return res;

  const float rad = std::max(params.max_gap, 1e-4f);
  const float cos_n = static_cast<float>(std::cos(std::clamp(params.max_normal_angle_deg, 1.0f, 179.0f) * kPi / 180.0));
  const bool check_color = (params.max_color_diff > 0.0f && w.has_rgb());
  const float color_d2 = params.max_color_diff * params.max_color_diff;

  std::vector<int32_t> label(n, -1);
  std::vector<std::vector<size_t>> raw_groups;
  std::vector<uint32_t> nb_buf;
  nb_buf.reserve(64);
  std::queue<size_t> q;

  // Every point is popped exactly once, so the visited count drives both the cancel poll and
  // progress, even when one surface spans the whole cloud.
  StageProgress grow(progress, "Connected Surfaces: Growing surfaces...", n, 0.4f, 0.85f);
  grow.begin();
  size_t visited = 0;
  for (size_t seed = 0; seed < n; ++seed) {
    if (label[seed] != -1) continue;

    const int32_t gid = static_cast<int32_t>(raw_groups.size());
    std::vector<size_t> comp;
    label[seed] = gid;
    q.push(seed);

    while (!q.empty()) {
      const size_t cur = q.front();
      q.pop();
      comp.push_back(cur);
      if ((++visited & 4095u) == 0) {
        if (cancelled()) return res;
        grow.set(visited);
      }

      nb_buf.clear();
      kd.radius_search(w.x[cur], w.y[cur], w.z[cur], rad, nb_buf);
      const float cnx = w.nx[cur], cny = w.ny[cur], cnz = w.nz[cur];
      for (uint32_t nb : nb_buf) {
        if (label[nb] != -1) continue;
        const float nd = std::fabs(cnx * w.nx[nb] + cny * w.ny[nb] + cnz * w.nz[nb]);
        if (nd < cos_n) continue;
        if (check_color) {
          const float dr = static_cast<float>(w.r[cur]) - static_cast<float>(w.r[nb]);
          const float dg = static_cast<float>(w.g[cur]) - static_cast<float>(w.g[nb]);
          const float db = static_cast<float>(w.b[cur]) - static_cast<float>(w.b[nb]);
          if (dr * dr + dg * dg + db * db > color_d2) continue;
        }
        label[nb] = gid;
        q.push(nb);
      }
    }

    if (comp.size() >= params.min_points) {
      raw_groups.push_back(std::move(comp));
    } else {
      for (size_t idx : comp) label[idx] = -2; // below min_points
    }
  }
  grow.finish();
  if (cancelled()) return res;
  report_progress(progress, 0.85f, "Connected Surfaces: Labelling...");

  // Sort surfaces largest-first
  std::sort(raw_groups.begin(), raw_groups.end(), [](const auto& a, const auto& b) {
    return a.size() > b.size();
  });

  res.labeled_cloud = working;
  res.labeled_cloud.name = cloud.name + "_Surfaces";
  if (params.auto_color) {
    res.labeled_cloud.enable_rgb_uninitialized(n);
    for (size_t i = 0; i < n; ++i) {
      res.labeled_cloud.r[i] = 85;
      res.labeled_cloud.g[i] = 90;
      res.labeled_cloud.b[i] = 100;
    }
  }
  auto& sf_sid = res.labeled_cloud.replace_scalar_field("SurfaceID", n);
  for (size_t i = 0; i < n; ++i) sf_sid.values[i] = -1.0f;

  size_t assigned = 0;
  for (size_t gi = 0; gi < raw_groups.size(); ++gi) {
    if (cancelled()) return res; // groups are sorted largest-first; one atomic load each
    const auto& grp = raw_groups[gi];
    const auto col = palette_color(gi);
    Vec3d cen{}, mnrm{};
    for (size_t pi : grp) {
      cen.x += w.x[pi]; cen.y += w.y[pi]; cen.z += w.z[pi];
      double sgn = (w.nz[pi] >= 0.0f) ? 1.0 : -1.0;
      mnrm.x += w.nx[pi] * sgn; mnrm.y += w.ny[pi] * sgn; mnrm.z += w.nz[pi] * sgn;
      sf_sid.values[pi] = static_cast<float>(gi + 1);
      if (params.auto_color) {
        res.labeled_cloud.r[pi] = col[0];
        res.labeled_cloud.g[pi] = col[1];
        res.labeled_cloud.b[pi] = col[2];
      }
    }
    cen = cen * (1.0 / static_cast<double>(grp.size()));
    mnrm = normalize3(mnrm);
    assigned += grp.size();

    SurfaceLabelInfo info;
    info.id = static_cast<uint32_t>(gi + 1);
    info.point_count = grp.size();
    info.centroid = {cen.x, cen.y, cen.z};
    info.mean_normal = {mnrm.x, mnrm.y, mnrm.z};
    info.color = col;
    res.surfaces.push_back(std::move(info));

    if (params.split_clouds && res.split_clouds.size() < params.max_split_clouds) {
      res.split_clouds.push_back(extract_subset_simple(w, grp, cloud.name + "_Surface_" + std::to_string(gi + 1)));
    }
  }

  sf_sid.recompute_stats();
  res.labeled_cloud.recompute_bounds();
  res.assigned_points = assigned;
  if (cancelled()) return res;
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

} // namespace cnori
