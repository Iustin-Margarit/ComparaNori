#include "cnori/registration.hpp"

#include "cnori/kdtree.hpp"
#include "cnori/processing.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <unordered_map>

namespace cnori {
namespace {

constexpr double kPi = 3.14159265358979323846;

inline std::array<double, 16> mat4_identity() noexcept {
  return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
}

inline std::array<double, 16> mat4_mul(
    const std::array<double, 16>& A,
    const std::array<double, 16>& B) noexcept {
  std::array<double, 16> C{};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      double s = 0.0;
      for (int k = 0; k < 4; ++k) {
        s += A[r * 4 + k] * B[k * 4 + c];
      }
      C[r * 4 + c] = s;
    }
  }
  return C;
}

inline std::array<double, 3> mat4_transform_point(
    const std::array<double, 16>& M, double x, double y, double z) noexcept {
  return {
      M[0] * x + M[1] * y + M[2] * z + M[3],
      M[4] * x + M[5] * y + M[6] * z + M[7],
      M[8] * x + M[9] * y + M[10] * z + M[11]};
}

/// Jacobi symmetric 4x4 eigensolver — returns eigenvector corresponding to the MAXIMUM eigenvalue.
/// Exact double precision for Horn's unit quaternion matrix N.
std::array<double, 4> max_eigenvector_sym4(double A[4][4]) noexcept {
  double V[4][4] = {
      {1, 0, 0, 0},
      {0, 1, 0, 0},
      {0, 0, 1, 0},
      {0, 0, 0, 1}};

  for (int iter = 0; iter < 60; ++iter) {
    int p = 0, q = 1;
    double max_off = std::abs(A[0][1]);
    for (int i = 0; i < 4; ++i) {
      for (int j = i + 1; j < 4; ++j) {
        const double v = std::abs(A[i][j]);
        if (v > max_off) {
          max_off = v;
          p = i;
          q = j;
        }
      }
    }
    if (max_off < 1e-15) break;

    const double app = A[p][p];
    const double aqq = A[q][q];
    const double apq = A[p][q];
    const double tau = (aqq - app) / (2.0 * apq);
    const double t = (tau >= 0.0)
                         ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                         : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
    const double c = 1.0 / std::sqrt(1.0 + t * t);
    const double s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = 0.0;
    A[q][p] = 0.0;

    for (int r = 0; r < 4; ++r) {
      if (r == p || r == q) continue;
      const double arp = A[r][p];
      const double arq = A[r][q];
      A[r][p] = A[p][r] = c * arp - s * arq;
      A[r][q] = A[q][r] = s * arp + c * arq;
    }
    for (int r = 0; r < 4; ++r) {
      const double vrp = V[r][p];
      const double vrq = V[r][q];
      V[r][p] = c * vrp - s * vrq;
      V[r][q] = s * vrp + c * vrq;
    }
  }

  int best = 0;
  for (int i = 1; i < 4; ++i) {
    if (A[i][i] > A[best][best]) best = i;
  }
  std::array<double, 4> q = {V[0][best], V[1][best], V[2][best], V[3][best]};
  const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (n > 1e-18) {
    for (double& v : q) v /= n;
  } else {
    q = {1.0, 0.0, 0.0, 0.0};
  }
  return q;
}

void quat_to_rot3(const std::array<double, 4>& q, double R[3][3]) noexcept {
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  R[0][0] = 1.0 - 2.0 * (y * y + z * z);
  R[0][1] = 2.0 * (x * y - z * w);
  R[0][2] = 2.0 * (x * z + y * w);
  R[1][0] = 2.0 * (x * y + z * w);
  R[1][1] = 1.0 - 2.0 * (x * x + z * z);
  R[1][2] = 2.0 * (y * z - x * w);
  R[2][0] = 2.0 * (x * z - y * w);
  R[2][1] = 2.0 * (y * z + x * w);
  R[2][2] = 1.0 - 2.0 * (x * x + y * y);
}

void rodrigues_to_rot3(double rx, double ry, double rz, double R[3][3]) noexcept {
  const double theta = std::sqrt(rx * rx + ry * ry + rz * rz);
  if (theta < 1e-12) {
    R[0][0] = 1.0; R[0][1] = -rz; R[0][2] = ry;
    R[1][0] = rz;  R[1][1] = 1.0; R[1][2] = -rx;
    R[2][0] = -ry; R[2][1] = rx;  R[2][2] = 1.0;
    return;
  }
  const double kx = rx / theta, ky = ry / theta, kz = rz / theta;
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  const double ic = 1.0 - c;
  R[0][0] = c + kx * kx * ic;
  R[0][1] = kx * ky * ic - kz * s;
  R[0][2] = kx * kz * ic + ky * s;
  R[1][0] = ky * kx * ic + kz * s;
  R[1][1] = c + ky * ky * ic;
  R[1][2] = ky * kz * ic - kx * s;
  R[2][0] = kz * kx * ic - ky * s;
  R[2][1] = kz * ky * ic + kx * s;
  R[2][2] = c + kz * kz * ic;
}

/// Weighted Horn / Umeyama / Constrained Rigid+Scale solver mapping `src` -> `dst`.
bool solve_weighted_transform(
    const std::vector<std::array<double, 3>>& dst,
    const std::vector<std::array<double, 3>>& src,
    const std::vector<double>& weights,
    const AlignConstraints& c,
    std::array<double, 16>& out_mat,
    double& out_scale) noexcept {
  const size_t n = std::min(dst.size(), src.size());
  if (n == 0) return false;

  double w_sum = 0.0;
  double cx_d = 0.0, cy_d = 0.0, cz_d = 0.0;
  double cx_s = 0.0, cy_s = 0.0, cz_s = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double w = (i < weights.size()) ? weights[i] : 1.0;
    if (w <= 0.0) continue;
    w_sum += w;
    cx_d += w * dst[i][0]; cy_d += w * dst[i][1]; cz_d += w * dst[i][2];
    cx_s += w * src[i][0]; cy_s += w * src[i][1]; cz_s += w * src[i][2];
  }
  if (w_sum <= 1e-18) return false;
  cx_d /= w_sum; cy_d /= w_sum; cz_d /= w_sum;
  cx_s /= w_sum; cy_s /= w_sum; cz_s /= w_sum;

  // If all translations are free we can center at centroids directly;
  // if any translation axis is locked, keep the origin fixed along locked axes via 3 alternating passes.
  const bool any_t_locked = !(c.translate_x && c.translate_y && c.translate_z);
  double t[3] = {0.0, 0.0, 0.0};
  double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  double scale = 1.0;

  const int passes = any_t_locked ? 4 : 1;
  for (int pass = 0; pass < passes; ++pass) {
    double S[3][3] = {{0}};
    double src_norm2 = 0.0;
    double dst_dot_rsrc = 0.0;

    for (size_t i = 0; i < n; ++i) {
      const double w = (i < weights.size()) ? weights[i] : 1.0;
      if (w <= 0.0) continue;
      const double sx = any_t_locked ? src[i][0] : (src[i][0] - cx_s);
      const double sy = any_t_locked ? src[i][1] : (src[i][1] - cy_s);
      const double sz = any_t_locked ? src[i][2] : (src[i][2] - cz_s);
      const double dx = any_t_locked ? (dst[i][0] - t[0]) : (dst[i][0] - cx_d);
      const double dy = any_t_locked ? (dst[i][1] - t[1]) : (dst[i][1] - cy_d);
      const double dz = any_t_locked ? (dst[i][2] - t[2]) : (dst[i][2] - cz_d);

      S[0][0] += w * sx * dx; S[0][1] += w * sx * dy; S[0][2] += w * sx * dz;
      S[1][0] += w * sy * dx; S[1][1] += w * sy * dy; S[1][2] += w * sy * dz;
      S[2][0] += w * sz * dx; S[2][1] += w * sz * dy; S[2][2] += w * sz * dz;
      src_norm2 += w * (sx * sx + sy * sy + sz * sz);
    }

    if (c.rotation_lock == RotationLock::None) {
      R[0][0] = 1; R[0][1] = 0; R[0][2] = 0;
      R[1][0] = 0; R[1][1] = 1; R[1][2] = 0;
      R[2][0] = 0; R[2][1] = 0; R[2][2] = 1;
    } else if (c.rotation_lock == RotationLock::OnlyZ) {
      // Maximize sum( (sx*c - sy*s)*dx + (sx*s + sy*c)*dy ) => c*(S00+S11) + s*(S01-S10)
      const double ang = std::atan2(S[0][1] - S[1][0], S[0][0] + S[1][1]);
      const double co = std::cos(ang), si = std::sin(ang);
      R[0][0] = co; R[0][1] = -si; R[0][2] = 0;
      R[1][0] = si; R[1][1] =  co; R[1][2] = 0;
      R[2][0] = 0;  R[2][1] =  0;  R[2][2] = 1;
    } else if (c.rotation_lock == RotationLock::OnlyX) {
      const double ang = std::atan2(S[1][2] - S[2][1], S[1][1] + S[2][2]);
      const double co = std::cos(ang), si = std::sin(ang);
      R[0][0] = 1; R[0][1] = 0;  R[0][2] = 0;
      R[1][0] = 0; R[1][1] = co; R[1][2] = -si;
      R[2][0] = 0; R[2][1] = si; R[2][2] = co;
    } else if (c.rotation_lock == RotationLock::OnlyY) {
      const double ang = std::atan2(S[2][0] - S[0][2], S[0][0] + S[2][2]);
      const double co = std::cos(ang), si = std::sin(ang);
      R[0][0] =  co; R[0][1] = 0; R[0][2] = si;
      R[1][0] =  0;  R[1][1] = 1; R[1][2] = 0;
      R[2][0] = -si; R[2][1] = 0; R[2][2] = co;
    } else {
      // Horn's exact 4x4 symmetric N-matrix (1987)
      const double Sxx = S[0][0], Sxy = S[0][1], Sxz = S[0][2];
      const double Syx = S[1][0], Syy = S[1][1], Syz = S[1][2];
      const double Szx = S[2][0], Szy = S[2][1], Szz = S[2][2];
      double N[4][4] = {
          {Sxx + Syy + Szz, Syz - Szy,       Szx - Sxz,       Sxy - Syx},
          {Syz - Szy,       Sxx - Syy - Szz, Sxy + Syx,       Szx + Sxz},
          {Szx - Sxz,       Sxy + Syx,      -Sxx + Syy - Szz, Syz + Szy},
          {Sxy - Syx,       Szx + Sxz,       Syz + Szy,      -Sxx - Syy + Szz}};
      const auto q = max_eigenvector_sym4(N);
      quat_to_rot3(q, R);
    }

    if (c.adjust_scale && src_norm2 > 1e-18) {
      dst_dot_rsrc = 0.0;
      for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 3; ++k) {
          // sum_i w_i * dst_r * R[r][k] * src_k = R[r][k] * S[k][r]
          dst_dot_rsrc += R[r][k] * S[k][r];
        }
      }
      scale = std::max(1e-6, dst_dot_rsrc / src_norm2);
    } else {
      scale = 1.0;
    }

    const double rcs0 = R[0][0] * cx_s + R[0][1] * cy_s + R[0][2] * cz_s;
    const double rcs1 = R[1][0] * cx_s + R[1][1] * cy_s + R[1][2] * cz_s;
    const double rcs2 = R[2][0] * cx_s + R[2][1] * cy_s + R[2][2] * cz_s;
    t[0] = c.translate_x ? (cx_d - scale * rcs0) : 0.0;
    t[1] = c.translate_y ? (cy_d - scale * rcs1) : 0.0;
    t[2] = c.translate_z ? (cz_d - scale * rcs2) : 0.0;
  }

  out_scale = scale;
  out_mat = {
      scale * R[0][0], scale * R[0][1], scale * R[0][2], t[0],
      scale * R[1][0], scale * R[1][1], scale * R[1][2], t[1],
      scale * R[2][0], scale * R[2][1], scale * R[2][2], t[2],
      0.0, 0.0, 0.0, 1.0};
  return true;
}

/// Gaussian elimination with partial pivoting for small N x N linear systems (N <= 6).
bool solve_linear_6x6(double A[6][6], double b[6], double x[6], int dim) noexcept {
  double M[6][7] = {{0}};
  for (int i = 0; i < dim; ++i) {
    for (int j = 0; j < dim; ++j) M[i][j] = A[i][j];
    M[i][dim] = b[i];
  }
  for (int col = 0; col < dim; ++col) {
    int piv = col;
    double best = std::abs(M[col][col]);
    for (int row = col + 1; row < dim; ++row) {
      if (std::abs(M[row][col]) > best) {
        best = std::abs(M[row][col]);
        piv = row;
      }
    }
    if (best < 1e-14) return false;
    if (piv != col) {
      for (int k = col; k <= dim; ++k) std::swap(M[col][k], M[piv][k]);
    }
    const double inv = 1.0 / M[col][col];
    for (int row = col + 1; row < dim; ++row) {
      const double f = M[row][col] * inv;
      for (int k = col; k <= dim; ++k) M[row][k] -= f * M[col][k];
    }
  }
  for (int i = dim - 1; i >= 0; --i) {
    double s = M[i][dim];
    for (int j = i + 1; j < dim; ++j) s -= M[i][j] * x[j];
    x[i] = s / M[i][i];
  }
  return true;
}

/// 3x3 inverse transpose for normal transformation.
bool invert_transpose_3x3(const std::array<double, 16>& M, double out[3][3]) noexcept {
  const double a00 = M[0], a01 = M[1], a02 = M[2];
  const double a10 = M[4], a11 = M[5], a12 = M[6];
  const double a20 = M[8], a21 = M[9], a22 = M[10];
  const double c00 = a11 * a22 - a12 * a21;
  const double c01 = -(a10 * a22 - a12 * a20);
  const double c02 = a10 * a21 - a11 * a20;
  const double det = a00 * c00 + a01 * c01 + a02 * c02;
  if (std::abs(det) < 1e-18) return false;
  const double inv = 1.0 / det;
  // Cofactor matrix / det IS (M^{-1})^T!
  out[0][0] = c00 * inv;
  out[0][1] = c01 * inv;
  out[0][2] = c02 * inv;
  out[1][0] = -(a01 * a22 - a02 * a21) * inv;
  out[1][1] = (a00 * a22 - a02 * a20) * inv;
  out[1][2] = -(a00 * a21 - a01 * a20) * inv;
  out[2][0] = (a01 * a12 - a02 * a11) * inv;
  out[2][1] = -(a00 * a12 - a02 * a10) * inv;
  out[2][2] = (a00 * a11 - a01 * a10) * inv;
  return true;
}

std::string trim_label(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
  size_t e = s.size();
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
  return s.substr(b, e - b);
}

} // namespace

// =============================================================================
// 6.2 Point-Pair & Target-ID Registration
// =============================================================================

PointPairAlignResult align_point_pairs(
    const std::vector<PointPairInput>& pairs,
    const AlignConstraints& constraints) {
  const double t0 = now_seconds() * 1000.0;
  PointPairAlignResult res{};

  std::vector<std::array<double, 3>> dst;
  std::vector<std::array<double, 3>> src;
  std::vector<double> w;
  dst.reserve(pairs.size());
  src.reserve(pairs.size());
  w.reserve(pairs.size());

  for (const auto& p : pairs) {
    if (!p.enabled) continue;
    dst.push_back(p.ref_pt);
    src.push_back(p.aligned_pt);
    w.push_back(1.0);
  }

  const size_t min_needed = (constraints.rotation_lock == RotationLock::None) ? 1u : 3u;
  if (dst.size() < min_needed) {
    res.error = "At least " + std::to_string(min_needed) +
                " enabled point pairs are required for alignment";
    return res;
  }

  if (!solve_weighted_transform(dst, src, w, constraints, res.transform, res.scale)) {
    res.error = "Degenerate point pair configuration";
    return res;
  }

  res.pair_count = static_cast<uint32_t>(dst.size());
  res.residuals.reserve(pairs.size());
  double sq_sum = 0.0;
  size_t active_n = 0;

  for (const auto& p : pairs) {
    const auto tp = mat4_transform_point(res.transform, p.aligned_pt[0], p.aligned_pt[1], p.aligned_pt[2]);
    const double dx = tp[0] - p.ref_pt[0];
    const double dy = tp[1] - p.ref_pt[1];
    const double dz = tp[2] - p.ref_pt[2];
    const double horz = std::hypot(dx, dy);
    const double err3 = std::sqrt(dx * dx + dy * dy + dz * dz);

    PointPairResidual r{};
    r.label = p.label;
    r.ref_pt = p.ref_pt;
    r.aligned_pt = p.aligned_pt;
    r.transformed_pt = tp;
    r.dx = dx;
    r.dy = dy;
    r.dz = dz;
    r.horz_err = horz;
    r.vert_err = dz;
    r.err_3d = err3;
    r.enabled = p.enabled;
    res.residuals.push_back(std::move(r));

    if (p.enabled) {
      sq_sum += err3 * err3;
      ++active_n;
    }
  }

  res.rms = (active_n > 0) ? std::sqrt(sq_sum / static_cast<double>(active_n)) : 0.0;

  std::ostringstream oss;
  oss << std::fixed << std::setprecision(6);
  oss << "ComparaNori Point-Pair Registration Report\n";
  oss << "Pairs used: " << res.pair_count << " | RMS: " << res.rms
      << " | Scale: " << res.scale << "\n";
  oss << "4x4 Transformation Matrix:\n";
  for (int row = 0; row < 4; ++row) {
    oss << "  " << std::setw(12) << res.transform[row * 4 + 0] << " "
        << std::setw(12) << res.transform[row * 4 + 1] << " "
        << std::setw(12) << res.transform[row * 4 + 2] << " "
        << std::setw(12) << res.transform[row * 4 + 3] << "\n";
  }
  oss << "Per-Pair Residuals (Label | dX | dY | dZ | Horz | Vert | 3D Err):\n";
  for (const auto& r : res.residuals) {
    oss << "  [" << (r.enabled ? "ON " : "OFF") << "] " << r.label
        << " | dX=" << r.dx << " dY=" << r.dy << " dZ=" << r.dz
        << " | H=" << r.horz_err << " V=" << r.vert_err << " 3D=" << r.err_3d << "\n";
  }
  res.report = oss.str();
  res.ok = true;
  res.elapsed_ms = now_seconds() * 1000.0 - t0;
  return res;
}

PointPairAlignResult align_by_target_labels(
    const PointCloud& ref_targets,
    const PointCloud& aligned_targets,
    const AlignConstraints& constraints) {
  PointPairAlignResult res{};
  if (!ref_targets.has_labels() || !aligned_targets.has_labels()) {
    res.error = "Both target clouds must contain per-point TargetID labels";
    return res;
  }

  std::unordered_map<std::string, size_t> ref_map;
  ref_map.reserve(ref_targets.size());
  for (size_t i = 0; i < ref_targets.size(); ++i) {
    const std::string key = trim_label(ref_targets.point_labels[i]);
    if (!key.empty() && ref_map.find(key) == ref_map.end()) {
      ref_map.emplace(key, i);
    }
  }

  std::vector<PointPairInput> pairs;
  std::unordered_map<std::string, bool> used;
  for (size_t j = 0; j < aligned_targets.size(); ++j) {
    const std::string key = trim_label(aligned_targets.point_labels[j]);
    if (key.empty() || used.count(key)) continue;
    auto it = ref_map.find(key);
    if (it == ref_map.end()) continue;
    used[key] = true;
    const size_t i = it->second;

    PointPairInput p{};
    p.label = key;
    p.ref_pt = {
        static_cast<double>(ref_targets.x[i]) + ref_targets.global_shift[0],
        static_cast<double>(ref_targets.y[i]) + ref_targets.global_shift[1],
        static_cast<double>(ref_targets.z[i]) + ref_targets.global_shift[2]};
    p.aligned_pt = {
        static_cast<double>(aligned_targets.x[j]) + aligned_targets.global_shift[0],
        static_cast<double>(aligned_targets.y[j]) + aligned_targets.global_shift[1],
        static_cast<double>(aligned_targets.z[j]) + aligned_targets.global_shift[2]};
    p.enabled = true;
    pairs.push_back(std::move(p));
  }

  if (pairs.size() < 3) {
    res.error = "Matched only " + std::to_string(pairs.size()) +
                " common TargetIDs (need at least 3)";
    return res;
  }

  return align_point_pairs(pairs, constraints);
}

void apply_global_transform_to_cloud(
    PointCloud& cloud,
    const std::array<double, 16>& mat4,
    bool apply_to_global) {
  const size_t n = cloud.size();
  if (n == 0) return;

  const auto gs = cloud.global_shift;
  std::array<double, 3> new_shift = gs;

  if (apply_to_global) {
    // Compute transformed sample point to see if global shift should be recentered
    const double gx0 = static_cast<double>(cloud.x[0]) + gs[0];
    const double gy0 = static_cast<double>(cloud.y[0]) + gs[1];
    const double gz0 = static_cast<double>(cloud.z[0]) + gs[2];
    const auto tp0 = mat4_transform_point(mat4, gx0, gy0, gz0);
    if (needs_global_shift(tp0[0], tp0[1], tp0[2])) {
      new_shift = compute_auto_global_shift(tp0[0], tp0[1], tp0[2]);
    } else {
      new_shift = {0.0, 0.0, 0.0};
    }
  }

  double nmat[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const bool has_norm = cloud.has_normals() && invert_transpose_3x3(mat4, nmat);

  auto& pool = ThreadPool::global();
  pool.parallel_for(n, 4096, [&](size_t begin, size_t end, uint32_t) {
    for (size_t i = begin; i < end; ++i) {
      const double px = static_cast<double>(cloud.x[i]) + (apply_to_global ? gs[0] : 0.0);
      const double py = static_cast<double>(cloud.y[i]) + (apply_to_global ? gs[1] : 0.0);
      const double pz = static_cast<double>(cloud.z[i]) + (apply_to_global ? gs[2] : 0.0);
      const double tx = mat4[0] * px + mat4[1] * py + mat4[2] * pz + mat4[3];
      const double ty = mat4[4] * px + mat4[5] * py + mat4[6] * pz + mat4[7];
      const double tz = mat4[8] * px + mat4[9] * py + mat4[10] * pz + mat4[11];
      cloud.x[i] = static_cast<float>(tx - (apply_to_global ? new_shift[0] : 0.0));
      cloud.y[i] = static_cast<float>(ty - (apply_to_global ? new_shift[1] : 0.0));
      cloud.z[i] = static_cast<float>(tz - (apply_to_global ? new_shift[2] : 0.0));

      if (has_norm) {
        const double nx = cloud.nx[i], ny = cloud.ny[i], nz = cloud.nz[i];
        const double tnx = nmat[0][0] * nx + nmat[0][1] * ny + nmat[0][2] * nz;
        const double tny = nmat[1][0] * nx + nmat[1][1] * ny + nmat[1][2] * nz;
        const double tnz = nmat[2][0] * nx + nmat[2][1] * ny + nmat[2][2] * nz;
        const double len = std::sqrt(tnx * tnx + tny * tny + tnz * tnz);
        if (len > 1e-12) {
          cloud.nx[i] = static_cast<float>(tnx / len);
          cloud.ny[i] = static_cast<float>(tny / len);
          cloud.nz[i] = static_cast<float>(tnz / len);
        }
      }
    }
  });

  if (apply_to_global) {
    cloud.global_shift = new_shift;
    if (cloud.sensor.has_pose) {
      cloud.sensor.origin = mat4_transform_point(
          mat4, cloud.sensor.origin[0], cloud.sensor.origin[1], cloud.sensor.origin[2]);
      cloud.sensor.transform = mat4_mul(mat4, cloud.sensor.transform);
    }
  }
  cloud.recompute_bounds();
}

std::array<double, 16> shown_global_matrix(
    const EntityTransform& entity,
    const std::array<double, 3>& global_shift,
    const std::array<double, 16>& then) {
  if (!entity) return then;
  std::array<double, 16> to_local = mat4_identity();
  std::array<double, 16> to_global = mat4_identity();
  for (size_t r = 0; r < 3; ++r) {
    to_local[r * 4 + 3] = -global_shift[r];
    to_global[r * 4 + 3] = global_shift[r];
  }
  return mat4_mul(then, mat4_mul(to_global, mat4_mul(*entity, to_local)));
}

std::shared_ptr<const PointCloud> placed_as_shown(std::shared_ptr<const PointCloud> src, const EntityTransform& entity) {
  if (!src || !entity) return src;
  auto placed = std::make_shared<PointCloud>(*src);  // shares every column; the moved ones detach
  apply_global_transform_to_cloud(*placed, shown_global_matrix(entity, src->global_shift), true);
  return placed;
}

void apply_global_transform_to_mesh(
    TriangleMesh& mesh,
    const std::array<double, 16>& mat4,
    bool apply_to_global) {
  const size_t nv = mesh.vertex_count();
  if (nv == 0) return;

  const auto gs = mesh.global_shift;
  std::array<double, 3> new_shift = gs;
  if (apply_to_global) {
    const auto tp0 = mat4_transform_point(
        mat4,
        static_cast<double>(mesh.vx[0]) + gs[0],
        static_cast<double>(mesh.vy[0]) + gs[1],
        static_cast<double>(mesh.vz[0]) + gs[2]);
    new_shift = needs_global_shift(tp0[0], tp0[1], tp0[2])
                    ? compute_auto_global_shift(tp0[0], tp0[1], tp0[2])
                    : std::array<double, 3>{0.0, 0.0, 0.0};
  }

  for (size_t i = 0; i < nv; ++i) {
    const double px = static_cast<double>(mesh.vx[i]) + (apply_to_global ? gs[0] : 0.0);
    const double py = static_cast<double>(mesh.vy[i]) + (apply_to_global ? gs[1] : 0.0);
    const double pz = static_cast<double>(mesh.vz[i]) + (apply_to_global ? gs[2] : 0.0);
    const auto tp = mat4_transform_point(mat4, px, py, pz);
    mesh.vx[i] = static_cast<float>(tp[0] - (apply_to_global ? new_shift[0] : 0.0));
    mesh.vy[i] = static_cast<float>(tp[1] - (apply_to_global ? new_shift[1] : 0.0));
    mesh.vz[i] = static_cast<float>(tp[2] - (apply_to_global ? new_shift[2] : 0.0));
  }
  if (apply_to_global) mesh.global_shift = new_shift;
  mesh.recompute_bounds();
  mesh.compute_normals_and_pseudonormals();
  double area_unused = 0.0, vol_unused = 0.0;
  mesh.compute_area_and_volume(area_unused, vol_unused);
}

TriangleMesh moved_mesh(const TriangleMesh& src, const EntityTransform& entity, const std::array<double, 16>& mat4) {
  TriangleMesh next = src;
  apply_global_transform_to_mesh(next, shown_global_matrix(entity, src.global_shift, mat4), true);
  return next;
}

// =============================================================================
// 6.3 High-Speed ICP (Point-to-Point & Point-to-Plane + Trimmed + Huber/Tukey)
// =============================================================================

IcpResult run_icp(
    const PointCloud& reference,
    const PointCloud& aligned,
    const IcpOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds() * 1000.0;
  IcpResult res{};

  if (reference.empty() || aligned.empty()) {
    res.error = "Reference and aligned clouds must both be non-empty";
    return res;
  }

  const uint32_t max_iters = std::clamp(opts.max_iterations, 1u, 500u);
  const double overlap = std::clamp(opts.overlap_ratio, 0.05, 1.0);
  const double max_d2 = (opts.max_corr_distance > 0.0)
                            ? (opts.max_corr_distance * opts.max_corr_distance)
                            : std::numeric_limits<double>::infinity();

  // Build KD-Tree on reference cloud (local reference frame)
  StageProgress kd_progress(progress, "Building KD-tree", reference.size(), 0.0f, 0.15f);
  const auto ref_kd_ptr = shared_kdtree(reference, cancel, &kd_progress);  // H-14: reused per version
  const KdTree3f& ref_kd = *ref_kd_ptr;
  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    return res;
  }

  // Ensure reference normals are available when running Point-to-Plane ICP
  CowColumn<float> auto_nx, auto_ny, auto_nz;
  const float* ref_nx = reference.has_normals() ? reference.nx.data() : nullptr;
  const float* ref_ny = reference.has_normals() ? reference.ny.data() : nullptr;
  const float* ref_nz = reference.has_normals() ? reference.nz.data() : nullptr;

  if (opts.mode == IcpMode::PointToPlane && !ref_nx) {
    // xyz only, shared copy-on-write with the reference (no copy: normals write their own columns).
    PointCloud ref_copy;
    ref_copy.x = reference.x;
    ref_copy.y = reference.y;
    ref_copy.z = reference.z;
    ref_copy.bounds = reference.bounds;
    NormalEstimationOptions nopts{};
    nopts.model = NormalModel::Plane;
    nopts.use_knn = true;
    nopts.k_neighbors = 12;
    nopts.orient = NormalOrientMode::None;
    ProgressReporter normals_progress = sub_progress(progress, 0.15f, 0.3f);
    estimate_normals(ref_copy, nopts, cancel, &normals_progress);
    if (cancel && cancel->is_cancelled()) {
      res.cancelled = true;
      return res;
    }
    auto_nx = std::move(ref_copy.nx);
    auto_ny = std::move(ref_copy.ny);
    auto_nz = std::move(ref_copy.nz);
    ref_nx = auto_nx.data();
    ref_ny = auto_ny.data();
    ref_nz = auto_nz.data();
  }

  // Select sample indices from aligned cloud (deterministic Fisher-Yates / stride)
  const size_t na = aligned.size();
  const size_t sample_n = (opts.sample_limit > 0 && opts.sample_limit < na)
                              ? static_cast<size_t>(opts.sample_limit)
                              : na;
  std::vector<uint32_t> sample_idx(sample_n);
  if (sample_n == na) {
    std::iota(sample_idx.begin(), sample_idx.end(), 0u);
  } else {
    std::vector<uint32_t> all_idx(na);
    std::iota(all_idx.begin(), all_idx.end(), 0u);
    std::mt19937 rng(opts.random_seed);
    for (size_t i = 0; i < sample_n; ++i) {
      std::uniform_int_distribution<size_t> dist(i, na - 1);
      std::swap(all_idx[i], all_idx[dist(rng)]);
      sample_idx[i] = all_idx[i];
    }
  }

  // Express sampled aligned points in Reference cloud's local frame (double precision!)
  const double dshift_x = aligned.global_shift[0] - reference.global_shift[0];
  const double dshift_y = aligned.global_shift[1] - reference.global_shift[1];
  const double dshift_z = aligned.global_shift[2] - reference.global_shift[2];

  std::vector<std::array<double, 3>> src_pts(sample_n);
  for (size_t i = 0; i < sample_n; ++i) {
    const uint32_t idx = sample_idx[i];
    src_pts[i] = {
        static_cast<double>(aligned.x[idx]) + dshift_x,
        static_cast<double>(aligned.y[idx]) + dshift_y,
        static_cast<double>(aligned.z[idx]) + dshift_z};
  }

  // Cumulative transform T_local maps Reference-frame initial aligned points -> Reference frame
  std::array<double, 16> T_local = mat4_identity();
  double cum_scale = 1.0;

  struct Corr {
    uint32_t src_i;
    uint32_t ref_idx;
    double dist2;
    double px, py, pz;
  };
  std::vector<Corr> corrs(sample_n);
  std::vector<uint8_t> valid_mask(sample_n);

  double prev_rms = std::numeric_limits<double>::infinity();
  auto& pool = ThreadPool::global();
  res.rms_history.reserve(max_iters);

  StageProgress iter_progress(progress, "ICP iterations", max_iters, 0.3f, 1.0f);
  iter_progress.begin();
  for (uint32_t iter = 0; iter < max_iters; ++iter) {
    if (cancel && cancel->is_cancelled()) {
      res = IcpResult{};
      res.cancelled = true;
      return res;
    }
    iter_progress.set(iter);

    // 1. Parallel nearest-neighbor correspondence search (pure per-index body: polled every 8,192
    //    samples inside each worker's block, not only between blocks).
    pool.parallel_for_steps(sample_n, 1024, 8192, [&](size_t begin, size_t end, uint32_t) {
      for (size_t i = begin; i < end; ++i) {
        const auto tp = mat4_transform_point(T_local, src_pts[i][0], src_pts[i][1], src_pts[i][2]);
        uint32_t nn_idx = 0;
        float nn_d2 = 0.0f;
        const uint32_t found = ref_kd.knn_search(
            static_cast<float>(tp[0]),
            static_cast<float>(tp[1]),
            static_cast<float>(tp[2]),
            1u, &nn_idx, &nn_d2);
        if (found == 1u && static_cast<double>(nn_d2) <= max_d2) {
          valid_mask[i] = 1u;
          corrs[i] = Corr{
              static_cast<uint32_t>(i), nn_idx, static_cast<double>(nn_d2),
              tp[0], tp[1], tp[2]};
        } else {
          valid_mask[i] = 0u;
        }
      }
    }, cancel, nullptr);
    if (cancel && cancel->is_cancelled()) {
      res = IcpResult{};
      res.cancelled = true;
      return res;
    }

    std::vector<Corr> active;
    active.reserve(sample_n);
    for (size_t i = 0; i < sample_n; ++i) {
      if (valid_mask[i]) active.push_back(corrs[i]);
    }
    if (active.size() < 3) {
      res.error = "Too few correspondences (" + std::to_string(active.size()) + ") in ICP";
      return res;
    }

    // 2. Trimmed ICP overlap selection
    size_t keep_n = std::max<size_t>(3, static_cast<size_t>(std::floor(static_cast<double>(active.size()) * overlap)));
    if (keep_n < active.size()) {
      std::nth_element(
          active.begin(),
          active.begin() + static_cast<ptrdiff_t>(keep_n),
          active.end(),
          [](const Corr& a, const Corr& b) { return a.dist2 < b.dist2; });
      active.resize(keep_n);
    }

    // Compute current RMS & MAD sigma for robust M-estimator weighting
    double sq_sum = 0.0;
    std::vector<double> dists(active.size());
    for (size_t i = 0; i < active.size(); ++i) {
      sq_sum += active[i].dist2;
      dists[i] = std::sqrt(std::max(0.0, active[i].dist2));
    }
    const double cur_rms = std::sqrt(sq_sum / static_cast<double>(active.size()));
    res.rms_history.push_back(cur_rms);
    res.final_rms = cur_rms;
    res.matched_count = static_cast<uint32_t>(active.size());
    res.iterations = iter + 1u;

    if (iter > 0 && std::abs(prev_rms - cur_rms) < opts.rms_diff_threshold) {
      break;
    }
    prev_rms = cur_rms;

    double robust_thresh = 1.0;
    if (opts.robust_kernel != RobustKernel::None) {
      const size_t mid = dists.size() / 2;
      std::nth_element(dists.begin(), dists.begin() + static_cast<ptrdiff_t>(mid), dists.end());
      const double med = dists[mid];
      const double sigma = std::max(1e-6, 1.4826 * med);
      robust_thresh = std::max(1e-6, opts.robust_k * sigma);
    }

    // 3. Solve incremental step transform T_step
    std::array<double, 16> T_step = mat4_identity();
    double step_scale = 1.0;

    if (opts.mode == IcpMode::PointToPlane && ref_nx && !opts.constraints.adjust_scale) {
      // Linearized 6-DOF Gauss-Newton: minimize sum w_i * ((R(r)*p + t - q) . n)^2
      // Residual r_i = (q - p) . n, Jacobian J_i = [ (p x n)_x, (p x n)_y, (p x n)_z, n_x, n_y, n_z ]
      bool dof_active[6] = {
          opts.constraints.rotation_lock == RotationLock::Free || opts.constraints.rotation_lock == RotationLock::OnlyX,
          opts.constraints.rotation_lock == RotationLock::Free || opts.constraints.rotation_lock == RotationLock::OnlyY,
          opts.constraints.rotation_lock == RotationLock::Free || opts.constraints.rotation_lock == RotationLock::OnlyZ,
          opts.constraints.translate_x,
          opts.constraints.translate_y,
          opts.constraints.translate_z};
      int dof_map[6];
      int dim = 0;
      for (int d = 0; d < 6; ++d) {
        if (dof_active[d]) dof_map[dim++] = d;
      }
      if (dim == 0) break;

      double AtA[6][6] = {{0}};
      double Atb[6] = {0};

      for (size_t i = 0; i < active.size(); ++i) {
        const auto& c = active[i];
        const double qx = reference.x[c.ref_idx];
        const double qy = reference.y[c.ref_idx];
        const double qz = reference.z[c.ref_idx];
        const double nx = ref_nx[c.ref_idx];
        const double ny = ref_ny[c.ref_idx];
        const double nz = ref_nz[c.ref_idx];
        const double nlen2 = nx * nx + ny * ny + nz * nz;
        if (nlen2 < 0.25) continue;

        const double e_plane = (qx - c.px) * nx + (qy - c.py) * ny + (qz - c.pz) * nz;
        const double abs_e = std::abs(e_plane);
        double w = 1.0;
        if (opts.robust_kernel == RobustKernel::Huber) {
          if (abs_e > robust_thresh) w = robust_thresh / abs_e;
        } else if (opts.robust_kernel == RobustKernel::Tukey) {
          if (abs_e >= robust_thresh) {
            w = 0.0;
          } else {
            const double u = abs_e / robust_thresh;
            const double t = 1.0 - u * u;
            w = t * t;
          }
        }
        if (w <= 0.0) continue;

        const double Jfull[6] = {
            c.py * nz - c.pz * ny,
            c.pz * nx - c.px * nz,
            c.px * ny - c.py * nx,
            nx, ny, nz};

        for (int a = 0; a < dim; ++a) {
          const double ja = Jfull[dof_map[a]];
          Atb[a] += w * ja * e_plane;
          for (int b = a; b < dim; ++b) {
            AtA[a][b] += w * ja * Jfull[dof_map[b]];
          }
        }
      }
      for (int a = 0; a < dim; ++a) {
        AtA[a][a] += 1e-8; // mild Levenberg-Marquardt regularization
        for (int b = 0; b < a; ++b) AtA[a][b] = AtA[b][a];
      }

      double sol[6] = {0};
      if (!solve_linear_6x6(AtA, Atb, sol, dim)) break;

      double full_dx[6] = {0};
      for (int a = 0; a < dim; ++a) full_dx[dof_map[a]] = sol[a];

      // Clamp large rotational steps per iteration for stability
      const double rot_mag = std::sqrt(
          full_dx[0] * full_dx[0] + full_dx[1] * full_dx[1] + full_dx[2] * full_dx[2]);
      if (rot_mag > 0.5) {
        const double s = 0.5 / rot_mag;
        full_dx[0] *= s; full_dx[1] *= s; full_dx[2] *= s;
      }

      double R[3][3];
      rodrigues_to_rot3(full_dx[0], full_dx[1], full_dx[2], R);
      T_step = {
          R[0][0], R[0][1], R[0][2], full_dx[3],
          R[1][0], R[1][1], R[1][2], full_dx[4],
          R[2][0], R[2][1], R[2][2], full_dx[5],
          0.0, 0.0, 0.0, 1.0};
    } else {
      // Point-to-Point weighted Horn / Umeyama step
      std::vector<std::array<double, 3>> dst_pts(active.size());
      std::vector<std::array<double, 3>> cur_pts(active.size());
      std::vector<double> w(active.size(), 1.0);

      for (size_t i = 0; i < active.size(); ++i) {
        const auto& c = active[i];
        dst_pts[i] = {reference.x[c.ref_idx], reference.y[c.ref_idx], reference.z[c.ref_idx]};
        cur_pts[i] = {c.px, c.py, c.pz};
        const double d = std::sqrt(std::max(0.0, c.dist2));
        if (opts.robust_kernel == RobustKernel::Huber) {
          if (d > robust_thresh) w[i] = robust_thresh / d;
        } else if (opts.robust_kernel == RobustKernel::Tukey) {
          if (d >= robust_thresh) {
            w[i] = 0.0;
          } else {
            const double u = d / robust_thresh;
            const double t = 1.0 - u * u;
            w[i] = t * t;
          }
        }
      }
      if (!solve_weighted_transform(dst_pts, cur_pts, w, opts.constraints, T_step, step_scale)) {
        break;
      }
    }

    T_local = mat4_mul(T_step, T_local);
    cum_scale *= step_scale;
  }

  // Convert T_local (defined in Reference local coordinates) into Global Coordinates:
  // p_global_new = ref_shift + T_local * (p_global_old - ref_shift)
  // => T_global = Translate(+ref_shift) * T_local * Translate(-ref_shift)
  const auto& rs = reference.global_shift;
  const std::array<double, 16> T_plus = {
      1, 0, 0, rs[0],
      0, 1, 0, rs[1],
      0, 0, 1, rs[2],
      0, 0, 0, 1};
  const std::array<double, 16> T_minus = {
      1, 0, 0, -rs[0],
      0, 1, 0, -rs[1],
      0, 0, 1, -rs[2],
      0, 0, 0, 1};

  res.transform = mat4_mul(T_plus, mat4_mul(T_local, T_minus));
  res.scale = cum_scale;
  res.ok = true;
  res.elapsed_ms = now_seconds() * 1000.0 - t0;
  return res;
}

} // namespace cnori
