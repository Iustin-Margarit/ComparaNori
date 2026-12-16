#include "cnori/comparison.hpp"

#include "cnori/kdtree.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace cnori {
namespace {

/// Upsert a scalar field safely without dangling vector references.
void upsert_scalar_field(PointCloud& cloud, const std::string& name, AlignedBuffer<float>&& vals) {
  for (auto& sf : cloud.scalar_fields) {
    if (sf.name == name) {
      sf.values = std::move(vals);
      sf.recompute_stats();
      return;
    }
  }
  ScalarField sf;
  sf.name = name;
  sf.values = std::move(vals);
  sf.recompute_stats();
  cloud.scalar_fields.push_back(std::move(sf));
}

/// Computes summary stats (min, max, mean, std_dev, rms) over finite entries.
void compute_array_stats(const AlignedBuffer<float>& vals, DistanceStatsResult& out) noexcept {
  double sum = 0.0;
  double sum_sq = 0.0;
  double vmin = std::numeric_limits<double>::infinity();
  double vmax = -std::numeric_limits<double>::infinity();
  uint64_t cnt = 0;

  for (size_t i = 0; i < vals.size(); ++i) {
    const float f = vals[i];
    if (!std::isfinite(f)) continue;
    const double d = static_cast<double>(f);
    if (d < vmin) vmin = d;
    if (d > vmax) vmax = d;
    sum += d;
    sum_sq += d * d;
    ++cnt;
  }

  out.valid_count = cnt;
  if (cnt > 0) {
    const double inv = 1.0 / static_cast<double>(cnt);
    out.min_val = vmin;
    out.max_val = vmax;
    out.mean = sum * inv;
    const double var = std::max(0.0, sum_sq * inv - out.mean * out.mean);
    out.std_dev = std::sqrt(var);
    out.rms = std::sqrt(sum_sq * inv);
  }
}

/// Exact double-precision 3x3 symmetric Jacobi eigensolver.
/// Outputs eigenvalues sorted ascending (evals[0] <= evals[1] <= evals[2])
/// and corresponding unit eigenvectors as columns of evecs[row][col].
void eigen_sym3(const double C[3][3], double evals[3], double evecs[3][3]) noexcept {
  double A[3][3] = {
      {C[0][0], C[0][1], C[0][2]},
      {C[1][0], C[1][1], C[1][2]},
      {C[2][0], C[2][1], C[2][2]}};
  double V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

  for (int iter = 0; iter < 32; ++iter) {
    int p = 0, q = 1;
    double max_off = std::abs(A[0][1]);
    if (std::abs(A[0][2]) > max_off) { max_off = std::abs(A[0][2]); p = 0; q = 2; }
    if (std::abs(A[1][2]) > max_off) { max_off = std::abs(A[1][2]); p = 1; q = 2; }
    if (max_off < 1e-15) break;

    const double app = A[p][p], aqq = A[q][q], apq = A[p][q];
    const double tau = (aqq - app) / (2.0 * apq);
    const double t = (tau >= 0.0)
                         ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                         : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
    const double c = 1.0 / std::sqrt(1.0 + t * t);
    const double s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = A[q][p] = 0.0;

    const int r = 3 - p - q;
    const double arp = A[r][p], arq = A[r][q];
    A[r][p] = A[p][r] = c * arp - s * arq;
    A[r][q] = A[q][r] = s * arp + c * arq;

    for (int i = 0; i < 3; ++i) {
      const double vip = V[i][p], viq = V[i][q];
      V[i][p] = c * vip - s * viq;
      V[i][q] = s * vip + c * viq;
    }
  }

  int order[3] = {0, 1, 2};
  if (A[order[1]][order[1]] < A[order[0]][order[0]]) std::swap(order[0], order[1]);
  if (A[order[2]][order[2]] < A[order[1]][order[1]]) std::swap(order[1], order[2]);
  if (A[order[1]][order[1]] < A[order[0]][order[0]]) std::swap(order[0], order[1]);

  for (int col = 0; col < 3; ++col) {
    const int k = order[col];
    evals[col] = A[k][k];
    for (int row = 0; row < 3; ++row) evecs[row][col] = V[row][k];
  }
}

/// Solves a 6x6 symmetric positive-definite/regularized linear system via partial pivoting.
bool solve_6x6(double A[6][6], double b[6], double x[6]) noexcept {
  double M[6][7];
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) M[i][j] = A[i][j];
    M[i][6] = b[i];
  }
  for (int col = 0; col < 6; ++col) {
    int piv = col;
    double best = std::abs(M[col][col]);
    for (int row = col + 1; row < 6; ++row) {
      if (std::abs(M[row][col]) > best) {
        best = std::abs(M[row][col]);
        piv = row;
      }
    }
    if (best < 1e-14) return false;
    if (piv != col) {
      for (int k = col; k <= 6; ++k) std::swap(M[col][k], M[piv][k]);
    }
    const double inv = 1.0 / M[col][col];
    for (int row = col + 1; row < 6; ++row) {
      const double f = M[row][col] * inv;
      for (int k = col; k <= 6; ++k) M[row][k] -= f * M[col][k];
    }
  }
  for (int i = 5; i >= 0; --i) {
    double s = M[i][6];
    for (int j = i + 1; j < 6; ++j) s -= M[i][j] * x[j];
    x[i] = s / M[i][i];
  }
  return true;
}

/// Exact closest point on 3D triangle (a, b, c) to query point p; returns squared distance.
double point_tri_dist2(
    double px, double py, double pz,
    double ax, double ay, double az,
    double bx, double by, double bz,
    double cx, double cy, double cz,
    double& out_x, double& out_y, double& out_z) noexcept {
  const double abx = bx - ax, aby = by - ay, abz = bz - az;
  const double acx = cx - ax, acy = cy - ay, acz = cz - az;
  const double apx = px - ax, apy = py - ay, apz = pz - az;
  const double d1 = abx * apx + aby * apy + abz * apz;
  const double d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0.0 && d2 <= 0.0) {
    out_x = ax; out_y = ay; out_z = az;
    return apx * apx + apy * apy + apz * apz;
  }
  const double bpx = px - bx, bpy = py - by, bpz = pz - bz;
  const double d3 = abx * bpx + aby * bpy + abz * bpz;
  const double d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0.0 && d4 <= d3) {
    out_x = bx; out_y = by; out_z = bz;
    return bpx * bpx + bpy * bpy + bpz * bpz;
  }
  const double vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    const double v = d1 / (d1 - d3);
    out_x = ax + v * abx; out_y = ay + v * aby; out_z = az + v * abz;
    const double dx = px - out_x, dy = py - out_y, dz = pz - out_z;
    return dx * dx + dy * dy + dz * dz;
  }
  const double cpx = px - cx, cpy = py - cy, cpz = pz - cz;
  const double d5 = abx * cpx + aby * cpy + abz * cpz;
  const double d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0.0 && d5 <= d6) {
    out_x = cx; out_y = cy; out_z = cz;
    return cpx * cpx + cpy * cpy + cpz * cpz;
  }
  const double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    const double w = d2 / (d2 - d6);
    out_x = ax + w * acx; out_y = ay + w * acy; out_z = az + w * acz;
    const double dx = px - out_x, dy = py - out_y, dz = pz - out_z;
    return dx * dx + dy * dy + dz * dz;
  }
  const double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    out_x = bx + w * (cx - bx); out_y = by + w * (cy - by); out_z = bz + w * (cz - bz);
    const double dx = px - out_x, dy = py - out_y, dz = pz - out_z;
    return dx * dx + dy * dy + dz * dz;
  }
  const double denom = 1.0 / (va + vb + vc);
  const double v = vb * denom;
  const double w = vc * denom;
  out_x = ax + abx * v + acx * w;
  out_y = ay + aby * v + acy * w;
  out_z = az + abz * v + acz * w;
  const double dx = px - out_x, dy = py - out_y, dz = pz - out_z;
  return dx * dx + dy * dy + dz * dz;
}

} // namespace

// =============================================================================
// 6.4 Cloud-to-Cloud (C2C) Distance
// =============================================================================

DistanceStatsResult compute_c2c_distance(
    const PointCloud& reference,
    PointCloud& compared,
    const C2COptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds() * 1000.0;
  DistanceStatsResult res{};
  // Const view for reads: only scalar fields are added to `compared` (ADR-0002 column sharing).
  const PointCloud& cmp = compared;

  if (reference.empty() || compared.empty()) {
    res.error = "Reference and compared clouds must both be non-empty";
    return res;
  }

  StageProgress kd_progress(progress, "Building KD-tree", reference.size(), 0.0f, 0.3f);
  const auto kd_ptr = shared_kdtree(reference, cancel, &kd_progress);  // H-14: reused per version
  const KdTree3f& kd = *kd_ptr;
  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    return res;
  }

  const size_t n = compared.size();
  const uint32_t k_req = (opts.local_model == C2CLocalModel::None)
                             ? 1u
                             : std::clamp(opts.k_neighbors, 6u, 64u);
  const float max_dist = (opts.max_distance > 0.0f) ? opts.max_distance : 0.0f;

  // Double-precision shift reconciliation: query_in_ref = compared_local + (compared_shift - ref_shift)
  const double dsx = compared.global_shift[0] - reference.global_shift[0];
  const double dsy = compared.global_shift[1] - reference.global_shift[1];
  const double dsz = compared.global_shift[2] - reference.global_shift[2];

  AlignedBuffer<float> dist_buf(n);
  AlignedBuffer<float> dx_buf;
  AlignedBuffer<float> dy_buf;
  AlignedBuffer<float> dz_buf;
  if (opts.split_xyz) {
    dx_buf.resize(n);
    dy_buf.resize(n);
    dz_buf.resize(n);
  }

  auto& pool = ThreadPool::global();
  StageProgress dist_progress(progress, "Computing distances", n, 0.3f, 1.0f);
  pool.parallel_for(n, 2048, [&](size_t begin, size_t end, uint32_t) {
    uint32_t nn_idx[64];
    float nn_d2[64];

    for (size_t i = begin; i < end; ++i) {
      if ((i & 4095u) == 0u) {
        if (cancel && cancel->is_cancelled()) return;
        dist_progress.add(4096);
      }

      const double qx = static_cast<double>(cmp.x[i]) + dsx;
      const double qy = static_cast<double>(cmp.y[i]) + dsy;
      const double qz = static_cast<double>(cmp.z[i]) + dsz;

      const uint32_t found = kd.knn_search(
          static_cast<float>(qx), static_cast<float>(qy), static_cast<float>(qz),
          k_req, nn_idx, nn_d2);
      if (found == 0) {
        dist_buf[i] = std::numeric_limits<float>::quiet_NaN();
        if (opts.split_xyz) {
          dx_buf[i] = dy_buf[i] = dz_buf[i] = std::numeric_limits<float>::quiet_NaN();
        }
        continue;
      }

      const uint32_t i0 = nn_idx[0];
      double cx = reference.x[i0];
      double cy = reference.y[i0];
      double cz = reference.z[i0];
      double d2 = (qx - cx) * (qx - cx) + (qy - cy) * (qy - cy) + (qz - cz) * (qz - cz);

      if (opts.local_model != C2CLocalModel::None && found >= 3 && d2 > 1e-18) {
        // Compute local centroid and PCA frame
        double mx = 0.0, my = 0.0, mz = 0.0;
        for (uint32_t j = 0; j < found; ++j) {
          mx += reference.x[nn_idx[j]];
          my += reference.y[nn_idx[j]];
          mz += reference.z[nn_idx[j]];
        }
        const double inv_f = 1.0 / static_cast<double>(found);
        mx *= inv_f; my *= inv_f; mz *= inv_f;

        double cov[3][3] = {{0}};
        for (uint32_t j = 0; j < found; ++j) {
          const double vx = reference.x[nn_idx[j]] - mx;
          const double vy = reference.y[nn_idx[j]] - my;
          const double vz = reference.z[nn_idx[j]] - mz;
          cov[0][0] += vx * vx; cov[0][1] += vx * vy; cov[0][2] += vx * vz;
          cov[1][1] += vy * vy; cov[1][2] += vy * vz;
          cov[2][2] += vz * vz;
        }
        cov[1][0] = cov[0][1]; cov[2][0] = cov[0][2]; cov[2][1] = cov[1][2];

        double evals[3], evecs[3][3];
        eigen_sym3(cov, evals, evecs);
        const double nx = evecs[0][0], ny = evecs[1][0], nz = evecs[2][0];
        const double ux = evecs[0][2], uy = evecs[1][2], uz = evecs[2][2];
        const double vx_ax = evecs[0][1], vy_ax = evecs[1][1], vz_ax = evecs[2][1];

        if (opts.local_model == C2CLocalModel::LeastSquaresPlane) {
          const double h = (qx - mx) * nx + (qy - my) * ny + (qz - mz) * nz;
          const double px = qx - h * nx;
          const double py = qy - h * ny;
          const double pz = qz - h * nz;
          const double pd2 = h * h;
          if (pd2 < d2) {
            d2 = pd2;
            cx = px; cy = py; cz = pz;
          }
        } else if (opts.local_model == C2CLocalModel::Triangulation2D5 && found >= 4) {
          // Star fan around closest neighbor (nn_idx[0]) sorted by polar angle in local tangent plane
          struct AngPt { double ang; uint32_t idx; };
          AngPt ring[64];
          uint32_t rcnt = 0;
          const double ax = reference.x[i0], ay = reference.y[i0], az = reference.z[i0];
          for (uint32_t j = 1; j < found; ++j) {
            const uint32_t idx = nn_idx[j];
            const double rx = reference.x[idx] - ax;
            const double ry = reference.y[idx] - ay;
            const double rz = reference.z[idx] - az;
            const double pu = rx * ux + ry * uy + rz * uz;
            const double pv = rx * vx_ax + ry * vy_ax + rz * vz_ax;
            ring[rcnt++] = AngPt{std::atan2(pv, pu), idx};
          }
          std::sort(ring, ring + rcnt, [](const AngPt& a, const AngPt& b) { return a.ang < b.ang; });
          for (uint32_t j = 0; j < rcnt; ++j) {
            const uint32_t ib = ring[j].idx;
            const uint32_t ic = ring[(j + 1u) % rcnt].idx;
            double tx = 0, ty = 0, tz = 0;
            const double td2 = point_tri_dist2(
                qx, qy, qz,
                ax, ay, az,
                reference.x[ib], reference.y[ib], reference.z[ib],
                reference.x[ic], reference.y[ic], reference.z[ic],
                tx, ty, tz);
            if (td2 < d2) {
              d2 = td2;
              cx = tx; cy = ty; cz = tz;
            }
          }
        } else if (opts.local_model == C2CLocalModel::Quadric && found >= 6) {
          // Fit h(u,v) = c0 + c1*u + c2*v + c3*u^2 + c4*u*v + c5*v^2
          double AtA[6][6] = {{0}};
          double Atb[6] = {0};
          for (uint32_t j = 0; j < found; ++j) {
            const double rx = reference.x[nn_idx[j]] - mx;
            const double ry = reference.y[nn_idx[j]] - my;
            const double rz = reference.z[nn_idx[j]] - mz;
            const double u = rx * ux + ry * uy + rz * uz;
            const double v = rx * vx_ax + ry * vy_ax + rz * vz_ax;
            const double h = rx * nx + ry * ny + rz * nz;
            const double row[6] = {1.0, u, v, u * u, u * v, v * v};
            for (int a = 0; a < 6; ++a) {
              Atb[a] += row[a] * h;
              for (int b = a; b < 6; ++b) AtA[a][b] += row[a] * row[b];
            }
          }
          for (int a = 0; a < 6; ++a) {
            AtA[a][a] += 1e-8;
            for (int b = 0; b < a; ++b) AtA[a][b] = AtA[b][a];
          }
          double c[6] = {0};
          if (solve_6x6(AtA, Atb, c)) {
            const double rx = qx - mx, ry = qy - my, rz = qz - mz;
            const double uq = rx * ux + ry * uy + rz * uz;
            const double vq = rx * vx_ax + ry * vy_ax + rz * vz_ax;
            const double hq = rx * nx + ry * ny + rz * nz;
            const double h_fit = c[0] + c[1] * uq + c[2] * vq + c[3] * uq * uq + c[4] * uq * vq + c[5] * vq * vq;
            const double dh = hq - h_fit;
            const double qd2 = dh * dh;
            if (qd2 < d2) {
              d2 = qd2;
              cx = qx - dh * nx;
              cy = qy - dh * ny;
              cz = qz - dh * nz;
            }
          }
        }
      }

      double dist = std::sqrt(std::max(0.0, d2));
      if (max_dist > 0.0f && dist > static_cast<double>(max_dist)) {
        dist = static_cast<double>(max_dist);
      }
      dist_buf[i] = static_cast<float>(dist);
      if (opts.split_xyz) {
        dx_buf[i] = static_cast<float>(qx - cx);
        dy_buf[i] = static_cast<float>(qy - cy);
        dz_buf[i] = static_cast<float>(qz - cz);
      }
    }
  }, cancel);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    return res;
  }

  compute_array_stats(dist_buf, res);
  compared.scalar_fields.reserve(compared.scalar_fields.size() + (opts.split_xyz ? 4 : 1));
  upsert_scalar_field(compared, "C2C_Distance", std::move(dist_buf));
  res.primary_scalar_field = "C2C_Distance";
  res.scalar_fields_added.push_back("C2C_Distance");

  if (opts.split_xyz) {
    upsert_scalar_field(compared, "C2C_dX", std::move(dx_buf));
    upsert_scalar_field(compared, "C2C_dY", std::move(dy_buf));
    upsert_scalar_field(compared, "C2C_dZ", std::move(dz_buf));
    res.scalar_fields_added.push_back("C2C_dX");
    res.scalar_fields_added.push_back("C2C_dY");
    res.scalar_fields_added.push_back("C2C_dZ");
  }

  res.ok = true;
  res.elapsed_ms = now_seconds() * 1000.0 - t0;
  return res;
}

// =============================================================================
// 6.5 Cloud-to-Mesh (C2M) Signed Distance
// =============================================================================

DistanceStatsResult compute_c2m_distance(
    const TriangleMesh& mesh,
    const MeshBvh& bvh,
    PointCloud& compared,
    const C2MOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds() * 1000.0;
  DistanceStatsResult res{};
  const PointCloud& cmp = compared;  // const view for reads (see C2C)

  if (mesh.empty() || bvh.empty() || compared.empty()) {
    res.error = "Mesh, BVH, and compared cloud must all be non-empty";
    return res;
  }

  const size_t n = compared.size();
  const float max_d2 = (opts.max_distance > 0.0f)
                           ? (opts.max_distance * opts.max_distance)
                           : 1e30f;

  // Reconcile double[3] Global Shifts between compared cloud and reference mesh
  const double dsx = compared.global_shift[0] - mesh.global_shift[0];
  const double dsy = compared.global_shift[1] - mesh.global_shift[1];
  const double dsz = compared.global_shift[2] - mesh.global_shift[2];

  AlignedBuffer<float> dist_buf(n);

  auto& pool = ThreadPool::global();
  StageProgress dist_progress(progress, "Computing distances", n, 0.0f, 1.0f);
  dist_progress.begin();
  pool.parallel_for(n, 2048, [&](size_t begin, size_t end, uint32_t) {
    for (size_t i = begin; i < end; ++i) {
      if ((i & 4095u) == 0u) {
        if (cancel && cancel->is_cancelled()) return;
        dist_progress.add(4096);
      }

      const float qx = static_cast<float>(static_cast<double>(cmp.x[i]) + dsx);
      const float qy = static_cast<float>(static_cast<double>(cmp.y[i]) + dsy);
      const float qz = static_cast<float>(static_cast<double>(cmp.z[i]) + dsz);

      const MeshClosestHit hit = bvh.closest_point(mesh, qx, qy, qz, max_d2);
      if (!hit.hit) {
        dist_buf[i] = std::numeric_limits<float>::quiet_NaN();
      } else if (opts.signed_distance) {
        dist_buf[i] = opts.flip_normals ? -hit.signed_distance : hit.signed_distance;
      } else {
        dist_buf[i] = std::sqrt(std::max(0.0f, hit.dist2));
      }
    }
  }, cancel);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    return res;
  }

  compute_array_stats(dist_buf, res);
  const std::string sf_name = opts.signed_distance ? "C2M_SignedDistance" : "C2M_UnsignedDistance";
  upsert_scalar_field(compared, sf_name, std::move(dist_buf));
  res.primary_scalar_field = sf_name;
  res.scalar_fields_added.push_back(sf_name);
  res.ok = true;
  res.elapsed_ms = now_seconds() * 1000.0 - t0;
  return res;
}

// =============================================================================
// 6.6 M3C2 Distance Algorithm (Lague et al., 2013)
// =============================================================================

DistanceStatsResult compute_m3c2_distance(
    PointCloud& cloud1,
    const PointCloud& cloud2,
    const M3C2Options& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds() * 1000.0;
  DistanceStatsResult res{};
  const PointCloud& c1 = cloud1;  // const view for reads (see C2C)

  if (cloud1.empty() || cloud2.empty()) {
    res.error = "Both M3C2 clouds must be non-empty";
    return res;
  }
  if (opts.normal_scale <= 0.0f || opts.proj_scale <= 0.0f || opts.max_depth <= 0.0f) {
    res.error = "M3C2 scales (normal_scale, proj_scale, max_depth) must be > 0";
    return res;
  }

  StageProgress kd1_progress(progress, "Building KD-tree (cloud 1)", cloud1.size(), 0.0f, 0.15f);
  const auto kd1_ptr = shared_kdtree(c1, cancel, &kd1_progress);  // H-14: reused per version
  const KdTree3f& kd1 = *kd1_ptr;
  if (cancel && cancel->is_cancelled()) { res.cancelled = true; return res; }
  StageProgress kd2_progress(progress, "Building KD-tree (cloud 2)", cloud2.size(), 0.15f, 0.3f);
  const auto kd2_ptr = shared_kdtree(cloud2, cancel, &kd2_progress);
  const KdTree3f& kd2 = *kd2_ptr;
  if (cancel && cancel->is_cancelled()) { res.cancelled = true; return res; }

  const size_t n = cloud1.size();
  const float r_norm = opts.normal_scale * 0.5f;
  const float r_norm2 = r_norm * r_norm;
  const double r_proj = static_cast<double>(opts.proj_scale) * 0.5;
  const double max_depth = static_cast<double>(opts.max_depth);
  const double reg2 = static_cast<double>(opts.registration_error) * static_cast<double>(opts.registration_error);
  const uint32_t min_pts = std::max(1u, opts.min_points_per_cloud);

  // Preferred normal orientation vector (normalized)
  double pref_x = opts.preferred_orientation[0];
  double pref_y = opts.preferred_orientation[1];
  double pref_z = opts.preferred_orientation[2];
  const double pref_len = std::sqrt(pref_x * pref_x + pref_y * pref_y + pref_z * pref_z);
  if (pref_len > 1e-12) {
    pref_x /= pref_len; pref_y /= pref_len; pref_z /= pref_len;
  } else {
    pref_x = 0.0; pref_y = 0.0; pref_z = 1.0;
  }

  const bool reuse_normals = opts.use_cloud1_normals && cloud1.has_normals();

  // Double-precision shift reconciliation: query_in_c2 = c1_local + (c1_shift - c2_shift)
  const double dsx = cloud1.global_shift[0] - cloud2.global_shift[0];
  const double dsy = cloud1.global_shift[1] - cloud2.global_shift[1];
  const double dsz = cloud1.global_shift[2] - cloud2.global_shift[2];

  AlignedBuffer<float> dist_buf(n);
  AlignedBuffer<float> lod_buf(n);
  AlignedBuffer<float> sig_buf(n);
  AlignedBuffer<float> rough1_buf(n);
  AlignedBuffer<float> rough2_buf(n);

  const float nan_f = std::numeric_limits<float>::quiet_NaN();

  auto& pool = ThreadPool::global();
  StageProgress dist_progress(progress, "M3C2 distances", n, 0.3f, 1.0f);
  pool.parallel_for(n, 2048, [&](size_t begin, size_t end, uint32_t) {
    for (size_t i = begin; i < end; ++i) {
      if ((i & 1023u) == 0u) {
        if (cancel && cancel->is_cancelled()) return;
        dist_progress.add(1024);
      }

      const float q1x = c1.x[i];
      const float q1y = c1.y[i];
      const float q1z = c1.z[i];

      // 1. Multi-scale normal at scale D on Cloud 1 (zero-alloc contiguous SoA covariance)
      double nx = pref_x, ny = pref_y, nz = pref_z;
      if (reuse_normals) {
        const double l = std::sqrt(
            static_cast<double>(c1.nx[i]) * c1.nx[i] +
            static_cast<double>(c1.ny[i]) * c1.ny[i] +
            static_cast<double>(c1.nz[i]) * c1.nz[i]);
        if (l > 1e-9) {
          nx = c1.nx[i] / l;
          ny = c1.ny[i] / l;
          nz = c1.nz[i] / l;
        }
      } else {
        double cov[3][3];
        if (kd1.radius_covariance(q1x, q1y, q1z, r_norm2, cov) >= 3) {
          double evals[3], evecs[3][3];
          eigen_sym3(cov, evals, evecs);
          nx = evecs[0][0]; ny = evecs[1][0]; nz = evecs[2][0];
          if (nx * pref_x + ny * pref_y + nz * pref_z < 0.0) {
            nx = -nx; ny = -ny; nz = -nz;
          }
        }
      }

      // 2. Cylinder projection on Cloud 1 (exact OBB-culled KD-tree traversal)
      const auto s1 = kd1.cylinder_projection_stats(
          static_cast<double>(q1x), static_cast<double>(q1y), static_cast<double>(q1z),
          nx, ny, nz, r_proj, max_depth);

      // 3. Cylinder projection on Cloud 2 (with global shift reconciliation)
      const double q2x = static_cast<double>(q1x) + dsx;
      const double q2y = static_cast<double>(q1y) + dsy;
      const double q2z = static_cast<double>(q1z) + dsz;
      const auto s2 = kd2.cylinder_projection_stats(
          q2x, q2y, q2z, nx, ny, nz, r_proj, max_depth);

      const uint32_t n1 = s1.count;
      const uint32_t n2 = s2.count;
      if (n1 < min_pts || n2 < min_pts) {
        dist_buf[i] = nan_f;
        lod_buf[i] = nan_f;
        sig_buf[i] = 0.0f;
        rough1_buf[i] = nan_f;
        rough2_buf[i] = nan_f;
        continue;
      }

      const double var1 = (n1 >= 2) ? (s1.m2 / static_cast<double>(n1 - 1)) : 0.0;
      const double var2 = (n2 >= 2) ? (s2.m2 / static_cast<double>(n2 - 1)) : 0.0;
      const double dist = s2.mean - s1.mean;
      const double lod95 = 1.96 * std::sqrt(
          (n1 >= 2 ? var1 / static_cast<double>(n1) : 0.0) +
          (n2 >= 2 ? var2 / static_cast<double>(n2) : 0.0) +
          reg2);

      dist_buf[i] = static_cast<float>(dist);
      lod_buf[i] = static_cast<float>(lod95);
      sig_buf[i] = (std::abs(dist) > lod95) ? 1.0f : 0.0f;
      rough1_buf[i] = static_cast<float>(std::sqrt(std::max(0.0, var1)));
      rough2_buf[i] = static_cast<float>(std::sqrt(std::max(0.0, var2)));
    }
  }, cancel);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    return res;
  }

  compute_array_stats(dist_buf, res);
  cloud1.scalar_fields.reserve(cloud1.scalar_fields.size() + 5);
  upsert_scalar_field(cloud1, "M3C2_Distance", std::move(dist_buf));
  upsert_scalar_field(cloud1, "M3C2_Uncertainty", std::move(lod_buf));
  upsert_scalar_field(cloud1, "M3C2_SignificantChange", std::move(sig_buf));
  upsert_scalar_field(cloud1, "M3C2_Roughness1", std::move(rough1_buf));
  upsert_scalar_field(cloud1, "M3C2_Roughness2", std::move(rough2_buf));

  res.primary_scalar_field = "M3C2_Distance";
  res.scalar_fields_added = {
      "M3C2_Distance",
      "M3C2_Uncertainty",
      "M3C2_SignificantChange",
      "M3C2_Roughness1",
      "M3C2_Roughness2"};
  res.ok = true;
  res.elapsed_ms = now_seconds() * 1000.0 - t0;
  return res;
}

} // namespace cnori
