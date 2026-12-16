// H-10: radius neighbourhoods are complete. `KdTree3f::radius_search(..., max_out)` returns the
// FIRST max_out points found in tree order (a spatially clustered subset), not the nearest ones, so
// every geometric computation must use the full radius result. Each section compares an algorithm
// with a brute-force reference over ALL points within the radius, on a dense curved surface where
// a capped (clustered) subset gives clearly different answers.
#include <catch2/catch_test_macros.hpp>

#include "cnori/comparison.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/processing.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace {

// Paraboloid z = 0.5 (x^2 + y^2) + dz over [-1, 1]^2 with a little noise: dense (n / 4 per m^2) and
// curved, so the normal, covariance and averages of a clustered subset differ from the full disc.
cnori::PointCloud make_paraboloid(size_t n, uint32_t seed, float dz = 0.0f) {
  cnori::PointCloud c;
  c.name = "paraboloid";
  c.resize_xyz_uninitialized(n);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::normal_distribution<float> noise(0.0f, 0.002f);
  for (size_t i = 0; i < n; ++i) {
    const float x = u(rng);
    const float y = u(rng);
    c.x[i] = x;
    c.y[i] = y;
    c.z[i] = 0.5f * (x * x + y * y) + dz + noise(rng);
  }
  c.recompute_bounds();
  return c;
}

std::vector<uint32_t> brute_radius(const cnori::PointCloud& c, float qx, float qy, float qz, float r2) {
  std::vector<uint32_t> out;
  for (size_t j = 0; j < c.size(); ++j) {
    const float dx = c.x[j] - qx, dy = c.y[j] - qy, dz = c.z[j] - qz;
    if (dx * dx + dy * dy + dz * dz <= r2) out.push_back(static_cast<uint32_t>(j));
  }
  return out;
}

struct Pca {
  double mean[3];
  double evals[3];      // ascending
  double normal[3];     // eigenvector of the smallest eigenvalue
};

// Cyclic Jacobi on the (population) covariance: an independent reference, not the SIMD solver.
Pca brute_pca(const cnori::PointCloud& c, const std::vector<uint32_t>& idx) {
  Pca p{};
  for (uint32_t j : idx) { p.mean[0] += c.x[j]; p.mean[1] += c.y[j]; p.mean[2] += c.z[j]; }
  for (double& m : p.mean) m /= static_cast<double>(idx.size());
  double a[3][3] = {};
  for (uint32_t j : idx) {
    const double d[3] = {c.x[j] - p.mean[0], c.y[j] - p.mean[1], c.z[j] - p.mean[2]};
    for (int r = 0; r < 3; ++r)
      for (int s = 0; s < 3; ++s) a[r][s] += d[r] * d[s];
  }
  for (auto& row : a)
    for (double& v : row) v /= static_cast<double>(idx.size());
  double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int sweep = 0; sweep < 50; ++sweep) {
    for (int pi = 0; pi < 2; ++pi) {
      for (int q = pi + 1; q < 3; ++q) {
        if (std::fabs(a[pi][q]) < 1e-30) continue;
        const double theta = (a[q][q] - a[pi][pi]) / (2.0 * a[pi][q]);
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
        const double cs = 1.0 / std::sqrt(t * t + 1.0), sn = t * cs;
        for (int k = 0; k < 3; ++k) {
          const double akp = a[k][pi], akq = a[k][q];
          a[k][pi] = cs * akp - sn * akq;
          a[k][q] = sn * akp + cs * akq;
        }
        for (int k = 0; k < 3; ++k) {
          const double apk = a[pi][k], aqk = a[q][k];
          a[pi][k] = cs * apk - sn * aqk;
          a[q][k] = sn * apk + cs * aqk;
        }
        for (int k = 0; k < 3; ++k) {
          const double vkp = v[k][pi], vkq = v[k][q];
          v[k][pi] = cs * vkp - sn * vkq;
          v[k][q] = sn * vkp + cs * vkq;
        }
      }
    }
  }
  int order[3] = {0, 1, 2};
  std::sort(order, order + 3, [&](int l, int r) { return a[l][l] < a[r][r]; });
  for (int k = 0; k < 3; ++k) p.evals[k] = a[order[k]][order[k]];
  for (int k = 0; k < 3; ++k) p.normal[k] = v[k][order[0]];
  return p;
}

std::vector<size_t> sample_interior(const cnori::PointCloud& c, size_t count, float margin) {
  std::vector<size_t> out;
  for (size_t i = 0; i < c.size() && out.size() < count; i += 97) {
    if (std::fabs(c.x[i]) < 1.0f - margin && std::fabs(c.y[i]) < 1.0f - margin) out.push_back(i);
  }
  return out;
}

const float* field(const cnori::PointCloud& c, const std::string& name) {
  const auto* sf = c.find_scalar_field(name);
  REQUIRE(sf != nullptr);
  return sf->values.data();
}

}  // namespace

TEST_CASE("H-10: radius neighbourhoods are complete (dense clouds vs brute force)", "[h10]") {
  constexpr float kR = 0.15f;  // ~700 neighbours at 10k pts/m^2: far above the old 64 / 128 caps
  constexpr float kR2 = kR * kR;
  auto cloud = make_paraboloid(40'000, 7);
  const auto probes = sample_interior(cloud, 120, kR);
  REQUIRE(probes.size() >= 100);

  SECTION("geometric features: neighbour count, surface variation, roughness") {
    const auto res = cnori::compute_geometric_features(
        cloud, kR, cnori::GF_NeighborCount | cnori::GF_SurfaceVariation | cnori::GF_Roughness);
    REQUIRE(res.ok);
    const float* cnt = field(cloud, "NumberOfNeighbors");
    const float* svar = field(cloud, "SurfaceVariation");
    const float* rough = field(cloud, "Roughness");
    for (size_t i : probes) {
      const auto nb = brute_radius(cloud, cloud.x[i], cloud.y[i], cloud.z[i], kR2);
      REQUIRE(nb.size() > 300);
      REQUIRE(cnt[i] == static_cast<float>(nb.size()));
      const Pca p = brute_pca(cloud, nb);
      const double ref_svar = p.evals[0] / (p.evals[0] + p.evals[1] + p.evals[2]);
      REQUIRE(std::fabs(svar[i] - ref_svar) <= 0.02 * ref_svar + 1e-6);
      const double d[3] = {cloud.x[i] - p.mean[0], cloud.y[i] - p.mean[1], cloud.z[i] - p.mean[2]};
      const double ref_rough = std::fabs(d[0] * p.normal[0] + d[1] * p.normal[1] + d[2] * p.normal[2]);
      REQUIRE(std::fabs(rough[i] - ref_rough) <= 2e-4);
    }
  }

  SECTION("normals (radius mode) are the PCA normal of the full disc") {
    cnori::NormalEstimationOptions opts;
    opts.use_knn = false;
    opts.radius = kR;
    opts.orient = cnori::NormalOrientMode::PlusZ;
    const auto res = cnori::estimate_normals(cloud, opts);
    REQUIRE(res.ok);
    for (size_t i : probes) {
      const Pca p = brute_pca(cloud, brute_radius(cloud, cloud.x[i], cloud.y[i], cloud.z[i], kR2));
      const double dot = cloud.nx[i] * p.normal[0] + cloud.ny[i] * p.normal[1] + cloud.nz[i] * p.normal[2];
      REQUIRE(std::fabs(dot) >= 1.0 - 1e-5);
    }
  }

  SECTION("noise filter (radius mode) removes what the full-disc plane residuals say") {
    std::vector<double> errs;
    errs.reserve(cloud.size());
    for (size_t i = 0; i < cloud.size(); ++i) {
      const auto nb = brute_radius(cloud, cloud.x[i], cloud.y[i], cloud.z[i], kR2);
      const Pca p = brute_pca(cloud, nb);
      const double d[3] = {cloud.x[i] - p.mean[0], cloud.y[i] - p.mean[1], cloud.z[i] - p.mean[2]};
      errs.push_back(std::fabs(d[0] * p.normal[0] + d[1] * p.normal[1] + d[2] * p.normal[2]));
    }
    std::vector<double> sorted = errs;
    std::nth_element(sorted.begin(), sorted.begin() + sorted.size() * 3 / 4, sorted.end());
    const double thr = sorted[sorted.size() * 3 / 4];
    const auto expected = static_cast<uint64_t>(std::count_if(errs.begin(), errs.end(), [&](double e) { return e > thr; }));

    cnori::NoiseFilterOptions opts;
    opts.use_knn = false;
    opts.radius = kR;
    opts.relative_error = false;
    opts.max_error = thr;
    const auto res = cnori::filter_noise_plane(cloud, opts);
    REQUIRE(res.ok);
    // Float vs double residuals may flip a few points sitting exactly at the threshold.
    const auto diff = res.removed_count > expected ? res.removed_count - expected : expected - res.removed_count;
    REQUIRE(diff <= cloud.size() / 200);
  }

  SECTION("SF calculator: gaussian_smooth and gradient average the full radius") {
    REQUIRE(cnori::evaluate_sf_expression(cloud, "X*X + Y*Y", "f").ok);
    REQUIRE(cnori::evaluate_sf_expression(cloud, "gaussian_smooth(f, 0.06)", "smooth").ok);  // radius 2.5 sigma = kR
    REQUIRE(cnori::evaluate_sf_expression(cloud, "gradient(f, 0.15)", "grad").ok);
    const float* f = field(cloud, "f");
    const float* smooth = field(cloud, "smooth");
    const float* grad = field(cloud, "grad");
    const double inv_2s2 = 1.0 / (2.0 * 0.06 * 0.06);
    for (size_t i : probes) {
      const auto nb = brute_radius(cloud, cloud.x[i], cloud.y[i], cloud.z[i], kR2);
      double ws = 0, vs = 0, gxn = 0, gyn = 0, gzn = 0, wx = 0, wy = 0, wz = 0;
      for (uint32_t p : nb) {
        const double dx = cloud.x[p] - cloud.x[i], dy = cloud.y[p] - cloud.y[i], dz = cloud.z[p] - cloud.z[i];
        const double d2 = static_cast<double>(static_cast<float>(dx * dx + dy * dy + dz * dz));
        const double w = std::exp(-d2 * inv_2s2);
        ws += w;
        vs += w * f[p];
        if (d2 < 1e-10) continue;
        const double df = static_cast<double>(f[p] - f[i]);
        gxn += df * dx / d2; gyn += df * dy / d2; gzn += df * dz / d2;
        wx += dx * dx / d2; wy += dy * dy / d2; wz += dz * dz / d2;
      }
      REQUIRE(std::fabs(smooth[i] - vs / ws) <= 1e-5);
      const double gx = gxn / wx, gy = gyn / wy, gz = wz > 1e-6 ? gzn / wz : 0.0;
      const double ref_grad = std::sqrt(gx * gx + gy * gy + gz * gz);
      REQUIRE(std::fabs(grad[i] - ref_grad) <= 1e-3 * ref_grad + 1e-5);
    }
  }
}

TEST_CASE("H-10: M3C2 cylinders use every point (uncertainty from the true counts)", "[h10]") {
  // ~15k pts/m^2: a cylinder's bounding sphere (r = 0.335) holds ~5k points, above the old 2048 cap.
  auto c1 = make_paraboloid(60'000, 11);
  const auto c2 = make_paraboloid(60'000, 12, 0.1f);
  cnori::M3C2Options opts;
  opts.normal_scale = 0.3f;
  opts.proj_scale = 0.3f;
  opts.max_depth = 0.3f;
  const auto res = cnori::compute_m3c2_distance(c1, c2, opts);
  REQUIRE(res.ok);
  const float* dist = field(c1, "M3C2_Distance");
  const float* lod = field(c1, "M3C2_Uncertainty");

  const double r_norm2 = 0.15 * 0.15, r_proj2 = 0.15 * 0.15;
  const float r_sph2 = static_cast<float>(r_proj2 + 0.3 * 0.3);
  const auto probes = sample_interior(c1, 60, 0.4f);
  REQUIRE(probes.size() >= 40);
  for (size_t i : probes) {
    const float qx = c1.x[i], qy = c1.y[i], qz = c1.z[i];
    Pca p = brute_pca(c1, brute_radius(c1, qx, qy, qz, static_cast<float>(r_norm2)));
    if (p.normal[2] < 0) for (double& v : p.normal) v = -v;
    auto cyl = [&](const cnori::PointCloud& c, double& mean, double& var) {
      std::vector<double> ts;
      for (uint32_t j : brute_radius(c, qx, qy, qz, r_sph2)) {
        const double rx = c.x[j] - qx, ry = c.y[j] - qy, rz = c.z[j] - qz;
        const double t = rx * p.normal[0] + ry * p.normal[1] + rz * p.normal[2];
        if (std::fabs(t) > 0.3) continue;
        const double px = rx - t * p.normal[0], py = ry - t * p.normal[1], pz = rz - t * p.normal[2];
        if (px * px + py * py + pz * pz > r_proj2) continue;
        ts.push_back(t);
      }
      mean = 0;
      for (double t : ts) mean += t;
      mean /= static_cast<double>(ts.size());
      var = 0;
      for (double t : ts) var += (t - mean) * (t - mean);
      var /= static_cast<double>(ts.size() - 1);
      return ts.size();
    };
    double m1, v1, m2, v2;
    const size_t n1 = cyl(c1, m1, v1);
    const size_t n2 = cyl(c2, m2, v2);
    REQUIRE(n1 > 500);
    const double ref_lod = 1.96 * std::sqrt(v1 / static_cast<double>(n1) + v2 / static_cast<double>(n2));
    REQUIRE(std::fabs(dist[i] - (m2 - m1)) <= 2e-4);
    REQUIRE(std::fabs(lod[i] - ref_lod) <= 0.01 * ref_lod);
  }
}
