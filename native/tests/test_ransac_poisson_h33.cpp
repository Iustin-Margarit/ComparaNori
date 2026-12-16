// H-33: ground-truth tests for RANSAC cones and tori (never tested before) and Screened Poisson on
// an open scan. Each surface is sampled from known parameters; the detector must recover them.

#include <catch2/catch_test_macros.hpp>

#include "cnori/reconstruction.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct V3 {
  double x, y, z;
};
V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double len(V3 a) { return std::sqrt(dot(a, a)); }
V3 unit(V3 a) { return a * (1.0 / len(a)); }
V3 of(const std::array<double, 3>& a) { return {a[0], a[1], a[2]}; }

void basis(V3 a, V3& u, V3& v) {
  const V3 t = std::fabs(a.x) < 0.9 ? V3{1, 0, 0} : V3{0, 1, 0};
  u = unit(cross(a, t));
  v = cross(a, u);
}

/// Angle between two axes, ignoring their sign, in degrees.
double axis_angle_deg(V3 a, V3 b) {
  return std::acos(std::min(1.0, std::fabs(dot(unit(a), unit(b))))) * 180.0 / kPi;
}

/// Distance from point p to the line through c along a.
double dist_to_line(V3 p, V3 c, V3 a) {
  const V3 r = p - c;
  return len(r - unit(a) * dot(r, unit(a)));
}

struct Builder {
  std::vector<V3> p, n;
  void add(V3 point, V3 normal) {
    p.push_back(point);
    n.push_back(normal);
  }
  cnori::PointCloud cloud(bool with_normals) const {
    cnori::PointCloud c;
    c.resize_xyz_uninitialized(p.size());
    if (with_normals) c.enable_normals_uninitialized(p.size());
    for (size_t i = 0; i < p.size(); ++i) {
      c.x[i] = static_cast<float>(p[i].x);
      c.y[i] = static_cast<float>(p[i].y);
      c.z[i] = static_cast<float>(p[i].z);
      if (with_normals) {
        c.nx[i] = static_cast<float>(n[i].x);
        c.ny[i] = static_cast<float>(n[i].y);
        c.nz[i] = static_cast<float>(n[i].z);
      }
    }
    c.recompute_bounds();
    return c;
  }
};

struct ConeTruth {
  V3 apex{2.0, -1.0, 3.0};
  V3 axis = unit({0.3, 0.2, 1.0});
  double half_angle_deg = 25.0;
  double h0 = 0.8, h1 = 4.0;  // distance from the apex along the axis
};

/// Area-uniform samples on a cone frustum with outward normals and isotropic noise.
Builder sample_cone(const ConeTruth& t, size_t count, double noise, uint32_t seed) {
  Builder b;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> g(0.0, noise > 0 ? noise : 1.0);
  V3 u, v;
  basis(t.axis, u, v);
  const double a = t.half_angle_deg * kPi / 180.0;
  for (size_t i = 0; i < count; ++i) {
    const double h = std::sqrt(t.h0 * t.h0 + u01(rng) * (t.h1 * t.h1 - t.h0 * t.h0));
    const double th = 2.0 * kPi * u01(rng);
    const V3 radial = u * std::cos(th) + v * std::sin(th);
    V3 p = t.apex + t.axis * h + radial * (h * std::tan(a));
    if (noise > 0) p = p + V3{g(rng), g(rng), g(rng)};
    b.add(p, radial * std::cos(a) - t.axis * std::sin(a));
  }
  return b;
}

struct TorusTruth {
  V3 center{-3.0, 4.0, 1.0};
  V3 axis = unit({-0.4, 0.25, 1.0});
  double major = 3.0, minor = 0.6;
};

/// Area-uniform samples on a torus (rejection on the circumference factor) with outward normals.
Builder sample_torus(const TorusTruth& t, size_t count, double noise, uint32_t seed) {
  Builder b;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> g(0.0, noise > 0 ? noise : 1.0);
  V3 u, v;
  basis(t.axis, u, v);
  while (b.p.size() < count) {
    const double th = 2.0 * kPi * u01(rng);
    const double ph = 2.0 * kPi * u01(rng);
    if (u01(rng) * (t.major + t.minor) > t.major + t.minor * std::cos(ph)) continue;
    const V3 radial = u * std::cos(th) + v * std::sin(th);
    const V3 normal = radial * std::cos(ph) + t.axis * std::sin(ph);
    V3 p = t.center + radial * t.major + normal * t.minor;
    if (noise > 0) p = p + V3{g(rng), g(rng), g(rng)};
    b.add(p, normal);
  }
  return b;
}

cnori::RansacParams only(cnori::PrimitiveType type) {
  cnori::RansacParams rp;
  rp.detect_planes = type == cnori::PrimitiveType::Plane;
  rp.detect_spheres = type == cnori::PrimitiveType::Sphere;
  rp.detect_cylinders = type == cnori::PrimitiveType::Cylinder;
  rp.detect_cones = type == cnori::PrimitiveType::Cone;
  rp.detect_tori = type == cnori::PrimitiveType::Torus;
  rp.epsilon = 0.03f;
  rp.bitmap_epsilon = 0.3f;
  rp.normal_threshold_deg = 20.0f;
  rp.min_support_points = 1000;
  rp.max_primitives = 3;
  rp.spawn_primitive_meshes = true;
  return rp;
}

void check_cone(const cnori::RansacResult& res, const ConeTruth& t, size_t count) {
  REQUIRE(res.ok);
  REQUIRE_FALSE(res.primitives.empty());
  const auto& c = res.primitives.front();
  INFO("apex " << c.center[0] << " " << c.center[1] << " " << c.center[2] << ", axis " << c.axis[0] << " "
               << c.axis[1] << " " << c.axis[2] << ", half angle " << c.half_angle_deg << ", inliers "
               << c.inlier_count << ", rms " << c.rms_error << ", extent " << c.extent_min << " .. " << c.extent_max);
  CHECK(c.type == cnori::PrimitiveType::Cone);
  CHECK(len(of(c.center) - t.apex) < 0.005);
  CHECK(axis_angle_deg(of(c.axis), t.axis) < 0.2);
  CHECK(std::fabs(c.half_angle_deg - t.half_angle_deg) < 0.1);
  CHECK(c.inlier_count >= count * 95 / 100);
  CHECK(c.extent_min > t.h0 - 0.1);
  CHECK(c.extent_max < t.h1 + 0.1);
}

void check_torus(const cnori::RansacResult& res, const TorusTruth& t, size_t count) {
  REQUIRE(res.ok);
  REQUIRE_FALSE(res.primitives.empty());
  const auto& c = res.primitives.front();
  INFO("center " << c.center[0] << " " << c.center[1] << " " << c.center[2] << ", axis " << c.axis[0] << " "
                 << c.axis[1] << " " << c.axis[2] << ", R " << c.radius << ", r " << c.minor_radius << ", inliers "
                 << c.inlier_count << ", rms " << c.rms_error);
  CHECK(c.type == cnori::PrimitiveType::Torus);
  CHECK(len(of(c.center) - t.center) < 0.005);
  CHECK(axis_angle_deg(of(c.axis), t.axis) < 0.2);
  CHECK(std::fabs(c.radius - t.major) < 0.005);
  CHECK(std::fabs(c.minor_radius - t.minor) < 0.003);
  CHECK(c.inlier_count >= count * 95 / 100);
}

}  // namespace

TEST_CASE("H-33: RANSAC recovers a tilted cone: apex, axis, half angle, extent", "[h33][ransac]") {
  const ConeTruth t;
  const size_t count = 6000;
  SECTION("exact normals, 3 mm noise") {
    check_cone(cnori::detect_ransac_primitives(sample_cone(t, count, 0.003, 7u).cloud(true), only(cnori::PrimitiveType::Cone)), t, count);
  }
  SECTION("estimated normals, 3 mm noise") {
    check_cone(cnori::detect_ransac_primitives(sample_cone(t, count, 0.003, 8u).cloud(false), only(cnori::PrimitiveType::Cone)), t, count);
  }
  SECTION("several seeds") {
    for (uint32_t seed = 1; seed <= 5; ++seed) {
      auto rp = only(cnori::PrimitiveType::Cone);
      rp.seed = seed * 101u;
      check_cone(cnori::detect_ransac_primitives(sample_cone(t, count, 0.003, seed).cloud(true), rp), t, count);
    }
  }
}

TEST_CASE("H-33: RANSAC recovers a tilted torus: center, axis, both radii", "[h33][ransac]") {
  const TorusTruth t;
  const size_t count = 10000;
  SECTION("exact normals, 3 mm noise") {
    check_torus(cnori::detect_ransac_primitives(sample_torus(t, count, 0.003, 7u).cloud(true), only(cnori::PrimitiveType::Torus)), t, count);
  }
  SECTION("estimated normals, 3 mm noise") {
    check_torus(cnori::detect_ransac_primitives(sample_torus(t, count, 0.003, 8u).cloud(false), only(cnori::PrimitiveType::Torus)), t, count);
  }
  SECTION("several seeds") {
    for (uint32_t seed = 1; seed <= 5; ++seed) {
      auto rp = only(cnori::PrimitiveType::Torus);
      rp.seed = seed * 101u;
      check_torus(cnori::detect_ransac_primitives(sample_torus(t, count, 0.003, seed).cloud(true), rp), t, count);
    }
  }
}

TEST_CASE("H-33: a scene with a plane, a cone and a torus is split into the right shapes", "[h33][ransac]") {
  Builder all;
  {  // ground plane z = -2 under both shapes
    std::mt19937 rng(3u);
    std::uniform_real_distribution<double> ux(-8.0, 6.0), uy(-3.0, 9.0);
    for (int i = 0; i < 6000; ++i) all.add({ux(rng), uy(rng), -2.0}, {0, 0, 1});
  }
  const ConeTruth cone;
  const TorusTruth torus;
  const auto c = sample_cone(cone, 6000, 0.002, 11u);
  const auto tr = sample_torus(torus, 10000, 0.002, 12u);
  for (size_t i = 0; i < c.p.size(); ++i) all.add(c.p[i], c.n[i]);
  for (size_t i = 0; i < tr.p.size(); ++i) all.add(tr.p[i], tr.n[i]);

  auto rp = only(cnori::PrimitiveType::Plane);
  rp.detect_cones = true;
  rp.detect_tori = true;
  rp.max_primitives = 6;
  const auto res = cnori::detect_ransac_primitives(all.cloud(true), rp);
  REQUIRE(res.ok);
  size_t planes = 0, cones = 0, tori = 0;
  for (const auto& p : res.primitives) {
    INFO(p.name << " inliers " << p.inlier_count);
    if (p.type == cnori::PrimitiveType::Plane) {
      ++planes;
      CHECK(axis_angle_deg(of(p.axis), {0, 0, 1}) < 0.5);
    } else if (p.type == cnori::PrimitiveType::Cone) {
      ++cones;
      CHECK(len(of(p.center) - cone.apex) < 0.005);
      CHECK(axis_angle_deg(of(p.axis), cone.axis) < 0.2);
      CHECK(std::fabs(p.half_angle_deg - cone.half_angle_deg) < 0.1);
    } else if (p.type == cnori::PrimitiveType::Torus) {
      ++tori;
      CHECK(len(of(p.center) - torus.center) < 0.005);
      CHECK(axis_angle_deg(of(p.axis), torus.axis) < 0.2);
      CHECK(std::fabs(p.radius - torus.major) < 0.005);
      CHECK(std::fabs(p.minor_radius - torus.minor) < 0.003);
    }
  }
  CHECK(planes == 1);
  CHECK(cones == 1);
  CHECK(tori == 1);
  CHECK(res.assigned_points >= (6000 + 6000 + 10000) * 95 / 100);
}

namespace {

/// An open terrain-like scan: z = 0.4 sin(x) cos(0.8 y) over a 8 x 8 m patch, upward normals.
cnori::PointCloud open_scan(size_t count) {
  Builder b;
  std::mt19937 rng(5u);
  std::uniform_real_distribution<double> u(-4.0, 4.0);
  for (size_t i = 0; i < count; ++i) {
    const double x = u(rng), y = u(rng);
    const double z = 0.4 * std::sin(x) * std::cos(0.8 * y);
    const V3 n = unit({-0.4 * std::cos(x) * std::cos(0.8 * y), 0.32 * std::sin(x) * std::sin(0.8 * y), 1.0});
    b.add({x, y, z}, n);
  }
  return b.cloud(true);
}

double height_at(double x, double y) { return 0.4 * std::sin(x) * std::cos(0.8 * y); }

}  // namespace

TEST_CASE("H-33: Poisson on an open scan: density trimming removes the closing surface", "[h33][reconstruct][poisson]") {
  const auto scan = open_scan(40000);
  cnori::ScreenedPoissonParams pp;
  pp.octree_depth = 6;

  // Untrimmed, the zero boundary closes the sheet into a blob: some vertices are far from the scan.
  pp.density_trim_quantile = 0.0f;
  const auto closed = cnori::reconstruct_screened_poisson(scan, pp);
  REQUIRE(closed.ok);
  double worst_untrimmed = 0.0;
  for (size_t i = 0; i < closed.mesh.vertex_count(); ++i) {
    worst_untrimmed = std::max(worst_untrimmed, std::fabs(closed.mesh.vz[i] - height_at(closed.mesh.vx[i], closed.mesh.vy[i])));
  }
  INFO("untrimmed: " << closed.mesh.triangle_count() << " triangles, worst |dz| " << worst_untrimmed);
  CHECK(worst_untrimmed > 1.0);

  // Trimmed, every kept triangle lies on the scanned surface, and the sheet still covers it.
  pp.density_trim_quantile = 0.5f;
  const auto open = cnori::reconstruct_screened_poisson(scan, pp);
  REQUIRE(open.ok);
  const auto& m = open.mesh;
  double worst = 0.0;
  double area_in = 0.0;  // kept area over the scanned 8 x 8 m patch
  double reach = 0.0;    // how far kept vertices extend past the patch edge
  for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
    V3 v[3];
    for (int k = 0; k < 3; ++k) {
      const uint32_t i = m.indices[t + k];
      v[k] = {m.vx[i], m.vy[i], m.vz[i]};
      worst = std::max(worst, std::fabs(v[k].z - height_at(v[k].x, v[k].y)));
      reach = std::max(reach, std::max(std::fabs(v[k].x), std::fabs(v[k].y)) - 4.0);
    }
    const V3 g = (v[0] + v[1] + v[2]) * (1.0 / 3.0);
    if (std::fabs(g.x) <= 4.0 && std::fabs(g.y) <= 4.0) area_in += 0.5 * len(cross(v[1] - v[0], v[2] - v[0]));
  }
  // The true surface over the patch is ~66 m^2 (64 m^2 projected, gentle slopes).
  const double voxel = 8.0 * 1.35 / 64.0;
  INFO("trimmed: " << m.triangle_count() << " triangles, worst |dz| " << worst << ", area over the patch " << area_in
                   << ", reach past the edge " << reach << " m (voxel " << voxel << ")");
  CHECK(worst < voxel);
  CHECK(area_in > 0.95 * 64.0);
  CHECK(area_in < 1.10 * 64.0);
  CHECK(reach < 4.0 * voxel);
}

TEST_CASE("H-33: five shapes of every type are each found once, whole, with their geometry", "[h33][ransac]") {
  // Plane z = -3; sphere (12, 0, 2) R 2; cylinder axis (-12, 0, z) R 1.5; cone apex (4, 0, 0) +z 25 deg;
  // torus (-4, 0, 1) +z R 2.5 r 0.6. Exact normals, 2 mm noise.
  const size_t per = 10000;
  Builder b;
  std::mt19937 rng(17u);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> g(0.0, 0.002);
  const auto add = [&](V3 p, V3 n) { b.add(p + V3{g(rng), g(rng), g(rng)}, n); };
  for (size_t i = 0; i < per; ++i) add({-20.0 + 40.0 * u01(rng), -6.0 + 12.0 * u01(rng), -3.0}, {0, 0, 1});
  for (size_t i = 0; i < per; ++i) {
    const double th = 2.0 * kPi * u01(rng), cz = -1.0 + 2.0 * u01(rng), sz = std::sqrt(1.0 - cz * cz);
    const V3 n{sz * std::cos(th), sz * std::sin(th), cz};
    add(V3{12.0, 0.0, 2.0} + n * 2.0, n);
  }
  for (size_t i = 0; i < per; ++i) {
    const double th = 2.0 * kPi * u01(rng);
    const V3 n{std::cos(th), std::sin(th), 0.0};
    add(V3{-12.0, 0.0, 6.0 * u01(rng)} + n * 1.5, n);
  }
  ConeTruth cone;
  cone.apex = {4.0, 0.0, 0.0};
  cone.axis = {0.0, 0.0, 1.0};
  const auto c = sample_cone(cone, per, 0.002, 21u);
  for (size_t i = 0; i < per; ++i) b.add(c.p[i], c.n[i]);
  TorusTruth torus;
  torus.center = {-4.0, 0.0, 1.0};
  torus.axis = {0.0, 0.0, 1.0};
  torus.major = 2.5;
  const auto t = sample_torus(torus, per, 0.002, 22u);
  for (size_t i = 0; i < per; ++i) b.add(t.p[i], t.n[i]);

  cnori::RansacParams rp;
  rp.detect_cones = true;
  rp.detect_tori = true;
  rp.epsilon = 0.02f;
  rp.bitmap_epsilon = 0.3f;
  rp.min_support_points = per / 4;
  rp.max_primitives = 8;
  const auto res = cnori::detect_ransac_primitives(b.cloud(true), rp);
  REQUIRE(res.ok);
  std::array<int, 5> seen{};
  for (const auto& p : res.primitives) {
    INFO(p.name << " inliers " << p.inlier_count << " radius " << p.radius << " axis " << p.axis[0] << " " << p.axis[1]
                << " " << p.axis[2]);
    ++seen[static_cast<size_t>(p.type)];
    CHECK(p.inlier_count >= per * 99 / 100);  // whole, not a band of a shape plus a duplicate
    if (p.type == cnori::PrimitiveType::Cylinder) {
      CHECK(axis_angle_deg(of(p.axis), {0, 0, 1}) < 0.2);
      CHECK(std::fabs(p.radius - 1.5) < 0.005);
      CHECK(dist_to_line({-12.0, 0.0, 0.0}, of(p.center), of(p.axis)) < 0.005);
    } else if (p.type == cnori::PrimitiveType::Sphere) {
      CHECK(len(of(p.center) - V3{12.0, 0.0, 2.0}) < 0.005);
      CHECK(std::fabs(p.radius - 2.0) < 0.005);
    } else if (p.type == cnori::PrimitiveType::Plane) {
      CHECK(axis_angle_deg(of(p.axis), {0, 0, 1}) < 0.2);
    } else if (p.type == cnori::PrimitiveType::Cone) {
      CHECK(len(of(p.center) - cone.apex) < 0.005);
      CHECK(std::fabs(p.half_angle_deg - cone.half_angle_deg) < 0.1);
    } else {
      CHECK(len(of(p.center) - torus.center) < 0.005);
      CHECK(std::fabs(p.radius - torus.major) < 0.005);
      CHECK(std::fabs(p.minor_radius - torus.minor) < 0.003);
    }
  }
  CHECK(seen == std::array<int, 5>{1, 1, 1, 1, 1});
  CHECK(res.assigned_points >= 5 * per * 99 / 100);
}
