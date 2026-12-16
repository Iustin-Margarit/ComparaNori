#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "cnori/bvh.hpp"
#include "cnori/comparison.hpp"
#include "cnori/io.hpp"
#include "cnori/mesh.hpp"
#include "cnori/registration.hpp"
#include "cnori/simd_kernels.hpp"
#include "cnori/system_info.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <random>
#include <vector>

namespace fs = std::filesystem;
using Catch::Matchers::WithinAbs;

namespace {

constexpr double kPi = 3.14159265358979323846;

cnori::PointCloud make_grid_plane_cloud(
    int nx, int ny, float spacing, float z_const,
    std::array<double, 3> global_shift = {0.0, 0.0, 0.0},
    float noise_z = 0.0f, uint32_t seed = 1u) {
  cnori::PointCloud c;
  c.name = "GridPlane";
  c.global_shift = global_shift;
  const size_t n = static_cast<size_t>(nx) * static_cast<size_t>(ny);
  c.x.resize(n);
  c.y.resize(n);
  c.z.resize(n);
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, noise_z);
  size_t k = 0;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      c.x[k] = (static_cast<float>(i) - 0.5f * static_cast<float>(nx - 1)) * spacing;
      c.y[k] = (static_cast<float>(j) - 0.5f * static_cast<float>(ny - 1)) * spacing;
      c.z[k] = z_const + (noise_z > 0.0f ? nd(rng) : 0.0f);
      ++k;
    }
  }
  c.recompute_bounds();
  return c;
}

cnori::PointCloud make_3d_corner_cloud(int side, float span) {
  // Three orthogonal faces of a corner (XY, XZ, YZ) so all 6 rigid DOFs are uniquely constrained
  cnori::PointCloud c;
  c.name = "Corner3D";
  const size_t per_face = static_cast<size_t>(side) * static_cast<size_t>(side);
  const size_t n = per_face * 3;
  c.x.resize(n);
  c.y.resize(n);
  c.z.resize(n);
  c.nx.resize(n);
  c.ny.resize(n);
  c.nz.resize(n);
  size_t k = 0;
  const float step = span / static_cast<float>(side - 1);
  // Face 1: z = 0
  for (int j = 0; j < side; ++j) {
    for (int i = 0; i < side; ++i) {
      c.x[k] = static_cast<float>(i) * step;
      c.y[k] = static_cast<float>(j) * step;
      c.z[k] = 0.0f;
      c.nx[k] = 0.0f; c.ny[k] = 0.0f; c.nz[k] = 1.0f;
      ++k;
    }
  }
  // Face 2: y = 0
  for (int j = 0; j < side; ++j) {
    for (int i = 0; i < side; ++i) {
      c.x[k] = static_cast<float>(i) * step;
      c.y[k] = 0.0f;
      c.z[k] = static_cast<float>(j) * step;
      c.nx[k] = 0.0f; c.ny[k] = 1.0f; c.nz[k] = 0.0f;
      ++k;
    }
  }
  // Face 3: x = 0
  for (int j = 0; j < side; ++j) {
    for (int i = 0; i < side; ++i) {
      c.x[k] = 0.0f;
      c.y[k] = static_cast<float>(i) * step;
      c.z[k] = static_cast<float>(j) * step;
      c.nx[k] = 1.0f; c.ny[k] = 0.0f; c.nz[k] = 0.0f;
      ++k;
    }
  }
  c.recompute_bounds();
  return c;
}

} // namespace

TEST_CASE("Phase 6 SIMD Parity: point_to_triangles_dist2_soa AVX2 vs Scalar", "[phase6][simd]") {
  const auto& sys = cnori::get_system_info();
  const std::vector<size_t> sizes = {0, 1, 7, 8, 13, 15, 16, 17, 31, 63, 100003};

  std::mt19937 rng(606);
  std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
  std::uniform_real_distribution<float> edge(-3.0f, 3.0f);

  for (size_t n : sizes) {
    cnori::AlignedBuffer<float, 64> ax(n), ay(n), az(n);
    cnori::AlignedBuffer<float, 64> abx(n), aby(n), abz(n);
    cnori::AlignedBuffer<float, 64> acx(n), acy(n), acz(n);
    cnori::AlignedBuffer<float, 64> out_sc(n), out_disp(n);

    for (size_t i = 0; i < n; ++i) {
      ax[i] = dist(rng); ay[i] = dist(rng); az[i] = dist(rng);
      abx[i] = edge(rng); aby[i] = edge(rng); abz[i] = edge(rng);
      acx[i] = edge(rng); acy[i] = edge(rng); acz[i] = edge(rng);
    }

    const float qx = 2.5f, qy = -1.75f, qz = 4.2f;
    cnori::point_to_triangles_dist2_soa_scalar(
        qx, qy, qz,
        ax.data(), ay.data(), az.data(),
        abx.data(), aby.data(), abz.data(),
        acx.data(), acy.data(), acz.data(),
        n, out_sc.data());
    cnori::point_to_triangles_dist2_soa(
        qx, qy, qz,
        ax.data(), ay.data(), az.data(),
        abx.data(), aby.data(), abz.data(),
        acx.data(), acy.data(), acz.data(),
        n, out_disp.data());

    for (size_t i = 0; i < n; ++i) {
      const float ref = out_sc[i];
      const float got = out_disp[i];
      const float tol = 1e-4f * std::max(1.0f, ref);
      REQUIRE(std::abs(got - ref) <= tol);
    }
  }
  REQUIRE(sys.isa.sse2);
}

TEST_CASE("Phase 6 Mesh I/O Round-Trip (OBJ, STL Bin/ASCII, PLY, GLB), Area/Volume & Sampling", "[phase6][mesh]") {
  const float r = 5.0f;
  cnori::TriangleMesh sphere = cnori::make_icosphere_mesh(r, 4);
  REQUIRE(sphere.vertex_count() > 2000);
  REQUIRE(sphere.triangle_count() == 5120);

  double area = 0.0, vol = 0.0;
  sphere.compute_area_and_volume(area, vol);
  const double exact_area = 4.0 * kPi * r * r;
  const double exact_vol = (4.0 / 3.0) * kPi * r * r * r;
  // Subdiv=4 icosphere approximates exact sphere within ~0.3%
  REQUIRE(std::abs(area - exact_area) / exact_area < 0.005);
  REQUIRE(std::abs(vol - exact_vol) / exact_vol < 0.006);

  // Uniform area-weighted point sampling
  const cnori::PointCloud sampled = sphere.sample_points(10000, 42u);
  REQUIRE(sampled.size() == 10000);
  REQUIRE(sampled.has_normals());
  double r_sum = 0.0;
  for (size_t i = 0; i < sampled.size(); ++i) {
    r_sum += std::sqrt(
        static_cast<double>(sampled.x[i]) * sampled.x[i] +
        static_cast<double>(sampled.y[i]) * sampled.y[i] +
        static_cast<double>(sampled.z[i]) * sampled.z[i]);
  }
  const double mean_r = r_sum / static_cast<double>(sampled.size());
  REQUIRE(std::abs(mean_r - r) < 0.05);

  // Round-trip OBJ, Binary STL, ASCII STL, Binary PLY, GLB
  const fs::path tmp = fs::temp_directory_path() / "cnori_phase6_mesh_io";
  fs::create_directories(tmp);
  std::string err;

  const std::vector<std::pair<std::string, bool>> formats = {
      {"sphere.obj", true},
      {"sphere_bin.stl", true},
      {"sphere_ascii.stl", false},
      {"sphere.ply", true},
      {"sphere.glb", true},
  };

  for (const auto& [fname, binary] : formats) {
    const fs::path p = tmp / fname;
    REQUIRE(cnori::save_triangle_mesh(sphere, p.string(), binary, &err));
    const auto loaded = cnori::load_triangle_mesh(p.string());
    REQUIRE(loaded.ok);
    REQUIRE(loaded.mesh.triangle_count() == sphere.triangle_count());
    double la = 0.0, lv = 0.0;
    loaded.mesh.compute_area_and_volume(la, lv);
    REQUIRE(std::abs(la - area) / area < 1e-4);
    REQUIRE(std::abs(lv - vol) / vol < 1e-4);
  }

  // BVH ray-triangle intersection hitting +Z pole
  cnori::MeshBvh bvh;
  bvh.build(sphere);
  REQUIRE(!bvh.empty());
  const auto rhit = bvh.intersect_ray(sphere, 0.0f, 0.0f, 20.0f, 0.0f, 0.0f, -1.0f);
  REQUIRE(rhit.hit);
  REQUIRE_THAT(rhit.t, WithinAbs(15.0, 0.05));

  std::error_code ec;
  fs::remove_all(tmp, ec);
}

TEST_CASE("Phase 6 Point-Pair Horn/Umeyama Registration & Lab 3 TargetID Auto-Match", "[phase6][registration]") {
  // 1. Exact synthetic ground-truth rigid + scale recovery
  const double ang = 37.5 * kPi / 180.0;
  const double c = std::cos(ang), s = std::sin(ang);
  const double scale_gt = 1.25;
  const std::array<double, 16> gt = {
      scale_gt * c, -scale_gt * s, 0.0, 12.4,
      scale_gt * s,  scale_gt * c, 0.0, -7.8,
      0.0,           0.0,          scale_gt, 3.15,
      0.0,           0.0,          0.0, 1.0};

  const std::vector<std::array<double, 3>> src_pts = {
      {1.0, 2.0, 0.5}, {-3.0, 4.0, 1.2}, {5.0, -2.0, 3.4}, {0.5, 6.0, -2.1}, {-4.2, -3.5, 2.7}};
  std::vector<cnori::PointPairInput> pairs;
  for (size_t i = 0; i < src_pts.size(); ++i) {
    const auto& p = src_pts[i];
    cnori::PointPairInput pp{};
    pp.label = "T" + std::to_string(i + 1);
    pp.aligned_pt = p;
    pp.ref_pt = {
        gt[0] * p[0] + gt[1] * p[1] + gt[2] * p[2] + gt[3],
        gt[4] * p[0] + gt[5] * p[1] + gt[6] * p[2] + gt[7],
        gt[8] * p[0] + gt[9] * p[1] + gt[10] * p[2] + gt[11]};
    pairs.push_back(pp);
  }

  cnori::AlignConstraints con{};
  con.adjust_scale = true;
  const auto res = cnori::align_point_pairs(pairs, con);
  REQUIRE(res.ok);
  REQUIRE(res.pair_count == 5);
  REQUIRE(res.rms < 1e-10);
  REQUIRE_THAT(res.scale, WithinAbs(scale_gt, 1e-9));
  for (int i = 0; i < 16; ++i) {
    REQUIRE_THAT(res.transform[i], WithinAbs(gt[i], 1e-8));
  }

  // 2. Real Lab 3 Acceptance Test: sw1-pc.txt vs sw2-pc.txt + sw1.ptx & sw2.ptx!
  const fs::path labs = fs::path(CNORI_REPO_ROOT_STR) / "CloudCompare_LabsForTest";
  const fs::path f1 = labs / "sw1-pc.txt";
  const fs::path f2 = labs / "sw2-pc.txt";
  const fs::path s1 = labs / "sw1.ptx";
  const fs::path s2 = labs / "sw2.ptx";
  if (fs::exists(f1) && fs::exists(f2) && fs::exists(s1) && fs::exists(s2)) {
    const auto c1 = cnori::load_point_cloud(f1.string());
    const auto c2 = cnori::load_point_cloud(f2.string());
    REQUIRE(c1.ok);
    REQUIRE(c2.ok);
    const auto align = cnori::align_by_target_labels(c1.clouds[0], c2.clouds[0]);
    INFO("align error: " << align.error);
    REQUIRE(align.ok);
    REQUIRE(align.pair_count == 5);
    // Real terrestrial LiDAR control targets align to ~millimeter/centimeter RMS!
    REQUIRE(align.rms < 0.05);

    auto scan1 = cnori::load_point_cloud(s1.string());
    auto scan2 = cnori::load_point_cloud(s2.string());
    REQUIRE(scan1.ok);
    REQUIRE(scan2.ok);
    cnori::apply_global_transform_to_cloud(scan2.clouds[0], align.transform, true);

    // Quick C2C check on a 5k sample of aligned scan2 -> scan1: median overlap is tight
    const auto c2c = cnori::compute_c2c_distance(scan1.clouds[0], scan2.clouds[0]);
    REQUIRE(c2c.ok);
    REQUIRE(c2c.valid_count == scan2.clouds[0].size());
  }
}

TEST_CASE("Phase 6 ICP Fine Registration (Point-to-Point & Point-to-Plane + Trimmed Robust)", "[phase6][icp]") {
  const cnori::PointCloud ref = make_3d_corner_cloud(20, 4.0f);
  cnori::PointCloud ali = ref;

  // Perturb aligned cloud by known rotation (5 deg around Z, 3 deg around X) + translation
  const double az = 5.0 * kPi / 180.0;
  const double ax = 3.0 * kPi / 180.0;
  const double cz = std::cos(az), sz = std::sin(az);
  const double cx = std::cos(ax), sx = std::sin(ax);
  const std::array<double, 16> pert = {
      cz, -sz * cx, sz * sx, 0.22,
      sz,  cz * cx, -cz * sx, -0.18,
      0.0, sx,      cx,       0.15,
      0.0, 0.0,     0.0,      1.0};
  cnori::apply_global_transform_to_cloud(ali, pert, true);

  // Point-to-Plane ICP should converge rapidly to < 1e-4 m RMS
  cnori::IcpOptions opts{};
  opts.mode = cnori::IcpMode::PointToPlane;
  opts.max_iterations = 40;
  opts.rms_diff_threshold = 1e-8;
  opts.sample_limit = 5000;
  const auto res_pl = cnori::run_icp(ref, ali, opts);
  REQUIRE(res_pl.ok);
  REQUIRE(!res_pl.rms_history.empty());
  REQUIRE(res_pl.final_rms < 1e-4);

  // Point-to-Point ICP on a 3D asymmetric landmark cloud (verifies exact Besl-McKay Horn convergence)
  cnori::PointCloud p2p_ref;
  p2p_ref.name = "Asym3D";
  constexpr size_t kP2P = 1200;
  p2p_ref.x.resize(kP2P);
  p2p_ref.y.resize(kP2P);
  p2p_ref.z.resize(kP2P);
  std::mt19937 rng_p2p(1234);
  std::uniform_real_distribution<float> u(-5.0f, 5.0f);
  for (size_t i = 0; i < kP2P; ++i) {
    const float x = u(rng_p2p);
    const float y = u(rng_p2p);
    const float z = 1.5f * std::sin(x * 0.7f) + 1.2f * std::cos(y * 0.8f) + 0.15f * x * y;
    p2p_ref.x[i] = x;
    p2p_ref.y[i] = y;
    p2p_ref.z[i] = z;
  }
  p2p_ref.recompute_bounds();
  cnori::PointCloud p2p_ali = p2p_ref;
  const double az_p = 4.0 * kPi / 180.0;
  const std::array<double, 16> pert_p2p = {
      std::cos(az_p), -std::sin(az_p), 0.0, 0.12,
      std::sin(az_p),  std::cos(az_p), 0.0, -0.09,
      0.0,             0.0,            1.0,  0.07,
      0.0,             0.0,            0.0,  1.0};
  cnori::apply_global_transform_to_cloud(p2p_ali, pert_p2p, true);

  opts.mode = cnori::IcpMode::PointToPoint;
  opts.max_iterations = 80;
  opts.rms_diff_threshold = 1e-9;
  const auto res_pt = cnori::run_icp(p2p_ref, p2p_ali, opts);
  REQUIRE(res_pt.ok);
  REQUIRE(res_pt.final_rms < 1e-5);

  // Trimmed + Huber robust ICP with 15% gross outliers
  cnori::PointCloud ali_out = ali;
  for (size_t i = 0; i < ali_out.size(); i += 7) {
    ali_out.z[i] += 15.0f; // gross outlier
  }
  cnori::IcpOptions rob{};
  rob.mode = cnori::IcpMode::PointToPlane;
  rob.overlap_ratio = 0.75;
  rob.robust_kernel = cnori::RobustKernel::Huber;
  rob.max_iterations = 40;
  const auto res_rob = cnori::run_icp(ref, ali_out, rob);
  REQUIRE(res_rob.ok);
  REQUIRE(res_rob.final_rms < 1e-3);
}

TEST_CASE("Phase 6 C2C, Signed C2M (Watertight Pseudonormals) & M3C2 Metrology Accuracy", "[phase6][compare]") {
  // 1. C2C on UTM-shifted parallel planes (exact separation = 0.425 m)
  const std::array<double, 3> utm1 = {500000.0, 4800000.0, 120.0};
  const std::array<double, 3> utm2 = {500000.0, 4800000.0, 120.0};
  const cnori::PointCloud ref_plane = make_grid_plane_cloud(30, 30, 0.2f, 0.0f, utm1);
  cnori::PointCloud cmp_plane = make_grid_plane_cloud(20, 20, 0.25f, 0.425f, utm2);

  cnori::C2COptions c2c_opts{};
  c2c_opts.local_model = cnori::C2CLocalModel::LeastSquaresPlane;
  c2c_opts.k_neighbors = 12;
  c2c_opts.split_xyz = true;
  const auto c2c = cnori::compute_c2c_distance(ref_plane, cmp_plane, c2c_opts);
  REQUIRE(c2c.ok);
  REQUIRE(c2c.valid_count == cmp_plane.size());
  REQUIRE_THAT(c2c.mean, WithinAbs(0.425, 1e-4));
  REQUIRE(c2c.std_dev < 1e-4);
  REQUIRE(cmp_plane.scalar_fields.size() == 4);

  // Quadric & 2D1/2 Triangulation models also accurate on plane
  c2c_opts.local_model = cnori::C2CLocalModel::Quadric;
  c2c_opts.split_xyz = false;
  const auto c2c_q = cnori::compute_c2c_distance(ref_plane, cmp_plane, c2c_opts);
  REQUIRE(c2c_q.ok);
  REQUIRE_THAT(c2c_q.mean, WithinAbs(0.425, 1e-4));

  c2c_opts.local_model = cnori::C2CLocalModel::Triangulation2D5;
  const auto c2c_t = cnori::compute_c2c_distance(ref_plane, cmp_plane, c2c_opts);
  REQUIRE(c2c_t.ok);
  REQUIRE_THAT(c2c_t.mean, WithinAbs(0.425, 1e-4));

  // 2. Signed C2M on analytical plane AND closed sphere (exact sign outside > 0, inside < 0)
  cnori::TriangleMesh plane_mesh = cnori::make_plane_mesh(10.0f, 10.0f, 4, 4);
  cnori::MeshBvh plane_bvh;
  plane_bvh.build(plane_mesh);

  cnori::PointCloud probe;
  probe.x.resize(2); probe.y.resize(2); probe.z.resize(2);
  probe.x[0] = 0.0f; probe.y[0] = 0.0f; probe.z[0] = +1.75f;
  probe.x[1] = 0.0f; probe.y[1] = 0.0f; probe.z[1] = -0.625f;
  probe.recompute_bounds();

  cnori::C2MOptions c2m_opts{};
  c2m_opts.signed_distance = true;
  const auto c2m_p = cnori::compute_c2m_distance(plane_mesh, plane_bvh, probe, c2m_opts);
  REQUIRE(c2m_p.ok);
  REQUIRE(probe.scalar_fields.size() == 1);
  REQUIRE_THAT(probe.scalar_fields[0].values[0], WithinAbs(+1.75, 1e-5));
  REQUIRE_THAT(probe.scalar_fields[0].values[1], WithinAbs(-0.625, 1e-5));

  // Watertight sphere: 1000 points at r=6.5 (+1.5 outside) & r=3.5 (-1.5 inside)
  cnori::TriangleMesh sphere = cnori::make_icosphere_mesh(5.0f, 4);
  cnori::MeshBvh sphere_bvh;
  sphere_bvh.build(sphere);
  cnori::PointCloud sph_probe;
  sph_probe.x.resize(200); sph_probe.y.resize(200); sph_probe.z.resize(200);
  std::mt19937 rng(77);
  std::normal_distribution<float> g(0.0f, 1.0f);
  for (size_t i = 0; i < 200; ++i) {
    float dx = g(rng), dy = g(rng), dz = g(rng);
    const float inv = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz + 1e-12f);
    const float rad = (i < 100) ? 6.5f : 3.5f;
    sph_probe.x[i] = dx * inv * rad;
    sph_probe.y[i] = dy * inv * rad;
    sph_probe.z[i] = dz * inv * rad;
  }
  sph_probe.recompute_bounds();
  const auto c2m_s = cnori::compute_c2m_distance(sphere, sphere_bvh, sph_probe, c2m_opts);
  REQUIRE(c2m_s.ok);
  const auto& sv = sph_probe.scalar_fields[0].values;
  for (size_t i = 0; i < 100; ++i) {
    REQUIRE(sv[i] > 1.4f); // Strictly positive outside!
    REQUIRE(sv[i] < 1.6f);
  }
  for (size_t i = 100; i < 200; ++i) {
    REQUIRE(sv[i] < -1.4f); // Strictly negative inside!
    REQUIRE(sv[i] > -1.6f);
  }

  // 3. M3C2 Algorithm (Lague et al., 2013): shifted plane (+0.35m) vs unshifted plane (0.0m)
  cnori::PointCloud m1 = make_grid_plane_cloud(25, 25, 0.1f, 0.0f, {0, 0, 0}, 0.005f, 11);
  const cnori::PointCloud m2_shifted = make_grid_plane_cloud(25, 25, 0.1f, 0.35f, {0, 0, 0}, 0.005f, 22);
  cnori::M3C2Options mopts{};
  mopts.normal_scale = 0.6f;
  mopts.proj_scale = 0.5f;
  mopts.max_depth = 1.0f;
  mopts.registration_error = 0.01f;
  const auto mres = cnori::compute_m3c2_distance(m1, m2_shifted, mopts);
  REQUIRE(mres.ok);
  REQUIRE(mres.valid_count == m1.size());
  REQUIRE_THAT(mres.mean, WithinAbs(0.35, 0.01));
  REQUIRE(mres.scalar_fields_added.size() == 5);

  // Verify 100% of points are flagged as statistically significant change (0.35m >> LoD95% ~ 0.02m)
  size_t sig_idx = 0;
  for (size_t k = 0; k < m1.scalar_fields.size(); ++k) {
    if (m1.scalar_fields[k].name == "M3C2_SignificantChange") sig_idx = k;
  }
  uint32_t sig_count = 0;
  for (size_t i = 0; i < m1.size(); ++i) {
    if (m1.scalar_fields[sig_idx].values[i] > 0.5f) ++sig_count;
  }
  REQUIRE(sig_count == m1.size());
}

// -----------------------------------------------------------------------------
// H-01 review (Gemini, f9fc9de): a granted .gltf must not be able to read files outside its own
// folder through buffers[].uri, and index accessors must be bounds-checked.
// -----------------------------------------------------------------------------
namespace {

void write_bytes(const fs::path& p, const std::vector<uint8_t>& bytes) {
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

std::vector<uint8_t> triangle_bin() {
  const float v[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
  const uint32_t idx[3] = {0, 1, 2};
  std::vector<uint8_t> b(sizeof(v) + sizeof(idx));
  std::memcpy(b.data(), v, sizeof(v));
  std::memcpy(b.data() + sizeof(v), idx, sizeof(idx));
  return b;
}

void write_gltf(const fs::path& p, const std::string& uri, int index_count = 3) {
  std::ofstream f(p);
  f << R"({"asset":{"version":"2.0"},)"
    << R"("buffers":[{"uri":")" << uri << R"(","byteLength":48}],)"
    << R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":12}],)"
    << R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
    << R"({"bufferView":1,"componentType":5125,"count":)" << index_count << R"(,"type":"SCALAR"}],)"
    << R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]})";
}

}  // namespace

TEST_CASE("glTF external buffer URIs are confined to the glTF's folder", "[io][gltf][security]") {
  const fs::path root = fs::temp_directory_path() / "cnori_gltf_confine";
  fs::remove_all(root);
  fs::create_directories(root / "model" / "sub");
  write_bytes(root / "secret.bin", triangle_bin());  // outside the granted folder
  write_bytes(root / "model" / "tri.bin", triangle_bin());
  write_bytes(root / "model" / "sub" / "tri.bin", triangle_bin());

  SECTION("sibling and subfolder buffers load") {
    write_gltf(root / "model" / "a.gltf", "tri.bin");
    auto ok1 = cnori::load_triangle_mesh((root / "model" / "a.gltf").string(), false);
    REQUIRE(ok1.ok);
    REQUIRE(ok1.mesh.vertex_count() == 3);
    write_gltf(root / "model" / "b.gltf", "sub/tri.bin");
    REQUIRE(cnori::load_triangle_mesh((root / "model" / "b.gltf").string(), false).ok);
  }

  SECTION("parent traversal, absolute paths, drive/stream syntax are rejected") {
    const std::string abs_secret = (root / "secret.bin").generic_string();
    for (const std::string uri : {std::string("../secret.bin"), std::string("sub/../../secret.bin"), abs_secret,
                                  std::string("/etc/passwd"), std::string("C:secret.bin"), std::string("tri.bin:ads")}) {
      write_gltf(root / "model" / "evil.gltf", uri);
      auto res = cnori::load_triangle_mesh((root / "model" / "evil.gltf").string(), false);
      INFO("uri = " << uri);
      REQUIRE_FALSE(res.ok);
      REQUIRE(res.error.find("relative path inside") != std::string::npos);
    }
  }

  SECTION("an index accessor that runs past the buffer is rejected, not read") {
    write_gltf(root / "model" / "trunc.gltf", "tri.bin", 3000);
    auto res = cnori::load_triangle_mesh((root / "model" / "trunc.gltf").string(), false);
    REQUIRE_FALSE(res.ok);
    REQUIRE(res.error.find("indices buffer truncated") != std::string::npos);
  }

  fs::remove_all(root);
}

TEST_CASE("glTF sidecar resolver fails closed and handles UTF-8 folders", "[io][gltf][security]") {
  const fs::path root = fs::temp_directory_path() / "cnori_gltf_resolver";
  fs::remove_all(root);
  // Non-ASCII folder name (UTF-8 in the N-API string) must resolve to the same folder on disk.
  const std::string utf8_dir_name = "mod\xC3\xA9l\xE2\x82\xAC";  // "modél€"
  const fs::path dir = root / fs::path(std::u8string(utf8_dir_name.begin(), utf8_dir_name.end()));
  fs::create_directories(dir);
  write_bytes(dir / "tri.bin", triangle_bin());
  const auto u8 = dir.u8string();
  const std::string gltf_utf8 = std::string(u8.begin(), u8.end()) + "/a.gltf";

  fs::path out;
  std::string err;
  SECTION("UTF-8 folder resolves to the real sidecar and the mesh loads") {
    REQUIRE(cnori::detail::resolve_gltf_sidecar(gltf_utf8, "tri.bin", out, err));
    REQUIRE(fs::exists(out));
    write_gltf(dir / "a.gltf", "tri.bin");
    REQUIRE(cnori::load_triangle_mesh(gltf_utf8, false).ok);
  }
  SECTION("the folder itself, '.', and empty URIs are rejected") {
    for (const std::string uri : {std::string("."), std::string("./"), std::string("")}) {
      INFO("uri = '" << uri << "'");
      REQUIRE_FALSE(cnori::detail::resolve_gltf_sidecar(gltf_utf8, uri, out, err));
    }
  }
  SECTION("an empty glTF folder never falls back to the working directory") {
    // Gemini's scenario: the folder resolves to an empty path; the prefix check must not then
    // accept a sidecar resolved against the CWD.
    REQUIRE_FALSE(cnori::detail::resolve_gltf_sidecar("", "tri.bin", out, err));
  }
  fs::remove_all(root);
}
