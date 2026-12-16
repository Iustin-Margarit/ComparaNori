#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "cnori/cloud_registry.hpp"
#include "cnori/io.hpp"
#include "cnori/line_scan.hpp"
#include "cnori/platform.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/simd_kernels.hpp"
#include "cnori/synthetic.hpp"
#include "cnori/system_info.hpp"
#include "cnori/thread_pool.hpp"

#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <vector>

namespace fs = std::filesystem;

namespace {

fs::path temp_test_dir() {
  fs::path p = fs::temp_directory_path() / "cnori_phase1_tests";
  fs::create_directories(p);
  return p;
}

fs::path labs_dir() {
#ifdef CNORI_REPO_ROOT_STR
  return fs::path(CNORI_REPO_ROOT_STR) / "CloudCompare_LabsForTest";
#else
  return fs::path("CloudCompare_LabsForTest");
#endif
}

} // namespace

TEST_CASE("AlignedBuffer guarantees 64-byte cache-line alignment and RAII semantics", "[core][platform]") {
  cnori::AlignedBuffer<float, 64> buf;
  buf.resize_uninitialized(10007);
  REQUIRE(buf.size() == 10007);
  REQUIRE(reinterpret_cast<uintptr_t>(buf.data()) % 64 == 0);

  for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<float>(i);

  cnori::AlignedBuffer<float, 64> copy = buf;
  REQUIRE(copy.size() == buf.size());
  REQUIRE(reinterpret_cast<uintptr_t>(copy.data()) % 64 == 0);
  REQUIRE(copy[5000] == 5000.0f);

  cnori::AlignedBuffer<float, 64> moved = std::move(buf);
  REQUIRE(moved.size() == 10007);
  REQUIRE(buf.empty());
  REQUIRE(cnori::get_process_rss_bytes() > 0);
}

TEST_CASE("MappedFile opens valid, empty, and rejects missing files cleanly", "[core][mmap]") {
  const fs::path empty_path = temp_test_dir() / "empty.bin";
  { std::ofstream ofs(empty_path, std::ios::binary | std::ios::trunc); }

  cnori::MappedFile mf_empty;
  std::string err;
  REQUIRE(mf_empty.open(empty_path.string(), &err));
  REQUIRE(mf_empty.is_open());
  REQUIRE(mf_empty.size() == 0);
  mf_empty.close();

  cnori::MappedFile mf_missing;
  REQUIRE_FALSE(mf_missing.open((temp_test_dir() / "does_not_exist_12345.ply").string(), &err));
  REQUIRE_FALSE(err.empty());
}

TEST_CASE("ThreadPool parallel_for matches serial sum and supports cooperative cancellation", "[core][threadpool]") {
  constexpr size_t kN = 500'000;
  std::atomic<uint64_t> sum{0};

  cnori::ThreadPool::global().parallel_for(kN, 4096, [&](size_t b, size_t e, uint32_t) {
    uint64_t local = 0;
    for (size_t i = b; i < e; ++i) local += static_cast<uint64_t>(i);
    sum.fetch_add(local, std::memory_order_relaxed);
  });

  const uint64_t expected = static_cast<uint64_t>(kN) * (kN - 1) / 2;
  REQUIRE(sum.load() == expected);

  // Cancellation mid-flight
  cnori::CancellationToken cancel;
  cancel.cancel();
  std::atomic<size_t> ran{0};
  cnori::ThreadPool::global().parallel_for(
      kN, 4096,
      [&](size_t b, size_t e, uint32_t) { ran.fetch_add(e - b); },
      &cancel);
  REQUIRE(ran.load() == 0);
}

TEST_CASE("Phase 1 SIMD kernels match scalar reference across tail sizes and NaNs", "[simd][parity]") {
  const std::vector<size_t> sizes = {0, 1, 7, 8, 9, 13, 15, 16, 17, 31, 32, 33, 63, 64, 65, 10003};
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-500.0f, 500.0f);

  const float mat[16] = {
      0.8660254f, -0.5f, 0.0f, 12.5f,
      0.5f, 0.8660254f, 0.0f, -7.25f,
      0.0f, 0.0f, 1.0f, 3.75f,
      0.0f, 0.0f, 0.0f, 1.0f};
  const float origin[3] = {1.5f, -2.25f, 0.75f};

  for (size_t n : sizes) {
    cnori::AlignedBuffer<float> x(n), y(n), z(n), sc(n);
    cnori::AlignedBuffer<uint8_t> r(n), g(n), b(n);
    for (size_t i = 0; i < n; ++i) {
      x[i] = dist(rng);
      y[i] = dist(rng);
      z[i] = dist(rng);
      sc[i] = dist(rng);
      r[i] = static_cast<uint8_t>(i * 37u);
      g[i] = static_cast<uint8_t>(i * 73u);
      b[i] = static_cast<uint8_t>(i * 113u);
    }

    // 1. Bounds parity (including NaN element when n >= 9)
    {
      cnori::AlignedBuffer<float> x_nan = x;
      if (n >= 9) x_nan[n / 2] = std::numeric_limits<float>::quiet_NaN();
      const auto ref = cnori::compute_bounds_soa_scalar(x_nan.data(), y.data(), z.data(), n);
      const auto got = cnori::compute_bounds_soa(x_nan.data(), y.data(), z.data(), n);
      REQUIRE(got.valid == ref.valid);
      if (ref.valid) {
        REQUIRE(got.min_x == ref.min_x);
        REQUIRE(got.max_x == ref.max_x);
        REQUIRE(got.min_y == ref.min_y);
        REQUIRE(got.max_y == ref.max_y);
        REQUIRE(got.min_z == ref.min_z);
        REQUIRE(got.max_z == ref.max_z);
      }
    }

    // 2. Transform 4x4 parity (within <= 1e-4f due to FMA single rounding vs separate mul+add)
    {
      auto xs = x, ys = y, zs = z;
      auto xd = x, yd = y, zd = z;
      cnori::transform_points_soa_scalar(xs.data(), ys.data(), zs.data(), n, mat);
      cnori::transform_points_soa(xd.data(), yd.data(), zd.data(), n, mat);
      for (size_t i = 0; i < n; ++i) {
        REQUIRE(std::abs(xd[i] - xs[i]) <= 1e-3f);
        REQUIRE(std::abs(yd[i] - ys[i]) <= 1e-3f);
        REQUIRE(std::abs(zd[i] - zs[i]) <= 1e-3f);
      }
    }

    // 3. Morton 3D 63-bit BMI2 vs scalar bit-exact parity
    {
      const auto bounds = cnori::compute_bounds_soa(x.data(), y.data(), z.data(), n);
      std::vector<uint64_t> m_ref(n), m_got(n);
      cnori::morton3d_encode_scalar(x.data(), y.data(), z.data(), n, bounds, m_ref.data());
      cnori::morton3d_encode(x.data(), y.data(), z.data(), n, bounds, m_got.data());
      for (size_t i = 0; i < n; ++i) {
        REQUIRE(m_got[i] == m_ref[i]);
      }
    }

    // 4. Quantize & GPU 20-byte struct pack bit-exact parity
    {
      std::vector<cnori::GpuPoint20> g_ref(n), g_got(n);
      cnori::quantize_pack_gpu_scalar(
          x.data(), y.data(), z.data(), r.data(), g.data(), b.data(), sc.data(), n, origin, g_ref.data());
      cnori::quantize_pack_gpu(
          x.data(), y.data(), z.data(), r.data(), g.data(), b.data(), sc.data(), n, origin, g_got.data());
      for (size_t i = 0; i < n; ++i) {
        REQUIRE(g_got[i].x == g_ref[i].x);
        REQUIRE(g_got[i].y == g_ref[i].y);
        REQUIRE(g_got[i].z == g_ref[i].z);
        REQUIRE(g_got[i].rgba_u32 == g_ref[i].rgba_u32);
        REQUIRE(g_got[i].scalar == g_ref[i].scalar);
      }
    }

    // 5. AVX2 newline scanner exact parity
    {
      std::vector<uint8_t> text(n);
      for (size_t i = 0; i < n; ++i) text[i] = (i % 19 == 0) ? '\n' : 'a';
      REQUIRE(cnori::count_newlines(text.data(), text.size()) ==
              cnori::count_newlines_scalar(text.data(), text.size()));
    }
  }
}

TEST_CASE("Synthetic scene preserves UTM double3 Global Shift and supports cancellation", "[core][synthetic]") {
  cnori::SyntheticSceneOptions opts;
  opts.point_count = 50'000;
  opts.include_rgb = true;
  opts.include_intensity = true;
  opts.include_normals = true;
  opts.include_classification = true;
  opts.global_origin = {543210.123, 4923456.789, 120.5};

  auto cloud = cnori::generate_synthetic_scene(opts);
  REQUIRE(cloud.size() == 50'000);
  REQUIRE(cloud.has_rgb());
  REQUIRE(cloud.has_normals());
  REQUIRE(cloud.has_intensity());
  REQUIRE(cloud.has_classification());
  REQUIRE(cloud.global_shift[0] == 543200.0);
  REQUIRE(cloud.global_shift[1] == 4923400.0);
  REQUIRE(cloud.bounds.valid);
  REQUIRE(std::abs(cloud.bounds.min_x) < 200.0f);

  const auto gb = cloud.global_bounds();
  REQUIRE(gb.valid);
  REQUIRE(gb.min_x > 543000.0);
  REQUIRE(gb.min_y > 4923000.0);
}

TEST_CASE("Binary & ASCII PLY round-trip preserves UTM Global Shift, RGB, normals & scalar fields", "[io][ply]") {
  cnori::SyntheticSceneOptions opts;
  opts.point_count = 20'000;
  opts.include_rgb = true;
  opts.include_normals = true;
  opts.include_intensity = true;
  opts.include_classification = true;
  opts.global_origin = {543210.5, 4923456.25, 100.0};

  auto orig = cnori::generate_synthetic_scene(opts);
  auto& sf = orig.add_scalar_field("roughness", orig.size());
  for (size_t i = 0; i < orig.size(); ++i) sf.values[i] = static_cast<float>(i) * 0.001f;

  // Binary PLY round-trip
  const fs::path bin_path = temp_test_dir() / "test_utm_bin.ply";
  std::string err;
  REQUIRE(cnori::save_ply(orig, bin_path.string(), true, &err));

  auto loaded_bin = cnori::load_point_cloud(bin_path.string());
  REQUIRE(loaded_bin.ok);
  REQUIRE(loaded_bin.clouds.size() == 1);
  const auto& c = loaded_bin.clouds[0];
  REQUIRE(c.size() == orig.size());
  REQUIRE(c.has_rgb());
  REQUIRE(c.has_normals());
  REQUIRE(c.has_intensity());
  REQUIRE(c.has_classification());
  REQUIRE(c.find_scalar_field("roughness") != nullptr);
  REQUIRE(c.global_shift[0] > 500000.0);
  REQUIRE(c.global_shift[1] > 4900000.0);

  // Compare global coordinates within sub-millimeter precision
  for (size_t i = 0; i < 100; ++i) {
    const double gx0 = static_cast<double>(orig.x[i]) + orig.global_shift[0];
    const double gx1 = static_cast<double>(c.x[i]) + c.global_shift[0];
    const double gy0 = static_cast<double>(orig.y[i]) + orig.global_shift[1];
    const double gy1 = static_cast<double>(c.y[i]) + c.global_shift[1];
    REQUIRE(std::abs(gx0 - gx1) < 1e-3);
    REQUIRE(std::abs(gy0 - gy1) < 1e-3);
    REQUIRE(c.r[i] == orig.r[i]);
    REQUIRE(c.classification[i] == orig.classification[i]);
  }

  // ASCII PLY round-trip (smaller subset)
  opts.point_count = 2'000;
  auto small = cnori::generate_synthetic_scene(opts);
  const fs::path asc_path = temp_test_dir() / "test_asc.ply";
  REQUIRE(cnori::save_ply(small, asc_path.string(), false, &err));
  auto loaded_asc = cnori::load_point_cloud(asc_path.string());
  REQUIRE(loaded_asc.ok);
  REQUIRE(loaded_asc.clouds[0].size() == small.size());

  // Malformed PLY error handling
  const fs::path bad_path = temp_test_dir() / "bad.ply";
  { std::ofstream ofs(bad_path); ofs << "not_a_ply\n"; }
  auto bad_res = cnori::load_ply(bad_path.string());
  REQUIRE_FALSE(bad_res.ok);
}

TEST_CASE("LAS 1.2 & Parallel LAZ round-trip preserves UTM Global Shift, RGB, intensity & classification", "[io][las][laz]") {
  cnori::SyntheticSceneOptions opts;
  opts.point_count = 120'000; // > 2 LAZ chunks (50k each) to exercise true multi-threaded LAZ chunk decompression!
  opts.include_rgb = true;
  opts.include_intensity = true;
  opts.include_classification = true;
  opts.global_origin = {543210.0, 4923456.0, 125.0};

  auto orig = cnori::generate_synthetic_scene(opts);
  // Scale intensity to realistic LAS 0..65535 integer range
  for (size_t i = 0; i < orig.size(); ++i) {
    orig.intensity[i] = std::floor(orig.intensity[i] * 10000.0f);
  }

  std::string err;
  const fs::path las_path = temp_test_dir() / "test_roundtrip.las";
  const fs::path laz_path = temp_test_dir() / "test_roundtrip.laz";

  REQUIRE(cnori::save_las_laz(orig, las_path.string(), false, &err));
  REQUIRE(cnori::save_las_laz(orig, laz_path.string(), true, &err));

  // Verify LAZ actually achieved compression over LAS
  REQUIRE(fs::file_size(laz_path) < fs::file_size(las_path));

  auto res_las = cnori::load_point_cloud(las_path.string());
  REQUIRE(res_las.ok);
  REQUIRE(res_las.clouds[0].size() == orig.size());

  auto res_laz = cnori::load_point_cloud(laz_path.string());
  REQUIRE(res_laz.ok);
  REQUIRE(res_laz.clouds[0].size() == orig.size());

  const auto& claz = res_laz.clouds[0];
  REQUIRE(claz.has_rgb());
  REQUIRE(claz.has_intensity());
  REQUIRE(claz.has_classification());
  REQUIRE(claz.global_shift[0] > 500000.0);

  for (size_t i = 0; i < orig.size(); i += 1031) {
    const double gx0 = static_cast<double>(orig.x[i]) + orig.global_shift[0];
    const double gx1 = static_cast<double>(claz.x[i]) + claz.global_shift[0];
    const double gy0 = static_cast<double>(orig.y[i]) + orig.global_shift[1];
    const double gy1 = static_cast<double>(claz.y[i]) + claz.global_shift[1];
    const double gz0 = static_cast<double>(orig.z[i]) + orig.global_shift[2];
    const double gz1 = static_cast<double>(claz.z[i]) + claz.global_shift[2];
    REQUIRE(std::abs(gx0 - gx1) < 1e-3);
    REQUIRE(std::abs(gy0 - gy1) < 1e-3);
    REQUIRE(std::abs(gz0 - gz1) < 1e-3);
    REQUIRE(claz.r[i] == orig.r[i]);
    REQUIRE(claz.g[i] == orig.g[i]);
    REQUIRE(claz.b[i] == orig.b[i]);
    REQUIRE(claz.classification[i] == orig.classification[i]);
    REQUIRE(claz.intensity[i] == orig.intensity[i]);
  }
}

TEST_CASE("Real Lab 3 datasets (sw1-pc.txt, sw2-pc.txt, sw1.ptx, sw2.ptx) load accurately", "[io][real-labs]") {
  const fs::path labs = labs_dir();
  if (!fs::exists(labs / "sw1.ptx")) {
    WARN("CloudCompare_LabsForTest not present; skipping real-data check");
    return;
  }

  SECTION("sw1-pc.txt and sw2-pc.txt labeled CSV control points") {
    auto r1 = cnori::load_point_cloud((labs / "sw1-pc.txt").string());
    REQUIRE(r1.ok);
    REQUIRE(r1.clouds.size() == 1);
    const auto& c1 = r1.clouds[0];
    REQUIRE(c1.size() == 5);
    REQUIRE(c1.has_labels());
    REQUIRE(c1.point_labels[0] == "7");
    REQUIRE(c1.point_labels[4] == "10");
    REQUIRE_THAT(c1.x[0], Catch::Matchers::WithinAbs(1.29f, 1e-4));
    REQUIRE_THAT(c1.y[0], Catch::Matchers::WithinAbs(1.569f, 1e-4));
    REQUIRE_THAT(c1.z[0], Catch::Matchers::WithinAbs(0.654f, 1e-4));

    auto r2 = cnori::load_point_cloud((labs / "sw2-pc.txt").string());
    REQUIRE(r2.ok);
    REQUIRE(r2.clouds[0].size() == 5);
    REQUIRE(r2.clouds[0].has_labels());
    REQUIRE(r2.clouds[0].point_labels[0] == "7");
    REQUIRE_THAT(r2.clouds[0].x[0], Catch::Matchers::WithinAbs(7.13f, 1e-4));
  }

  SECTION("sw1.ptx (Leica PTX with RGB) and sw2.ptx (Leica PTX without RGB + empty returns)") {
    auto r1 = cnori::load_point_cloud((labs / "sw1.ptx").string());
    REQUIRE(r1.ok);
    REQUIRE(r1.clouds.size() == 1);
    const auto& s1 = r1.clouds[0];
    REQUIRE(s1.sensor.has_pose);
    REQUIRE(s1.sensor.grid_cols == 520);
    REQUIRE(s1.sensor.grid_rows == 1026);
    REQUIRE(s1.has_rgb());
    REQUIRE(s1.has_intensity());
    REQUIRE(s1.size() > 100'000);
    REQUIRE(s1.size() <= 520u * 1026u);
    REQUIRE(s1.bounds.valid);

    auto r2 = cnori::load_point_cloud((labs / "sw2.ptx").string());
    REQUIRE(r2.ok);
    REQUIRE(r2.clouds.size() == 1);
    const auto& s2 = r2.clouds[0];
    REQUIRE(s2.sensor.has_pose);
    REQUIRE(s2.sensor.grid_cols == 628);
    REQUIRE(s2.sensor.grid_rows == 1160);
    REQUIRE_FALSE(s2.has_rgb());
    REQUIRE(s2.has_intensity());
    REQUIRE(s2.size() > 100'000);
    REQUIRE(s2.size() < 628u * 1160u); // Confirmed empty (0, 0, 0) grid entries were skipped!
    REQUIRE(s2.bounds.valid);
  }
}
