#include "cnori/bvh.hpp"
#include "cnori/cloud_registry.hpp"
#include "cnori/comparison.hpp"
#include "cnori/geospatial_io.hpp"
#include "cnori/gpu_tile.hpp"
#include "cnori/gis_lidar.hpp"
#include "cnori/interactive_tools.hpp"
#include "cnori/io.hpp"
#include "cnori/kdtree.hpp"
#include "cnori/line_scan.hpp"
#include "cnori/mesh.hpp"
#include "cnori/cache_budget.hpp"
#include "cnori/cnori_ingest.hpp"
#include "cnori/cnori_store.hpp"
#include "cnori/file_io.hpp"
#include "cnori/octree.hpp"
#include "cnori/platform.hpp"
#include "cnori/processing.hpp"
#include "cnori/reconstruction.hpp"
#include "cnori/registration.hpp"
#include "cnori/simd_kernels.hpp"
#include "cnori/simd_probe.hpp"
#include "cnori/synthetic.hpp"
#include "cnori/system_info.hpp"
#if __has_include("cnori/point_batch_reader.hpp")
#include "cnori/point_batch_reader.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

namespace fs = std::filesystem;

namespace {

template <typename Fn>
double bench_best_ms(int iters, Fn&& fn) {
  double best = 1e9;
  for (int i = 0; i < iters; ++i) {
    const double t0 = cnori::now_seconds();
    fn();
    const double ms = (cnori::now_seconds() - t0) * 1000.0;
    if (ms < best) best = ms;
  }
  return best;
}

} // namespace

namespace {

struct CommitInfo {
  double now_mb = 0.0;
  double peak_mb = 0.0;
};

/// Committed private memory of this process (now and peak), Windows only.
CommitInfo commit_info() {
  CommitInfo ci;
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS_EX pmc{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
    ci.now_mb = static_cast<double>(pmc.PrivateUsage) / (1024.0 * 1024.0);
    ci.peak_mb = static_cast<double>(pmc.PeakPagefileUsage) / (1024.0 * 1024.0);
  }
#endif
  return ci;
}

/// H-08: `cnori_bench --octree-ram <millions>` measures, in a fresh process, the octree build's
/// peak extra commit and the memory the finished octree retains on top of the cloud.
int octree_ram_mode(size_t millions) {
  cnori::SyntheticSceneOptions o;
  o.point_count = millions * 1'000'000;
  o.include_rgb = true;
  o.include_intensity = true;
  const auto cloud = cnori::generate_synthetic_scene(o);
  const CommitInfo before = commit_info();
  double ms = 0.0, retained = 0.0, peak = 0.0;
  {
    const auto built = cnori::build_morton_octree(cloud);
    ms = built.elapsed_ms;
    const CommitInfo after = commit_info();
    retained = after.now_mb - before.now_mb;
    peak = after.peak_mb - before.now_mb;
  }
  std::printf("Octree RAM (%zuM pts) | build %8.1f ms | cloud %7.1f MB | build peak +%7.1f MB | retained +%7.1f MB (%.2f B/pt)\n",
              millions, ms, before.now_mb, peak, retained, retained * 1024.0 * 1024.0 / static_cast<double>(o.point_count));
  return 0;
}

/// 9.2: `cnori_bench --las-gen <millions> <path>` writes a LAS 1.2 PDRF 2 file of that many points
/// without holding them all: 10M-point synthetic tiles (each its own seed) laid on a grid 120 m
/// apart, near UTM coordinates, streamed tile by tile. The stress test's input (500M-1B points).
int las_gen_mode(size_t millions, const std::string& path) {
  constexpr size_t kTile = 10'000'000;
  constexpr double kSpacing = 120.0;
  constexpr double kScale = 0.001;
  const double base[3] = {512000.0, 5401000.0, 0.0};
  const size_t total = millions * 1'000'000;
  const size_t tiles = (total + kTile - 1) / kTile;
  const size_t side = static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(tiles))));
  if (total > 0xFFFFFFFFull) {
    std::printf("las-gen: at most 4294M points (LAS 1.2 point count)\n");
    return 1;
  }
  std::ofstream f(fs::path(path), std::ios::binary | std::ios::trunc);
  if (!f) {
    std::printf("las-gen: cannot open %s\n", path.c_str());
    return 1;
  }
  constexpr uint32_t kHeader = 227, kRec = 26;
  std::vector<uint8_t> header(kHeader, 0);
  f.write(reinterpret_cast<const char*>(header.data()), header.size());  // rewritten at the end

  double mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300};
  const double t0 = cnori::now_seconds();
  std::vector<uint8_t> recs;
  size_t written = 0;
  for (size_t t = 0; t < tiles; ++t) {
    cnori::SyntheticSceneOptions o;
    o.point_count = std::min(kTile, total - written);
    o.seed = static_cast<uint32_t>(1000 + t);
    o.include_rgb = true;
    o.include_intensity = true;
    o.global_origin = {base[0] + static_cast<double>(t % side) * kSpacing,
                       base[1] + static_cast<double>(t / side) * kSpacing, base[2]};
    const auto c = cnori::generate_synthetic_scene(o);
    const size_t n = c.size();
    recs.assign(n * kRec, 0);
    for (size_t i = 0; i < n; ++i) {
      const double w[3] = {static_cast<double>(c.x[i]) + c.global_shift[0], static_cast<double>(c.y[i]) + c.global_shift[1],
                           static_cast<double>(c.z[i]) + c.global_shift[2]};
      uint8_t* r = recs.data() + i * kRec;
      for (int k = 0; k < 3; ++k) {
        mn[k] = std::min(mn[k], w[k]);
        mx[k] = std::max(mx[k], w[k]);
        const auto v = static_cast<int32_t>(std::llround((w[k] - base[k]) / kScale));
        std::memcpy(r + 4 * k, &v, 4);
      }
      const auto inten = static_cast<uint16_t>(std::clamp(c.intensity[i], 0.0f, 65535.0f));
      std::memcpy(r + 12, &inten, 2);
      r[14] = 0x09;  // return 1 of 1
      r[15] = c.has_classification() ? static_cast<uint8_t>(c.classification[i] & 0x1F) : 1;
      const uint16_t rgb[3] = {static_cast<uint16_t>(c.r[i] * 257u), static_cast<uint16_t>(c.g[i] * 257u),
                               static_cast<uint16_t>(c.b[i] * 257u)};
      std::memcpy(r + 20, rgb, 6);
    }
    f.write(reinterpret_cast<const char*>(recs.data()), static_cast<std::streamsize>(recs.size()));
    if (!f) {
      std::printf("las-gen: write failed after %zu points\n", written);
      return 1;
    }
    written += n;
    std::printf("\rlas-gen: %zu / %zu M points", written / 1'000'000, total / 1'000'000);
    std::fflush(stdout);
  }

  // Header (LAS 1.2, spec offsets).
  auto put = [&](size_t off, const void* v, size_t len) { std::memcpy(header.data() + off, v, len); };
  std::memcpy(header.data(), "LASF", 4);
  header[24] = 1;
  header[25] = 2;
  const char sw[] = "ComparaNori las-gen";
  std::memcpy(header.data() + 58, sw, sizeof(sw));
  const uint16_t hsize = kHeader;
  put(94, &hsize, 2);
  const uint32_t offset_pts = kHeader;
  put(96, &offset_pts, 4);
  header[104] = 2;
  const uint16_t rec_len = kRec;
  put(105, &rec_len, 2);
  const auto count = static_cast<uint32_t>(written);
  put(107, &count, 4);
  put(111, &count, 4);  // all first returns
  const double scale[3] = {kScale, kScale, kScale};
  put(131, scale, 24);
  put(155, base, 24);
  const double ext[6] = {mx[0], mn[0], mx[1], mn[1], mx[2], mn[2]};
  put(179, ext, 48);
  f.seekp(0);
  f.write(reinterpret_cast<const char*>(header.data()), header.size());
  f.close();
  if (!f) {
    std::printf("las-gen: header write failed\n");
    return 1;
  }
  std::printf("\nlas-gen: %zu points in %zu tiles (%zu x %zu grid, %.0f m) written in %.1f s\n", written, tiles, side,
              side, kSpacing, cnori::now_seconds() - t0);
  return 0;
}

/// BL-084 review: `cnori_bench --mesh-ram <triangles> soup|grid` measures, in a fresh process, the
/// peak commit of a mesh's columns plus `compute_normals_and_pseudonormals` (the glTF load peak
/// that `detail::mesh_load_peak_bytes` estimates), per vertex and per index. `soup`: every
/// triangle has its own 3 vertices (non-indexed or instanced glTF, 1 edge per index); `grid`: a
/// regular grid sharing vertices and edges (a typical scanned mesh).
int mesh_ram_mode(size_t triangles, const std::string& kind) {
  const CommitInfo before = commit_info();
  double peak = 0.0;
  size_t nv = 0, ni = 0;
  {
    cnori::TriangleMesh m;
    if (kind == "grid") {
      const size_t side = static_cast<size_t>(std::sqrt(static_cast<double>(triangles) / 2.0)) + 1;  // quads per side
      const size_t vs = side + 1;
      m.resize_vertices(vs * vs);
      for (size_t y = 0; y < vs; ++y) {
        for (size_t x = 0; x < vs; ++x) {
          const size_t i = y * vs + x;
          m.vx[i] = static_cast<float>(x);
          m.vy[i] = static_cast<float>(y);
          m.vz[i] = static_cast<float>((x * 7 + y * 13) % 5) * 0.1f;
        }
      }
      m.indices.reserve(side * side * 6);
      for (size_t y = 0; y < side; ++y) {
        for (size_t x = 0; x < side; ++x) {
          const auto a = static_cast<uint32_t>(y * vs + x), b = a + 1, c = static_cast<uint32_t>(a + vs), d = c + 1;
          m.indices.insert(m.indices.end(), {a, b, c, b, d, c});
        }
      }
    } else {
      m.resize_vertices(triangles * 3);
      m.indices.resize(triangles * 3);
      for (size_t t = 0; t < triangles; ++t) {
        const float o = static_cast<float>(t);
        for (size_t k = 0; k < 3; ++k) {
          const size_t i = t * 3 + k;
          m.vx[i] = o + (k == 1 ? 1.0f : 0.0f);
          m.vy[i] = (k == 2 ? 1.0f : 0.0f);
          m.vz[i] = 0.0f;
          m.indices[i] = static_cast<uint32_t>(i);
        }
      }
    }
    m.compute_normals_and_pseudonormals();
    nv = m.vertex_count();
    ni = m.indices.size();
    peak = commit_info().peak_mb - before.now_mb;
  }
  const double bytes = peak * 1024.0 * 1024.0;
  const double est = static_cast<double>(cnori::detail::mesh_load_peak_bytes(nv, ni));
  std::printf("Mesh RAM %-4s | %zu vertices, %zu indices | peak +%8.1f MB | estimate %8.1f MB (%.2fx) | %.1f B per (vertex + index)\n",
              kind.c_str(), nv, ni, peak, est / (1024.0 * 1024.0), bytes / est, bytes / static_cast<double>(nv + ni));
  return 0;
}

/// H-11b: `cnori_bench --e57-write <millions> <path>` writes a synthetic RGB + intensity E57;
/// `cnori_bench --e57-ram <path>` then loads it in a fresh process and reports the load's peak
/// extra commit and what the loaded cloud retains (the writer's own peak would hide the reader's).
int e57_write_mode(size_t millions, const std::string& path) {
  cnori::SyntheticSceneOptions o;
  o.point_count = millions * 1'000'000;
  o.include_rgb = true;
  o.include_intensity = true;
  const auto cloud = cnori::generate_synthetic_scene(o);
  std::string err;
  if (!cnori::save_e57(cloud, path, &err)) {
    std::printf("E57 write failed: %s\n", err.c_str());
    return 1;
  }
  return 0;
}

// H-27b1: test files for the loader A/B (`--io-gen`), and best / median whole-file load time plus
// batch-stream throughput (`--load`; the stream part only where the batch reader exists).
int io_gen_mode(size_t millions, const std::string& dir) {
  cnori::SyntheticSceneOptions o;
  o.point_count = millions * 1'000'000;
  o.include_rgb = true;
  o.include_intensity = true;
  auto cloud = cnori::generate_synthetic_scene(o);
  cloud.global_shift = {512000.0, 5401000.0, 250.0};
  std::string err;
  fs::create_directories(dir);
  const auto out = [&](const char* name) { return (fs::path(dir) / name).string(); };
  bool ok = cnori::save_las_laz(cloud, out("io.las"), false, &err) && cnori::save_las_laz(cloud, out("io.laz"), true, &err) &&
            cnori::save_ply(cloud, out("io_bin.ply"), true, &err) && cnori::save_e57(cloud, out("io.e57"), &err);
  // ASCII PLY: a fifth of the points (the text is ~5x larger).
  cnori::PointCloud fifth;
  const size_t ns = cloud.size() / 5;
  fifth.resize_xyz_uninitialized(ns);
  fifth.enable_rgb_uninitialized(ns);
  fifth.enable_intensity_uninitialized(ns);
  for (size_t i = 0; i < ns; ++i) {
    fifth.x[i] = cloud.x[i];
    fifth.y[i] = cloud.y[i];
    fifth.z[i] = cloud.z[i];
    fifth.r[i] = cloud.r[i];
    fifth.g[i] = cloud.g[i];
    fifth.b[i] = cloud.b[i];
    fifth.intensity[i] = cloud.intensity[i];
  }
  fifth.global_shift = cloud.global_shift;
  ok = ok && cnori::save_ply(fifth, out("io_ascii.ply"), false, &err);
  if (!ok) {
    std::printf("io-gen failed: %s\n", err.c_str());
    return 1;
  }
  return 0;
}

int load_mode(const std::string& path, int runs, size_t batch) {
  std::vector<double> ms;
  size_t pts = 0;
  for (int r = 0; r < runs; ++r) {
    const double t0 = cnori::now_seconds();
    const auto res = cnori::load_point_cloud(path);
    const double t = (cnori::now_seconds() - t0) * 1000.0;
    if (!res.ok) {
      std::printf("load failed: %s\n", res.error.c_str());
      return 1;
    }
    pts = 0;
    for (const auto& c : res.clouds) pts += c.size();
    ms.push_back(t);
  }
  std::sort(ms.begin(), ms.end());
  std::printf("load %-12s | %zu pts | best %8.1f ms | median %8.1f ms | %6.1f M pts/s\n",
              fs::path(path).filename().string().c_str(), pts, ms.front(), ms[ms.size() / 2],
              static_cast<double>(pts) / 1e3 / ms.front());
#if __has_include("cnori/point_batch_reader.hpp")
  std::vector<double> sms;
  size_t spts = 0, batches = 0;
  for (int r = 0; r < runs; ++r) {
    const double t0 = cnori::now_seconds();
    std::string err;
    auto rd = cnori::open_point_batch_reader(path, {}, &err);
    if (!rd) {
      std::printf("stream open failed: %s\n", err.c_str());
      return 1;
    }
    rd->resolve_rgb_depth();
    cnori::PointBatch b;
    spts = 0;
    batches = 0;
    while (rd->next(b, batch)) {
      spts += b.cloud.size();
      ++batches;
    }
    sms.push_back((cnori::now_seconds() - t0) * 1000.0);
  }
  std::sort(sms.begin(), sms.end());
  std::printf("stream %-10s | %zu pts in %zu batches of <= %zu | best %8.1f ms | median %8.1f ms | %6.1f M pts/s\n",
              fs::path(path).filename().string().c_str(), spts, batches, batch, sms.front(), sms[sms.size() / 2],
              static_cast<double>(spts) / 1e3 / sms.front());
#else
  (void)batch;
#endif
  return 0;
}

int e57_ram_mode(const std::string& path) {
  const CommitInfo before = commit_info();
  double ms = 0.0, retained = 0.0, peak = 0.0;
  size_t pts = 0;
  {
    const auto r = cnori::load_point_cloud(path);
    if (!r.ok) {
      std::printf("E57 load failed: %s\n", r.error.c_str());
      return 1;
    }
    ms = r.elapsed_ms;
    for (const auto& c : r.clouds) pts += c.size();
    const CommitInfo after = commit_info();
    retained = after.now_mb - before.now_mb;
    peak = after.peak_mb - before.now_mb;
  }
  std::printf("E57 load RAM (%zu pts) | load %8.1f ms | peak +%7.1f MB (%.1f B/pt) | retained +%7.1f MB (%.1f B/pt)\n",
              pts, ms, peak, peak * 1024.0 * 1024.0 / static_cast<double>(std::max<size_t>(1, pts)), retained,
              retained * 1024.0 * 1024.0 / static_cast<double>(std::max<size_t>(1, pts)));
  return 0;
}

// H-33: full RANSAC detection on a 5-shape scene (plane, sphere, cylinder, cone, torus; exact
// normals, 2 mm noise): `pts_per_shape` points per shape, all five types enabled, `rounds` runs.
// With `classic`, only the plane / sphere / cylinder are generated and detected.
// Prints each run's time and the detected types.
int ransac_mode(size_t pts_per_shape, int rounds, bool classic) {
  constexpr double kPi = 3.14159265358979323846;
  std::mt19937 rng(17u);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> g(0.0, 0.002);
  std::vector<float> xs, ys, zs, nxs, nys, nzs;
  const auto add = [&](double x, double y, double z, double nx, double ny, double nz) {
    xs.push_back(static_cast<float>(x + g(rng)));
    ys.push_back(static_cast<float>(y + g(rng)));
    zs.push_back(static_cast<float>(z + g(rng)));
    nxs.push_back(static_cast<float>(nx));
    nys.push_back(static_cast<float>(ny));
    nzs.push_back(static_cast<float>(nz));
  };
  for (size_t i = 0; i < pts_per_shape; ++i) add(-20.0 + 40.0 * u01(rng), -6.0 + 12.0 * u01(rng), -3.0, 0, 0, 1);
  for (size_t i = 0; i < pts_per_shape; ++i) {  // sphere (12, 0, 2), R 2
    const double th = 2.0 * kPi * u01(rng), cz = -1.0 + 2.0 * u01(rng), sz = std::sqrt(1.0 - cz * cz);
    add(12.0 + 2.0 * sz * std::cos(th), 2.0 * sz * std::sin(th), 2.0 + 2.0 * cz, sz * std::cos(th), sz * std::sin(th), cz);
  }
  for (size_t i = 0; i < pts_per_shape; ++i) {  // vertical cylinder (-12, 0), R 1.5, z 0..6
    const double th = 2.0 * kPi * u01(rng);
    add(-12.0 + 1.5 * std::cos(th), 1.5 * std::sin(th), 6.0 * u01(rng), std::cos(th), std::sin(th), 0.0);
  }
  const double ca = std::cos(25.0 * kPi / 180.0), sa = std::sin(25.0 * kPi / 180.0);
  for (size_t i = 0; i < (classic ? 0 : pts_per_shape); ++i) {  // cone, apex (4, 0, 0), axis +z, 25 deg, h 0.8..4
    const double h = std::sqrt(0.64 + u01(rng) * (16.0 - 0.64)), th = 2.0 * kPi * u01(rng);
    const double r = h * sa / ca;
    add(4.0 + r * std::cos(th), r * std::sin(th), h, ca * std::cos(th), ca * std::sin(th), -sa);
  }
  for (size_t got = 0; got < (classic ? 0 : pts_per_shape);) {  // torus (-4, 0, 1), axis +z, R 2.5, r 0.6
    const double th = 2.0 * kPi * u01(rng), ph = 2.0 * kPi * u01(rng);
    if (u01(rng) * 3.1 > 2.5 + 0.6 * std::cos(ph)) continue;
    const double rho = 2.5 + 0.6 * std::cos(ph);
    add(-4.0 + rho * std::cos(th), rho * std::sin(th), 1.0 + 0.6 * std::sin(ph), std::cos(ph) * std::cos(th),
        std::cos(ph) * std::sin(th), std::sin(ph));
    ++got;
  }
  cnori::PointCloud scene;
  const size_t n = xs.size();
  scene.resize_xyz_uninitialized(n);
  scene.enable_normals_uninitialized(n);
  for (size_t i = 0; i < n; ++i) {
    scene.x[i] = xs[i]; scene.y[i] = ys[i]; scene.z[i] = zs[i];
    scene.nx[i] = nxs[i]; scene.ny[i] = nys[i]; scene.nz[i] = nzs[i];
  }
  scene.recompute_bounds();
  cnori::RansacParams rp;
  rp.detect_cones = !classic;
  rp.detect_tori = !classic;
  rp.epsilon = 0.02f;
  rp.bitmap_epsilon = 0.3f;
  rp.min_support_points = pts_per_shape / 4;
  rp.max_primitives = 8;
  for (int r = 0; r < rounds; ++r) {
    const auto res = cnori::detect_ransac_primitives(scene, rp);
    std::string types;
    for (const auto& p : res.primitives) types += p.name.substr(0, p.name.find('_')) + "(" + std::to_string(p.inlier_count) + ") ";
    std::printf("RANSAC %d-shape scene (%zu pts) | %8.1f ms | %zu primitives: %s| assigned %zu\n", classic ? 3 : 5, n, res.elapsed_ms,
                res.primitives.size(), types.c_str(), res.assigned_points);
  }
  return 0;
}

// H-24: Morton kernels on 10M synthetic points. `rounds` interleaved rounds of scalar / AVX2
// magic bits / AVX2 + PDEP, each the best of 5 single-threaded and of 5 parallel (octree-build
// chunking: 65,536-point blocks on the global pool); prints the per-kernel minimum over rounds.
int morton_mode(int rounds) {
  cnori::SyntheticSceneOptions o;
  o.point_count = 10'000'000;
  const auto cloud = cnori::generate_synthetic_scene(o);
  const size_t n = cloud.size();
  std::vector<uint64_t> out(n);
  using Enc = void (*)(const float*, const float*, const float*, size_t, const cnori::AABB3f&, uint64_t*) noexcept;
  struct K { const char* name; Enc fn; double st = 1e9, mt = 1e9; };
  std::vector<K> ks = {{"scalar", &cnori::morton3d_encode_scalar}};
#if defined(_M_X64) || defined(__x86_64__)
  const auto& isa = cnori::get_system_info().isa;
  if (cnori::can_run_avx2_tus(isa)) ks.push_back({"avx2 magic bits", &cnori::morton3d_encode_avx2});
  if (cnori::can_run_avx2_tus(isa)) ks.push_back({"avx2 + pdep", &cnori::morton3d_encode_avx2_bmi2});
#endif
  const float* x = cloud.x.data();
  const float* y = cloud.y.data();
  const float* z = cloud.z.data();
  for (int r = 0; r < rounds; ++r) {
    for (auto& k : ks) {
      k.st = std::min(k.st, bench_best_ms(5, [&] { k.fn(x, y, z, n, cloud.bounds, out.data()); }));
      k.mt = std::min(k.mt, bench_best_ms(5, [&] {
        cnori::ThreadPool::global().parallel_for(n, 65536, [&](size_t b, size_t e, uint32_t) {
          k.fn(x + b, y + b, z + b, e - b, cloud.bounds, out.data() + b);
        });
      }));
    }
  }
  const auto& sys = cnori::get_system_info();
  std::printf("Morton kernels (10M pts, %s family 0x%X, fast_pdep=%d, dispatched: %s)\n", sys.cpu_vendor.c_str(),
              sys.cpu_family, sys.isa.fast_pdep ? 1 : 0, cnori::morton_kernel_name(cnori::active_morton_kernel()));
  for (const auto& k : ks) {
    std::printf("  %-16s | 1T %7.2f ms (%7.1f M/s) | %uT %6.2f ms (%7.1f M/s)\n", k.name, k.st, n / 1e3 / k.st,
                sys.logical_cores, k.mt, n / 1e3 / k.mt);
  }
  return 0;
}

// H-27: `cnori_bench --cnori <millions> <dir> [rounds]` writes a synthetic cloud with RGB,
// intensity, classification, normals and one scalar field as `.cnori` v1 (render payload only)
// and v2 (every attribute), and as uncompressed LAS. Rounds alternate the order. Prints best
// save / open times and file sizes. "LAS + octree" is what reopening an editable cloud cost
// before v2: load the LAS, then build the octree.
int cnori_mode(size_t millions, const std::string& dir, int rounds) {
  namespace fs = std::filesystem;
  cnori::SyntheticSceneOptions o;
  o.point_count = millions * 1'000'000;
  o.include_rgb = true;
  o.include_intensity = true;
  o.include_normals = true;
  o.include_classification = true;
  cnori::PointCloud cloud = cnori::generate_synthetic_scene(o);
  auto& sf = cloud.add_scalar_field("C2C", cloud.size());
  for (size_t i = 0; i < cloud.size(); ++i) sf.values.data()[i] = static_cast<float>(i % 1000) * 0.01f;
  sf.recompute_stats();
  cloud.freeze();
  const auto built = cnori::build_morton_octree(cloud);
  const fs::path base = cnori::utf8_path(dir);
  const std::string v1 = cnori::path_to_utf8(base / "bench_h27_v1.cnori");
  const std::string v2 = cnori::path_to_utf8(base / "bench_h27_v2.cnori");
  const std::string las = cnori::path_to_utf8(base / "bench_h27.las");
  auto ms_of = [](auto&& fn) {
    const double t0 = cnori::now_seconds();
    fn();
    return (cnori::now_seconds() - t0) * 1000.0;
  };
  double s1 = 1e18, s2 = 1e18, sl = 1e18, o1 = 1e18, o2 = 1e18, ol = 1e18;
  for (int r = 0; r < rounds; ++r) {
    // Alternate which format goes first (AGENTS: interleaved A/B; this laptop drifts).
    auto save_v1 = [&] { s1 = std::min(s1, ms_of([&] { cnori::save_cnori_cache(*built.octree, v1); })); };
    auto save_v2 = [&] { s2 = std::min(s2, ms_of([&] { cnori::save_cnori(cloud, built.octree.get(), v2); })); };
    auto save_l = [&] { sl = std::min(sl, ms_of([&] { cnori::save_las_laz(cloud, las, false); })); };
    auto open_v1 = [&] { o1 = std::min(o1, ms_of([&] { auto x = cnori::open_cnori(v1); })); };
    auto open_v2 = [&] {
      o2 = std::min(o2, ms_of([&] {
        auto x = cnori::open_cnori(v2);
        if (!x.ok) std::printf("v2 open failed: %s\n", x.error.c_str());
      }));
    };
    auto open_l = [&] {
      ol = std::min(ol, ms_of([&] {
        auto x = cnori::load_las_laz(las);
        auto t = cnori::build_morton_octree(x.clouds.at(0));
      }));
    };
    if (r % 2 == 0) {
      save_v1(); save_v2(); save_l(); open_v1(); open_v2(); open_l();
    } else {
      save_l(); save_v2(); save_v1(); open_l(); open_v2(); open_v1();
    }
  }
  const double n = static_cast<double>(cloud.size());
  auto mb = [](const std::string& p) { return static_cast<double>(fs::file_size(cnori::utf8_path(p))) / 1048576.0; };
  std::printf(".cnori H-27 (%zuM pts: rgb, intensity, class, normals, 1 SF; best of %d, warm file cache)\n", millions, rounds);
  std::printf("  v1 (payload only)   | save %8.1f ms | open %8.2f ms (mmap, view-only) | %7.1f MB (%.1f B/pt)\n", s1, o1,
              mb(v1), mb(v1) * 1048576.0 / n);
  std::printf("  v2 (all attributes) | save %8.1f ms | open %8.1f ms (cloud + octree)  | %7.1f MB (%.1f B/pt) | open %6.1f M pts/s\n",
              s2, o2, mb(v2), mb(v2) * 1048576.0 / n, n / 1e3 / o2);
  std::printf("  LAS 1.4 + octree    | save %8.1f ms | open %8.1f ms (load + build)   | %7.1f MB (%.1f B/pt)\n", sl, ol,
              mb(las), mb(las) * 1048576.0 / n);
  // H-27c: work on the opened v2 cloud (mapped columns since H-27c, a RAM copy before): pack every
  // node's GPU tile, and build a KD-tree. Best of `rounds`, after a warm-up pass.
  {
    const auto opened = cnori::open_cnori(v2);
    const cnori::OctreeIndex& oct = *opened.octree;
    std::vector<cnori::GpuPoint20> tile(cnori::kDefaultMaxNodePoints * 2);
    auto pack_all = [&] {
      uint64_t sum = 0;
      for (uint32_t id = 0; id < oct.nodes.size(); ++id) {
        const uint32_t c = oct.node_point_count(id);
        if (c > tile.size()) tile.resize(c);
        sum += oct.copy_node_points(id, tile.data());
      }
      return sum;
    };
    pack_all();
    double tp = 1e18, tk = 1e18;
    for (int r = 0; r < rounds; ++r) {
      tp = std::min(tp, ms_of([&] { pack_all(); }));
      tk = std::min(tk, ms_of([&] {
        cnori::KdTree3f kd;
        kd.build(opened.cloud);
      }));
    }
    std::printf("  v2 opened cloud     | pack all tiles %8.1f ms (%.0f M pts/s) | KD-tree build %8.1f ms\n", tp,
                n / 1e3 / tp, tk);
  }
  return 0;
}

/// H-27: `cnori_bench --cnori-ram <path>` opens a v2 file in a fresh process and reports the
/// open's peak extra commit and what the opened cloud + octree retain.
/// H-27b2: `cnori_bench --ingest <in> <out.cnori> <budget MB> [whole]`, one run per process.
/// Streams `in` into `out` under the RAM budget and reports time, peak extra commit and the
/// ingest's buckets; `whole` instead times load -> build_morton_octree -> save_cnori.
int ingest_mode(const std::string& in, const std::string& out, size_t budget_mb, bool whole) {
  const CommitInfo before = commit_info();
  const double t0 = cnori::now_seconds();
  uint64_t pts = 0;
  std::string extra;
  if (whole) {
    const auto loaded = cnori::load_point_cloud(in);
    if (!loaded.ok || loaded.clouds.empty()) {
      std::printf("load failed: %s\n", loaded.error.c_str());
      return 1;
    }
    const auto built = cnori::build_morton_octree(loaded.clouds[0]);
    std::string err;
    if (!cnori::save_cnori(loaded.clouds[0], built.octree.get(), out, &err)) {
      std::printf("save failed: %s\n", err.c_str());
      return 1;
    }
    pts = loaded.clouds[0].size();
  } else {
    cnori::CnoriIngestOptions io;
    io.ram_budget_bytes = budget_mb * 1024 * 1024;
    // 9.3c: when each stage label is first reported (the stages run in this order; the RGB depth
    // pass, if any, falls inside "bounds", and seal + rename inside "writing columns").
    std::vector<std::pair<std::string, double>> stages;
    cnori::ProgressReporter rep(
        [&](float, const std::string& s) {
          if (stages.empty() || stages.back().first != s) stages.emplace_back(s, cnori::now_seconds());
        },
        0.0);
    const auto r = cnori::ingest_file_to_cnori(in, {}, 0, out, io, nullptr, &rep);
    const double t_end = cnori::now_seconds();
    for (size_t i = 0; i < stages.size(); ++i) {
      const double next = i + 1 < stages.size() ? stages[i + 1].second : t_end;
      std::printf("  stage %-26s %9.1f ms\n", stages[i].first.c_str(), (next - stages[i].second) * 1000.0);
    }
    if (!r.ok) {
      std::printf("ingest failed: %s\n", r.error.c_str());
      return 1;
    }
    pts = r.stats.points;
    {
      // 9.3c: the app opens the cache file right after the ingest (IngestToCnoriWorker).
      const double o0 = cnori::now_seconds();
      const auto opened = cnori::open_cnori(out);
      std::printf("  open (verify all nodes)        %9.1f ms%s\n", (cnori::now_seconds() - o0) * 1000.0,
                  opened.ok ? "" : " FAILED");
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), " | L %u, %u buckets (largest %.2fM, cap %.2fM)%s, spill %.0f MB", r.stats.level,
                  r.stats.buckets, static_cast<double>(r.stats.largest_bucket) / 1e6,
                  static_cast<double>(r.stats.bucket_capacity) / 1e6, r.stats.over_budget ? " OVER" : (r.stats.header_bounds_used ? " header-bounds" : ""),
                  static_cast<double>(r.stats.spill_bytes) / 1048576.0);
    extra = buf;
  }
  const double ms = (cnori::now_seconds() - t0) * 1000.0;
  const CommitInfo after = commit_info();
  std::printf("%s %-12s | %llu pts | %8.1f ms | peak +%7.1f MB (%.1f B/pt)%s\n", whole ? "whole " : "ingest",
              std::filesystem::path(in).filename().string().c_str(), static_cast<unsigned long long>(pts), ms,
              after.peak_mb - before.now_mb, (after.peak_mb - before.now_mb) * 1048576.0 / static_cast<double>(std::max<uint64_t>(1, pts)),
              extra.c_str());
  return 0;
}

int cnori_ram_mode(const std::string& path) {
  const CommitInfo before = commit_info();
  double ms = 0.0, retained = 0.0, peak = 0.0;
  size_t pts = 0;
  {
    const auto r = cnori::open_cnori(path);
    if (!r.ok) {
      std::printf("open failed: %s\n", r.error.c_str());
      return 1;
    }
    ms = r.elapsed_ms;
    pts = r.cloud.size();
    const CommitInfo after = commit_info();
    retained = after.now_mb - before.now_mb;
    peak = after.peak_mb - before.now_mb;
  }
  const double per = 1048576.0 / static_cast<double>(std::max<size_t>(1, pts));
  std::printf(".cnori v2 open RAM (%zu pts) | open %8.1f ms | peak +%7.1f MB (%.1f B/pt) | retained +%7.1f MB (%.1f B/pt)\n",
              pts, ms, peak, peak * per, retained, retained * per);
  return 0;
}

// H-28: `cnori_bench --history <millions>`: undo / redo cost and what each retained step holds.
int history_mode(size_t millions) {
  cnori::SyntheticSceneOptions o;
  o.point_count = millions * 1'000'000;
  o.include_rgb = true;
  o.include_intensity = true;
  cnori::CloudRegistry reg;
  const uint32_t id = reg.add(cnori::generate_synthetic_scene(o));
  const auto v1 = reg.get(id);
  const CommitInfo c0 = commit_info();
  // Step 1: add a scalar field (shares every other column).
  cnori::PointCloud a = *v1;
  auto& sf = a.add_scalar_field("s", a.size());
  for (size_t i = 0; i < a.size(); ++i) sf.values.data()[i] = static_cast<float>(i);
  reg.commit(id, v1, std::move(a));
  const auto s1 = reg.history_stats();
  // Step 2: a baked transform (rewrites x / y / z).
  const auto v2 = reg.get(id);
  cnori::PointCloud b = *v2;
  const double m[16] = {1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3, 0, 0, 0, 1};
  cnori::apply_transform_to_cloud(b, m);
  reg.commit(id, v2, std::move(b));
  const auto s2 = reg.history_stats();
  const CommitInfo c1 = commit_info();
  // Undo / redo round trips.
  constexpr int kRounds = 100'000;
  const double t0 = cnori::now_seconds();
  for (int i = 0; i < kRounds; ++i) {
    reg.restore_version(id, 1);
    reg.restore_version(id, 3);
  }
  const double us = (cnori::now_seconds() - t0) * 1e6 / (2.0 * kRounds);
  std::printf("H-28 history (%zuM pts, rgb + intensity) | undo/redo %.3f us per restore (%d round trips)\n", millions, us,
              kRounds);
  std::printf("  retained after +scalar field: %zu version(s), %.1f MB | after +transform: %zu, %.1f MB | commit growth %.1f MB\n",
              s1.versions, static_cast<double>(s1.bytes) / 1048576.0, s2.versions, static_cast<double>(s2.bytes) / 1048576.0,
              c1.now_mb - c0.now_mb);
  return 0;
}

/// BL-102: octree build time with the rank-stride LOD sample (old) against the even one, on a
/// real file, in one process; the order alternates each round (this laptop drifts).
int octree_lod_mode(const std::string& path, int rounds) {
  auto loaded = cnori::load_point_cloud(path);
  if (!loaded.ok || loaded.clouds.empty()) {
    std::printf("load failed: %s\n", loaded.error.c_str());
    return 1;
  }
  const auto& cloud = loaded.clouds[0];
  cnori::OctreeBuildOptions rank;
  rank.rank_lod_levels = 99;
  const cnori::OctreeBuildOptions even;
  std::vector<double> tr, te;
  size_t nodes_r = 0, nodes_e = 0;
  auto run = [&](const cnori::OctreeBuildOptions& o, std::vector<double>& out, size_t& nodes) {
    const double t0 = cnori::now_seconds();
    const auto b = cnori::build_morton_octree(cloud, o);
    out.push_back((cnori::now_seconds() - t0) * 1000.0);
    nodes = b.ok ? b.octree->nodes.size() : 0;
  };
  run(even, te, nodes_e);  // warm-up, not counted
  te.clear();
  for (int r = 0; r < rounds; ++r) {
    if (r % 2 == 0) {
      run(rank, tr, nodes_r);
      run(even, te, nodes_e);
    } else {
      run(even, te, nodes_e);
      run(rank, tr, nodes_r);
    }
  }
  auto stats = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return std::pair<double, double>{v.front(), v[v.size() / 2]};
  };
  const auto [rb, rm] = stats(tr);
  const auto [eb, em] = stats(te);
  std::printf("BL-102 octree build (%s, %zu pts, %d rounds, order alternated)\n", path.c_str(), cloud.size(), rounds);
  std::printf("  rank stride (old) | best %8.1f ms | median %8.1f ms | %zu nodes\n", rb, rm, nodes_r);
  std::printf("  even in space     | best %8.1f ms | median %8.1f ms | %zu nodes\n", eb, em, nodes_e);

  // Coverage of what a zoomed-out view draws: the nodes down to level L. Share of the cloud's
  // occupied voxels (edge = root / 256) holding at least one of those points; more = fewer holes.
  const auto br = cnori::build_morton_octree(cloud, rank);
  const auto be = cnori::build_morton_octree(cloud, even);
  if (!br.ok || !be.ok) return 1;
  const float vox = br.octree->root_size / 256.0f;
  const float* rm0 = br.octree->root_min;
  auto key = [&](float x, float y, float z) {
    const auto q = [&](float v, float m) { return static_cast<uint64_t>(std::max(0.0f, (v - m) / vox)) & 0x1FFFFF; };
    return q(x, rm0[0]) | (q(y, rm0[1]) << 21) | (q(z, rm0[2]) << 42);
  };
  std::unordered_set<uint64_t> all;
  for (size_t i = 0; i < cloud.size(); ++i) all.insert(key(cloud.x[i], cloud.y[i], cloud.z[i]));
  std::printf("  overview coverage (voxel %.2f m, %zu occupied):\n", vox, all.size());
  for (uint32_t L = 0; L <= 5; ++L) {
    double cov[2];
    uint64_t pts[2];
    int k = 0;
    for (const auto* t : {br.octree.get(), be.octree.get()}) {
      std::unordered_set<uint64_t> hit;
      uint64_t n = 0;
      for (uint32_t id = 0; id < t->nodes.size(); ++id) {
        if (t->nodes[id].level > L) continue;
        n += t->for_each_node_xyz(id, [&](float x, float y, float z) { hit.insert(key(x, y, z)); });
      }
      cov[k] = 100.0 * static_cast<double>(hit.size()) / static_cast<double>(all.size());
      pts[k] = n;
      ++k;
    }
    std::printf("    levels 0..%u | rank %5.1f%% of voxels (%9llu pts) | even %5.1f%% (%9llu pts)\n", L, cov[0],
                static_cast<unsigned long long>(pts[0]), cov[1], static_cast<unsigned long long>(pts[1]));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 3 && std::string(argv[1]) == "--octree-lod") {
    return octree_lod_mode(argv[2], argc >= 4 ? std::stoi(argv[3]) : 6);
  }
  if (argc >= 3 && std::string(argv[1]) == "--history") {
    return history_mode(static_cast<size_t>(std::stoul(argv[2])));
  }
  if (argc >= 4 && std::string(argv[1]) == "--cnori") {
    return cnori_mode(static_cast<size_t>(std::stoul(argv[2])), argv[3], argc >= 5 ? std::stoi(argv[4]) : 3);
  }
  if (argc >= 5 && std::string(argv[1]) == "--ingest") {
    return ingest_mode(argv[2], argv[3], static_cast<size_t>(std::stoul(argv[4])), argc >= 6 && std::string(argv[5]) == "whole");
  }
  if (argc >= 3 && std::string(argv[1]) == "--cnori-ram") {
    return cnori_ram_mode(argv[2]);
  }
  if (argc >= 2 && std::string(argv[1]) == "--ransac") {
    return ransac_mode(argc >= 3 ? static_cast<size_t>(std::stoul(argv[2])) : 40000, argc >= 4 ? std::stoi(argv[3]) : 3,
                       argc >= 5 && std::string(argv[4]) == "classic");
  }
  if (argc >= 2 && std::string(argv[1]) == "--morton") {
    return morton_mode(argc >= 3 ? std::stoi(argv[2]) : 3);
  }
  if (argc >= 4 && std::string(argv[1]) == "--las-gen") {
    return las_gen_mode(static_cast<size_t>(std::stoul(argv[2])), argv[3]);
  }
  if (argc >= 4 && std::string(argv[1]) == "--mesh-ram") {
    return mesh_ram_mode(static_cast<size_t>(std::stoul(argv[2])), argv[3]);
  }
  if (argc >= 3 && std::string(argv[1]) == "--octree-ram") {
    return octree_ram_mode(static_cast<size_t>(std::stoul(argv[2])));
  }
  if (argc >= 4 && std::string(argv[1]) == "--e57-write") {
    return e57_write_mode(static_cast<size_t>(std::stoul(argv[2])), argv[3]);
  }
  if (argc >= 4 && std::string(argv[1]) == "--io-gen") {
    return io_gen_mode(static_cast<size_t>(std::stoul(argv[2])), argv[3]);
  }
  if (argc >= 3 && std::string(argv[1]) == "--load") {
    return load_mode(argv[2], argc >= 4 ? std::stoi(argv[3]) : 5,
                     argc >= 5 ? static_cast<size_t>(std::stoul(argv[4])) : size_t{1} << 20);
  }
  if (argc >= 3 && std::string(argv[1]) == "--e57-ram") {
    return e57_ram_mode(argv[2]);
  }
  const cnori::SystemInfo& sys = cnori::get_system_info();
  std::printf("=== ComparaNori C++20/SIMD Micro-Benchmarks (Phase 1) ===\n");
  std::printf("CPU: %s (%u threads) | RAM: %.2f GB | SIMD: %s\n\n",
              sys.cpu_brand.c_str(),
              sys.logical_cores,
              static_cast<double>(sys.total_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
              cnori::simd_level_to_string(sys.simd_level));

  // ---------------------------------------------------------------------------
  // 1. SIMD Kernel Benchmarks (Scalar vs Runtime-Dispatched AVX2/FMA3/BMI2)
  // ---------------------------------------------------------------------------
  constexpr size_t kPts = 10'000'000;
  cnori::SyntheticSceneOptions gen_opts;
  gen_opts.point_count = kPts;
  gen_opts.include_rgb = true;
  gen_opts.include_intensity = true;

  const double t_gen0 = cnori::now_seconds();
  cnori::PointCloud cloud = cnori::generate_synthetic_scene(gen_opts);
  const double gen_ms = (cnori::now_seconds() - t_gen0) * 1000.0;
  std::printf("[Synthetic Gen] 10M pts | %7.2f ms | %7.2f M pts/s\n\n",
              gen_ms, (static_cast<double>(kPts) / 1e6) / (gen_ms / 1e3));

  // H-05 (ADR-0002): cost of the copy-on-write column API, and RAM of a new version.
  {
    cnori::PointCloud w = cloud;  // shares storage with `cloud`
    float* raw = w.x.data();       // detaches once; the timed loops below write in place
    const double t_raw = bench_best_ms(5, [&]() {
      for (size_t i = 0; i < kPts; ++i) raw[i] = static_cast<float>(i) * 0.5f;
    });
    const double t_col = bench_best_ms(5, [&]() {
      for (size_t i = 0; i < kPts; ++i) w.x[i] = static_cast<float>(i) * 0.5f;
    });
    cnori::AlignedBuffer<float> plain;  // the pre-H-05 column type
    plain.resize_uninitialized(kPts);
    const double t_plain = bench_best_ms(5, [&]() {
      for (size_t i = 0; i < kPts; ++i) plain[i] = static_cast<float>(i) * 0.5f;
    });
    std::printf("CowColumn write loop (10M) | raw ptr: %7.2f ms | AlignedBuffer[i]: %7.2f ms | CowColumn[i]: %7.2f ms (%.2fx)\n",
                t_raw, t_plain, t_col, t_col / t_plain);

    cnori::CloudRegistry reg;
    const uint32_t id = reg.add(cnori::PointCloud(cloud));
    const auto base = reg.get(id);
    const uint64_t rss0 = cnori::get_process_rss_bytes();
    const double t_sf0 = cnori::now_seconds();
    {
      cnori::PointCloud next = *base;
      auto& sf = next.add_scalar_field("Bench", next.size());
      float* v = sf.values.data();
      for (size_t i = 0; i < next.size(); ++i) v[i] = 1.0f;
      reg.commit(id, base, std::move(next));
    }
    const double sf_ms = (cnori::now_seconds() - t_sf0) * 1000.0;
    const uint64_t rss1 = cnori::get_process_rss_bytes();
    const auto head = reg.get(id);
    cnori::PointCloud deep = *head;  // what a full copy would cost: detach every column
    (void)deep.x.data(); (void)deep.y.data(); (void)deep.z.data(); (void)deep.r.data(); (void)deep.g.data();
    (void)deep.b.data(); (void)deep.intensity.data(); (void)deep.scalar_fields[0].values.data();
    const uint64_t rss2 = cnori::get_process_rss_bytes();
    std::printf("Add scalar field v2 (10M) | %7.2f ms | RSS +%.1f MB (full deep copy would be +%.1f MB)\n\n", sf_ms,
                static_cast<double>(rss1 - rss0) / 1048576.0, static_cast<double>(rss2 - rss1) / 1048576.0);
  }

  // Bounds SoA
  volatile float sink = 0.0f;
  const double b_sc = bench_best_ms(5, [&]() {
    auto b = cnori::compute_bounds_soa_scalar(cloud.x.data(), cloud.y.data(), cloud.z.data(), kPts);
    sink = b.min_x + b.max_z;
  });
  const double b_av = bench_best_ms(5, [&]() {
    auto b = cnori::compute_bounds_soa(cloud.x.data(), cloud.y.data(), cloud.z.data(), kPts);
    sink = b.min_x + b.max_z;
  });
  std::printf("compute_bounds_soa  (10M pts) | Scalar: %7.2f ms (%6.1f M/s) | AVX2: %6.2f ms (%7.1f M/s) | %.2fx\n",
              b_sc, 10.0 / (b_sc / 1e3), b_av, 10.0 / (b_av / 1e3), b_sc / b_av);

  // Transform 4x4 SoA
  const float mat[16] = {
      0.9998f, -0.0174f, 0.0f, 0.1f,
      0.0174f,  0.9998f, 0.0f, -0.1f,
      0.0f,     0.0f,    1.0f, 0.05f,
      0.0f,     0.0f,    0.0f, 1.0f};
  auto tx = cloud.x, ty = cloud.y, tz = cloud.z;
  const double t_sc = bench_best_ms(5, [&]() {
    cnori::transform_points_soa_scalar(tx.data(), ty.data(), tz.data(), kPts, mat);
  });
  const double t_av = bench_best_ms(5, [&]() {
    cnori::transform_points_soa(tx.data(), ty.data(), tz.data(), kPts, mat);
  });
  std::printf("transform_points    (10M pts) | Scalar: %7.2f ms (%6.1f M/s) | AVX2: %6.2f ms (%7.1f M/s) | %.2fx\n",
              t_sc, 10.0 / (t_sc / 1e3), t_av, 10.0 / (t_av / 1e3), t_sc / t_av);

  // Morton 3D 63-bit
  std::vector<uint64_t> morton(kPts);
  const double m_sc = bench_best_ms(5, [&]() {
    cnori::morton3d_encode_scalar(cloud.x.data(), cloud.y.data(), cloud.z.data(), kPts, cloud.bounds, morton.data());
  });
  const double m_av = bench_best_ms(5, [&]() {
    cnori::morton3d_encode(cloud.x.data(), cloud.y.data(), cloud.z.data(), kPts, cloud.bounds, morton.data());
  });
  std::printf("morton3d_encode     (10M pts) | Scalar: %7.2f ms (%6.1f M/s) | Dispatch: %6.2f ms (%7.1f M/s) | %.2fx\n",
              m_sc, 10.0 / (m_sc / 1e3), m_av, 10.0 / (m_av / 1e3), m_sc / m_av);

  // GPU Pack 20-byte struct
  std::vector<cnori::GpuPoint20> gpu_buf(kPts);
  const float origin[3] = {0.0f, 0.0f, 0.0f};
  const double g_sc = bench_best_ms(3, [&]() {
    cnori::quantize_pack_gpu_scalar(
        cloud.x.data(), cloud.y.data(), cloud.z.data(),
        cloud.r.data(), cloud.g.data(), cloud.b.data(),
        cloud.intensity.data(), kPts, origin, gpu_buf.data());
  });
  const double g_av = bench_best_ms(3, [&]() {
    cnori::quantize_pack_gpu(
        cloud.x.data(), cloud.y.data(), cloud.z.data(),
        cloud.r.data(), cloud.g.data(), cloud.b.data(),
        cloud.intensity.data(), kPts, origin, gpu_buf.data());
  });
  std::printf("quantize_pack_gpu   (10M pts) | Scalar: %7.2f ms (%6.1f M/s) | AVX2: %6.2f ms (%7.1f M/s) | %.2fx\n",
              g_sc, 10.0 / (g_sc / 1e3), g_av, 10.0 / (g_av / 1e3), g_sc / g_av);

  // AVX2 Newline Scanner (100 MB text buffer)
  std::vector<uint8_t> text_buf(100'000'000, 'x');
  for (size_t i = 0; i < text_buf.size(); i += 48) text_buf[i] = '\n';
  volatile size_t nl_sink = 0;
  const double n_sc = bench_best_ms(5, [&]() { nl_sink = cnori::count_newlines_scalar(text_buf.data(), text_buf.size()); });
  const double n_av = bench_best_ms(5, [&]() { nl_sink = cnori::count_newlines(text_buf.data(), text_buf.size()); });
  std::printf("count_newlines      (100 MB)  | Scalar: %7.2f ms (%5.1f GB/s)| AVX2: %6.2f ms (%6.1f GB/s)| %.2fx\n\n",
              n_sc, 0.1 / (n_sc / 1e3), n_av, 0.1 / (n_av / 1e3), n_sc / n_av);

  // ---------------------------------------------------------------------------
  // 2. Multi-Format Point Cloud I/O Throughput Benchmarks
  // ---------------------------------------------------------------------------
  std::printf("--- I/O Loader Throughput Benchmarks ---\n");
  const fs::path tmp = fs::temp_directory_path() / "cnori_phase1_bench";
  fs::create_directories(tmp);

  cnori::SyntheticSceneOptions io_opts;
  io_opts.point_count = 2'000'000;
  io_opts.include_rgb = true;
  io_opts.include_intensity = true;
  io_opts.include_classification = true;
  cnori::PointCloud io_cloud = cnori::generate_synthetic_scene(io_opts);

  // Binary PLY (2M pts)
  const fs::path ply_path = tmp / "bench_2m.ply";
  cnori::save_ply(io_cloud, ply_path.string(), true);
  const auto r_ply = cnori::load_point_cloud(ply_path.string());
  std::printf("Binary PLY Load     (2.0M pts) | %7.2f ms | %7.2f M pts/s\n",
              r_ply.elapsed_ms, (static_cast<double>(r_ply.clouds[0].size()) / 1e6) / (r_ply.elapsed_ms / 1e3));

  // Uncompressed LAS (2M pts)
  const fs::path las_path = tmp / "bench_2m.las";
  const double t_lasw = cnori::now_seconds();
  cnori::save_las_laz(io_cloud, las_path.string(), false);
  const double las_w_ms = (cnori::now_seconds() - t_lasw) * 1000.0;
  const auto r_las = cnori::load_point_cloud(las_path.string());
  std::printf("LAS 1.2 Load        (2.0M pts) | %7.2f ms | %7.2f M pts/s\n",
              r_las.elapsed_ms, (static_cast<double>(r_las.clouds[0].size()) / 1e6) / (r_las.elapsed_ms / 1e3));

  // Parallel Compressed LAZ (2M pts = 40 chunks!)
  const fs::path laz_path = tmp / "bench_2m.laz";
  const double t_lazw = cnori::now_seconds();
  cnori::save_las_laz(io_cloud, laz_path.string(), true);
  const double laz_w_ms = (cnori::now_seconds() - t_lazw) * 1000.0;
  std::printf("LAS / LAZ Save      (2.0M pts) | LAS %7.2f ms | LAZ %7.2f ms\n", las_w_ms, laz_w_ms);
  const auto r_laz = cnori::load_point_cloud(laz_path.string());
  std::printf("Parallel LAZ Load   (2.0M pts) | %7.2f ms | %7.2f M pts/s (%.1f MB compressed)\n",
              r_laz.elapsed_ms,
              (static_cast<double>(r_laz.clouds[0].size()) / 1e6) / (r_laz.elapsed_ms / 1e3),
              static_cast<double>(fs::file_size(laz_path)) / (1024.0 * 1024.0));

  // SIMD ASCII / XYZ (1M pts)
  io_opts.point_count = 1'000'000;
  cnori::PointCloud asc_cloud = cnori::generate_synthetic_scene(io_opts);
  const fs::path xyz_path = tmp / "bench_1m.xyz";
  cnori::save_ascii(asc_cloud, xyz_path.string(), ' ');
  const auto r_xyz = cnori::load_point_cloud(xyz_path.string());
  std::printf("SIMD ASCII/XYZ Load (1.0M pts) | %7.2f ms | %7.2f M pts/s\n",
              r_xyz.elapsed_ms, (static_cast<double>(r_xyz.clouds[0].size()) / 1e6) / (r_xyz.elapsed_ms / 1e3));

  // Real Lab 3 Leica PTX datasets (sw1.ptx & sw2.ptx)
#ifdef CNORI_REPO_ROOT_STR
  const fs::path labs = fs::path(CNORI_REPO_ROOT_STR) / "CloudCompare_LabsForTest";
  if (fs::exists(labs / "sw1.ptx")) {
    const auto r_sw1 = cnori::load_point_cloud((labs / "sw1.ptx").string());
    const auto r_sw2 = cnori::load_point_cloud((labs / "sw2.ptx").string());
    if (r_sw1.ok) {
      std::printf("Real Lab3 sw1.ptx   (%zu pts) | %7.2f ms | %7.2f M pts/s\n",
                  r_sw1.clouds[0].size(), r_sw1.elapsed_ms,
                  (static_cast<double>(r_sw1.clouds[0].size()) / 1e6) / (r_sw1.elapsed_ms / 1e3));
    }
    if (r_sw2.ok) {
      std::printf("Real Lab3 sw2.ptx   (%zu pts) | %7.2f ms | %7.2f M pts/s\n",
                  r_sw2.clouds[0].size(), r_sw2.elapsed_ms,
                  (static_cast<double>(r_sw2.clouds[0].size()) / 1e6) / (r_sw2.elapsed_ms / 1e3));
    }
  }
#endif

  // ---------------------------------------------------------------------------
  // 3. Phase 2: Parallel Morton Octree Build & .cnori mmap Cold-Open Benchmarks
  // ---------------------------------------------------------------------------
  std::printf("\n--- Phase 2: Morton Octree & .cnori Cache Benchmarks ---\n");
  {
    const auto oct_10m = cnori::build_morton_octree(cloud);
    std::printf("Morton Octree Build (10.0M pts) | %7.2f ms | %7.2f M pts/s | %zu nodes (depth %u)\n",
                oct_10m.elapsed_ms,
                (static_cast<double>(kPts) / 1e6) / (oct_10m.elapsed_ms / 1e3),
                oct_10m.octree->nodes.size(),
                oct_10m.octree->max_depth);

    {
      // H-08: tiles are packed on demand from the cloud columns; measure the gather rate.
      const auto& t = *oct_10m.octree;
      std::vector<cnori::GpuPoint20> all(static_cast<size_t>(t.total_points));
      const double t0 = cnori::now_seconds();
      for (uint32_t nid = 0; nid < t.nodes.size(); ++nid) {
        t.copy_node_points(nid, all.data() + t.nodes[nid].payload_byte_offset / sizeof(cnori::GpuPoint20));
      }
      const double seq_ms = (cnori::now_seconds() - t0) * 1000.0;
      const double t1 = cnori::now_seconds();
      cnori::ThreadPool::global().parallel_for(t.nodes.size(), 1, [&](size_t b, size_t e, uint32_t) {
        for (size_t nid = b; nid < e; ++nid) {
          t.copy_node_points(static_cast<uint32_t>(nid), all.data() + t.nodes[nid].payload_byte_offset / sizeof(cnori::GpuPoint20));
        }
      });
      const double par_ms = (cnori::now_seconds() - t1) * 1000.0;
      std::printf("Tile pack all nodes (10M)  | seq: %7.2f ms (%.2f GB/s) | parallel: %7.2f ms (%.2f GB/s)\n",
                  seq_ms, 0.2 / (seq_ms / 1e3), par_ms, 0.2 / (par_ms / 1e3));

      // H-09: the same parallel fetch through the tile cache: first pass fills, second is memcpy.
      auto& budget = cnori::CacheBudget::global();
      budget.set_limit(size_t{1} << 30);
      double pass_ms[2] = {0, 0};
      for (double& ms : pass_ms) {
        const double tc = cnori::now_seconds();
        cnori::ThreadPool::global().parallel_for(t.nodes.size(), 1, [&](size_t b, size_t e, uint32_t) {
          for (size_t nid = b; nid < e; ++nid) {
            t.copy_node_points(static_cast<uint32_t>(nid),
                               all.data() + t.nodes[nid].payload_byte_offset / sizeof(cnori::GpuPoint20), true);
          }
        });
        budget.enforce();
        ms = (cnori::now_seconds() - tc) * 1000.0;
      }
      std::printf("Tile fetch cached (10M)    | fill: %7.2f ms | hit: %7.2f ms (%.2f GB/s) | cache %.0f MB\n",
                  pass_ms[0], pass_ms[1], 0.2 / (pass_ms[1] / 1e3),
                  static_cast<double>(budget.stats().used_bytes) / (1024.0 * 1024.0));
      budget.set_limit(cnori::CacheBudget::kDefaultLimit);

      // H-22: the extra quantize pass the tile fetch now runs (GpuPoint20 -> 16 B/pt GPU tile).
      std::vector<uint8_t> q16(static_cast<size_t>(t.total_points) * cnori::kGpuTileBytesPerPoint);
      std::vector<float> quant(t.nodes.size() * cnori::kGpuTileQuantFloats);
      double qms[2] = {0, 0};
      for (double& ms : qms) {
        const double tq = cnori::now_seconds();
        cnori::ThreadPool::global().parallel_for(t.nodes.size(), 1, [&](size_t b, size_t e, uint32_t) {
          for (size_t nid = b; nid < e; ++nid) {
            const uint64_t first = t.nodes[nid].payload_byte_offset / sizeof(cnori::GpuPoint20);
            cnori::pack_gpu_tile(all.data() + first, t.nodes[nid].point_count,
                                 q16.data() + first * cnori::kGpuTileBytesPerPoint,
                                 quant.data() + nid * cnori::kGpuTileQuantFloats);
          }
        });
        ms = (cnori::now_seconds() - tq) * 1000.0;
      }
      std::printf("Tile quantize 16 B/pt (10M)| parallel: %7.2f ms / %7.2f ms (%.0f M pts/s)\n", qms[0], qms[1],
                  (static_cast<double>(t.total_points) / 1e6) / (qms[1] / 1e3));
    }

    const fs::path cnori_path = tmp / "bench_10m.cnori";
    const double t_save0 = cnori::now_seconds();
    cnori::save_cnori_cache(*oct_10m.octree, cnori_path.string());
    const double save_ms = (cnori::now_seconds() - t_save0) * 1000.0;
    const auto reopened = cnori::open_cnori_cache(cnori_path.string());
    std::printf(".cnori Save (10M, %.0f MB)      | %7.2f ms | .cnori mmap Cold Open: %.3f ms\n",
                static_cast<double>(fs::file_size(cnori_path)) / (1024.0 * 1024.0),
                save_ms,
                reopened.elapsed_ms);

    // -------------------------------------------------------------------------
    // 4. Phase 4: SIMD Clipping, Screen Polygon & Brush + Octree Ray Picking
    // -------------------------------------------------------------------------
    std::printf("\n--- Phase 4: Interactive Tools SIMD & Octree Ray-Pick Benchmarks ---\n");
    std::vector<uint8_t> mask_buf(kPts, 0u);
    const float inv_box[16] = {
        0.866025f, 0.5f, 0.0f, 0.0f,
       -0.5f, 0.866025f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f};
    const float half_ext[3] = {15.0f, 15.0f, 10.0f};
    const double t_cb_sc = bench_best_ms(5, [&] {
      cnori::classify_clip_box_soa_scalar(cloud.x.data(), cloud.y.data(), cloud.z.data(), kPts, inv_box, half_ext, mask_buf.data());
    });
    const double t_cb_avx = bench_best_ms(5, [&] {
      cnori::classify_clip_box_soa(cloud.x.data(), cloud.y.data(), cloud.z.data(), kPts, inv_box, half_ext, mask_buf.data());
    });
    std::printf("classify_clip_box   (10M) | Scalar: %7.2f ms | Dispatch: %7.2f ms (%6.1f M/s, %.2fx)\n",
                t_cb_sc, t_cb_avx, (kPts / 1e6) / (t_cb_avx / 1e3), t_cb_sc / t_cb_avx);

    const float mvp_col[16] = {
        0.02f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.02f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.02f, 0.0f,
        0.0f, 0.0f, 0.5f, 1.0f};
    const float poly_x[6] = {-0.4f, 0.4f, 0.4f, 0.0f, 0.0f, -0.4f};
    const float poly_y[6] = {-0.4f, -0.4f, 0.0f, 0.0f, 0.4f, 0.4f};
    const double t_pg_sc = bench_best_ms(5, [&] {
      cnori::classify_screen_polygon_soa_scalar(
          cloud.x.data(), cloud.y.data(), cloud.z.data(), kPts, mvp_col, poly_x, poly_y, 6, true, mask_buf.data());
    });
    const double t_pg_avx = bench_best_ms(5, [&] {
      cnori::classify_screen_polygon_soa(
          cloud.x.data(), cloud.y.data(), cloud.z.data(), kPts, mvp_col, poly_x, poly_y, 6, true, mask_buf.data());
    });
    std::printf("classify_screen_poly(10M) | Scalar: %7.2f ms | Dispatch: %7.2f ms (%6.1f M/s, %.2fx)\n",
                t_pg_sc, t_pg_avx, (kPts / 1e6) / (t_pg_avx / 1e3), t_pg_sc / t_pg_avx);

    const float sp_c[3] = {0.0f, 0.0f, 2.0f};
    const double t_sp_sc = bench_best_ms(5, [&] {
      cnori::classify_sphere_brush_soa_scalar(cloud.x.data(), cloud.y.data(), cloud.z.data(), kPts, sp_c, 8.0f, mask_buf.data());
    });
    const double t_sp_avx = bench_best_ms(5, [&] {
      cnori::classify_sphere_brush_soa(cloud.x.data(), cloud.y.data(), cloud.z.data(), kPts, sp_c, 8.0f, mask_buf.data());
    });
    std::printf("classify_sphere     (10M) | Scalar: %7.2f ms | Dispatch: %7.2f ms (%6.1f M/s, %.2fx)\n",
                t_sp_sc, t_sp_avx, (kPts / 1e6) / (t_sp_avx / 1e3), t_sp_sc / t_sp_avx);

    cnori::RayPickRequest pick_req{};
    pick_req.ray_origin = {0.0, 0.0, 60.0};
    pick_req.ray_dir = {0.0, 0.0, -1.0};
    pick_req.cone_tan_half_angle = 0.008;
    const auto p_hit = cnori::pick_point_octree(*oct_10m.octree, nullptr, pick_req);
    std::printf("Octree Ray-Cone Pick(10M) | %7.3f ms | hit=%s | visited=%u nodes\n",
                p_hit.elapsed_ms, p_hit.hit ? "yes" : "no", p_hit.visited_nodes);

    // -------------------------------------------------------------------------
    // 5. Phase 5: SIMD 3x3 Eigensolver, Cloud DNA, Subsampling & KD-Tree SOR
    // -------------------------------------------------------------------------
    std::printf("\n--- Phase 5: Filtering, Normals & SIMD 3x3 Eigensolver Benchmarks ---\n");
    constexpr size_t kEigN = 2'000'000;
    std::vector<float> e00(kEigN), e01(kEigN), e02(kEigN), e11(kEigN), e12(kEigN), e22(kEigN);
    std::vector<float> el0(kEigN), el1(kEigN), el2(kEigN), enx(kEigN), eny(kEigN), enz(kEigN);
    for (size_t i = 0; i < kEigN; ++i) {
      const float f = static_cast<float>(i & 255u) * 0.01f;
      e00[i] = 1.2f + f; e01[i] = 0.25f; e02[i] = -0.15f;
      e11[i] = 0.8f + f * 0.5f; e12[i] = 0.1f; e22[i] = 0.05f;
    }
    const double t_eig_sc = bench_best_ms(3, [&] {
      cnori::solve_sym3x3_eigen_batch_soa_scalar(
          e00.data(), e01.data(), e02.data(), e11.data(), e12.data(), e22.data(),
          kEigN, el0.data(), el1.data(), el2.data(), enx.data(), eny.data(), enz.data());
    });
    const double t_eig_avx = bench_best_ms(3, [&] {
      cnori::solve_sym3x3_eigen_batch_soa(
          e00.data(), e01.data(), e02.data(), e11.data(), e12.data(), e22.data(),
          kEigN, el0.data(), el1.data(), el2.data(), enx.data(), eny.data(), enz.data());
    });
    std::printf("sym3x3_eigen_batch  (2M)  | Scalar: %7.2f ms | AVX2: %7.2f ms (%6.1f M/s, %.2fx)\n",
                t_eig_sc, t_eig_avx, (kEigN / 1e6) / (t_eig_avx / 1e3), t_eig_sc / t_eig_avx);

    const auto dna_10m = cnori::compute_cloud_dna(cloud);
    std::printf("Cloud DNA Profiler  (10M) | %7.2f ms | p50=%.4fm | density=%.0f/m2\n",
                dna_10m.elapsed_ms, dna_10m.spacing_p50, dna_10m.surface_density_pts_m2);

    const auto sub_10m = cnori::subsample_spatial(cloud, 0.35f);
    std::printf("Spatial Subsample   (10M) | %7.2f ms | kept=%zu pts (%.2f M pts/s)\n",
                sub_10m.elapsed_ms, sub_10m.cloud.size(),
                (static_cast<double>(kPts) / 1e6) / (sub_10m.elapsed_ms / 1e3));

    // 11.0: dense output (most points kept), the case real LiDAR hits.
    const auto sub_dense = cnori::subsample_spatial(cloud, 0.002f);
    std::printf("Spatial Subsample   (10M, dense) | %7.2f ms | kept=%zu pts (%.2f M pts/s)\n",
                sub_dense.elapsed_ms, sub_dense.cloud.size(),
                (static_cast<double>(kPts) / 1e6) / (sub_dense.elapsed_ms / 1e3));

    const auto sub_1m = cnori::subsample_random(cloud, 1'000'000, 42);
    const auto sor_1m = cnori::filter_sor(sub_1m.cloud, 6, 1.5, false);
    std::printf("Parallel KDTree SOR (1M)  | %7.2f ms | removed=%llu pts (%.2f M pts/s)\n",
                sor_1m.elapsed_ms, static_cast<unsigned long long>(sor_1m.removed_count),
                1.0 / (sor_1m.elapsed_ms / 1e3));

    // H-14: KD-tree build, sequential vs parallel (same tree), and a shared-tree cache hit.
    {
      cnori::KdTree3f seq_tree, par_tree;
      seq_tree.force_sequential_build = true;
      const double t_seq = bench_best_ms(2, [&] { seq_tree.build(cloud); });
      const double t_par = bench_best_ms(2, [&] { par_tree.build(cloud); });
      std::printf("KD-tree build (10M)       | seq: %7.2f ms | parallel: %7.2f ms (%.2fx)\n", t_seq, t_par,
                  t_seq / t_par);
      cnori::PointCloud frozen = cloud;
      frozen.freeze();
      cnori::clear_kdtree_cache();
      const auto t0 = std::chrono::steady_clock::now();
      const auto first = cnori::shared_kdtree(frozen);
      const auto t1 = std::chrono::steady_clock::now();
      const auto again = cnori::shared_kdtree(frozen);
      const auto t2 = std::chrono::steady_clock::now();
      std::printf("Shared KD-tree (10M)      | miss: %7.2f ms | hit: %7.4f ms | same=%d\n",
                  std::chrono::duration<double, std::milli>(t1 - t0).count(),
                  std::chrono::duration<double, std::milli>(t2 - t1).count(), first == again ? 1 : 0);
      cnori::clear_kdtree_cache();
    }

    // H-10: radius neighbourhoods are uncapped; r = 0.4 m holds ~175 pts at this 1M density
    // (above the old 64 / 128 caps), a typical user setting.
    {
      auto nc = sub_1m.cloud;
      cnori::NormalEstimationOptions no;
      no.radius = 0.4f;
      no.orient = cnori::NormalOrientMode::PlusZ;
      const auto nr = cnori::estimate_normals(nc, no);
      std::printf("Normals radius 0.4 (1M)   | %7.2f ms\n", nr.elapsed_ms);
      const auto gf = cnori::compute_geometric_features(
          nc, 0.4f, cnori::GF_NeighborCount | cnori::GF_SurfaceVariation | cnori::GF_MeanCurvature);
      std::printf("Geom features r0.4 (1M)   | %7.2f ms\n", gf.elapsed_ms);
      cnori::NoiseFilterOptions nfo;
      nfo.radius = 0.4f;
      const auto nf = cnori::filter_noise_plane(sub_1m.cloud, nfo);
      std::printf("Noise filter r0.4 (1M)    | %7.2f ms | removed=%llu\n", nf.elapsed_ms,
                  static_cast<unsigned long long>(nf.removed_count));
      const auto sm = cnori::evaluate_sf_expression(nc, "gaussian_smooth(Z, 0.16)", "SmoothZ");
      std::printf("SF gaussian_smooth (1M)   | %7.2f ms\n", sm.elapsed_ms);
      cnori::RegionGrowOptions rg;
      rg.search_radius = 0.4f;
      const auto rgr = cnori::region_grow_smooth_surfaces(nc, rg);
      std::printf("Region growing r0.4 (1M)  | %7.2f ms | regions=%u\n", rgr.elapsed_ms, rgr.region_count);
      auto m1 = cnori::subsample_random(cloud, 200'000, 7).cloud;
      const auto m2 = cnori::subsample_random(cloud, 1'000'000, 8).cloud;
      cnori::M3C2Options mo;
      mo.normal_scale = 0.8f;
      mo.proj_scale = 0.8f;
      mo.max_depth = 1.0f;
      const auto m3 = cnori::compute_m3c2_distance(m1, m2, mo);
      std::printf("M3C2 200k core vs 1M      | %7.2f ms | valid=%llu\n", m3.elapsed_ms,
                  static_cast<unsigned long long>(m3.valid_count));
    }

    std::printf("\n--- Phase 6 Benchmarks: SIMD Point-Tri, SAH BVH C2M, C2C & ICP ---\n");
    constexpr size_t kTriN = 1'000'000;
    cnori::AlignedBuffer<float, 64> tax(kTriN), tay(kTriN), taz(kTriN);
    cnori::AlignedBuffer<float, 64> tabx(kTriN), taby(kTriN), tabz(kTriN);
    cnori::AlignedBuffer<float, 64> tacx(kTriN), tacy(kTriN), tacz(kTriN);
    cnori::AlignedBuffer<float, 64> td_sc(kTriN), td_avx(kTriN);
    for (size_t i = 0; i < kTriN; ++i) {
      const float f = static_cast<float>(i % 1024) * 0.05f;
      tax[i] = f; tay[i] = f * 0.7f; taz[i] = f * 0.3f;
      tabx[i] = 0.5f; taby[i] = 0.2f; tabz[i] = -0.1f;
      tacx[i] = 0.1f; tacy[i] = 0.6f; tacz[i] = 0.3f;
    }
    const double t_tri_sc = bench_best_ms(3, [&]() {
      cnori::point_to_triangles_dist2_soa_scalar(
          10.0f, 5.0f, 2.0f,
          tax.data(), tay.data(), taz.data(),
          tabx.data(), taby.data(), tabz.data(),
          tacx.data(), tacy.data(), tacz.data(),
          kTriN, td_sc.data());
    });
    const double t_tri_avx = bench_best_ms(3, [&]() {
      cnori::point_to_triangles_dist2_soa(
          10.0f, 5.0f, 2.0f,
          tax.data(), tay.data(), taz.data(),
          tabx.data(), taby.data(), tabz.data(),
          tacx.data(), tacy.data(), tacz.data(),
          kTriN, td_avx.data());
    });
    std::printf("point_tri_dist2_soa (1M)  | Scalar: %7.2f ms | AVX2: %7.2f ms (%6.1f M/s, %.2fx)\n",
                t_tri_sc, t_tri_avx, (kTriN / 1e6) / (t_tri_avx / 1e3), t_tri_sc / t_tri_avx);

    cnori::TriangleMesh bench_mesh = cnori::make_icosphere_mesh(15.0f, 5);
    const double tbvh0 = cnori::now_seconds();
    cnori::MeshBvh bench_bvh;
    bench_bvh.build(bench_mesh);
    const double bvh_ms = (cnori::now_seconds() - tbvh0) * 1000.0;
    cnori::PointCloud c2m_cloud = sub_1m.cloud;
    const auto c2m_1m = cnori::compute_c2m_distance(bench_mesh, bench_bvh, c2m_cloud);
    std::printf("SAH BVH + Signed C2M (1M) | BVH (%zu tris): %6.2f ms | C2M: %7.2f ms (%.2f M pts/s)\n",
                bench_mesh.triangle_count(), bvh_ms, c2m_1m.elapsed_ms,
                1.0 / (c2m_1m.elapsed_ms / 1e3));

    cnori::PointCloud c2c_cloud = sub_1m.cloud;
    const auto c2c_1m = cnori::compute_c2c_distance(sub_1m.cloud, c2c_cloud);
    std::printf("Parallel C2C NN (1M->1M)  | %7.2f ms (%.2f M pts/s)\n",
                c2c_1m.elapsed_ms, 1.0 / (c2c_1m.elapsed_ms / 1e3));

    cnori::PointCloud icp_ali = cnori::subsample_random(cloud, 100'000, 7).cloud;
    const std::array<double, 16> shift_m = {
        1, 0, 0, 0.25,
        0, 1, 0, -0.15,
        0, 0, 1, 0.10,
        0, 0, 0, 1};
    cnori::apply_global_transform_to_cloud(icp_ali, shift_m, true);
    cnori::IcpOptions icp_opts{};
    icp_opts.mode = cnori::IcpMode::PointToPoint;
    icp_opts.max_iterations = 15;
    icp_opts.sample_limit = 50'000;
    const auto icp_res = cnori::run_icp(sub_1m.cloud, icp_ali, icp_opts);
    std::printf("Parallel ICP P2P (50k/it) | %7.2f ms (%u iters, rms=%.5f m)\n",
                icp_res.elapsed_ms, icp_res.iterations, icp_res.final_rms);

    // -------------------------------------------------------------------------
    // 7. Phase 7 Benchmarks: SIMD CSF/RANSAC, E57/PCD I/O, CSF, DEM, Delaunay, Poisson
    // -------------------------------------------------------------------------
    std::printf("\n--- Phase 7 Benchmarks: SIMD CSF/RANSAC, E57/PCD, CSF, DEM, Delaunay & Poisson ---\n");
    constexpr size_t kCsfN = 2'000'000;
    cnori::AlignedBuffer<float, 64> cpos(kCsfN), cold(kCsfN), clim(kCsfN);
    cnori::AlignedBuffer<uint8_t, 64> cmov(kCsfN);
    for (size_t i = 0; i < kCsfN; ++i) {
      cpos[i] = 10.0f; cold[i] = 10.05f; clim[i] = 0.0f; cmov[i] = 1u;
    }
    const double t_csf_sc = bench_best_ms(5, [&]() {
      for (size_t i = 0; i < kCsfN; ++i) { cpos[i] = 10.0f; cold[i] = 10.05f; cmov[i] = 1u; }
      cnori::csf_verlet_step_soa_scalar(cpos.data(), cold.data(), clim.data(), cmov.data(), kCsfN, 0.99f, -0.0845f);
    });
    const double t_csf_avx = bench_best_ms(5, [&]() {
      for (size_t i = 0; i < kCsfN; ++i) { cpos[i] = 10.0f; cold[i] = 10.05f; cmov[i] = 1u; }
      cnori::csf_verlet_step_soa(cpos.data(), cold.data(), clim.data(), cmov.data(), kCsfN, 0.99f, -0.0845f);
    });
    std::printf("csf_verlet_step_soa (2M)  | Scalar: %7.2f ms | AVX2: %7.2f ms (%6.1f M/s, %.2fx)\n",
                t_csf_sc, t_csf_avx, (kCsfN / 1e6) / (t_csf_avx / 1e3), t_csf_sc / t_csf_avx);

    volatile size_t r_sink = 0;
    const double t_rp_sc = bench_best_ms(5, [&]() {
      r_sink = cnori::ransac_plane_inliers_soa_scalar(
          cloud.x.data(), cloud.y.data(), cloud.z.data(), nullptr, nullptr, nullptr, kPts,
          0.0f, 0.0f, 1.0f, -1.0f, 0.25f, 0.0f, nullptr);
    });
    const double t_rp_avx = bench_best_ms(5, [&]() {
      r_sink = cnori::ransac_plane_inliers_soa(
          cloud.x.data(), cloud.y.data(), cloud.z.data(), nullptr, nullptr, nullptr, kPts,
          0.0f, 0.0f, 1.0f, -1.0f, 0.25f, 0.0f, nullptr);
    });
    std::printf("ransac_plane_inlier (10M) | Scalar: %7.2f ms | AVX2: %7.2f ms (%6.1f M/s, %.2fx)\n",
                t_rp_sc, t_rp_avx, (kPts / 1e6) / (t_rp_avx / 1e3), t_rp_sc / t_rp_avx);
    (void)r_sink;

    // E57 & PCD Load (1M pts)
    const fs::path e57_bench = tmp / "bench_1m.e57";
    cnori::save_e57(sub_1m.cloud, e57_bench.string());
    const auto r_e57 = cnori::load_point_cloud(e57_bench.string());
    std::printf("ASTM E57 Load       (1.0M)| %7.2f ms | %6.2f M pts/s (CRC-32C verified)\n",
                r_e57.elapsed_ms, 1.0 / (r_e57.elapsed_ms / 1e3));

    const fs::path pcd_bench = tmp / "bench_1m.pcd";
    cnori::save_pcd(sub_1m.cloud, pcd_bench.string(), true, true);
    const auto r_pcd = cnori::load_point_cloud(pcd_bench.string());
    std::printf("PCD LZF Load        (1.0M)| %7.2f ms | %6.2f M pts/s\n",
                r_pcd.elapsed_ms, 1.0 / (r_pcd.elapsed_ms / 1e3));

    // CSF 1M points
    cnori::CsfParams csf_p;
    csf_p.cloth_resolution = 1.0f;
    csf_p.max_iterations = 200;
    const auto csf_1m = cnori::run_csf(sub_1m.cloud, csf_p);
    std::printf("CSF Ground Filter   (1.0M)| %7.2f ms | %6.2f M pts/s (%ux%u cloth, %d iters)\n",
                csf_1m.elapsed_ms, 1.0 / (csf_1m.elapsed_ms / 1e3),
                csf_1m.cloth_cols, csf_1m.cloth_rows, csf_1m.iterations_run);

    // 2.5D Rasterize + Hillshade + Marching Squares (1M points)
    cnori::RasterizeParams rp;
    rp.grid_step = 0.5f;
    rp.generate_cloud = false;
    rp.generate_hillshade = true;
    rp.contour_interval = 2.0f;
    const auto dem_1m = cnori::rasterize_cloud(sub_1m.cloud, rp);
    std::printf("DEM+Hillshade+Cont  (1.0M)| %7.2f ms | %ux%u grid, %zu contours\n",
                dem_1m.elapsed_ms, dem_1m.grid.width, dem_1m.grid.height, dem_1m.contours.size());

    // 2.5D Delaunay (100k pts)
    const auto sub_100k = cnori::subsample_random(cloud, 100'000, 11);
    const auto del_100k = cnori::reconstruct_delaunay_2d5(sub_100k.cloud);
    std::printf("Delaunay 2.5D       (100k)| %7.2f ms | %zu tris (%.2f M pts/s)\n",
                del_100k.elapsed_ms, del_100k.mesh.triangle_count(),
                0.1 / (del_100k.elapsed_ms / 1e3));

    // H-15: 2.5D Delaunay on a 1M-point regular grid (every lattice square cocircular: the exact
    // predicate path) and on 1M random points (the fast filter path).
    {
      cnori::PointCloud grid;
      grid.name = "grid1m";
      grid.resize_xyz_uninitialized(1'000'000);
      for (size_t j = 0, k = 0; j < 1000; ++j) {
        for (size_t i = 0; i < 1000; ++i, ++k) {
          grid.x[k] = 0.05f * static_cast<float>(i);
          grid.y[k] = 0.05f * static_cast<float>(j);
          grid.z[k] = 0.01f * static_cast<float>((i * 7 + j * 13) % 17);
        }
      }
      grid.recompute_bounds();
      const auto del_grid = cnori::reconstruct_delaunay_2d5(grid);
      std::printf("Delaunay 2.5D   (1M grid) | %7.2f ms | %zu tris%s",
                  del_grid.elapsed_ms, del_grid.mesh.triangle_count(), "\n");
      const auto rnd_1m = cnori::subsample_random(cloud, 1'000'000, 12);
      const auto del_1m = cnori::reconstruct_delaunay_2d5(rnd_1m.cloud);
      std::printf("Delaunay 2.5D (1M random) | %7.2f ms | %zu tris%s",
                  del_1m.elapsed_ms, del_1m.mesh.triangle_count(), "\n");
    }

    // Screened Poisson Depth 6 (20k sphere pts)
    cnori::PointCloud sph_pts = bench_mesh.sample_points(20'000, 42u);
    cnori::ScreenedPoissonParams pois_p;
    pois_p.octree_depth = 6;
    const auto pois_res = cnori::reconstruct_screened_poisson(sph_pts, pois_p);
    std::printf("Screened Poisson d=6 (20k)| %7.2f ms | %zu tris\n",
                pois_res.elapsed_ms, pois_res.mesh.triangle_count());
  }

  // Clean up temp benchmark files
  std::error_code ec;
  fs::remove_all(tmp, ec);
  (void)sink;
  (void)nl_sink;
  return 0;
}
