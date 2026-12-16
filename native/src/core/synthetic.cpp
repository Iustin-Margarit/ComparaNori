#include "cnori/synthetic.hpp"

#include <algorithm>
#include <cmath>

namespace cnori {

namespace {

// Fast deterministic SplitMix64 PRNG (zero mutex contention across threads)
struct FastRng {
  uint64_t state;
  explicit FastRng(uint64_t seed) noexcept : state(seed) {}

  inline uint64_t next_u64() noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  inline float next_f01() noexcept {
    return static_cast<float>((next_u64() >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
  }
};

} // namespace

PointCloud generate_synthetic_scene(
    const SyntheticSceneOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  PointCloud cloud;
  cloud.name = "Synthetic_Scene_" + std::to_string(opts.point_count);
  const size_t n = opts.point_count;
  if (n == 0) return cloud;

  cloud.global_shift = compute_auto_global_shift(
      opts.global_origin[0], opts.global_origin[1], opts.global_origin[2]);
  const float off_x = static_cast<float>(opts.global_origin[0] - cloud.global_shift[0]);
  const float off_y = static_cast<float>(opts.global_origin[1] - cloud.global_shift[1]);
  const float off_z = static_cast<float>(opts.global_origin[2] - cloud.global_shift[2]);

  cloud.resize_xyz_uninitialized(n);
  if (opts.include_rgb) cloud.enable_rgb_uninitialized(n);
  if (opts.include_intensity) cloud.enable_intensity_uninitialized(n);
  if (opts.include_normals) cloud.enable_normals_uninitialized(n);
  if (opts.include_classification) cloud.enable_classification_uninitialized(n);

  if (progress) progress->report(0.05f, "Generating synthetic scene", true);

  float* px = cloud.x.data();
  float* py = cloud.y.data();
  float* pz = cloud.z.data();
  uint8_t* pr = opts.include_rgb ? cloud.r.data() : nullptr;
  uint8_t* pg = opts.include_rgb ? cloud.g.data() : nullptr;
  uint8_t* pb = opts.include_rgb ? cloud.b.data() : nullptr;
  float* pint = opts.include_intensity ? cloud.intensity.data() : nullptr;
  float* pnx = opts.include_normals ? cloud.nx.data() : nullptr;
  float* pny = opts.include_normals ? cloud.ny.data() : nullptr;
  float* pnz = opts.include_normals ? cloud.nz.data() : nullptr;
  uint8_t* pcls = opts.include_classification ? cloud.classification.data() : nullptr;

  StageProgress stage(progress, "Generating synthetic scene", n, 0.05f, 0.95f);
  ThreadPool::global().parallel_for(
      n,
      65536,
      [&](size_t begin, size_t end, uint32_t) {
        size_t reported = begin;
        // H-26b: one RNG stream per 65,536-point run, seeded by the run's index, so the scene
        // depends only on (seed, n), not on the thread count or how parallel_for splits blocks
        // (blocks start on multiples of the 65,536 grain).
        FastRng rng(0);
        for (size_t i = begin; i < end; ++i) {
          if ((i & 65535u) == 0 || i == begin) {
            if (cancel && cancel->is_cancelled()) return;
            stage.add(i - reported);
            reported = i;
            rng = FastRng(static_cast<uint64_t>(opts.seed) * 0x9e3779b97f4a7c15ULL ^
                          ((static_cast<uint64_t>(i >> 16) + 1315423911ULL) << 1));
          }

          const float u = rng.next_f01();
          float x = 0.0f, y = 0.0f, z = 0.0f;
          float nx = 0.0f, ny = 0.0f, nz = 1.0f;
          float inten = 0.5f;
          uint8_t r = 180, g = 180, b = 180;
          uint8_t cls = 2; // ASPRS 2 = Ground

          if (u < 0.55f) {
            // Rolling terrain (ground)
            x = (rng.next_f01() - 0.5f) * 100.0f;
            y = (rng.next_f01() - 0.5f) * 100.0f;
            z = 2.5f * std::sin(x * 0.07f) * std::cos(y * 0.07f) +
                0.6f * std::sin(x * 0.25f + y * 0.18f) +
                (rng.next_f01() - 0.5f) * 0.03f;
            inten = 0.35f + 0.2f * rng.next_f01();
            r = static_cast<uint8_t>(95 + z * 10.0f);
            g = static_cast<uint8_t>(115 + z * 8.0f);
            b = 85;
            cls = 2;
          } else if (u < 0.85f) {
            // Building box (4 walls + roof) at x in [-15, 15], y in [-10, 10], z in [0, 14]
            const int face = static_cast<int>(rng.next_f01() * 5.0f);
            if (face == 0) {
              x = -15.0f; y = (rng.next_f01() - 0.5f) * 20.0f; z = rng.next_f01() * 14.0f;
              nx = -1.0f; ny = 0.0f; nz = 0.0f;
            } else if (face == 1) {
              x = 15.0f; y = (rng.next_f01() - 0.5f) * 20.0f; z = rng.next_f01() * 14.0f;
              nx = 1.0f; ny = 0.0f; nz = 0.0f;
            } else if (face == 2) {
              x = (rng.next_f01() - 0.5f) * 30.0f; y = -10.0f; z = rng.next_f01() * 14.0f;
              nx = 0.0f; ny = -1.0f; nz = 0.0f;
            } else if (face == 3) {
              x = (rng.next_f01() - 0.5f) * 30.0f; y = 10.0f; z = rng.next_f01() * 14.0f;
              nx = 0.0f; ny = 1.0f; nz = 0.0f;
            } else {
              x = (rng.next_f01() - 0.5f) * 30.0f; y = (rng.next_f01() - 0.5f) * 20.0f; z = 14.0f;
              nx = 0.0f; ny = 0.0f; nz = 1.0f;
            }
            inten = 0.72f + 0.18f * rng.next_f01();
            r = 210; g = 212; b = 218;
            cls = 6; // ASPRS 6 = Building
          } else if (u < 0.97f) {
            // Vegetation cluster (spherical canopy near building)
            const float theta = rng.next_f01() * 6.2831853f;
            const float phi = std::acos(2.0f * rng.next_f01() - 1.0f);
            const float rad = 5.5f * std::cbrt(rng.next_f01());
            x = 26.0f + rad * std::sin(phi) * std::cos(theta);
            y = 14.0f + rad * std::sin(phi) * std::sin(theta);
            z = 7.0f + rad * std::cos(phi);
            inten = 0.14f + 0.12f * rng.next_f01();
            r = 55; g = static_cast<uint8_t>(135 + rng.next_f01() * 55.0f); b = 45;
            cls = 5; // ASPRS 5 = High Vegetation
          } else {
            // Isolated sensor noise / outliers
            x = (rng.next_f01() - 0.5f) * 120.0f;
            y = (rng.next_f01() - 0.5f) * 120.0f;
            z = rng.next_f01() * 28.0f;
            inten = 0.05f * rng.next_f01();
            r = 250; g = 90; b = 80;
            cls = 7; // ASPRS 7 = Low Point (noise)
          }

          px[i] = x + off_x;
          py[i] = y + off_y;
          pz[i] = z + off_z;
          if (pr) { pr[i] = r; pg[i] = g; pb[i] = b; }
          if (pint) { pint[i] = inten; }
          if (pnx) { pnx[i] = nx; pny[i] = ny; pnz[i] = nz; }
          if (pcls) { pcls[i] = cls; }
        }
        stage.add(end - reported);
      },
      cancel);

  if (cancel && cancel->is_cancelled()) {
    cloud.resize_xyz_uninitialized(0);
    return cloud;
  }

  cloud.recompute_bounds();
  if (progress) progress->report(1.0f, "Synthetic scene ready", true);
  return cloud;
}

} // namespace cnori
