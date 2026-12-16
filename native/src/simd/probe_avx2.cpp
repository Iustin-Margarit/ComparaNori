#include "cnori/simd_probe.hpp"

#include <immintrin.h>

namespace cnori {

namespace {

// AGENTS §2a.7 / H-25: no <cmath> / <limits> helpers in an ISA TU (they were emitted as shareable
// functions; see scripts/check-isa-objects.mjs). Infinities come from their bit patterns.
inline __m256 inf256() noexcept { return _mm256_castsi256_ps(_mm256_set1_epi32(0x7f800000)); }
inline __m256 neg_inf256() noexcept { return _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0xff800000u))); }

inline float hmin256_ps(__m256 v) noexcept {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 m = _mm_min_ps(lo, hi);
  m = _mm_min_ps(m, _mm_movehl_ps(m, m));
  m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
  return _mm_cvtss_f32(m);
}

inline float hmax256_ps(__m256 v) noexcept {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 m = _mm_max_ps(lo, hi);
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  return _mm_cvtss_f32(m);
}

} // namespace

MinMaxResult compute_minmax_f32_avx2(const float* data, size_t count) noexcept {
  MinMaxResult res{};
  res.simd_path = "avx2";
  if (data == nullptr || count == 0) {
    return res;
  }

  const __m256 pos_inf = inf256();
  const __m256 neg_inf = neg_inf256();

  // 4 independent vector accumulators hide VMINPS/VMAXPS latency and saturate dual pipes.
  // Passing `v` as the FIRST operand guarantees NaN lanes keep the accumulator (second operand).
  __m256 vmin0 = pos_inf, vmin1 = pos_inf, vmin2 = pos_inf, vmin3 = pos_inf;
  __m256 vmax0 = neg_inf, vmax1 = neg_inf, vmax2 = neg_inf, vmax3 = neg_inf;

  size_t i = 0;
  for (; i + 32 <= count; i += 32) {
    const __m256 v0 = _mm256_loadu_ps(data + i);
    const __m256 v1 = _mm256_loadu_ps(data + i + 8);
    const __m256 v2 = _mm256_loadu_ps(data + i + 16);
    const __m256 v3 = _mm256_loadu_ps(data + i + 24);

    vmin0 = _mm256_min_ps(v0, vmin0);
    vmax0 = _mm256_max_ps(v0, vmax0);
    vmin1 = _mm256_min_ps(v1, vmin1);
    vmax1 = _mm256_max_ps(v1, vmax1);
    vmin2 = _mm256_min_ps(v2, vmin2);
    vmax2 = _mm256_max_ps(v2, vmax2);
    vmin3 = _mm256_min_ps(v3, vmin3);
    vmax3 = _mm256_max_ps(v3, vmax3);
  }

  vmin0 = _mm256_min_ps(vmin0, vmin1);
  vmin2 = _mm256_min_ps(vmin2, vmin3);
  vmin0 = _mm256_min_ps(vmin0, vmin2);

  vmax0 = _mm256_max_ps(vmax0, vmax1);
  vmax2 = _mm256_max_ps(vmax2, vmax3);
  vmax0 = _mm256_max_ps(vmax0, vmax2);

  for (; i + 8 <= count; i += 8) {
    const __m256 v = _mm256_loadu_ps(data + i);
    vmin0 = _mm256_min_ps(v, vmin0);
    vmax0 = _mm256_max_ps(v, vmax0);
  }

  float vmin = hmin256_ps(vmin0);
  float vmax = hmax256_ps(vmax0);

  // Scalar tail for remaining 0..7 elements
  for (; i < count; ++i) {
    const float v = data[i];
    // NaN compares false both ways, so it never moves a bound (no isnan needed).
    if (v < vmin) vmin = v;
    if (v > vmax) vmax = v;
  }

  if (vmin <= vmax) {
    res.min_val = vmin;
    res.max_val = vmax;
    res.valid = true;
  }
  return res;
}

} // namespace cnori
