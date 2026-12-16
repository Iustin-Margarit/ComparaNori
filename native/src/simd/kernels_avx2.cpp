#include "cnori/simd_kernels.hpp"

#include <immintrin.h>

namespace cnori {

namespace {

// AGENTS §2a.7 / H-25: no <cmath> / <limits> helpers here. std::isnan, std::fabs and even
// std::numeric_limits<float>::infinity() were emitted as shareable ("pick any") functions in this
// AVX2 object, and the linker may give baseline code that VEX-encoded copy (SIGILL on pre-AVX CPUs).
// scripts/check-isa-objects.mjs checks the built objects for this.
inline __m256 inf256() noexcept { return _mm256_castsi256_ps(_mm256_set1_epi32(0x7f800000)); }
inline __m256 neg_inf256() noexcept { return _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0xff800000u))); }

inline float abs_ss(float v) noexcept {
  return _mm_cvtss_f32(_mm_andnot_ps(_mm_set_ss(-0.0f), _mm_set_ss(v)));
}

inline float hmin256(__m256 v) noexcept {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 m = _mm_min_ps(lo, hi);
  m = _mm_min_ps(m, _mm_movehl_ps(m, m));
  m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
  return _mm_cvtss_f32(m);
}

inline float hmax256(__m256 v) noexcept {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 m = _mm_max_ps(lo, hi);
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  return _mm_cvtss_f32(m);
}

} // namespace

AABB3f compute_bounds_soa_avx2(const float* x, const float* y, const float* z, size_t count) noexcept {
  AABB3f box{};
  if (!x || !y || !z || count == 0) return box;

  const __m256 pos_inf = inf256();
  const __m256 neg_inf = neg_inf256();

  __m256 min_vx0 = pos_inf, max_vx0 = neg_inf;
  __m256 min_vy0 = pos_inf, max_vy0 = neg_inf;
  __m256 min_vz0 = pos_inf, max_vz0 = neg_inf;

  __m256 min_vx1 = pos_inf, max_vx1 = neg_inf;
  __m256 min_vy1 = pos_inf, max_vy1 = neg_inf;
  __m256 min_vz1 = pos_inf, max_vz1 = neg_inf;

  size_t i = 0;
  for (; i + 16 <= count; i += 16) {
    const __m256 vx0 = _mm256_loadu_ps(x + i);
    const __m256 vx1 = _mm256_loadu_ps(x + i + 8);
    const __m256 vy0 = _mm256_loadu_ps(y + i);
    const __m256 vy1 = _mm256_loadu_ps(y + i + 8);
    const __m256 vz0 = _mm256_loadu_ps(z + i);
    const __m256 vz1 = _mm256_loadu_ps(z + i + 8);

    min_vx0 = _mm256_min_ps(vx0, min_vx0);
    max_vx0 = _mm256_max_ps(vx0, max_vx0);
    min_vx1 = _mm256_min_ps(vx1, min_vx1);
    max_vx1 = _mm256_max_ps(vx1, max_vx1);

    min_vy0 = _mm256_min_ps(vy0, min_vy0);
    max_vy0 = _mm256_max_ps(vy0, max_vy0);
    min_vy1 = _mm256_min_ps(vy1, min_vy1);
    max_vy1 = _mm256_max_ps(vy1, max_vy1);

    min_vz0 = _mm256_min_ps(vz0, min_vz0);
    max_vz0 = _mm256_max_ps(vz0, max_vz0);
    min_vz1 = _mm256_min_ps(vz1, min_vz1);
    max_vz1 = _mm256_max_ps(vz1, max_vz1);
  }

  min_vx0 = _mm256_min_ps(min_vx0, min_vx1);
  max_vx0 = _mm256_max_ps(max_vx0, max_vx1);
  min_vy0 = _mm256_min_ps(min_vy0, min_vy1);
  max_vy0 = _mm256_max_ps(max_vy0, max_vy1);
  min_vz0 = _mm256_min_ps(min_vz0, min_vz1);
  max_vz0 = _mm256_max_ps(max_vz0, max_vz1);

  for (; i + 8 <= count; i += 8) {
    const __m256 vx = _mm256_loadu_ps(x + i);
    const __m256 vy = _mm256_loadu_ps(y + i);
    const __m256 vz = _mm256_loadu_ps(z + i);
    min_vx0 = _mm256_min_ps(vx, min_vx0);
    max_vx0 = _mm256_max_ps(vx, max_vx0);
    min_vy0 = _mm256_min_ps(vy, min_vy0);
    max_vy0 = _mm256_max_ps(vy, max_vy0);
    min_vz0 = _mm256_min_ps(vz, min_vz0);
    max_vz0 = _mm256_max_ps(vz, max_vz0);
  }

  float min_x = hmin256(min_vx0), max_x = hmax256(max_vx0);
  float min_y = hmin256(min_vy0), max_y = hmax256(max_vy0);
  float min_z = hmin256(min_vz0), max_z = hmax256(max_vz0);

  // Every comparison with NaN is false, so NaN coordinates never move a bound (no isnan needed).
  for (; i < count; ++i) {
    const float vx = x[i], vy = y[i], vz = z[i];
    if (vx < min_x) min_x = vx;
    if (vx > max_x) max_x = vx;
    if (vy < min_y) min_y = vy;
    if (vy > max_y) max_y = vy;
    if (vz < min_z) min_z = vz;
    if (vz > max_z) max_z = vz;
  }

  if (min_x <= max_x && min_y <= max_y && min_z <= max_z) {
    box.min_x = min_x;
    box.min_y = min_y;
    box.min_z = min_z;
    box.max_x = max_x;
    box.max_y = max_y;
    box.max_z = max_z;
    box.valid = true;
  }
  return box;
}

void transform_points_soa_avx2(
    float* x, float* y, float* z, size_t count, const float m[16]) noexcept {
  if (!x || !y || !z || !m || count == 0) return;

  const __m256 vm00 = _mm256_set1_ps(m[0]),  vm01 = _mm256_set1_ps(m[1]),  vm02 = _mm256_set1_ps(m[2]),  vm03 = _mm256_set1_ps(m[3]);
  const __m256 vm10 = _mm256_set1_ps(m[4]),  vm11 = _mm256_set1_ps(m[5]),  vm12 = _mm256_set1_ps(m[6]),  vm13 = _mm256_set1_ps(m[7]);
  const __m256 vm20 = _mm256_set1_ps(m[8]),  vm21 = _mm256_set1_ps(m[9]),  vm22 = _mm256_set1_ps(m[10]), vm23 = _mm256_set1_ps(m[11]);

  size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256 px = _mm256_loadu_ps(x + i);
    const __m256 py = _mm256_loadu_ps(y + i);
    const __m256 pz = _mm256_loadu_ps(z + i);

    const __m256 nx = _mm256_fmadd_ps(vm00, px, _mm256_fmadd_ps(vm01, py, _mm256_fmadd_ps(vm02, pz, vm03)));
    const __m256 ny = _mm256_fmadd_ps(vm10, px, _mm256_fmadd_ps(vm11, py, _mm256_fmadd_ps(vm12, pz, vm13)));
    const __m256 nz = _mm256_fmadd_ps(vm20, px, _mm256_fmadd_ps(vm21, py, _mm256_fmadd_ps(vm22, pz, vm23)));

    _mm256_storeu_ps(x + i, nx);
    _mm256_storeu_ps(y + i, ny);
    _mm256_storeu_ps(z + i, nz);
  }

  for (; i < count; ++i) {
    const float px = x[i], py = y[i], pz = z[i];
    x[i] = m[0] * px + m[1] * py + m[2] * pz + m[3];
    y[i] = m[4] * px + m[5] * py + m[6] * pz + m[7];
    z[i] = m[8] * px + m[9] * py + m[10] * pz + m[11];
  }
}

#if defined(_MSC_VER)
#define CNORI_AVX2_INLINE __forceinline
#else
#define CNORI_AVX2_INLINE inline __attribute__((always_inline))
#endif

namespace {

// H-24: shared Morton quantization. Grid cell = trunc(clamp((v - min) * scale, 0, 2^21 - 1)),
// bit-identical to morton3d_encode_scalar (same float ops in the same order; NaN -> 0 because
// _mm256_max_ps returns its second operand when either is NaN).
struct MortonGrid {
  __m256 min_x, min_y, min_z, scale_x, scale_y, scale_z, zero, max_cell;
};

inline MortonGrid morton_grid(const AABB3f& bounds) noexcept {
  constexpr float kMaxGrid = static_cast<float>((1u << 21) - 1u);
  const float ext_x = bounds.max_x - bounds.min_x;
  const float ext_y = bounds.max_y - bounds.min_y;
  const float ext_z = bounds.max_z - bounds.min_z;
  MortonGrid g;
  g.min_x = _mm256_set1_ps(bounds.min_x);
  g.min_y = _mm256_set1_ps(bounds.min_y);
  g.min_z = _mm256_set1_ps(bounds.min_z);
  g.scale_x = _mm256_set1_ps(ext_x > 1e-12f ? (kMaxGrid / ext_x) : 0.0f);
  g.scale_y = _mm256_set1_ps(ext_y > 1e-12f ? (kMaxGrid / ext_y) : 0.0f);
  g.scale_z = _mm256_set1_ps(ext_z > 1e-12f ? (kMaxGrid / ext_z) : 0.0f);
  g.zero = _mm256_setzero_ps();
  g.max_cell = _mm256_set1_ps(kMaxGrid);
  return g;
}

CNORI_AVX2_INLINE __m256i morton_cells(__m256 v, __m256 vmin, __m256 vscale, const MortonGrid& g) noexcept {
  v = _mm256_mul_ps(_mm256_sub_ps(v, vmin), vscale);
  v = _mm256_min_ps(_mm256_max_ps(v, g.zero), g.max_cell);
  return _mm256_cvttps_epi32(v);
}

// Spreads the low 21 bits of each u64 lane to bits 0, 3, ..., 60 ("magic bits", no BMI2).
CNORI_AVX2_INLINE __m256i spread3_u21(__m256i v) noexcept {
  v = _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi64(v, 32)), _mm256_set1_epi64x(0x001f00000000ffffLL));
  v = _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi64(v, 16)), _mm256_set1_epi64x(0x001f0000ff0000ffLL));
  v = _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi64(v, 8)), _mm256_set1_epi64x(0x100f00f00f00f00fLL));
  v = _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi64(v, 4)), _mm256_set1_epi64x(0x10c30c30c30c30c3LL));
  v = _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi64(v, 2)), _mm256_set1_epi64x(0x1249249249249249LL));
  return v;
}

CNORI_AVX2_INLINE __m256i interleave4(__m128i x4, __m128i y4, __m128i z4) noexcept {
  const __m256i sx = spread3_u21(_mm256_cvtepu32_epi64(x4));
  const __m256i sy = spread3_u21(_mm256_cvtepu32_epi64(y4));
  const __m256i sz = spread3_u21(_mm256_cvtepu32_epi64(z4));
  return _mm256_or_si256(sx, _mm256_or_si256(_mm256_slli_epi64(sy, 1), _mm256_slli_epi64(sz, 2)));
}

CNORI_AVX2_INLINE void morton8_magic(const float* x, const float* y, const float* z, const MortonGrid& g, uint64_t* out) noexcept {
  const __m256i ix = morton_cells(_mm256_loadu_ps(x), g.min_x, g.scale_x, g);
  const __m256i iy = morton_cells(_mm256_loadu_ps(y), g.min_y, g.scale_y, g);
  const __m256i iz = morton_cells(_mm256_loadu_ps(z), g.min_z, g.scale_z, g);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),
                      interleave4(_mm256_castsi256_si128(ix), _mm256_castsi256_si128(iy), _mm256_castsi256_si128(iz)));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 4),
                      interleave4(_mm256_extracti128_si256(ix, 1), _mm256_extracti128_si256(iy, 1),
                                  _mm256_extracti128_si256(iz, 1)));
}

CNORI_AVX2_INLINE void morton8_pdep(const float* x, const float* y, const float* z, const MortonGrid& g, uint64_t* out) noexcept {
  constexpr uint64_t kMaskX = 0x1249249249249249ULL;
  constexpr uint64_t kMaskY = 0x2492492492492492ULL;
  constexpr uint64_t kMaskZ = 0x4924924924924924ULL;
  alignas(32) uint32_t ix[8];
  alignas(32) uint32_t iy[8];
  alignas(32) uint32_t iz[8];
  _mm256_store_si256(reinterpret_cast<__m256i*>(ix), morton_cells(_mm256_loadu_ps(x), g.min_x, g.scale_x, g));
  _mm256_store_si256(reinterpret_cast<__m256i*>(iy), morton_cells(_mm256_loadu_ps(y), g.min_y, g.scale_y, g));
  _mm256_store_si256(reinterpret_cast<__m256i*>(iz), morton_cells(_mm256_loadu_ps(z), g.min_z, g.scale_z, g));
  for (int k = 0; k < 8; ++k) {
    out[k] = _pdep_u64(ix[k], kMaskX) | _pdep_u64(iy[k], kMaskY) | _pdep_u64(iz[k], kMaskZ);
  }
}

// Full 8-point blocks, then the 1..7 tail through the same block kernel on a padded copy (no
// scalar tail code, so no std:: helpers in this ISA TU — AGENTS §2a.7).
template <void (*Block)(const float*, const float*, const float*, const MortonGrid&, uint64_t*)>
inline void morton_encode_blocks(const float* x, const float* y, const float* z, size_t count,
                                 const AABB3f& bounds, uint64_t* out_codes) noexcept {
  if (!x || !y || !z || !out_codes || count == 0) return;
  const MortonGrid g = morton_grid(bounds);
  size_t i = 0;
  for (; i + 8 <= count; i += 8) Block(x + i, y + i, z + i, g, out_codes + i);
  const size_t rem = count - i;
  if (rem == 0) return;
  alignas(32) float tx[8];
  alignas(32) float ty[8];
  alignas(32) float tz[8];
  alignas(32) uint64_t tc[8];
  for (size_t k = 0; k < 8; ++k) {
    tx[k] = k < rem ? x[i + k] : bounds.min_x;
    ty[k] = k < rem ? y[i + k] : bounds.min_y;
    tz[k] = k < rem ? z[i + k] : bounds.min_z;
  }
  Block(tx, ty, tz, g, tc);
  for (size_t k = 0; k < rem; ++k) out_codes[i + k] = tc[k];
}

} // namespace

void morton3d_encode_avx2(
    const float* x, const float* y, const float* z, size_t count,
    const AABB3f& bounds, uint64_t* out_codes) noexcept {
  morton_encode_blocks<morton8_magic>(x, y, z, count, bounds, out_codes);
}

void morton3d_encode_avx2_bmi2(
    const float* x, const float* y, const float* z, size_t count,
    const AABB3f& bounds, uint64_t* out_codes) noexcept {
  morton_encode_blocks<morton8_pdep>(x, y, z, count, bounds, out_codes);
}

void quantize_pack_gpu_avx2(
    const float* x, const float* y, const float* z,
    const uint8_t* r, const uint8_t* g, const uint8_t* b,
    const float* scalar, size_t count,
    const float origin[3], GpuPoint20* out) noexcept {
  if (!x || !y || !z || !out || count == 0) return;

  const float ox = origin ? origin[0] : 0.0f;
  const float oy = origin ? origin[1] : 0.0f;
  const float oz = origin ? origin[2] : 0.0f;
  const bool has_rgb = (r != nullptr && g != nullptr && b != nullptr);

  const __m256 vox = _mm256_set1_ps(ox);
  const __m256 voy = _mm256_set1_ps(oy);
  const __m256 voz = _mm256_set1_ps(oz);
  const __m256i valpha = _mm256_set1_epi32(static_cast<int>(0xFF000000u));

  alignas(32) float lx[8], ly[8], lz[8], sc[8];
  alignas(32) uint32_t rgba_buf[8];

  size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256 vx = _mm256_sub_ps(_mm256_loadu_ps(x + i), vox);
    const __m256 vy = _mm256_sub_ps(_mm256_loadu_ps(y + i), voy);
    const __m256 vz = _mm256_sub_ps(_mm256_loadu_ps(z + i), voz);
    _mm256_store_ps(lx, vx);
    _mm256_store_ps(ly, vy);
    _mm256_store_ps(lz, vz);

    if (scalar) {
      _mm256_store_ps(sc, _mm256_loadu_ps(scalar + i));
    } else {
      _mm256_store_ps(sc, vz);
    }

    if (has_rgb) {
      const __m256i vr = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(r + i)));
      const __m256i vg = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(g + i))), 8);
      const __m256i vb = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + i))), 16);
      const __m256i vrgba = _mm256_or_si256(_mm256_or_si256(vr, vg), _mm256_or_si256(vb, valpha));
      _mm256_store_si256(reinterpret_cast<__m256i*>(rgba_buf), vrgba);
    } else {
      for (int k = 0; k < 8; ++k) rgba_buf[k] = 0xFFFFFFFFu;
    }

    for (size_t k = 0; k < 8; ++k) {
      out[i + k].x = lx[k];
      out[i + k].y = ly[k];
      out[i + k].z = lz[k];
      out[i + k].rgba_u32 = rgba_buf[k];
      out[i + k].scalar = sc[k];
    }
  }

  for (; i < count; ++i) {
    const float sx = x[i] - ox;
    const float sy = y[i] - oy;
    const float sz = z[i] - oz;
    uint32_t rgba = 0xFFFFFFFFu;
    if (has_rgb) {
      rgba = static_cast<uint32_t>(r[i]) |
             (static_cast<uint32_t>(g[i]) << 8) |
             (static_cast<uint32_t>(b[i]) << 16) |
             0xFF000000u;
    }
    out[i] = GpuPoint20{sx, sy, sz, rgba, scalar ? scalar[i] : sz};
  }
}

void classify_clip_box_soa_avx2(
    const float* x, const float* y, const float* z, size_t count,
    const float m[16], const float half_extents[3],
    uint8_t* out_mask) noexcept {
  if (!x || !y || !z || !m || !half_extents || !out_mask || count == 0) return;

  const __m256 vm00 = _mm256_set1_ps(m[0]),  vm01 = _mm256_set1_ps(m[1]),  vm02 = _mm256_set1_ps(m[2]),  vm03 = _mm256_set1_ps(m[3]);
  const __m256 vm10 = _mm256_set1_ps(m[4]),  vm11 = _mm256_set1_ps(m[5]),  vm12 = _mm256_set1_ps(m[6]),  vm13 = _mm256_set1_ps(m[7]);
  const __m256 vm20 = _mm256_set1_ps(m[8]),  vm21 = _mm256_set1_ps(m[9]),  vm22 = _mm256_set1_ps(m[10]), vm23 = _mm256_set1_ps(m[11]);

  const __m256 vhx = _mm256_set1_ps(half_extents[0]);
  const __m256 vhy = _mm256_set1_ps(half_extents[1]);
  const __m256 vhz = _mm256_set1_ps(half_extents[2]);
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));

  size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256 px = _mm256_loadu_ps(x + i);
    const __m256 py = _mm256_loadu_ps(y + i);
    const __m256 pz = _mm256_loadu_ps(z + i);

    const __m256 lx = _mm256_and_ps(_mm256_fmadd_ps(vm00, px, _mm256_fmadd_ps(vm01, py, _mm256_fmadd_ps(vm02, pz, vm03))), abs_mask);
    const __m256 ly = _mm256_and_ps(_mm256_fmadd_ps(vm10, px, _mm256_fmadd_ps(vm11, py, _mm256_fmadd_ps(vm12, pz, vm13))), abs_mask);
    const __m256 lz = _mm256_and_ps(_mm256_fmadd_ps(vm20, px, _mm256_fmadd_ps(vm21, py, _mm256_fmadd_ps(vm22, pz, vm23))), abs_mask);

    const __m256 cx = _mm256_cmp_ps(lx, vhx, _CMP_LE_OQ);
    const __m256 cy = _mm256_cmp_ps(ly, vhy, _CMP_LE_OQ);
    const __m256 cz = _mm256_cmp_ps(lz, vhz, _CMP_LE_OQ);
    const int bits = _mm256_movemask_ps(_mm256_and_ps(_mm256_and_ps(cx, cy), cz));

    for (size_t k = 0; k < 8; ++k) {
      out_mask[i + k] = static_cast<uint8_t>((bits >> k) & 1);
    }
  }

  const float hx = half_extents[0], hy = half_extents[1], hz = half_extents[2];
  for (; i < count; ++i) {
    const float px = x[i], py = y[i], pz = z[i];
    const float lx = m[0] * px + m[1] * py + m[2] * pz + m[3];
    const float ly = m[4] * px + m[5] * py + m[6] * pz + m[7];
    const float lz = m[8] * px + m[9] * py + m[10] * pz + m[11];
    out_mask[i] = (abs_ss(lx) <= hx && abs_ss(ly) <= hy && abs_ss(lz) <= hz) ? 1u : 0u;
  }
}

void classify_screen_polygon_soa_avx2(
    const float* x, const float* y, const float* z, size_t count,
    const float mvp[16],
    const float* poly_ndc_x, const float* poly_ndc_y, size_t poly_count,
    bool depth_zero_to_one,
    uint8_t* out_mask) noexcept {
  if (!out_mask || count == 0) return;
  if (!x || !y || !z || !mvp || !poly_ndc_x || !poly_ndc_y || poly_count < 3) {
    for (size_t i = 0; i < count; ++i) out_mask[i] = 0u;
    return;
  }

  float min_px = poly_ndc_x[0], max_px = poly_ndc_x[0];
  float min_py = poly_ndc_y[0], max_py = poly_ndc_y[0];
  for (size_t k = 1; k < poly_count; ++k) {
    if (poly_ndc_x[k] < min_px) min_px = poly_ndc_x[k];
    if (poly_ndc_x[k] > max_px) max_px = poly_ndc_x[k];
    if (poly_ndc_y[k] < min_py) min_py = poly_ndc_y[k];
    if (poly_ndc_y[k] > max_py) max_py = poly_ndc_y[k];
  }

  // Precompute non-horizontal edge slopes for fast vectorized crossing test (stack buffer up to 256 edges)
  constexpr size_t kMaxStackEdges = 256;
  float edge_xi[kMaxStackEdges];
  float edge_yi[kMaxStackEdges];
  float edge_yj[kMaxStackEdges];
  float edge_slope[kMaxStackEdges];
  size_t active_edges = 0;
  const bool use_stack_edges = (poly_count <= kMaxStackEdges);
  if (use_stack_edges) {
    for (size_t e = 0, prev = poly_count - 1; e < poly_count; prev = e++) {
      const float yi = poly_ndc_y[e];
      const float yj = poly_ndc_y[prev];
      if (yi == yj) continue;
      edge_xi[active_edges] = poly_ndc_x[e];
      edge_yi[active_edges] = yi;
      edge_yj[active_edges] = yj;
      edge_slope[active_edges] = (poly_ndc_x[prev] - poly_ndc_x[e]) / (yj - yi);
      ++active_edges;
    }
  }

  const float z_min = depth_zero_to_one ? 0.0f : -1.0f;

  // Column-major MVP broadcast registers
  const __m256 vc00 = _mm256_set1_ps(mvp[0]),  vc01 = _mm256_set1_ps(mvp[4]),  vc02 = _mm256_set1_ps(mvp[8]),  vc03 = _mm256_set1_ps(mvp[12]);
  const __m256 vc10 = _mm256_set1_ps(mvp[1]),  vc11 = _mm256_set1_ps(mvp[5]),  vc12 = _mm256_set1_ps(mvp[9]),  vc13 = _mm256_set1_ps(mvp[13]);
  const __m256 vc20 = _mm256_set1_ps(mvp[2]),  vc21 = _mm256_set1_ps(mvp[6]),  vc22 = _mm256_set1_ps(mvp[10]), vc23 = _mm256_set1_ps(mvp[14]);
  const __m256 vc30 = _mm256_set1_ps(mvp[3]),  vc31 = _mm256_set1_ps(mvp[7]),  vc32 = _mm256_set1_ps(mvp[11]), vc33 = _mm256_set1_ps(mvp[15]);

  const __m256 vw_eps = _mm256_set1_ps(1e-5f);
  const __m256 vone = _mm256_set1_ps(1.0f);
  const __m256 vz_min = _mm256_set1_ps(z_min);
  const __m256 vmin_px = _mm256_set1_ps(min_px);
  const __m256 vmax_px = _mm256_set1_ps(max_px);
  const __m256 vmin_py = _mm256_set1_ps(min_py);
  const __m256 vmax_py = _mm256_set1_ps(max_py);

  size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256 px = _mm256_loadu_ps(x + i);
    const __m256 py = _mm256_loadu_ps(y + i);
    const __m256 pz = _mm256_loadu_ps(z + i);

    const __m256 cw = _mm256_fmadd_ps(vc30, px, _mm256_fmadd_ps(vc31, py, _mm256_fmadd_ps(vc32, pz, vc33)));
    const __m256 w_ok = _mm256_cmp_ps(cw, vw_eps, _CMP_GT_OQ);
    if (_mm256_movemask_ps(w_ok) == 0) {
      for (size_t k = 0; k < 8; ++k) out_mask[i + k] = 0u;
      continue;
    }

    const __m256 inv_w = _mm256_div_ps(vone, cw);
    const __m256 ndc_z = _mm256_mul_ps(_mm256_fmadd_ps(vc20, px, _mm256_fmadd_ps(vc21, py, _mm256_fmadd_ps(vc22, pz, vc23))), inv_w);
    const __m256 ndc_x = _mm256_mul_ps(_mm256_fmadd_ps(vc00, px, _mm256_fmadd_ps(vc01, py, _mm256_fmadd_ps(vc02, pz, vc03))), inv_w);
    const __m256 ndc_y = _mm256_mul_ps(_mm256_fmadd_ps(vc10, px, _mm256_fmadd_ps(vc11, py, _mm256_fmadd_ps(vc12, pz, vc13))), inv_w);

    const __m256 z_ok = _mm256_and_ps(_mm256_cmp_ps(ndc_z, vz_min, _CMP_GE_OQ), _mm256_cmp_ps(ndc_z, vone, _CMP_LE_OQ));
    const __m256 bx_ok = _mm256_and_ps(_mm256_cmp_ps(ndc_x, vmin_px, _CMP_GE_OQ), _mm256_cmp_ps(ndc_x, vmax_px, _CMP_LE_OQ));
    const __m256 by_ok = _mm256_and_ps(_mm256_cmp_ps(ndc_y, vmin_py, _CMP_GE_OQ), _mm256_cmp_ps(ndc_y, vmax_py, _CMP_LE_OQ));
    const __m256 cand = _mm256_and_ps(_mm256_and_ps(w_ok, z_ok), _mm256_and_ps(bx_ok, by_ok));

    if (_mm256_movemask_ps(cand) == 0) {
      for (size_t k = 0; k < 8; ++k) out_mask[i + k] = 0u;
      continue;
    }

    __m256 inside = _mm256_setzero_ps();
    if (use_stack_edges) {
      for (size_t e = 0; e < active_edges; ++e) {
        const __m256 vyi = _mm256_set1_ps(edge_yi[e]);
        const __m256 vyj = _mm256_set1_ps(edge_yj[e]);
        const __m256 cond = _mm256_xor_ps(_mm256_cmp_ps(vyi, ndc_y, _CMP_GT_OQ), _mm256_cmp_ps(vyj, ndc_y, _CMP_GT_OQ));
        const __m256 vxi = _mm256_set1_ps(edge_xi[e]);
        const __m256 vsl = _mm256_set1_ps(edge_slope[e]);
        const __m256 x_int = _mm256_fmadd_ps(vsl, _mm256_sub_ps(ndc_y, vyi), vxi);
        const __m256 hit = _mm256_and_ps(cond, _mm256_cmp_ps(ndc_x, x_int, _CMP_LT_OQ));
        inside = _mm256_xor_ps(inside, hit);
      }
    } else {
      for (size_t e = 0, prev = poly_count - 1; e < poly_count; prev = e++) {
        const float yi = poly_ndc_y[e];
        const float yj = poly_ndc_y[prev];
        if (yi == yj) continue;
        const __m256 vyi = _mm256_set1_ps(yi);
        const __m256 vyj = _mm256_set1_ps(yj);
        const __m256 cond = _mm256_xor_ps(_mm256_cmp_ps(vyi, ndc_y, _CMP_GT_OQ), _mm256_cmp_ps(vyj, ndc_y, _CMP_GT_OQ));
        const __m256 vxi = _mm256_set1_ps(poly_ndc_x[e]);
        const __m256 vsl = _mm256_set1_ps((poly_ndc_x[prev] - poly_ndc_x[e]) / (yj - yi));
        const __m256 x_int = _mm256_fmadd_ps(vsl, _mm256_sub_ps(ndc_y, vyi), vxi);
        const __m256 hit = _mm256_and_ps(cond, _mm256_cmp_ps(ndc_x, x_int, _CMP_LT_OQ));
        inside = _mm256_xor_ps(inside, hit);
      }
    }

    const int bits = _mm256_movemask_ps(_mm256_and_ps(cand, inside));
    for (size_t k = 0; k < 8; ++k) {
      out_mask[i + k] = static_cast<uint8_t>((bits >> k) & 1);
    }
  }

  // Scalar tail
  if (i < count) {
    classify_screen_polygon_soa_scalar(
        x + i, y + i, z + i, count - i,
        mvp, poly_ndc_x, poly_ndc_y, poly_count, depth_zero_to_one, out_mask + i);
  }
}

void classify_sphere_brush_soa_avx2(
    const float* x, const float* y, const float* z, size_t count,
    const float center[3], float radius,
    uint8_t* out_mask) noexcept {
  if (!x || !y || !z || !center || !out_mask || count == 0) return;
  if (radius < 0.0f) {
    for (size_t i = 0; i < count; ++i) out_mask[i] = 0u;
    return;
  }

  const __m256 vcx = _mm256_set1_ps(center[0]);
  const __m256 vcy = _mm256_set1_ps(center[1]);
  const __m256 vcz = _mm256_set1_ps(center[2]);
  const __m256 vr2 = _mm256_set1_ps(radius * radius);

  size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(x + i), vcx);
    const __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(y + i), vcy);
    const __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(z + i), vcz);
    const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dz, dz)));
    const int bits = _mm256_movemask_ps(_mm256_cmp_ps(d2, vr2, _CMP_LE_OQ));
    for (size_t k = 0; k < 8; ++k) {
      out_mask[i + k] = static_cast<uint8_t>((bits >> k) & 1);
    }
  }

  const float cx = center[0], cy = center[1], cz = center[2], r2 = radius * radius;
  for (; i < count; ++i) {
    const float dx = x[i] - cx;
    const float dy = y[i] - cy;
    const float dz = z[i] - cz;
    out_mask[i] = ((dx * dx + dy * dy + dz * dz) <= r2) ? 1u : 0u;
  }
}

void solve_sym3x3_eigen_batch_soa_avx2(
    const float* c00, const float* c01, const float* c02,
    const float* c11, const float* c12, const float* c22,
    size_t count,
    float* out_l0, float* out_l1, float* out_l2,
    float* out_nx, float* out_ny, float* out_nz) noexcept {
  if (!c00 || !c01 || !c02 || !c11 || !c12 || !c22 || count == 0) return;

  // 4-wide AVX2+FMA3 IEEE double-precision (__m256d) Cardano eigensolver:
  // eliminates float32 catastrophic cancellation near repeated/planar eigenvalues (|r| -> 1)
  // while keeping 100% branchless SIMD execution with zero trig calls!
  const __m256d v_third = _mm256_set1_pd(1.0 / 3.0);
  const __m256d v_sixth = _mm256_set1_pd(1.0 / 6.0);
  const __m256d v_half = _mm256_set1_pd(0.5);
  const __m256d v_nhalf = _mm256_set1_pd(-0.5);
  const __m256d v_zero = _mm256_setzero_pd();
  const __m256d v_one = _mm256_set1_pd(1.0);
  const __m256d v_none = _mm256_set1_pd(-1.0);
  const __m256d v_two = _mm256_set1_pd(2.0);
  const __m256d v_three = _mm256_set1_pd(3.0);
  const __m256d v_four = _mm256_set1_pd(4.0);
  const __m256d v_twelve = _mm256_set1_pd(12.0);
  const __m256d v_sqrt3_2 = _mm256_set1_pd(0.86602540378443864676);
  const __m256d v_eps_p1 = _mm256_set1_pd(1e-24);
  const __m256d v_eps_p = _mm256_set1_pd(1e-30);
  const __m256d v_eps_nr = _mm256_set1_pd(1e-12);
  const __m256d v_eps_norm = _mm256_set1_pd(1e-30);

  // Exact Taylor seed for cos(acos(r)/3) in u = sqrt(1 + r), refined with 3 Newton steps in f64 (< 1e-14 error!)
  const __m256d v_k1 = _mm256_set1_pd(0.4082482904638630);
  const __m256d v_k2 = _mm256_set1_pd(-0.0555555555555556);
  const __m256d v_k3 = _mm256_set1_pd(0.0133326688761312);

  size_t i = 0;
  for (; i + 4 <= count; i += 4) {
    const __m256d a = _mm256_cvtps_pd(_mm_loadu_ps(c00 + i));
    const __m256d d = _mm256_cvtps_pd(_mm_loadu_ps(c01 + i));
    const __m256d e = _mm256_cvtps_pd(_mm_loadu_ps(c02 + i));
    const __m256d b = _mm256_cvtps_pd(_mm_loadu_ps(c11 + i));
    const __m256d f = _mm256_cvtps_pd(_mm_loadu_ps(c12 + i));
    const __m256d c = _mm256_cvtps_pd(_mm_loadu_ps(c22 + i));

    const __m256d p1 = _mm256_fmadd_pd(d, d, _mm256_fmadd_pd(e, e, _mm256_mul_pd(f, f)));
    const __m256d is_diag = _mm256_cmp_pd(p1, v_eps_p1, _CMP_LE_OQ);

    const __m256d q = _mm256_mul_pd(_mm256_add_pd(_mm256_add_pd(a, b), c), v_third);
    const __m256d a0 = _mm256_sub_pd(a, q);
    const __m256d b0 = _mm256_sub_pd(b, q);
    const __m256d c0 = _mm256_sub_pd(c, q);
    const __m256d p2 = _mm256_fmadd_pd(
        v_two, p1,
        _mm256_fmadd_pd(a0, a0, _mm256_fmadd_pd(b0, b0, _mm256_mul_pd(c0, c0))));
    const __m256d p = _mm256_sqrt_pd(_mm256_max_pd(_mm256_mul_pd(p2, v_sixth), v_zero));
    const __m256d inv_p = _mm256_div_pd(v_one, _mm256_max_pd(p, v_eps_p));

    const __m256d ba = _mm256_mul_pd(a0, inv_p);
    const __m256d bb = _mm256_mul_pd(b0, inv_p);
    const __m256d bc = _mm256_mul_pd(c0, inv_p);
    const __m256d bd = _mm256_mul_pd(d, inv_p);
    const __m256d be = _mm256_mul_pd(e, inv_p);
    const __m256d bf = _mm256_mul_pd(f, inv_p);

    const __m256d t0 = _mm256_fmsub_pd(bb, bc, _mm256_mul_pd(bf, bf));
    const __m256d t1 = _mm256_fmsub_pd(bd, bc, _mm256_mul_pd(bf, be));
    const __m256d t2 = _mm256_fmsub_pd(bd, bf, _mm256_mul_pd(bb, be));
    const __m256d det_b = _mm256_fmadd_pd(be, t2, _mm256_fnmadd_pd(bd, t1, _mm256_mul_pd(ba, t0)));
    const __m256d r = _mm256_min_pd(_mm256_max_pd(_mm256_mul_pd(v_half, det_b), v_none), v_one);

    // Branchless cos(acos(r)/3) in f64 via u = sqrt(1 + r) + 3 Newton-Raphson iterations
    const __m256d u = _mm256_sqrt_pd(_mm256_max_pd(_mm256_add_pd(v_one, r), v_zero));
    __m256d y = _mm256_fmadd_pd(u, _mm256_fmadd_pd(u, _mm256_fmadd_pd(u, v_k3, v_k2), v_k1), v_half);
    for (int it = 0; it < 3; ++it) {
      const __m256d y2 = _mm256_mul_pd(y, y);
      const __m256d fy = _mm256_sub_pd(_mm256_fmsub_pd(v_four, _mm256_mul_pd(y2, y), _mm256_mul_pd(v_three, y)), r);
      const __m256d dfy = _mm256_max_pd(_mm256_fmsub_pd(v_twelve, y2, v_three), v_eps_nr);
      y = _mm256_sub_pd(y, _mm256_div_pd(fy, dfy));
    }
    const __m256d c_phi = _mm256_min_pd(_mm256_max_pd(y, v_half), v_one);
    const __m256d s_phi = _mm256_sqrt_pd(_mm256_max_pd(_mm256_fnmadd_pd(c_phi, c_phi, v_one), v_zero));

    const __m256d two_p = _mm256_mul_pd(v_two, p);
    __m256d l2 = _mm256_fmadd_pd(two_p, c_phi, q);
    __m256d l0 = _mm256_fmadd_pd(two_p, _mm256_fnmadd_pd(v_sqrt3_2, s_phi, _mm256_mul_pd(v_nhalf, c_phi)), q);
    __m256d l1 = _mm256_sub_pd(_mm256_fmsub_pd(v_three, q, l0), l2);

    l0 = _mm256_blendv_pd(l0, a, is_diag);
    l1 = _mm256_blendv_pd(l1, b, is_diag);
    l2 = _mm256_blendv_pd(l2, c, is_diag);

    // 3-element SIMD sorting network: l0 <= l1 <= l2
    {
      const __m256d mn01 = _mm256_min_pd(l0, l1);
      const __m256d mx01 = _mm256_max_pd(l0, l1);
      l0 = mn01; l1 = mx01;
      const __m256d mn12 = _mm256_min_pd(l1, l2);
      const __m256d mx12 = _mm256_max_pd(l1, l2);
      l1 = mn12; l2 = mx12;
      const __m256d mn01b = _mm256_min_pd(l0, l1);
      const __m256d mx01b = _mm256_max_pd(l0, l1);
      l0 = mn01b; l1 = mx01b;
    }

    if (out_l0) _mm_storeu_ps(out_l0 + i, _mm256_cvtpd_ps(l0));
    if (out_l1) _mm_storeu_ps(out_l1 + i, _mm256_cvtpd_ps(l1));
    if (out_l2) _mm_storeu_ps(out_l2 + i, _mm256_cvtpd_ps(l2));

    if (out_nx || out_ny || out_nz) {
      const __m256d m00 = _mm256_sub_pd(a, l0);
      const __m256d m11 = _mm256_sub_pd(b, l0);
      const __m256d m22 = _mm256_sub_pd(c, l0);

      const __m256d v0x = _mm256_fmsub_pd(d, f, _mm256_mul_pd(e, m11));
      const __m256d v0y = _mm256_fmsub_pd(e, d, _mm256_mul_pd(m00, f));
      const __m256d v0z = _mm256_fmsub_pd(m00, m11, _mm256_mul_pd(d, d));
      const __m256d n0 = _mm256_fmadd_pd(v0x, v0x, _mm256_fmadd_pd(v0y, v0y, _mm256_mul_pd(v0z, v0z)));

      const __m256d v1x = _mm256_fmsub_pd(d, m22, _mm256_mul_pd(e, f));
      const __m256d v1y = _mm256_fmsub_pd(e, e, _mm256_mul_pd(m00, m22));
      const __m256d v1z = _mm256_fmsub_pd(m00, f, _mm256_mul_pd(d, e));
      const __m256d n1 = _mm256_fmadd_pd(v1x, v1x, _mm256_fmadd_pd(v1y, v1y, _mm256_mul_pd(v1z, v1z)));

      const __m256d v2x = _mm256_fmsub_pd(m11, m22, _mm256_mul_pd(f, f));
      const __m256d v2y = _mm256_fmsub_pd(f, e, _mm256_mul_pd(d, m22));
      const __m256d v2z = _mm256_fmsub_pd(d, f, _mm256_mul_pd(m11, e));
      const __m256d n2 = _mm256_fmadd_pd(v2x, v2x, _mm256_fmadd_pd(v2y, v2y, _mm256_mul_pd(v2z, v2z)));

      const __m256d gt1 = _mm256_cmp_pd(n1, n0, _CMP_GT_OQ);
      __m256d bx = _mm256_blendv_pd(v0x, v1x, gt1);
      __m256d by = _mm256_blendv_pd(v0y, v1y, gt1);
      __m256d bz = _mm256_blendv_pd(v0z, v1z, gt1);
      __m256d bn = _mm256_blendv_pd(n0, n1, gt1);

      const __m256d gt2 = _mm256_cmp_pd(n2, bn, _CMP_GT_OQ);
      bx = _mm256_blendv_pd(bx, v2x, gt2);
      by = _mm256_blendv_pd(by, v2y, gt2);
      bz = _mm256_blendv_pd(bz, v2z, gt2);
      bn = _mm256_blendv_pd(bn, n2, gt2);

      const __m256d valid_n = _mm256_cmp_pd(bn, v_eps_norm, _CMP_GT_OQ);
      const __m256d inv_len = _mm256_div_pd(v_one, _mm256_sqrt_pd(_mm256_max_pd(bn, v_eps_norm)));
      __m256d nx = _mm256_blendv_pd(v_zero, _mm256_mul_pd(bx, inv_len), valid_n);
      __m256d ny = _mm256_blendv_pd(v_zero, _mm256_mul_pd(by, inv_len), valid_n);
      __m256d nz = _mm256_blendv_pd(v_one,  _mm256_mul_pd(bz, inv_len), valid_n);

      const __m256d b_lt_a = _mm256_cmp_pd(b, a, _CMP_LT_OQ);
      const __m256d min_ab = _mm256_min_pd(a, b);
      const __m256d c_lt_ab = _mm256_cmp_pd(c, min_ab, _CMP_LT_OQ);
      const __m256d diag_x = _mm256_andnot_pd(_mm256_or_pd(b_lt_a, c_lt_ab), v_one);
      const __m256d diag_y = _mm256_andnot_pd(c_lt_ab, _mm256_and_pd(b_lt_a, v_one));
      const __m256d diag_z = _mm256_and_pd(c_lt_ab, v_one);

      nx = _mm256_blendv_pd(nx, diag_x, is_diag);
      ny = _mm256_blendv_pd(ny, diag_y, is_diag);
      nz = _mm256_blendv_pd(nz, diag_z, is_diag);

      if (out_nx) _mm_storeu_ps(out_nx + i, _mm256_cvtpd_ps(nx));
      if (out_ny) _mm_storeu_ps(out_ny + i, _mm256_cvtpd_ps(ny));
      if (out_nz) _mm_storeu_ps(out_nz + i, _mm256_cvtpd_ps(nz));
    }
  }

  if (i < count) {
    solve_sym3x3_eigen_batch_soa_scalar(
        c00 + i, c01 + i, c02 + i, c11 + i, c12 + i, c22 + i,
        count - i,
        out_l0 ? out_l0 + i : nullptr,
        out_l1 ? out_l1 + i : nullptr,
        out_l2 ? out_l2 + i : nullptr,
        out_nx ? out_nx + i : nullptr,
        out_ny ? out_ny + i : nullptr,
        out_nz ? out_nz + i : nullptr);
  }
}

void point_to_triangles_dist2_soa_avx2(
    float qx, float qy, float qz,
    const float* ax, const float* ay, const float* az,
    const float* abx, const float* aby, const float* abz,
    const float* acx, const float* acy, const float* acz,
    size_t count,
    float* out_dist2) noexcept {
  if (!ax || !ay || !az || !abx || !aby || !abz || !acx || !acy || !acz || !out_dist2 || count == 0) return;

  // 8-wide branchless AVX2+FMA3 Ericson Voronoi closest-point-on-triangle squared distance
  const __m256 vqx = _mm256_set1_ps(qx);
  const __m256 vqy = _mm256_set1_ps(qy);
  const __m256 vqz = _mm256_set1_ps(qz);
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 vone = _mm256_set1_ps(1.0f);
  const __m256 veps = _mm256_set1_ps(1e-30f);

  size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256 pax = _mm256_sub_ps(vqx, _mm256_loadu_ps(ax + i));
    const __m256 pay = _mm256_sub_ps(vqy, _mm256_loadu_ps(ay + i));
    const __m256 paz = _mm256_sub_ps(vqz, _mm256_loadu_ps(az + i));

    const __m256 e0x = _mm256_loadu_ps(abx + i);
    const __m256 e0y = _mm256_loadu_ps(aby + i);
    const __m256 e0z = _mm256_loadu_ps(abz + i);

    const __m256 e1x = _mm256_loadu_ps(acx + i);
    const __m256 e1y = _mm256_loadu_ps(acy + i);
    const __m256 e1z = _mm256_loadu_ps(acz + i);

    const __m256 d1 = _mm256_fmadd_ps(e0x, pax, _mm256_fmadd_ps(e0y, pay, _mm256_mul_ps(e0z, paz)));
    const __m256 d2 = _mm256_fmadd_ps(e1x, pax, _mm256_fmadd_ps(e1y, pay, _mm256_mul_ps(e1z, paz)));

    const __m256 pbx = _mm256_sub_ps(pax, e0x);
    const __m256 pby = _mm256_sub_ps(pay, e0y);
    const __m256 pbz = _mm256_sub_ps(paz, e0z);
    const __m256 d3 = _mm256_fmadd_ps(e0x, pbx, _mm256_fmadd_ps(e0y, pby, _mm256_mul_ps(e0z, pbz)));
    const __m256 d4 = _mm256_fmadd_ps(e1x, pbx, _mm256_fmadd_ps(e1y, pby, _mm256_mul_ps(e1z, pbz)));

    const __m256 pcx = _mm256_sub_ps(pax, e1x);
    const __m256 pcy = _mm256_sub_ps(pay, e1y);
    const __m256 pcz = _mm256_sub_ps(paz, e1z);
    const __m256 d5 = _mm256_fmadd_ps(e0x, pcx, _mm256_fmadd_ps(e0y, pcy, _mm256_mul_ps(e0z, pcz)));
    const __m256 d6 = _mm256_fmadd_ps(e1x, pcx, _mm256_fmadd_ps(e1y, pcy, _mm256_mul_ps(e1z, pcz)));

    const __m256 vc = _mm256_fmsub_ps(d1, d4, _mm256_mul_ps(d3, d2));
    const __m256 vb = _mm256_fmsub_ps(d5, d2, _mm256_mul_ps(d1, d6));
    const __m256 va = _mm256_fmsub_ps(d3, d6, _mm256_mul_ps(d5, d4));

    // Region masks (mutually prioritized in reverse order via blendv)
    // Default: interior face (u = vb / (va+vb+vc), w = vc / (va+vb+vc))
    const __m256 inv_sum = _mm256_div_ps(vone, _mm256_max_ps(_mm256_add_ps(_mm256_add_ps(va, vb), vc), veps));
    __m256 bv = _mm256_mul_ps(vb, inv_sum);
    __m256 bw = _mm256_mul_ps(vc, inv_sum);

    // Edge BC: va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0
    const __m256 d43 = _mm256_sub_ps(d4, d3);
    const __m256 d56 = _mm256_sub_ps(d5, d6);
    const __m256 m_bc = _mm256_and_ps(
        _mm256_cmp_ps(va, vzero, _CMP_LE_OQ),
        _mm256_and_ps(_mm256_cmp_ps(d43, vzero, _CMP_GE_OQ), _mm256_cmp_ps(d56, vzero, _CMP_GE_OQ)));
    const __m256 w_bc = _mm256_div_ps(d43, _mm256_max_ps(_mm256_add_ps(d43, d56), veps));
    bv = _mm256_blendv_ps(bv, _mm256_sub_ps(vone, w_bc), m_bc);
    bw = _mm256_blendv_ps(bw, w_bc, m_bc);

    // Edge AC: vb <= 0 && d2 >= 0 && d6 <= 0
    const __m256 m_ac = _mm256_and_ps(
        _mm256_cmp_ps(vb, vzero, _CMP_LE_OQ),
        _mm256_and_ps(_mm256_cmp_ps(d2, vzero, _CMP_GE_OQ), _mm256_cmp_ps(d6, vzero, _CMP_LE_OQ)));
    const __m256 w_ac = _mm256_div_ps(d2, _mm256_max_ps(_mm256_sub_ps(d2, d6), veps));
    bv = _mm256_blendv_ps(bv, vzero, m_ac);
    bw = _mm256_blendv_ps(bw, w_ac, m_ac);

    // Vertex C: d6 >= 0 && d5 <= d6
    const __m256 m_c = _mm256_and_ps(_mm256_cmp_ps(d6, vzero, _CMP_GE_OQ), _mm256_cmp_ps(d5, d6, _CMP_LE_OQ));
    bv = _mm256_blendv_ps(bv, vzero, m_c);
    bw = _mm256_blendv_ps(bw, vone, m_c);

    // Edge AB: vc <= 0 && d1 >= 0 && d3 <= 0
    const __m256 m_ab = _mm256_and_ps(
        _mm256_cmp_ps(vc, vzero, _CMP_LE_OQ),
        _mm256_and_ps(_mm256_cmp_ps(d1, vzero, _CMP_GE_OQ), _mm256_cmp_ps(d3, vzero, _CMP_LE_OQ)));
    const __m256 v_ab = _mm256_div_ps(d1, _mm256_max_ps(_mm256_sub_ps(d1, d3), veps));
    bv = _mm256_blendv_ps(bv, v_ab, m_ab);
    bw = _mm256_blendv_ps(bw, vzero, m_ab);

    // Vertex B: d3 >= 0 && d4 <= d3
    const __m256 m_b = _mm256_and_ps(_mm256_cmp_ps(d3, vzero, _CMP_GE_OQ), _mm256_cmp_ps(d4, d3, _CMP_LE_OQ));
    bv = _mm256_blendv_ps(bv, vone, m_b);
    bw = _mm256_blendv_ps(bw, vzero, m_b);

    // Vertex A: d1 <= 0 && d2 <= 0
    const __m256 m_a = _mm256_and_ps(_mm256_cmp_ps(d1, vzero, _CMP_LE_OQ), _mm256_cmp_ps(d2, vzero, _CMP_LE_OQ));
    bv = _mm256_blendv_ps(bv, vzero, m_a);
    bw = _mm256_blendv_ps(bw, vzero, m_a);

    // diff = pax - (bv * e0 + bw * e1)
    const __m256 dx = _mm256_fnmadd_ps(bw, e1x, _mm256_fnmadd_ps(bv, e0x, pax));
    const __m256 dy = _mm256_fnmadd_ps(bw, e1y, _mm256_fnmadd_ps(bv, e0y, pay));
    const __m256 dz = _mm256_fnmadd_ps(bw, e1z, _mm256_fnmadd_ps(bv, e0z, paz));
    const __m256 d2_res = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dz, dz)));
    _mm256_storeu_ps(out_dist2 + i, d2_res);
  }

  if (i < count) {
    point_to_triangles_dist2_soa_scalar(
        qx, qy, qz,
        ax + i, ay + i, az + i,
        abx + i, aby + i, abz + i,
        acx + i, acy + i, acz + i,
        count - i, out_dist2 + i);
  }
}

void csf_verlet_step_soa_avx2(
    float* pos, float* old_pos, const float* min_limit, uint8_t* movable,
    size_t count, float damping, float gravity_dt2) noexcept {
  if (!pos || !old_pos || !min_limit || !movable || count == 0) return;

  const __m256 vdamp = _mm256_set1_ps(damping);
  const __m256 vgrav = _mm256_set1_ps(gravity_dt2);
  const __m256i vzero_i = _mm256_setzero_si256();

  size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    // Load 8 bytes of movable flags -> 8x32-bit int -> mask != 0
    const __m128i m8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(movable + i));
    const __m256i m32 = _mm256_cvtepu8_epi32(m8);
    const __m256i eq0 = _mm256_cmpeq_epi32(m32, vzero_i);
    const __m256 mov_mask = _mm256_castsi256_ps(_mm256_xor_si256(eq0, _mm256_set1_epi32(-1)));

    const int mov_bits = _mm256_movemask_ps(mov_mask);
    if (mov_bits == 0) continue; // Fast skip if all 8 cloth particles are already locked!

    const __m256 vp = _mm256_loadu_ps(pos + i);
    const __m256 vo = _mm256_loadu_ps(old_pos + i);
    const __m256 vlim = _mm256_loadu_ps(min_limit + i);

    const __m256 vel = _mm256_sub_ps(vp, vo);
    const __m256 next = _mm256_add_ps(_mm256_fmadd_ps(vel, vdamp, vp), vgrav);

    const __m256 hit_mask = _mm256_cmp_ps(next, vlim, _CMP_LE_OQ);
    const __m256 clamped = _mm256_blendv_ps(next, vlim, hit_mask);

    const __m256 final_pos = _mm256_blendv_ps(vp, clamped, mov_mask);
    const __m256 final_old = _mm256_blendv_ps(vo, vp, mov_mask);

    _mm256_storeu_ps(pos + i, final_pos);
    _mm256_storeu_ps(old_pos + i, final_old);

    const int hit_bits = _mm256_movemask_ps(hit_mask);
    const int newly_locked = mov_bits & hit_bits;
    if (newly_locked != 0) {
      for (size_t k = 0; k < 8; ++k) {
        if ((newly_locked >> k) & 1) {
          movable[i + k] = 0u;
        }
      }
    }
  }

  if (i < count) {
    csf_verlet_step_soa_scalar(
        pos + i, old_pos + i, min_limit + i, movable + i,
        count - i, damping, gravity_dt2);
  }
}

namespace {
inline unsigned popcount8(int bits) noexcept {
  // Fast portable 8-bit popcount table (zero extra ISA flags required)
  static constexpr uint8_t kPop4[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};
  const unsigned u = static_cast<unsigned>(bits) & 0xFFu;
  return static_cast<unsigned>(kPop4[u & 0xFu] + kPop4[(u >> 4) & 0xFu]);
}
} // namespace

size_t ransac_plane_inliers_soa_avx2(
    const float* x, const float* y, const float* z,
    const float* nx, const float* ny, const float* nz,
    size_t count,
    float px, float py, float pz, float d,
    float eps, float cos_normal_thresh,
    uint8_t* out_mask) noexcept {
  if (!x || !y || !z || count == 0) return 0;

  const __m256 vpx = _mm256_set1_ps(px);
  const __m256 vpy = _mm256_set1_ps(py);
  const __m256 vpz = _mm256_set1_ps(pz);
  const __m256 vd = _mm256_set1_ps(d);
  const __m256 veps = _mm256_set1_ps(eps);
  const __m256 vsign = _mm256_set1_ps(-0.0f);

  const bool check_normals = (nx != nullptr && ny != nullptr && nz != nullptr && cos_normal_thresh > 0.0f);
  size_t inliers = 0;
  size_t i = 0;

  if (check_normals) {
    const __m256 vcos = _mm256_set1_ps(cos_normal_thresh);
    for (; i + 8 <= count; i += 8) {
      const __m256 vx = _mm256_loadu_ps(x + i);
      const __m256 vy = _mm256_loadu_ps(y + i);
      const __m256 vz = _mm256_loadu_ps(z + i);
      const __m256 dist = _mm256_andnot_ps(
          vsign,
          _mm256_fmadd_ps(vpx, vx, _mm256_fmadd_ps(vpy, vy, _mm256_fmadd_ps(vpz, vz, vd))));
      const __m256 m_dist = _mm256_cmp_ps(dist, veps, _CMP_LE_OQ);

      const __m256 vnx = _mm256_loadu_ps(nx + i);
      const __m256 vny = _mm256_loadu_ps(ny + i);
      const __m256 vnz = _mm256_loadu_ps(nz + i);
      const __m256 ndot = _mm256_andnot_ps(
          vsign,
          _mm256_fmadd_ps(vpx, vnx, _mm256_fmadd_ps(vpy, vny, _mm256_mul_ps(vpz, vnz))));
      const __m256 m_norm = _mm256_cmp_ps(ndot, vcos, _CMP_GE_OQ);

      const int bits = _mm256_movemask_ps(_mm256_and_ps(m_dist, m_norm));
      inliers += popcount8(bits);
      if (out_mask) {
        for (size_t k = 0; k < 8; ++k) {
          out_mask[i + k] = static_cast<uint8_t>((bits >> k) & 1);
        }
      }
    }
  } else {
    for (; i + 8 <= count; i += 8) {
      const __m256 vx = _mm256_loadu_ps(x + i);
      const __m256 vy = _mm256_loadu_ps(y + i);
      const __m256 vz = _mm256_loadu_ps(z + i);
      const __m256 dist = _mm256_andnot_ps(
          vsign,
          _mm256_fmadd_ps(vpx, vx, _mm256_fmadd_ps(vpy, vy, _mm256_fmadd_ps(vpz, vz, vd))));
      const int bits = _mm256_movemask_ps(_mm256_cmp_ps(dist, veps, _CMP_LE_OQ));
      inliers += popcount8(bits);
      if (out_mask) {
        for (size_t k = 0; k < 8; ++k) {
          out_mask[i + k] = static_cast<uint8_t>((bits >> k) & 1);
        }
      }
    }
  }

  if (i < count) {
    inliers += ransac_plane_inliers_soa_scalar(
        x + i, y + i, z + i,
        check_normals ? nx + i : nullptr,
        check_normals ? ny + i : nullptr,
        check_normals ? nz + i : nullptr,
        count - i,
        px, py, pz, d, eps, cos_normal_thresh,
        out_mask ? out_mask + i : nullptr);
  }
  return inliers;
}

} // namespace cnori
