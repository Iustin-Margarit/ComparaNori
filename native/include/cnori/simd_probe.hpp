#pragma once

#include <cstddef>
#include <cstdint>

namespace cnori {

struct MinMaxResult {
  float min_val = 0.0f;
  float max_val = 0.0f;
  bool valid = false;
  const char* simd_path = "scalar";
};

/// Scalar baseline reference implementation (portable x86-64 SSE2 / any CPU).
MinMaxResult compute_minmax_f32_scalar(const float* data, size_t count) noexcept;

#if defined(_M_X64) || defined(__x86_64__)
/// AVX2 implementation compiled in its own TU (/arch:AVX2 or -mavx2).
/// Caller MUST verify get_system_info().isa.avx2 before invoking directly.
MinMaxResult compute_minmax_f32_avx2(const float* data, size_t count) noexcept;
#endif

/// Runtime-dispatched optimal min/max reduction over float32 array (ignores NaNs).
MinMaxResult compute_minmax_f32(const float* data, size_t count) noexcept;

/// Generates a deterministic 3D spiral point cloud packed as [x, y, z, r, g, b] floats (6 floats/pt).
void generate_test_spiral_points(float* out_xyzrgb, size_t point_count) noexcept;

} // namespace cnori
