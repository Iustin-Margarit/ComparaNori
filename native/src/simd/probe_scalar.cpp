#include "cnori/simd_probe.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cnori {

MinMaxResult compute_minmax_f32_scalar(const float* data, size_t count) noexcept {
  MinMaxResult res{};
  res.simd_path = "scalar";
  if (data == nullptr || count == 0) {
    return res;
  }

  float vmin = std::numeric_limits<float>::infinity();
  float vmax = -std::numeric_limits<float>::infinity();

  for (size_t i = 0; i < count; ++i) {
    const float v = data[i];
    if (std::isnan(v)) continue;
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

void generate_test_spiral_points(float* out_xyzrgb, size_t point_count) noexcept {
  if (out_xyzrgb == nullptr || point_count == 0) return;

  constexpr float kPi2 = 6.28318530717958647692f;
  const float inv_n = 1.0f / static_cast<float>(point_count);

  for (size_t i = 0; i < point_count; ++i) {
    const float t = static_cast<float>(i) * inv_n;
    const float angle = t * kPi2 * 18.0f;
    const float radius = 0.15f + 0.85f * t;
    const float wave = 0.18f * std::sin(t * kPi2 * 6.0f);

    const float x = radius * std::cos(angle);
    const float y = (t - 0.5f) * 1.4f + wave;
    const float z = radius * std::sin(angle);

    // Smooth Viridis-inspired RGB ramp along t
    const float r = std::clamp(0.267f + 0.72f * t * t, 0.0f, 1.0f);
    const float g = std::clamp(0.005f + 0.90f * std::sin(t * 2.5f), 0.0f, 1.0f);
    const float b = std::clamp(0.329f + 0.55f * (1.0f - t) - 0.25f * t * t, 0.0f, 1.0f);

    float* p = out_xyzrgb + i * 6;
    p[0] = x;
    p[1] = y;
    p[2] = z;
    p[3] = r;
    p[4] = g;
    p[5] = b;
  }
}

} // namespace cnori
