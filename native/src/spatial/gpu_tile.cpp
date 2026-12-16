#include "cnori/gpu_tile.hpp"

#include <cmath>
#include <cstring>

namespace cnori {

void pack_gpu_tile(const GpuPoint20* src, uint32_t n, uint8_t* dst, float quant[kGpuTileQuantFloats]) noexcept {
  float mn[3] = {0.0f, 0.0f, 0.0f};
  float mx[3] = {0.0f, 0.0f, 0.0f};
  bool any = false;
  for (uint32_t i = 0; i < n; ++i) {
    const float v[3] = {src[i].x, src[i].y, src[i].z};
    if (!(std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]))) continue;
    if (!any) {
      for (int a = 0; a < 3; ++a) mn[a] = mx[a] = v[a];
      any = true;
      continue;
    }
    for (int a = 0; a < 3; ++a) {
      mn[a] = v[a] < mn[a] ? v[a] : mn[a];
      mx[a] = v[a] > mx[a] ? v[a] : mx[a];
    }
  }
  float step[3];
  double inv[3];
  for (int a = 0; a < 3; ++a) {
    const double ext = static_cast<double>(mx[a]) - static_cast<double>(mn[a]);
    step[a] = static_cast<float>(ext / kQuantMax);
    inv[a] = step[a] > 0.0f ? 1.0 / static_cast<double>(step[a]) : 0.0;
    quant[a] = mn[a];
    quant[3 + a] = step[a];
  }

  uint32_t* w = reinterpret_cast<uint32_t*>(dst);
  float* scal = reinterpret_cast<float*>(dst + size_t{12} * n);
  for (uint32_t i = 0; i < n; ++i) {
    const float v[3] = {src[i].x, src[i].y, src[i].z};
    uint32_t q[3] = {0, 0, 0};
    for (int a = 0; a < 3; ++a) {
      const double t = (static_cast<double>(v[a]) - static_cast<double>(mn[a])) * inv[a];
      if (t > 0.0) {  // false for NaN
        const double r = std::floor(t + 0.5);
        q[a] = r >= static_cast<double>(kQuantMax) ? kQuantMax : static_cast<uint32_t>(r);
      }
    }
    w[3 * i + 0] = q[0] | (q[1] << 21);
    w[3 * i + 1] = (q[1] >> 11) | (q[2] << 10);
    w[3 * i + 2] = src[i].rgba_u32;
    scal[i] = src[i].scalar;
  }
}

GpuPoint20 unpack_gpu_tile_point(const uint8_t* tile, uint32_t n, uint32_t i, const float quant[kGpuTileQuantFloats]) noexcept {
  uint32_t w[3];
  std::memcpy(w, tile + size_t{12} * i, 12);
  float s = 0.0f;
  std::memcpy(&s, tile + size_t{12} * n + size_t{4} * i, 4);
  const uint32_t qx = w[0] & kQuantMax;
  const uint32_t qy = (w[0] >> 21) | ((w[1] & 0x3FFu) << 11);
  const uint32_t qz = (w[1] >> 10) & kQuantMax;
  GpuPoint20 p;
  p.x = quant[0] + static_cast<float>(qx) * quant[3];
  p.y = quant[1] + static_cast<float>(qy) * quant[4];
  p.z = quant[2] + static_cast<float>(qz) * quant[5];
  p.rgba_u32 = w[2];
  p.scalar = s;
  return p;
}

}  // namespace cnori
