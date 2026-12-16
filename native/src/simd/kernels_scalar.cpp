#include "cnori/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cnori {

namespace {

// Spreads lower 21 bits of `v` so each bit occupies positions 0, 3, 6, ..., 60 (63-bit Morton code)
inline uint64_t split_by_3_u21(uint32_t v) noexcept {
  uint64_t x = static_cast<uint64_t>(v) & 0x1fffffu;
  x = (x | (x << 32)) & 0x001f00000000ffffULL;
  x = (x | (x << 16)) & 0x001f0000ff0000ffULL;
  x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
  x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
  x = (x | (x << 2))  & 0x1249249249249249ULL;
  return x;
}

} // namespace

AABB3f compute_bounds_soa_scalar(const float* x, const float* y, const float* z, size_t count) noexcept {
  AABB3f box{};
  if (!x || !y || !z || count == 0) return box;

  float min_x = std::numeric_limits<float>::infinity();
  float min_y = std::numeric_limits<float>::infinity();
  float min_z = std::numeric_limits<float>::infinity();
  float max_x = -std::numeric_limits<float>::infinity();
  float max_y = -std::numeric_limits<float>::infinity();
  float max_z = -std::numeric_limits<float>::infinity();

  for (size_t i = 0; i < count; ++i) {
    const float vx = x[i];
    const float vy = y[i];
    const float vz = z[i];
    if (!std::isnan(vx)) {
      if (vx < min_x) min_x = vx;
      if (vx > max_x) max_x = vx;
    }
    if (!std::isnan(vy)) {
      if (vy < min_y) min_y = vy;
      if (vy > max_y) max_y = vy;
    }
    if (!std::isnan(vz)) {
      if (vz < min_z) min_z = vz;
      if (vz > max_z) max_z = vz;
    }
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

void transform_points_soa_scalar(
    float* x, float* y, float* z, size_t count, const float m[16]) noexcept {
  if (!x || !y || !z || !m || count == 0) return;

  const float m00 = m[0], m01 = m[1], m02 = m[2],  m03 = m[3];
  const float m10 = m[4], m11 = m[5], m12 = m[6],  m13 = m[7];
  const float m20 = m[8], m21 = m[9], m22 = m[10], m23 = m[11];

  for (size_t i = 0; i < count; ++i) {
    const float px = x[i];
    const float py = y[i];
    const float pz = z[i];
    x[i] = m00 * px + m01 * py + m02 * pz + m03;
    y[i] = m10 * px + m11 * py + m12 * pz + m13;
    z[i] = m20 * px + m21 * py + m22 * pz + m23;
  }
}

void morton3d_encode_scalar(
    const float* x, const float* y, const float* z, size_t count,
    const AABB3f& bounds, uint64_t* out_codes) noexcept {
  if (!x || !y || !z || !out_codes || count == 0) return;

  constexpr float kMaxGrid = static_cast<float>((1u << 21) - 1u); // 2,097,151
  const float ext_x = bounds.max_x - bounds.min_x;
  const float ext_y = bounds.max_y - bounds.min_y;
  const float ext_z = bounds.max_z - bounds.min_z;
  const float scale_x = ext_x > 1e-12f ? (kMaxGrid / ext_x) : 0.0f;
  const float scale_y = ext_y > 1e-12f ? (kMaxGrid / ext_y) : 0.0f;
  const float scale_z = ext_z > 1e-12f ? (kMaxGrid / ext_z) : 0.0f;

  for (size_t i = 0; i < count; ++i) {
    // H-24: NaN -> cell 0 (std::clamp passes NaN through and the cast would be undefined); this
    // is what the AVX2 kernels' max_ps(v, 0) does.
    const auto cell = [kMaxGrid](float v) noexcept {
      v = v > 0.0f ? v : 0.0f;
      return v < kMaxGrid ? v : kMaxGrid;
    };
    const float nx = cell((x[i] - bounds.min_x) * scale_x);
    const float ny = cell((y[i] - bounds.min_y) * scale_y);
    const float nz = cell((z[i] - bounds.min_z) * scale_z);

    const uint32_t ix = static_cast<uint32_t>(nx);
    const uint32_t iy = static_cast<uint32_t>(ny);
    const uint32_t iz = static_cast<uint32_t>(nz);

    out_codes[i] = split_by_3_u21(ix) | (split_by_3_u21(iy) << 1) | (split_by_3_u21(iz) << 2);
  }
}

void quantize_pack_gpu_scalar(
    const float* x, const float* y, const float* z,
    const uint8_t* r, const uint8_t* g, const uint8_t* b,
    const float* scalar, size_t count,
    const float origin[3], GpuPoint20* out) noexcept {
  if (!x || !y || !z || !out || count == 0) return;

  const float ox = origin ? origin[0] : 0.0f;
  const float oy = origin ? origin[1] : 0.0f;
  const float oz = origin ? origin[2] : 0.0f;
  const bool has_rgb = (r != nullptr && g != nullptr && b != nullptr);

  for (size_t i = 0; i < count; ++i) {
    const float lx = x[i] - ox;
    const float ly = y[i] - oy;
    const float lz = z[i] - oz;

    uint32_t rgba = 0xFFFFFFFFu;
    if (has_rgb) {
      rgba = static_cast<uint32_t>(r[i]) |
             (static_cast<uint32_t>(g[i]) << 8) |
             (static_cast<uint32_t>(b[i]) << 16) |
             0xFF000000u;
    }

    out[i].x = lx;
    out[i].y = ly;
    out[i].z = lz;
    out[i].rgba_u32 = rgba;
    out[i].scalar = scalar ? scalar[i] : lz;
  }
}

void classify_clip_box_soa_scalar(
    const float* x, const float* y, const float* z, size_t count,
    const float inv_box_mat4x4_row_major[16], const float half_extents[3],
    uint8_t* out_mask) noexcept {
  if (!x || !y || !z || !inv_box_mat4x4_row_major || !half_extents || !out_mask || count == 0) return;

  const float m00 = inv_box_mat4x4_row_major[0], m01 = inv_box_mat4x4_row_major[1],
              m02 = inv_box_mat4x4_row_major[2], m03 = inv_box_mat4x4_row_major[3];
  const float m10 = inv_box_mat4x4_row_major[4], m11 = inv_box_mat4x4_row_major[5],
              m12 = inv_box_mat4x4_row_major[6], m13 = inv_box_mat4x4_row_major[7];
  const float m20 = inv_box_mat4x4_row_major[8], m21 = inv_box_mat4x4_row_major[9],
              m22 = inv_box_mat4x4_row_major[10], m23 = inv_box_mat4x4_row_major[11];
  const float hx = half_extents[0];
  const float hy = half_extents[1];
  const float hz = half_extents[2];

  for (size_t i = 0; i < count; ++i) {
    const float px = x[i];
    const float py = y[i];
    const float pz = z[i];
    const float lx = m00 * px + m01 * py + m02 * pz + m03;
    const float ly = m10 * px + m11 * py + m12 * pz + m13;
    const float lz = m20 * px + m21 * py + m22 * pz + m23;
    const bool inside = (std::fabs(lx) <= hx) && (std::fabs(ly) <= hy) && (std::fabs(lz) <= hz);
    out_mask[i] = inside ? 1u : 0u;
  }
}

void classify_screen_polygon_soa_scalar(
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

  const float z_min = depth_zero_to_one ? 0.0f : -1.0f;

  // Column-major 4x4 MVP access
  const float c00 = mvp[0],  c01 = mvp[4],  c02 = mvp[8],  c03 = mvp[12];
  const float c10 = mvp[1],  c11 = mvp[5],  c12 = mvp[9],  c13 = mvp[13];
  const float c20 = mvp[2],  c21 = mvp[6],  c22 = mvp[10], c23 = mvp[14];
  const float c30 = mvp[3],  c31 = mvp[7],  c32 = mvp[11], c33 = mvp[15];

  for (size_t i = 0; i < count; ++i) {
    const float px = x[i];
    const float py = y[i];
    const float pz = z[i];

    const float cw = c30 * px + c31 * py + c32 * pz + c33;
    if (cw <= 1e-5f) {
      out_mask[i] = 0u;
      continue;
    }
    const float inv_w = 1.0f / cw;
    const float ndc_z = (c20 * px + c21 * py + c22 * pz + c23) * inv_w;
    if (ndc_z < z_min || ndc_z > 1.0f) {
      out_mask[i] = 0u;
      continue;
    }
    const float ndc_x = (c00 * px + c01 * py + c02 * pz + c03) * inv_w;
    const float ndc_y = (c10 * px + c11 * py + c12 * pz + c13) * inv_w;
    if (ndc_x < min_px || ndc_x > max_px || ndc_y < min_py || ndc_y > max_py) {
      out_mask[i] = 0u;
      continue;
    }

    bool inside = false;
    for (size_t e = 0, prev = poly_count - 1; e < poly_count; prev = e++) {
      const float xi = poly_ndc_x[e];
      const float yi = poly_ndc_y[e];
      const float xj = poly_ndc_x[prev];
      const float yj = poly_ndc_y[prev];
      const bool cond = (yi > ndc_y) != (yj > ndc_y);
      if (cond) {
        const float x_int = (xj - xi) * (ndc_y - yi) / (yj - yi) + xi;
        if (ndc_x < x_int) {
          inside = !inside;
        }
      }
    }
    out_mask[i] = inside ? 1u : 0u;
  }
}

void classify_sphere_brush_soa_scalar(
    const float* x, const float* y, const float* z, size_t count,
    const float center[3], float radius,
    uint8_t* out_mask) noexcept {
  if (!x || !y || !z || !center || !out_mask || count == 0) return;
  const float cx = center[0];
  const float cy = center[1];
  const float cz = center[2];
  const float r2 = radius * radius;
  if (radius < 0.0f) {
    for (size_t i = 0; i < count; ++i) out_mask[i] = 0u;
    return;
  }

  for (size_t i = 0; i < count; ++i) {
    const float dx = x[i] - cx;
    const float dy = y[i] - cy;
    const float dz = z[i] - cz;
    const float d2 = dx * dx + dy * dy + dz * dz;
    out_mask[i] = (d2 <= r2) ? 1u : 0u;
  }
}

void solve_sym3x3_eigen_batch_soa_scalar(
    const float* c00, const float* c01, const float* c02,
    const float* c11, const float* c12, const float* c22,
    size_t count,
    float* out_l0, float* out_l1, float* out_l2,
    float* out_nx, float* out_ny, float* out_nz) noexcept {
  if (!c00 || !c01 || !c02 || !c11 || !c12 || !c22 || count == 0) return;

  constexpr double kSqrt3Over2 = 0.86602540378443864676;

  for (size_t i = 0; i < count; ++i) {
    const double a = c00[i], d = c01[i], e = c02[i];
    const double b = c11[i], f = c12[i], c = c22[i];

    const double p1 = d * d + e * e + f * f;
    double l0 = 0.0, l1 = 0.0, l2 = 0.0;
    double nx = 0.0, ny = 0.0, nz = 1.0;

    if (p1 <= 1e-24) {
      l0 = a; l1 = b; l2 = c;
      int min_axis = 0;
      if (b < l0) min_axis = 1;
      if (c < (min_axis == 0 ? a : b)) min_axis = 2;
      if (l0 > l1) std::swap(l0, l1);
      if (l1 > l2) std::swap(l1, l2);
      if (l0 > l1) std::swap(l0, l1);
      nx = (min_axis == 0) ? 1.0 : 0.0;
      ny = (min_axis == 1) ? 1.0 : 0.0;
      nz = (min_axis == 2) ? 1.0 : 0.0;
    } else {
      const double q = (a + b + c) * (1.0 / 3.0);
      const double a0 = a - q, b0 = b - q, c0 = c - q;
      const double p2 = a0 * a0 + b0 * b0 + c0 * c0 + 2.0 * p1;
      const double p = std::sqrt(p2 * (1.0 / 6.0));
      const double inv_p = 1.0 / std::max(p, 1e-30);

      const double ba = a0 * inv_p, bb = b0 * inv_p, bc = c0 * inv_p;
      const double bd = d * inv_p,  be = e * inv_p,  bf = f * inv_p;
      const double det_b =
          ba * (bb * bc - bf * bf) -
          bd * (bd * bc - bf * be) +
          be * (bd * bf - bb * be);
      const double r = std::clamp(0.5 * det_b, -1.0, 1.0);

      const double phi = std::acos(r) * (1.0 / 3.0);
      const double c_phi = std::cos(phi);
      const double s_phi = std::sqrt(std::max(0.0, 1.0 - c_phi * c_phi));

      l2 = q + 2.0 * p * c_phi;
      l0 = q + 2.0 * p * (-0.5 * c_phi - kSqrt3Over2 * s_phi);
      l1 = 3.0 * q - l0 - l2;

      if (l0 > l1) std::swap(l0, l1);
      if (l1 > l2) std::swap(l1, l2);
      if (l0 > l1) std::swap(l0, l1);

      const double m00 = a - l0, m11 = b - l0, m22 = c - l0;
      const double v0x = d * f - e * m11;
      const double v0y = e * d - m00 * f;
      const double v0z = m00 * m11 - d * d;
      const double n0 = v0x * v0x + v0y * v0y + v0z * v0z;

      const double v1x = d * m22 - e * f;
      const double v1y = e * e - m00 * m22;
      const double v1z = m00 * f - d * e;
      const double n1 = v1x * v1x + v1y * v1y + v1z * v1z;

      const double v2x = m11 * m22 - f * f;
      const double v2y = f * e - d * m22;
      const double v2z = d * f - m11 * e;
      const double n2 = v2x * v2x + v2y * v2y + v2z * v2z;

      double bx = v0x, by = v0y, bz = v0z, bn = n0;
      if (n1 > bn) { bx = v1x; by = v1y; bz = v1z; bn = n1; }
      if (n2 > bn) { bx = v2x; by = v2y; bz = v2z; bn = n2; }

      if (bn > 1e-30) {
        const double inv_len = 1.0 / std::sqrt(bn);
        nx = bx * inv_len;
        ny = by * inv_len;
        nz = bz * inv_len;
      }
    }

    if (out_l0) out_l0[i] = static_cast<float>(l0);
    if (out_l1) out_l1[i] = static_cast<float>(l1);
    if (out_l2) out_l2[i] = static_cast<float>(l2);
    if (out_nx) out_nx[i] = static_cast<float>(nx);
    if (out_ny) out_ny[i] = static_cast<float>(ny);
    if (out_nz) out_nz[i] = static_cast<float>(nz);
  }
}

void point_to_triangles_dist2_soa_scalar(
    float qx, float qy, float qz,
    const float* ax, const float* ay, const float* az,
    const float* abx, const float* aby, const float* abz,
    const float* acx, const float* acy, const float* acz,
    size_t count,
    float* out_dist2) noexcept {
  if (!ax || !ay || !az || !abx || !aby || !abz || !acx || !acy || !acz || !out_dist2 || count == 0) return;

  // Ericson "Real-Time Collision Detection" exact closest-point-on-triangle Voronoi test
  for (size_t i = 0; i < count; ++i) {
    const float pax = qx - ax[i], pay = qy - ay[i], paz = qz - az[i];
    const float e0x = abx[i], e0y = aby[i], e0z = abz[i];
    const float e1x = acx[i], e1y = acy[i], e1z = acz[i];

    const float d1 = e0x * pax + e0y * pay + e0z * paz;
    const float d2 = e1x * pax + e1y * pay + e1z * paz;
    if (d1 <= 0.0f && d2 <= 0.0f) {
      out_dist2[i] = pax * pax + pay * pay + paz * paz;
      continue;
    }

    const float pbx = pax - e0x, pby = pay - e0y, pbz = paz - e0z;
    const float d3 = e0x * pbx + e0y * pby + e0z * pbz;
    const float d4 = e1x * pbx + e1y * pby + e1z * pbz;
    if (d3 >= 0.0f && d4 <= d3) {
      out_dist2[i] = pbx * pbx + pby * pby + pbz * pbz;
      continue;
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
      const float v = d1 / std::max(d1 - d3, 1e-30f);
      const float dx = pax - v * e0x, dy = pay - v * e0y, dz = paz - v * e0z;
      out_dist2[i] = dx * dx + dy * dy + dz * dz;
      continue;
    }

    const float pcx = pax - e1x, pcy = pay - e1y, pcz = paz - e1z;
    const float d5 = e0x * pcx + e0y * pcy + e0z * pcz;
    const float d6 = e1x * pcx + e1y * pcy + e1z * pcz;
    if (d6 >= 0.0f && d5 <= d6) {
      out_dist2[i] = pcx * pcx + pcy * pcy + pcz * pcz;
      continue;
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
      const float w = d2 / std::max(d2 - d6, 1e-30f);
      const float dx = pax - w * e1x, dy = pay - w * e1y, dz = paz - w * e1z;
      out_dist2[i] = dx * dx + dy * dy + dz * dz;
      continue;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
      const float denom = (d4 - d3) + (d5 - d6);
      const float w = (d4 - d3) / std::max(denom, 1e-30f);
      const float dx = pbx - w * (e1x - e0x);
      const float dy = pby - w * (e1y - e0y);
      const float dz = pbz - w * (e1z - e0z);
      out_dist2[i] = dx * dx + dy * dy + dz * dz;
      continue;
    }

    const float denom = 1.0f / std::max(va + vb + vc, 1e-30f);
    const float v = vb * denom;
    const float w = vc * denom;
    const float dx = pax - (e0x * v + e1x * w);
    const float dy = pay - (e0y * v + e1y * w);
    const float dz = paz - (e0z * v + e1z * w);
    out_dist2[i] = dx * dx + dy * dy + dz * dz;
  }
}

void csf_verlet_step_soa_scalar(
    float* pos, float* old_pos, const float* min_limit, uint8_t* movable,
    size_t count, float damping, float gravity_dt2) noexcept {
  if (!pos || !old_pos || !min_limit || !movable || count == 0) return;
  for (size_t i = 0; i < count; ++i) {
    if (movable[i] != 0u) {
      const float p = pos[i];
      const float next = p + (p - old_pos[i]) * damping + gravity_dt2;
      old_pos[i] = p;
      const float lim = min_limit[i];
      if (next <= lim) {
        pos[i] = lim;
        movable[i] = 0u;
      } else {
        pos[i] = next;
      }
    }
  }
}

size_t ransac_plane_inliers_soa_scalar(
    const float* x, const float* y, const float* z,
    const float* nx, const float* ny, const float* nz,
    size_t count,
    float px, float py, float pz, float d,
    float eps, float cos_normal_thresh,
    uint8_t* out_mask) noexcept {
  if (!x || !y || !z || count == 0) return 0;
  const bool check_normals = (nx != nullptr && ny != nullptr && nz != nullptr && cos_normal_thresh > 0.0f);
  size_t inliers = 0;
  if (check_normals) {
    for (size_t i = 0; i < count; ++i) {
      const float dist = std::fabs(px * x[i] + py * y[i] + pz * z[i] + d);
      const float ndot = std::fabs(px * nx[i] + py * ny[i] + pz * nz[i]);
      const uint8_t ok = (dist <= eps && ndot >= cos_normal_thresh) ? 1u : 0u;
      inliers += ok;
      if (out_mask) out_mask[i] = ok;
    }
  } else {
    for (size_t i = 0; i < count; ++i) {
      const float dist = std::fabs(px * x[i] + py * y[i] + pz * z[i] + d);
      const uint8_t ok = (dist <= eps) ? 1u : 0u;
      inliers += ok;
      if (out_mask) out_mask[i] = ok;
    }
  }
  return inliers;
}

} // namespace cnori
