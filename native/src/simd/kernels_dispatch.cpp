#include "cnori/simd_kernels.hpp"
#include "cnori/system_info.hpp"

namespace cnori {

AABB3f compute_bounds_soa(const float* x, const float* y, const float* z, size_t count) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
  static const bool use_avx2 = can_run_avx2_tus(get_system_info().isa);
  if (use_avx2) {
    return compute_bounds_soa_avx2(x, y, z, count);
  }
#endif
  return compute_bounds_soa_scalar(x, y, z, count);
}

void transform_points_soa(
    float* x, float* y, float* z, size_t count, const float mat4x4_row_major[16]) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
  static const bool use_avx2_fma = can_run_avx2_tus(get_system_info().isa);
  if (use_avx2_fma) {
    transform_points_soa_avx2(x, y, z, count, mat4x4_row_major);
    return;
  }
#endif
  transform_points_soa_scalar(x, y, z, count, mat4x4_row_major);
}

MortonKernel select_morton_kernel(const IsaFlags& isa) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
  if (can_run_avx2_tus(isa) && isa.fast_pdep) return MortonKernel::Avx2Pdep;
  if (can_run_avx2_tus(isa)) return MortonKernel::Avx2MagicBits;
#else
  (void)isa;
#endif
  return MortonKernel::Scalar;
}

MortonKernel active_morton_kernel() noexcept {
  static const MortonKernel k = select_morton_kernel(get_system_info().isa);
  return k;
}

const char* morton_kernel_name(MortonKernel kernel) noexcept {
  switch (kernel) {
    case MortonKernel::Avx2Pdep: return "AVX2 + BMI2 PDEP";
    case MortonKernel::Avx2MagicBits: return "AVX2 magic bits";
    default: return "Scalar";
  }
}

void morton3d_encode(
    const float* x, const float* y, const float* z, size_t count,
    const AABB3f& bounds, uint64_t* out_codes) noexcept {
  switch (active_morton_kernel()) {
#if defined(_M_X64) || defined(__x86_64__)
    case MortonKernel::Avx2Pdep: morton3d_encode_avx2_bmi2(x, y, z, count, bounds, out_codes); return;
    case MortonKernel::Avx2MagicBits: morton3d_encode_avx2(x, y, z, count, bounds, out_codes); return;
#endif
    default: morton3d_encode_scalar(x, y, z, count, bounds, out_codes); return;
  }
}

void quantize_pack_gpu(
    const float* x, const float* y, const float* z,
    const uint8_t* r, const uint8_t* g, const uint8_t* b,
    const float* scalar, size_t count,
    const float origin[3], GpuPoint20* out) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
  static const bool use_avx2 = can_run_avx2_tus(get_system_info().isa);
  if (use_avx2) {
    quantize_pack_gpu_avx2(x, y, z, r, g, b, scalar, count, origin, out);
    return;
  }
#endif
  quantize_pack_gpu_scalar(x, y, z, r, g, b, scalar, count, origin, out);
}

void classify_clip_box_soa(
    const float* x, const float* y, const float* z, size_t count,
    const float inv_box_mat4x4_row_major[16], const float half_extents[3],
    uint8_t* out_mask) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
  static const bool use_avx2_fma = can_run_avx2_tus(get_system_info().isa);
  if (use_avx2_fma) {
    classify_clip_box_soa_avx2(x, y, z, count, inv_box_mat4x4_row_major, half_extents, out_mask);
    return;
  }
#endif
  classify_clip_box_soa_scalar(x, y, z, count, inv_box_mat4x4_row_major, half_extents, out_mask);
}

void classify_screen_polygon_soa(
    const float* x, const float* y, const float* z, size_t count,
    const float mvp_col_major[16],
    const float* poly_ndc_x, const float* poly_ndc_y, size_t poly_count,
    bool depth_zero_to_one,
    uint8_t* out_mask) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
  static const bool use_avx2_fma = can_run_avx2_tus(get_system_info().isa);
  if (use_avx2_fma) {
    classify_screen_polygon_soa_avx2(
        x, y, z, count, mvp_col_major, poly_ndc_x, poly_ndc_y, poly_count, depth_zero_to_one, out_mask);
    return;
  }
#endif
  classify_screen_polygon_soa_scalar(
      x, y, z, count, mvp_col_major, poly_ndc_x, poly_ndc_y, poly_count, depth_zero_to_one, out_mask);
}

void classify_sphere_brush_soa(
    const float* x, const float* y, const float* z, size_t count,
    const float center[3], float radius,
    uint8_t* out_mask) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
  static const bool use_avx2_fma = can_run_avx2_tus(get_system_info().isa);
  if (use_avx2_fma) {
    classify_sphere_brush_soa_avx2(x, y, z, count, center, radius, out_mask);
    return;
  }
#endif
  classify_sphere_brush_soa_scalar(x, y, z, count, center, radius, out_mask);
}

void solve_sym3x3_eigen_batch_soa(
    const float* c00, const float* c01, const float* c02,
    const float* c11, const float* c12, const float* c22,
    size_t count,
    float* out_l0, float* out_l1, float* out_l2,
    float* out_nx, float* out_ny, float* out_nz) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
  static const bool use_avx2_fma = can_run_avx2_tus(get_system_info().isa);
  if (use_avx2_fma) {
    solve_sym3x3_eigen_batch_soa_avx2(
        c00, c01, c02, c11, c12, c22, count,
        out_l0, out_l1, out_l2, out_nx, out_ny, out_nz);
    return;
  }
#endif
  solve_sym3x3_eigen_batch_soa_scalar(
      c00, c01, c02, c11, c12, c22, count,
      out_l0, out_l1, out_l2, out_nx, out_ny, out_nz);
}

void point_to_triangles_dist2_soa(
    float qx, float qy, float qz,
    const float* ax, const float* ay, const float* az,
    const float* abx, const float* aby, const float* abz,
    const float* acx, const float* acy, const float* acz,
    size_t count,
    float* out_dist2) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
  static const bool use_avx2_fma = can_run_avx2_tus(get_system_info().isa);
  if (use_avx2_fma) {
    point_to_triangles_dist2_soa_avx2(
        qx, qy, qz, ax, ay, az, abx, aby, abz, acx, acy, acz, count, out_dist2);
    return;
  }
#endif
  point_to_triangles_dist2_soa_scalar(
      qx, qy, qz, ax, ay, az, abx, aby, abz, acx, acy, acz, count, out_dist2);
}

void csf_verlet_step_soa(
    float* pos, float* old_pos, const float* min_limit, uint8_t* movable,
    size_t count, float damping, float gravity_dt2) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
  static const bool use_avx2_fma = can_run_avx2_tus(get_system_info().isa);
  if (use_avx2_fma) {
    csf_verlet_step_soa_avx2(pos, old_pos, min_limit, movable, count, damping, gravity_dt2);
    return;
  }
#endif
  csf_verlet_step_soa_scalar(pos, old_pos, min_limit, movable, count, damping, gravity_dt2);
}

size_t ransac_plane_inliers_soa(
    const float* x, const float* y, const float* z,
    const float* nx, const float* ny, const float* nz,
    size_t count,
    float px, float py, float pz, float d,
    float eps, float cos_normal_thresh,
    uint8_t* out_mask) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
  static const bool use_avx2_fma = can_run_avx2_tus(get_system_info().isa);
  if (use_avx2_fma) {
    return ransac_plane_inliers_soa_avx2(
        x, y, z, nx, ny, nz, count, px, py, pz, d, eps, cos_normal_thresh, out_mask);
  }
#endif
  return ransac_plane_inliers_soa_scalar(
      x, y, z, nx, ny, nz, count, px, py, pz, d, eps, cos_normal_thresh, out_mask);
}

} // namespace cnori
