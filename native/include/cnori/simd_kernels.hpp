#pragma once

#include "cnori/point_cloud.hpp"
#include "cnori/system_info.hpp"

#include <cstddef>
#include <cstdint>

namespace cnori {

// -----------------------------------------------------------------------------
// Scalar Reference Kernels (compiled at portable x86-64 SSE2 baseline)
// -----------------------------------------------------------------------------
AABB3f compute_bounds_soa_scalar(const float* x, const float* y, const float* z, size_t count) noexcept;

void transform_points_soa_scalar(
    float* x, float* y, float* z, size_t count, const float mat4x4_row_major[16]) noexcept;

void morton3d_encode_scalar(
    const float* x, const float* y, const float* z, size_t count,
    const AABB3f& bounds, uint64_t* out_codes) noexcept;

void quantize_pack_gpu_scalar(
    const float* x, const float* y, const float* z,
    const uint8_t* r, const uint8_t* g, const uint8_t* b,
    const float* scalar, size_t count,
    const float origin[3], GpuPoint20* out) noexcept;

void classify_clip_box_soa_scalar(
    const float* x, const float* y, const float* z, size_t count,
    const float inv_box_mat4x4_row_major[16], const float half_extents[3],
    uint8_t* out_mask) noexcept;

void classify_screen_polygon_soa_scalar(
    const float* x, const float* y, const float* z, size_t count,
    const float mvp_col_major[16],
    const float* poly_ndc_x, const float* poly_ndc_y, size_t poly_count,
    bool depth_zero_to_one,
    uint8_t* out_mask) noexcept;

void classify_sphere_brush_soa_scalar(
    const float* x, const float* y, const float* z, size_t count,
    const float center[3], float radius,
    uint8_t* out_mask) noexcept;

/// Batched 3x3 symmetric eigensolver (outputs sorted eigenvalues l0 <= l1 <= l2 and unit normal for l0).
void solve_sym3x3_eigen_batch_soa_scalar(
    const float* c00, const float* c01, const float* c02,
    const float* c11, const float* c12, const float* c22,
    size_t count,
    float* out_l0, float* out_l1, float* out_l2,
    float* out_nx, float* out_ny, float* out_nz) noexcept;

/// Batched point-to-triangles exact squared distance (SoA triangle vertices A, edge AB, edge AC).
void point_to_triangles_dist2_soa_scalar(
    float qx, float qy, float qz,
    const float* ax, const float* ay, const float* az,
    const float* abx, const float* aby, const float* abz,
    const float* acx, const float* acy, const float* acz,
    size_t count,
    float* out_dist2) noexcept;

/// Phase 7: CSF Verlet cloth particle integration + terrain collision clamp (scalar reference).
void csf_verlet_step_soa_scalar(
    float* pos, float* old_pos, const float* min_limit, uint8_t* movable,
    size_t count, float damping, float gravity_dt2) noexcept;

/// Phase 7: RANSAC plane distance + optional normal dot-product inlier counter/classifier (scalar reference).
size_t ransac_plane_inliers_soa_scalar(
    const float* x, const float* y, const float* z,
    const float* nx, const float* ny, const float* nz,
    size_t count,
    float px, float py, float pz, float d,
    float eps, float cos_normal_thresh,
    uint8_t* out_mask) noexcept;

// -----------------------------------------------------------------------------
// AVX2 + FMA3 + BMI2 Kernels (compiled in separate TU with /arch:AVX2 or -mavx2 -mfma -mbmi2)
// -----------------------------------------------------------------------------
#if defined(_M_X64) || defined(__x86_64__)
AABB3f compute_bounds_soa_avx2(const float* x, const float* y, const float* z, size_t count) noexcept;

void transform_points_soa_avx2(
    float* x, float* y, float* z, size_t count, const float mat4x4_row_major[16]) noexcept;

/// H-24: AVX2 "magic bits" interleave (no BMI2). Bit-identical to morton3d_encode_scalar.
void morton3d_encode_avx2(
    const float* x, const float* y, const float* z, size_t count,
    const AABB3f& bounds, uint64_t* out_codes) noexcept;

/// AVX2 quantization + BMI2 PDEP interleave. Only dispatched where PDEP is fast (`isa.fast_pdep`).
void morton3d_encode_avx2_bmi2(
    const float* x, const float* y, const float* z, size_t count,
    const AABB3f& bounds, uint64_t* out_codes) noexcept;

void quantize_pack_gpu_avx2(
    const float* x, const float* y, const float* z,
    const uint8_t* r, const uint8_t* g, const uint8_t* b,
    const float* scalar, size_t count,
    const float origin[3], GpuPoint20* out) noexcept;

void classify_clip_box_soa_avx2(
    const float* x, const float* y, const float* z, size_t count,
    const float inv_box_mat4x4_row_major[16], const float half_extents[3],
    uint8_t* out_mask) noexcept;

void classify_screen_polygon_soa_avx2(
    const float* x, const float* y, const float* z, size_t count,
    const float mvp_col_major[16],
    const float* poly_ndc_x, const float* poly_ndc_y, size_t poly_count,
    bool depth_zero_to_one,
    uint8_t* out_mask) noexcept;

void classify_sphere_brush_soa_avx2(
    const float* x, const float* y, const float* z, size_t count,
    const float center[3], float radius,
    uint8_t* out_mask) noexcept;

void solve_sym3x3_eigen_batch_soa_avx2(
    const float* c00, const float* c01, const float* c02,
    const float* c11, const float* c12, const float* c22,
    size_t count,
    float* out_l0, float* out_l1, float* out_l2,
    float* out_nx, float* out_ny, float* out_nz) noexcept;

void point_to_triangles_dist2_soa_avx2(
    float qx, float qy, float qz,
    const float* ax, const float* ay, const float* az,
    const float* abx, const float* aby, const float* abz,
    const float* acx, const float* acy, const float* acz,
    size_t count,
    float* out_dist2) noexcept;

void csf_verlet_step_soa_avx2(
    float* pos, float* old_pos, const float* min_limit, uint8_t* movable,
    size_t count, float damping, float gravity_dt2) noexcept;

size_t ransac_plane_inliers_soa_avx2(
    const float* x, const float* y, const float* z,
    const float* nx, const float* ny, const float* nz,
    size_t count,
    float px, float py, float pz, float d,
    float eps, float cos_normal_thresh,
    uint8_t* out_mask) noexcept;
#endif

// -----------------------------------------------------------------------------
// Runtime CPUID-Dispatched Optimal Entry Points
// -----------------------------------------------------------------------------
AABB3f compute_bounds_soa(const float* x, const float* y, const float* z, size_t count) noexcept;

void transform_points_soa(
    float* x, float* y, float* z, size_t count, const float mat4x4_row_major[16]) noexcept;

void morton3d_encode(
    const float* x, const float* y, const float* z, size_t count,
    const AABB3f& bounds, uint64_t* out_codes) noexcept;

/// H-24: which Morton kernel a CPU gets. PDEP only where it is hardware (`isa.fast_pdep`);
/// AVX2 magic bits elsewhere (AMD Zen 1/Zen 2 microcode PDEP); scalar without AVX2.
enum class MortonKernel : uint32_t { Scalar = 0, Avx2MagicBits = 1, Avx2Pdep = 2 };
MortonKernel select_morton_kernel(const IsaFlags& isa) noexcept;
MortonKernel active_morton_kernel() noexcept;
const char* morton_kernel_name(MortonKernel kernel) noexcept;

void quantize_pack_gpu(
    const float* x, const float* y, const float* z,
    const uint8_t* r, const uint8_t* g, const uint8_t* b,
    const float* scalar, size_t count,
    const float origin[3], GpuPoint20* out) noexcept;

void classify_clip_box_soa(
    const float* x, const float* y, const float* z, size_t count,
    const float inv_box_mat4x4_row_major[16], const float half_extents[3],
    uint8_t* out_mask) noexcept;

void classify_screen_polygon_soa(
    const float* x, const float* y, const float* z, size_t count,
    const float mvp_col_major[16],
    const float* poly_ndc_x, const float* poly_ndc_y, size_t poly_count,
    bool depth_zero_to_one,
    uint8_t* out_mask) noexcept;

void classify_sphere_brush_soa(
    const float* x, const float* y, const float* z, size_t count,
    const float center[3], float radius,
    uint8_t* out_mask) noexcept;

void solve_sym3x3_eigen_batch_soa(
    const float* c00, const float* c01, const float* c02,
    const float* c11, const float* c12, const float* c22,
    size_t count,
    float* out_l0, float* out_l1, float* out_l2,
    float* out_nx, float* out_ny, float* out_nz) noexcept;

void point_to_triangles_dist2_soa(
    float qx, float qy, float qz,
    const float* ax, const float* ay, const float* az,
    const float* abx, const float* aby, const float* abz,
    const float* acx, const float* acy, const float* acz,
    size_t count,
    float* out_dist2) noexcept;

void csf_verlet_step_soa(
    float* pos, float* old_pos, const float* min_limit, uint8_t* movable,
    size_t count, float damping, float gravity_dt2) noexcept;

size_t ransac_plane_inliers_soa(
    const float* x, const float* y, const float* z,
    const float* nx, const float* ny, const float* nz,
    size_t count,
    float px, float py, float pz, float d,
    float eps, float cos_normal_thresh,
    uint8_t* out_mask) noexcept;

} // namespace cnori
