#pragma once

#include "cnori/mesh.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cnori {

enum class RotationLock : uint8_t {
  Free = 0,
  OnlyX = 1,
  OnlyY = 2,
  OnlyZ = 3,
  None = 4,
};

struct AlignConstraints {
  bool adjust_scale = false;
  RotationLock rotation_lock = RotationLock::Free;
  bool translate_x = true;
  bool translate_y = true;
  bool translate_z = true;
};

struct PointPairInput {
  std::string label;
  std::array<double, 3> ref_pt = {0.0, 0.0, 0.0};
  std::array<double, 3> aligned_pt = {0.0, 0.0, 0.0};
  bool enabled = true;
};

struct PointPairResidual {
  std::string label;
  std::array<double, 3> ref_pt = {0.0, 0.0, 0.0};
  std::array<double, 3> aligned_pt = {0.0, 0.0, 0.0};
  std::array<double, 3> transformed_pt = {0.0, 0.0, 0.0};
  double dx = 0.0;
  double dy = 0.0;
  double dz = 0.0;
  double horz_err = 0.0;
  double vert_err = 0.0;
  double err_3d = 0.0;
  bool enabled = true;
};

struct PointPairAlignResult {
  bool ok = false;
  std::string error;
  std::array<double, 16> transform = {
      1.0, 0.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0,
      0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, 0.0, 1.0};
  double scale = 1.0;
  double rms = 0.0;
  uint32_t pair_count = 0;
  std::vector<PointPairResidual> residuals;
  std::string report;
  double elapsed_ms = 0.0;
};

/// Exact Horn quaternion / Umeyama / axis-locked rigid+scale registration from 3D point pairs.
PointPairAlignResult align_point_pairs(
    const std::vector<PointPairInput>& pairs,
    const AlignConstraints& constraints = {});

/// 1-Click Auto-Match by Target Label (`TargetID`) between two labeled control-point clouds
/// (e.g. `sw1-pc.txt` vs `sw2-pc.txt`), computing exact double-precision global transform.
PointPairAlignResult align_by_target_labels(
    const PointCloud& ref_targets,
    const PointCloud& aligned_targets,
    const AlignConstraints& constraints = {});

/// Applies a row-major 4x4 transformation matrix to a point cloud in double precision,
/// preserving or updating its double[3] Global Shift cleanly.
void apply_global_transform_to_cloud(
    PointCloud& cloud,
    const std::array<double, 16>& mat4,
    bool apply_to_global = true);

/// Applies a row-major 4x4 transformation matrix to a triangle mesh in double precision.
void apply_global_transform_to_mesh(
    TriangleMesh& mesh,
    const std::array<double, 16>& mat4,
    bool apply_to_global = true);

/// BL-086: where the scene shows an entity that was moved without changing its data (gizmo,
/// scene-node transform): a row-major 4x4 that acts on its local coordinates, so the absolute
/// position is transform * local + global_shift. Empty = shown where its data is.
using EntityTransform = std::optional<std::array<double, 16>>;

/// The matrix in absolute coordinates that shows an entity's data at its place in the scene and then
/// moves it by `then`: then * T(shift) * entity * T(-shift).
std::array<double, 16> shown_global_matrix(
    const EntityTransform& entity,
    const std::array<double, 3>& global_shift,
    const std::array<double, 16>& then = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});

/// `src` with its points where the scene shows them (absolute = local + shift again). Operations on
/// two or more entities run on this private version; without a transform it is `src` itself, so the
/// caches that belong to that version keep working.
std::shared_ptr<const PointCloud> placed_as_shown(std::shared_ptr<const PointCloud> src, const EntityTransform& entity);

/// BL-124: a copy of `src` moved by the absolute matrix `mat4` from where the scene shows it, so the
/// entity transform is in the vertices.
TriangleMesh moved_mesh(const TriangleMesh& src, const EntityTransform& entity, const std::array<double, 16>& mat4);

// -----------------------------------------------------------------------------
// 6.3 High-Speed ICP Fine Registration
// -----------------------------------------------------------------------------
enum class IcpMode : uint8_t {
  PointToPoint = 0,
  PointToPlane = 1,
};

enum class RobustKernel : uint8_t {
  None = 0,
  Huber = 1,
  Tukey = 2,
};

struct IcpOptions {
  IcpMode mode = IcpMode::PointToPoint;
  uint32_t max_iterations = 50;
  double rms_diff_threshold = 1e-6;
  uint32_t sample_limit = 50000;
  double overlap_ratio = 1.0;        // (0.05..1.0], trimmed ICP keeps closest overlap fraction
  double max_corr_distance = 0.0;    // 0 = disabled
  RobustKernel robust_kernel = RobustKernel::None;
  double robust_k = 2.5;             // M-estimator tuning multiplier on MAD sigma
  AlignConstraints constraints{};
  uint32_t random_seed = 42u;
};

struct IcpResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  std::array<double, 16> transform = {
      1.0, 0.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0,
      0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, 0.0, 1.0};
  double scale = 1.0;
  double final_rms = 0.0;
  uint32_t iterations = 0;
  uint32_t matched_count = 0;
  std::vector<double> rms_history;
  double elapsed_ms = 0.0;
};

/// Multi-threaded Point-to-Point / Point-to-Plane ICP with trimmed overlap & Huber/Tukey weights.
/// Returns the 4x4 global-coordinate transform aligning `aligned` onto `reference`.
IcpResult run_icp(
    const PointCloud& reference,
    const PointCloud& aligned,
    const IcpOptions& opts = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

} // namespace cnori
