#pragma once

#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cnori {

struct ScalarHistogramResult {
  bool valid = false;
  std::string field_name;
  float min_val = 0.0f;
  float max_val = 0.0f;
  double mean = 0.0;
  double std_dev = 0.0;
  float otsu_threshold = 0.0f; // Bimodal optimal split threshold (e.g., vegetation vs building intensity)
  uint64_t total_count = 0;
  std::vector<uint32_t> bins;
};

struct ScalarFilterResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  PointCloud inside;
  PointCloud outside;
  bool has_outside = false;
  double elapsed_ms = 0.0;
};

/// Virtual built-in scalar channels backed directly by compact LAS/LAZ PointCloud columns (0 extra RAM).
enum class BuiltinScalarKind : uint8_t {
  None = 0,
  Classification,
  GpsTime,
  ReturnNumber,
  NumberOfReturns,
  ScanAngle,
  PointSourceID,
  UserData,
};

/// Returns the float32 display/filter shift for `cloud.gps_time` (0 when times fit cleanly in f32).
double compute_gps_time_display_shift(const PointCloud& cloud) noexcept;

/// Parses a built-in LAS scalar name (canonical or snake_case/spaced alias); returns None if unknown.
BuiltinScalarKind parse_builtin_scalar_name(
    const std::string& name,
    std::string* out_canonical_name = nullptr) noexcept;

/// True when `cloud` carries the underlying column for `kind`.
bool has_builtin_scalar(const PointCloud& cloud, BuiltinScalarKind kind) noexcept;

/// Evaluates point `i` of a built-in virtual LAS scalar channel.
inline float eval_builtin_scalar(
    const PointCloud& cloud,
    BuiltinScalarKind kind,
    double gps_shift,
    size_t i) noexcept {
  switch (kind) {
    case BuiltinScalarKind::Classification:
      return static_cast<float>(cloud.classification[i]);
    case BuiltinScalarKind::GpsTime:
      return static_cast<float>(cloud.gps_time[i] - gps_shift);
    case BuiltinScalarKind::ReturnNumber:
      return static_cast<float>(cloud.las_info[i].return_number());
    case BuiltinScalarKind::NumberOfReturns:
      return static_cast<float>(cloud.las_info[i].number_of_returns());
    case BuiltinScalarKind::ScanAngle:
      return static_cast<float>(static_cast<double>(cloud.las_info[i].scan_angle) * 0.006);
    case BuiltinScalarKind::PointSourceID:
      return static_cast<float>(cloud.las_info[i].point_source_id);
    case BuiltinScalarKind::UserData:
      return static_cast<float>(cloud.las_info[i].user_data);
    case BuiltinScalarKind::None:
      return 0.0f;
  }
  return 0.0f;
}

/// Unified zero-copy view over either a direct float32 scalar column or a virtual LAS column.
struct ScalarChannelView {
  const float* direct = nullptr;
  BuiltinScalarKind builtin = BuiltinScalarKind::None;
  const PointCloud* cloud = nullptr;
  double gps_shift = 0.0;
  std::string resolved_name;

  bool valid() const noexcept {
    return direct != nullptr || (builtin != BuiltinScalarKind::None && cloud != nullptr);
  }

  float at(size_t i) const noexcept {
    if (direct) return direct[i];
    return eval_builtin_scalar(*cloud, builtin, gps_shift, i);
  }
};

/// Resolves a scalar channel ("Intensity", "Z", custom ScalarField, or built-in LAS attribute).
ScalarChannelView resolve_scalar_view(
    const PointCloud& cloud,
    const std::string& field_name,
    bool fallback_to_z = true) noexcept;

/// Appends the canonical names of non-constant built-in LAS scalar fields not already present in `out`.
void append_non_constant_builtin_scalar_names(
    const PointCloud& cloud,
    std::vector<std::string>& out);

/// Resolves pointer to a direct float32 scalar channel ("Intensity", "Elevation (Z)", or custom ScalarField).
const float* resolve_scalar_channel(
    const PointCloud& cloud,
    const std::string& field_name,
    std::string* out_resolved_name = nullptr) noexcept;

/// Computes parallel histogram + mean/stdDev + Otsu bimodal threshold for any scalar channel.
ScalarHistogramResult compute_scalar_histogram(
    const PointCloud& cloud,
    const std::string& field_name,
    uint32_t bin_count = 128);

/// Filters or splits a cloud by [min_val, max_val] on a scalar channel (multi-threaded).
ScalarFilterResult filter_cloud_by_scalar(
    const PointCloud& src,
    const std::string& field_name,
    float min_val,
    float max_val,
    bool split_outside,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Gathers the points `idx` of `src` (every attribute, scalar field and label) into `dst`, in
/// parallel. If `cancel` fires, `dst` is left partially filled and the caller must discard it.
/// `progress` (optional) advances by one unit per gathered point.
void copy_cloud_subset(
    const PointCloud& src,
    const std::vector<uint32_t>& idx,
    PointCloud& dst,
    const CancellationToken* cancel = nullptr,
    StageProgress* progress = nullptr);

/// Deep-clones a PointCloud cleanly.
PointCloud clone_cloud(const PointCloud& src, const std::string& new_name = "");

/// Merges 2+ PointClouds while reconciling differing double[3] Global Shifts accurately. Scalar
/// fields are merged by name; the points of a cloud without a given field get NaN (no value) there,
/// and an empty label if only other clouds have labels.
PointCloud merge_clouds(
    const std::vector<std::shared_ptr<const PointCloud>>& clouds,
    const std::string& merged_name = "Merged_Cloud");

/// Applies a row-major 4x4 affine transform in-place using runtime-dispatched AVX2+FMA3 SIMD.
void apply_transform_to_cloud(PointCloud& cloud, const double mat4x4_row_major[16]);

} // namespace cnori
