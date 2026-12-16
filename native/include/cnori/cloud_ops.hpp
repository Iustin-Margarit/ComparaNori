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

/// Resolves pointer to a named scalar channel ("Intensity", "Elevation (Z)", or custom ScalarField).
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

/// Merges 2+ PointClouds while reconciling differing double[3] Global Shifts accurately.
PointCloud merge_clouds(
    const std::vector<std::shared_ptr<const PointCloud>>& clouds,
    const std::string& merged_name = "Merged_Cloud");

/// Applies a row-major 4x4 affine transform in-place using runtime-dispatched AVX2+FMA3 SIMD.
void apply_transform_to_cloud(PointCloud& cloud, const double mat4x4_row_major[16]);

} // namespace cnori
