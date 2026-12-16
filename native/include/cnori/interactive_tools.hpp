#pragma once

#include "cnori/cloud_ops.hpp"
#include "cnori/octree.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cnori {

struct OrientedClipBox {
  // Row-major 4x4 transform mapping world coordinates -> box-local coordinates
  std::array<double, 16> inv_matrix_row_major = {
      1.0, 0.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0,
      0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, 0.0, 1.0};
  std::array<double, 3> half_extents = {1.0, 1.0, 1.0};
  bool invert = false;
};

struct RayPickRequest {
  std::array<double, 3> ray_origin = {0.0, 0.0, 0.0};
  std::array<double, 3> ray_dir = {0.0, 0.0, -1.0};
  // Perspective cone angular tolerance (tan of half-angle)
  double cone_tan_half_angle = 0.012;
  // Orthographic cylinder pick radius (> 0 switches from cone to fixed cylinder radius)
  double ortho_radius = 0.0;
  double min_t = 0.0;
  double max_t = 1e30;
  // Optional GPU depth-buffer assist ray distance (> 0 biases tie-break toward foreground surface)
  double hint_depth_t = -1.0;
  // Cloud's row-major 4x4 model matrix in scene space
  std::array<double, 16> model_matrix_row_major = {
      1.0, 0.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0,
      0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, 0.0, 1.0};
  bool use_clip_box = false;
  OrientedClipBox clip_box;
  // BL-074: absolute position of the scene frame's origin (double). The model matrix maps the
  // cloud's local coordinates into that frame, so global = world + world_origin. Unset: the model
  // matrix maps into the cloud's own shifted frame, and global = world + the octree's shift.
  std::optional<std::array<double, 3>> world_origin;
};

struct RayPickHit {
  bool hit = false;
  uint32_t node_id = 0;
  uint32_t point_index = 0;
  bool has_cloud_attributes = false;
  std::array<float, 3> local_xyz = {0.0f, 0.0f, 0.0f};
  std::array<double, 3> world_xyz = {0.0, 0.0, 0.0};
  std::array<double, 3> global_xyz = {0.0, 0.0, 0.0};
  std::array<uint8_t, 3> rgb = {255, 255, 255};
  bool has_rgb = false;
  std::array<float, 3> normal = {0.0f, 0.0f, 1.0f};
  bool has_normal = false;
  float scalar = 0.0f;
  float intensity = 0.0f;
  bool has_intensity = false;
  uint8_t classification = 0;
  bool has_classification = false;
  std::string label;
  std::vector<std::pair<std::string, float>> scalar_fields;
  double ray_t = 0.0;
  double perp_distance = 0.0;
  double elapsed_ms = 0.0;
  uint32_t visited_nodes = 0;
};

struct ElevationProfileBin {
  double distance = 0.0;
  double min_z = 0.0;
  double mean_z = 0.0;
  double max_z = 0.0;
  double world_x = 0.0;
  double world_y = 0.0;
  uint32_t count = 0;
};

struct ElevationProfileResult {
  bool ok = false;
  double total_length = 0.0;
  double min_z = 0.0;
  double max_z = 0.0;
  double global_z_shift = 0.0;
  uint64_t total_samples = 0;
  std::vector<ElevationProfileBin> bins;
  double elapsed_ms = 0.0;
};

struct RepeatSliceOptions {
  std::array<double, 3> origin = {0.0, 0.0, 0.0};
  std::array<double, 3> axis = {0.0, 0.0, 1.0};
  double start_offset = -5.0;
  double end_offset = 5.0;
  double step = 1.0;
  double thickness = 0.25;
  bool extract_contours = true;
  bool use_clip_box = false;
  OrientedClipBox clip_box;
};

struct SliceContour {
  double axis_offset = 0.0;
  uint64_t point_count = 0;
  std::vector<std::array<double, 3>> world_points;
};

struct RepeatSliceResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  std::vector<PointCloud> slices;
  std::vector<SliceContour> contours;
  double elapsed_ms = 0.0;
};

enum class SegmentMode : uint8_t {
  KeepInside = 0,
  KeepOutside = 1,
  SplitBoth = 2,
};

struct SphereBrushStroke {
  std::array<double, 3> center_world = {0.0, 0.0, 0.0};
  double radius = 1.0;
  bool erase = false;
};

struct SegmentCloudResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  PointCloud inside;
  PointCloud outside;
  bool has_inside = false;
  bool has_outside = false;
  uint64_t selected_count = 0;
  uint64_t total_count = 0;
  std::vector<uint8_t> packed_bitmask; // 1 bit per point (ceil(N/8) bytes)
  double elapsed_ms = 0.0;
};

/// Hierarchical ray-cone / ray-cylinder point picking on an out-of-core OctreeIndex.
/// Optionally enriches the hit with full SoA PointCloud attributes (normal, intensity, labels, all SFs).
RayPickHit pick_point_octree(
    const OctreeIndex& octree,
    const PointCloud* optional_cloud,
    const RayPickRequest& req);

/// Samples a 2D elevation profile along a 3D world-space polyline using octree spatial pruning.
/// `world_origin` (BL-074): absolute origin of the world frame, so `global_z_shift` is its z;
/// unset, the world frame is the cloud's own shifted frame and `global_z_shift` the octree's.
ElevationProfileResult sample_elevation_profile(
    const OctreeIndex& octree,
    const std::array<double, 16>& model_matrix_row_major,
    const std::vector<std::array<double, 3>>& polyline_world,
    double corridor_width,
    uint32_t num_bins = 128,
    const std::optional<std::array<double, 3>>& world_origin = std::nullopt);

/// Clips or splits a PointCloud against an oriented 3D clipping box using parallel AVX2+FMA3 SIMD.
ScalarFilterResult clip_cloud_by_box(
    const PointCloud& src,
    const OrientedClipBox& box,
    const std::array<double, 16>& cloud_model_row_major,
    bool split_outside,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Extracts evenly spaced cross-section slices along an arbitrary axis + optional 2D convex contours.
RepeatSliceResult repeat_slice_cloud(
    const PointCloud& src,
    const RepeatSliceOptions& opts,
    const std::array<double, 16>& cloud_model_row_major,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Segments a PointCloud via 2D screen-space Polygon / Rectangle / Lasso using parallel AVX2+FMA3 SIMD.
SegmentCloudResult segment_cloud_polygon(
    const PointCloud& src,
    const std::array<double, 16>& vp_col_major,
    const std::array<double, 16>& cloud_model_row_major,
    const std::vector<float>& poly_ndc_x,
    const std::vector<float>& poly_ndc_y,
    bool depth_zero_to_one,
    SegmentMode mode,
    const OrientedClipBox* optional_clip_box = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Segments a PointCloud via 3D Sphere Brush strokes (Add / Erase) using parallel AVX2+FMA3 SIMD.
SegmentCloudResult segment_cloud_brush(
    const PointCloud& src,
    const std::vector<SphereBrushStroke>& strokes,
    const std::array<double, 16>& cloud_model_row_major,
    SegmentMode mode,
    const OrientedClipBox* optional_clip_box = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

} // namespace cnori
