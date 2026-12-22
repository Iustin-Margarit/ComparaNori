#pragma once

#include "cnori/cloud_ops.hpp"
#include "cnori/octree.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cnori {

// -----------------------------------------------------------------------------
// 5.1 Fast Subsampling Suite
// -----------------------------------------------------------------------------
struct SubsampleResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  PointCloud cloud;
  double elapsed_ms = 0.0;
};

SubsampleResult subsample_random(
    const PointCloud& src,
    size_t target_count,
    uint32_t seed = 42u,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

SubsampleResult subsample_spatial(
    const PointCloud& src,
    float min_distance,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// The points of the octree nodes up to `max_level`. The octree itself only knows position, colour
/// and intensity; with `cloud`, the cloud it was built from, every attribute is copied (normals,
/// classification, LAS fields, scalar fields, labels). A `cloud` whose points are not the ones the
/// octree indexes (moved or edited since) is ignored.
SubsampleResult subsample_octree_level(
    const OctreeIndex& octree,
    uint32_t max_level,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr,
    const PointCloud* cloud = nullptr);

// -----------------------------------------------------------------------------
// 5.2 Outlier & Noise Filtering Suite (SOR, ROR, Plane/Quadric Noise, Duplicates)
// -----------------------------------------------------------------------------
struct FilterStatsResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  PointCloud inliers;
  PointCloud outliers;
  bool has_outliers = false;
  uint64_t removed_count = 0;
  double threshold_used = 0.0;
  double elapsed_ms = 0.0;
};

FilterStatsResult filter_sor(
    const PointCloud& src,
    uint32_t k_neighbors = 6,
    double n_sigma = 1.0,
    bool split_outliers = false,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

FilterStatsResult filter_ror(
    const PointCloud& src,
    float radius = 0.5f,
    uint32_t min_neighbors = 4,
    bool split_outliers = false,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

struct NoiseFilterOptions {
  bool use_knn = false;
  uint32_t k_neighbors = 12;
  float radius = 0.25f;
  bool use_quadric = false;
  bool relative_error = true; // true: mean + max_error * stdDev; false: absolute max_error
  double max_error = 1.0;
  bool remove_isolated = true; // false: keep points with < 4 neighbors (CloudCompare parity)
  bool split_outliers = false;
};

FilterStatsResult filter_noise_plane(
    const PointCloud& src,
    const NoiseFilterOptions& opts,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

FilterStatsResult remove_duplicate_points(
    const PointCloud& src,
    float min_epsilon = 1e-5f,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

// -----------------------------------------------------------------------------
// 5.3 High-Speed Normals Estimation & Orientation + Dip / Dip-Direction HSV
// -----------------------------------------------------------------------------
enum class NormalModel : uint8_t {
  Plane = 0,
  Quadric = 1,
  Triangulation = 2,
};

enum class NormalOrientMode : uint8_t {
  None = 0,
  PlusZ = 1,
  MinusZ = 2,
  PlusX = 3,
  MinusX = 4,
  PlusY = 5,
  MinusY = 6,
  SensorOrigin = 7,
  MinimumSpanningTree = 8,
};

struct NormalEstimationOptions {
  NormalModel model = NormalModel::Plane;
  bool use_knn = false;
  uint32_t k_neighbors = 16;
  float radius = 0.5f;
  NormalOrientMode orient = NormalOrientMode::MinimumSpanningTree;
  std::array<double, 3> custom_viewpoint = {0.0, 0.0, 0.0};
  bool use_custom_viewpoint = false;
  bool convert_to_dip_hsv = false; // Adds Dip/DipDir scalar fields + HSV RGB mapping
};

struct NormalEstimationResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  uint64_t oriented_count = 0;
  double elapsed_ms = 0.0;
};

NormalEstimationResult estimate_normals(
    PointCloud& cloud,
    const NormalEstimationOptions& opts,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

// -----------------------------------------------------------------------------
// 5.4 Multi-Scale Geometric Features Suite (17 CloudCompare-Parity Features)
// -----------------------------------------------------------------------------
enum GeometricFeatureFlag : uint32_t {
  GF_NeighborCount    = 1u << 0,
  GF_SurfaceDensity   = 1u << 1,
  GF_VolumeDensity    = 1u << 2,
  GF_Roughness        = 1u << 3,
  GF_MeanCurvature    = 1u << 4,
  GF_GaussianCurv     = 1u << 5,
  GF_EigenSum         = 1u << 6,
  GF_Omnivariance     = 1u << 7,
  GF_Eigenentropy     = 1u << 8,
  GF_Anisotropy       = 1u << 9,
  GF_Planarity        = 1u << 10,
  GF_Linearity        = 1u << 11,
  GF_PCA1             = 1u << 12,
  GF_PCA2             = 1u << 13,
  GF_SurfaceVariation = 1u << 14,
  GF_Sphericity       = 1u << 15,
  GF_Verticality      = 1u << 16,
  GF_All              = (1u << 17) - 1u,
};

struct GeometricFeaturesResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  std::vector<std::string> created_fields;
  double elapsed_ms = 0.0;
};

GeometricFeaturesResult compute_geometric_features(
    PointCloud& cloud,
    float radius,
    uint32_t feature_mask,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

// -----------------------------------------------------------------------------
// 5.5 Connected Components & Smooth Surface Region Growing (Leica Cyclone Parity)
// -----------------------------------------------------------------------------
struct ConnectedComponentsOptions {
  float voxel_size = 0.25f;
  uint32_t min_points = 50;
  bool auto_color = true;
  bool split_clouds = false;
  uint32_t max_split_clouds = 32;
};

struct SegmentationGroupResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  uint32_t region_count = 0;
  uint64_t assigned_points = 0;
  PointCloud labeled_cloud; // Copy with ComponentID/RegionID scalar field + optional RGB coloring
  std::vector<PointCloud> split_clouds;
  double elapsed_ms = 0.0;
};

SegmentationGroupResult extract_connected_components(
    const PointCloud& src,
    const ConnectedComponentsOptions& opts,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

struct RegionGrowOptions {
  float search_radius = 0.35f;        // Max gap between neighboring points
  float max_plane_dist = 0.08f;       // Max thickness / orthogonal distance to fitted plane
  float normal_angle_deg = 15.0f;     // Max angle tolerance between normals
  uint32_t min_points = 100;
  float max_diameter = 0.0f;          // 0 = unlimited
  int64_t seed_point_index = -1;      // >= 0 grows single surface from seed; < 0 auto-extracts all surfaces
  bool auto_color = true;
  bool split_clouds = false;
  uint32_t max_split_clouds = 32;
};

SegmentationGroupResult region_grow_smooth_surfaces(
    const PointCloud& src,
    const RegionGrowOptions& opts,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

// -----------------------------------------------------------------------------
// 5.6 Scalar Field Calculator & Smart Parameter Auto-Tuner ("Cloud DNA")
// -----------------------------------------------------------------------------
struct SfCalcResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  std::string field_name;
  float min_val = 0.0f;
  float max_val = 0.0f;
  double elapsed_ms = 0.0;
};

SfCalcResult evaluate_sf_expression(
    PointCloud& cloud,
    const std::string& expression,
    const std::string& output_field_name,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

struct CloudDnaReport {
  bool ok = false;
  bool cancelled = false;
  uint64_t point_count = 0;
  double spacing_p10 = 0.0;
  double spacing_p50 = 0.0;
  double spacing_p90 = 0.0;
  double spacing_p99 = 0.0;
  double surface_density_pts_m2 = 0.0;
  double median_roughness = 0.0;
  double bbox_diagonal = 0.0;
  bool has_bimodal_intensity = false;
  double intensity_otsu_cutoff = 0.0;

  // Ready-to-apply recommended parameters across every Phase 5 tool
  uint32_t rec_sor_k = 6;
  double rec_sor_sigma = 1.5;
  double rec_ror_radius = 0.25;
  uint32_t rec_ror_min_neighbors = 4;
  double rec_noise_radius = 0.25;
  double rec_noise_max_error = 0.05;
  double rec_subsample_min_dist = 0.05;
  double rec_normal_radius = 0.3;
  double rec_cc_voxel_size = 0.25;

  std::vector<std::string> warnings;
  double elapsed_ms = 0.0;
};

CloudDnaReport compute_cloud_dna(
    const PointCloud& cloud,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

} // namespace cnori
