#pragma once

#include "cnori/mesh.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cnori {

namespace detail {
/// Sweep-hull 2D Delaunay (exact predicates, H-15) over distinct points; returns CCW index triples.
/// Exposed for tests. Collinear input and a cancelled run return no triangles.
std::vector<uint32_t> triangulate_delaunay_2d(
    const std::vector<double>& ux,
    const std::vector<double>& uy,
    const CancellationToken* cancel = nullptr,
    StageProgress* progress = nullptr);
}  // namespace detail

// =============================================================================
// 7.5 Surface Reconstruction (2.5D Delaunay & Screened Poisson)
// =============================================================================

struct Delaunay2d5Params {
  bool use_best_fit_plane = false; // false = XY plane, true = PCA best-fit plane
  float max_edge_length = 0.0f;    // <= 0 disables edge filter
  float xy_weld_epsilon = 1e-5f;   // Deduplicate nearly identical projected points
};

struct ReconstructionResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  TriangleMesh mesh;
  size_t trimmed_triangles = 0;
  double elapsed_ms = 0.0;
};

ReconstructionResult reconstruct_delaunay_2d5(
    const PointCloud& cloud,
    const Delaunay2d5Params& params = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

struct ScreenedPoissonParams {
  int octree_depth = 6;              // 4..8 (grid resolution 2^depth per axis, default 64^3)
  float point_weight = 4.0f;         // Kazhdan-Hoppe screening weight alpha
  float samples_per_node = 1.5f;     // Density smoothing factor
  float density_trim_quantile = 0.0f;// 0.0 = keep all, e.g. 0.05 trims bottom 5% low-density triangles
  bool auto_estimate_normals = true; // Compute & orient normals if cloud lacks them
};

ReconstructionResult reconstruct_screened_poisson(
    const PointCloud& cloud,
    const ScreenedPoissonParams& params = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

// =============================================================================
// 7.6 RANSAC Primitive Shape Detection (Planes, Spheres, Cylinders, Cones, Tori)
// =============================================================================

enum class PrimitiveType {
  Plane    = 0,
  Sphere   = 1,
  Cylinder = 2,
  Cone     = 3,
  Torus    = 4,
};

struct RansacParams {
  bool detect_planes = true;
  bool detect_spheres = true;
  bool detect_cylinders = true;
  bool detect_cones = false;
  bool detect_tori = false;
  float epsilon = 0.05f;             // Max point-to-primitive distance
  float bitmap_epsilon = 0.25f;      // 2D parametric bitmap cell size for connected-component filtering
  float normal_threshold_deg = 25.0f;// Max angle between point normal and primitive normal
  size_t min_support_points = 500;   // Min inliers required to accept a primitive
  float overlooking_probability = 0.01f;
  size_t max_primitives = 20;
  bool spawn_primitive_meshes = true;
  bool split_point_subsets = false;
  uint32_t seed = 42u;
};

struct DetectedPrimitive {
  PrimitiveType type = PrimitiveType::Plane;
  std::string name;
  size_t inlier_count = 0;
  float rms_error = 0.0f;
  std::array<double, 3> center = {0.0, 0.0, 0.0}; // Local center / apex / point on plane
  std::array<double, 3> axis = {0.0, 0.0, 1.0};   // Unit normal (plane) or symmetry axis
  double radius = 0.0;       // Sphere radius, cylinder radius, or torus major radius
  double minor_radius = 0.0; // Torus minor radius
  double half_angle_deg = 0.0; // Cone half-apex angle (degrees)
  double extent_min = 0.0;   // Axial / plane extent
  double extent_max = 0.0;
  std::array<uint8_t, 3> color = {200, 200, 200};
};

struct RansacResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  std::vector<DetectedPrimitive> primitives;
  PointCloud labeled_cloud; // Original cloud with PrimitiveID & PrimitiveDist SFs + color coding
  std::vector<TriangleMesh> primitive_meshes;
  std::vector<PointCloud> subset_clouds;
  size_t assigned_points = 0;
  size_t unassigned_points = 0;
  double elapsed_ms = 0.0;
};

RansacResult detect_ransac_primitives(
    const PointCloud& cloud,
    const RansacParams& params = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

// =============================================================================
// 7.7 2D/3D Facets, Virtual Broom & Label Connected Surfaces
// =============================================================================

struct FacetsParams {
  float max_distance = 0.05f;   // Max RMS / point-to-plane error per facet
  float max_angle_deg = 20.0f;  // Max normal angle between merged coplanar patches
  size_t min_points = 50;       // Min points per facet
  float max_edge_length = 2.0f; // Max spatial cell size for initial KD subdivision
  bool generate_mesh = true;
  std::string unit = "m";       ///< BL-134: length unit named in the CSV header; nothing is converted
};

struct FacetInfo {
  uint32_t id = 0;
  size_t point_count = 0;
  std::array<double, 3> centroid = {0.0, 0.0, 0.0};
  std::array<double, 3> normal = {0.0, 0.0, 1.0}; // Oriented upward (nz >= 0)
  double dip_deg = 0.0;           // 0..90 degrees from horizontal
  double dip_dir_deg = 0.0;       // 0..360 degrees clockwise from +Y (North)
  double area = 0.0;              // Convex hull 2D polygon area (m^2)
  float rms = 0.0f;
  std::array<uint8_t, 3> color = {180, 200, 240};
};

struct FacetsResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  std::vector<FacetInfo> facets;
  PointCloud labeled_cloud; // With FacetID, Dip, DipDir scalar fields
  bool has_mesh = false;
  TriangleMesh facets_mesh; // Combined colored 3D polygon facets mesh
  std::string csv_report;
  double elapsed_ms = 0.0;
};

FacetsResult extract_facets(
    const PointCloud& cloud,
    const FacetsParams& params = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

struct VirtualBroomParams {
  // Optional 3D sweep path (local coords); if < 2 points, auto-sweeps along principal XY axis
  std::vector<std::array<float, 3>> path_points;
  float broom_width = 5.0f;       // Half-width of broom corridor perpendicular to sweep path
  float step_length = 2.0f;       // Longitudinal broom window length
  float above_thickness = 0.15f;  // Keep points up to +above_thickness above fitted surface
  float below_thickness = 0.15f;  // Keep points down to -below_thickness below fitted surface
  bool auto_axis_x = true;        // Used when path_points is empty (true=sweep X, false=sweep Y)
};

struct VirtualBroomResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  PointCloud clean_cloud;
  PointCloud removed_cloud;
  size_t clean_count = 0;
  size_t removed_count = 0;
  size_t windows_swept = 0;
  double elapsed_ms = 0.0;
};

VirtualBroomResult run_virtual_broom(
    const PointCloud& cloud,
    const VirtualBroomParams& params = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

struct LabelConnectedSurfacesParams {
  float max_gap = 0.2f;              // Search radius between adjacent points
  float max_normal_angle_deg = 25.0f;// Normal angle threshold
  float max_color_diff = 0.0f;       // <= 0 disables color check; else max Euclidean RGB diff (0..441)
  size_t min_points = 50;
  bool auto_color = true;
  bool split_clouds = false;
  size_t max_split_clouds = 20;
};

struct SurfaceLabelInfo {
  uint32_t id = 0;
  size_t point_count = 0;
  std::array<double, 3> centroid = {0.0, 0.0, 0.0};
  std::array<double, 3> mean_normal = {0.0, 0.0, 1.0};
  std::array<uint8_t, 3> color = {180, 220, 255};
};

struct LabelConnectedSurfacesResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  std::vector<SurfaceLabelInfo> surfaces;
  PointCloud labeled_cloud; // With SurfaceID scalar field
  std::vector<PointCloud> split_clouds;
  size_t assigned_points = 0;
  double elapsed_ms = 0.0;
};

LabelConnectedSurfacesResult label_connected_surfaces(
    const PointCloud& cloud,
    const LabelConnectedSurfacesParams& params = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

} // namespace cnori
