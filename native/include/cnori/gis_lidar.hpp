#pragma once

#include "cnori/geospatial_io.hpp"
#include "cnori/mesh.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cnori {

// =============================================================================
// 7.2 CSF (Cloth Simulation Filter) Ground / Off-Ground Classification
// =============================================================================

enum class CsfScenePreset {
  SteepSlope = 0, // rigidness=1, slope_smooth=true
  Relief     = 1, // rigidness=2, slope_smooth=true
  Flat       = 2, // rigidness=3, slope_smooth=false
};

struct CsfParams {
  CsfScenePreset preset = CsfScenePreset::Relief;
  float cloth_resolution = 0.5f;   // Grid spacing (m)
  int rigidness = 0;               // 0 = derive from preset (1=steep, 2=relief, 3=flat)
  float time_step = 0.65f;         // Verlet integration step
  int max_iterations = 500;
  float class_threshold = 0.5f;    // Distance from cloth to classify as Ground (m)
  bool slope_smooth = true;        // Post-process steep slope ridges
  bool override_slope_smooth = false;
  bool generate_cloth_mesh = false;
};

struct CsfResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  PointCloud ground_cloud;
  PointCloud off_ground_cloud;
  bool has_cloth_mesh = false;
  TriangleMesh cloth_mesh;
  size_t ground_count = 0;
  size_t off_ground_count = 0;
  uint32_t cloth_cols = 0;
  uint32_t cloth_rows = 0;
  int iterations_run = 0;
  double elapsed_ms = 0.0;
};

CsfResult run_csf(
    const PointCloud& cloud,
    const CsfParams& params = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

// =============================================================================
// 7.3 2.5D Rasterize / DEM / Hillshade / Marching Squares Contours / GeoTIFF
// =============================================================================

enum class RasterStat {
  Min    = 0,
  Max    = 1,
  Mean   = 2,
  Median = 3,
  StdDev = 4,
};

enum class EmptyCellFill {
  LeaveEmpty        = 0,
  MinHeight         = 1,
  MaxHeight         = 2,
  LinearInterpolate = 3,
  KrigingIDW        = 4,
};

struct RasterizeParams {
  float grid_step = 0.5f;
  int projection_axis = 2; // 0=X, 1=Y, 2=Z (default Z elevation DEM)
  RasterStat height_stat = RasterStat::Mean;
  EmptyCellFill empty_fill = EmptyCellFill::LinearInterpolate;
  std::string scalar_field_name; // Optional scalar field to rasterize alongside height
  bool generate_cloud = true;
  bool generate_mesh = false;
  bool generate_hillshade = true;
  float hillshade_azimuth_deg = 315.0f;
  float hillshade_altitude_deg = 45.0f;
  double contour_interval = 0.0; // > 0 extracts Marching Squares contours automatically
  double contour_start = std::numeric_limits<double>::quiet_NaN();  // absolute (H-32: double, a UTM value needs it)
};

struct RasterGrid {
  uint32_t width = 0;
  uint32_t height = 0;
  float grid_step = 0.5f;
  double origin_x = 0.0; // Global X of col=0 cell left edge
  double origin_y = 0.0; // Global Y of row=0 cell bottom edge
  std::array<double, 3> global_shift = {0.0, 0.0, 0.0};
  std::string crs_wkt;
  float nodata_value = -9999.0f;
  /// H-32: `heights` are local float32; the absolute height of a cell is `heights[i] + height_shift`
  /// in double. It is the global shift of the projection axis (0 for a grid of differences).
  int projection_axis = 2;  ///< 0 = X, 1 = Y, 2 = Z: the world axis `heights` measure
  double height_shift = 0.0;

  // Row-major: index = row * width + col (row 0 = south/min_y, row height-1 = north/max_y)
  std::vector<float> heights;
  std::vector<float> stddevs;
  std::vector<uint32_t> counts;
  std::vector<float> scalar_values;
  std::vector<uint8_t> hillshade_rgba; // width * height * 4 (row 0 = top/north for display!)

  float min_height = 0.0f;
  float max_height = 0.0f;
  size_t valid_cells = 0;
};

struct RasterizeResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  RasterGrid grid;
  bool has_cloud = false;
  PointCloud raster_cloud;
  bool has_mesh = false;
  TriangleMesh raster_mesh;
  std::vector<Polyline3D> contours;
  uint64_t contour_levels_skipped = 0;  ///< BL-033: heights above the level limit, not drawn
  double elapsed_ms = 0.0;
};

RasterizeResult rasterize_cloud(
    const PointCloud& cloud,
    const RasterizeParams& params = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Extracts Marching Squares contour polylines from a RasterGrid in double global coordinates.
/// A cancel returns an empty vector; callers must check the token before using the result.
/// Levels are round absolute heights (multiples of `interval`, or `start_elevation + k * interval`).
/// At most `kMaxContourLevels` heights inside the grid's range are drawn, from the lowest up;
/// `levels_skipped` receives how many were left out (BL-033), so a caller can say so.
inline constexpr int kMaxContourLevels = 500;
std::vector<Polyline3D> extract_contours(
    const RasterGrid& grid,
    double interval,
    double start_elevation = std::numeric_limits<double>::quiet_NaN(),
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr,
    uint64_t* levels_skipped = nullptr);

/// Writes an uncompressed DEM GeoTIFF of absolute heights (`heights + height_shift`) with OGC GeoKeys &
/// CRS: Float32 when every height is within `kFloat32ExactHeight`, else Float64 (H-32). Or an RGB
/// hillshade GeoTIFF.
bool save_geotiff(
    const RasterGrid& grid,
    const std::string& path,
    bool export_hillshade_rgb = false,
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

struct GeoTiffInfo {
  bool ok = false;
  std::string error;
  uint32_t width = 0;
  uint32_t height = 0;
  uint16_t bits_per_sample = 0;
  uint16_t samples_per_pixel = 0;
  uint16_t sample_format = 0;
  double pixel_scale_x = 0.0;
  double pixel_scale_y = 0.0;
  double tiepoint_x = 0.0;
  double tiepoint_y = 0.0;
  uint16_t projected_epsg = 0;
  std::string geo_ascii_params;
  std::string nodata_str;
  std::vector<float> float_pixels; // populated for 1-band float32 GeoTIFFs
  std::vector<double> double_pixels; // populated for 1-band float64 GeoTIFFs (H-32: large absolute heights)
};

/// H-32: absolute heights up to this magnitude are exact to <= 1 mm in float32 (any terrain
/// elevation). Beyond it a DEM stays local (scalar field) or is written as Float64 (GeoTIFF).
constexpr double kFloat32ExactHeight = 16384.0;

/// Reads and validates GeoTIFF tags, CRS keys, and float32 elevation raster.
GeoTiffInfo read_geotiff_info(const std::string& path);

// =============================================================================
// 7.4 2.5D Volume Calculation (Cut / Fill / Net)
// =============================================================================

struct Volume2d5Params {
  float grid_step = 0.5f;
  RasterStat ground_stat = RasterStat::Mean;
  RasterStat ceil_stat = RasterStat::Mean;
  EmptyCellFill empty_fill = EmptyCellFill::LeaveEmpty; // 11.0d: match CloudCompare default (avoid phantom cut/fill in empty border cells)
  bool use_constant_plane = false;
  double constant_plane_z = 0.0; // Global Z when use_constant_plane=true
  bool generate_diff_cloud = true;
  bool generate_diff_mesh = false;
  std::string unit = "m";  ///< BL-134: what the report calls the data's length unit; nothing is converted
};

struct Volume2d5Result {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  double cut_volume = 0.0;   // Positive magnitude of material removed (ceil < ground)
  double fill_volume = 0.0;  // Positive magnitude of material added (ceil > ground)
  double net_volume = 0.0;   // fill_volume - cut_volume
  double matched_area = 0.0; // m^2 of valid overlapping cells
  uint32_t grid_width = 0;
  uint32_t grid_height = 0;
  size_t valid_cells = 0;
  double min_diff = 0.0;
  double max_diff = 0.0;
  double mean_diff = 0.0;
  std::string report;
  RasterGrid diff_grid;
  bool has_diff_cloud = false;
  PointCloud diff_cloud;
  bool has_diff_mesh = false;
  TriangleMesh diff_mesh;
  double elapsed_ms = 0.0;
};

Volume2d5Result compute_volume_2d5(
    const PointCloud* ground_cloud,
    const PointCloud& ceil_cloud,
    const Volume2d5Params& params = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

} // namespace cnori
