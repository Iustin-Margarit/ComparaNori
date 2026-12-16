#pragma once

#include "cnori/thread_pool.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cnori {

/// 3D polyline / contour entity in double-precision global coordinates.
struct Polyline3D {
  std::string name;
  std::string layer = "CONTOURS";
  double elevation = 0.0;
  bool closed = false;
  std::array<uint8_t, 3> color = {255, 200, 64};
  std::vector<std::array<double, 3>> points;
};

struct VectorLoadResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  std::string crs_wkt;
  std::vector<Polyline3D> polylines;
  double elapsed_ms = 0.0;
};

/// Loads 3D polylines / contours from AutoCAD DXF (POLYLINE/VERTEX, LWPOLYLINE, LINE).
VectorLoadResult load_dxf_polylines(
    const std::string& path,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Saves 3D polylines / contours to AutoCAD DXF (R12/R2000 compatible POLYLINE/VERTEX entities).
bool save_dxf_polylines(
    const std::vector<Polyline3D>& polylines,
    const std::string& path,
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Loads 2D/3D polylines from an ESRI Shapefile (.shp + optional .dbf + optional .prj).
VectorLoadResult load_shapefile_polylines(
    const std::string& path,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Saves 3D polylines to an ESRI Shapefile set (.shp PolyLineZ + .shx + .dbf + optional .prj WKT).
bool save_shapefile_polylines(
    const std::vector<Polyline3D>& polylines,
    const std::string& path,
    const std::string& crs_wkt = "",
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Saves 3D polylines / contours to CSV (polyline_id, layer, elevation, closed, x, y, z).
bool save_polylines_csv(
    const std::vector<Polyline3D>& polylines,
    const std::string& path,
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// H-34: polylines as GPU line geometry for the viewport. Positions are local float32
/// (absolute - `global_shift`), 10 floats per vertex like mesh buffers: position, normal (0, 0, 1),
/// colour (0..1), scalar (local z). `line_indices` is a line list: one pair per segment, plus the
/// closing segment of a closed polyline. A non-finite vertex is dropped and breaks its polyline.
struct PolylineGpuBuffers {
  bool ok = false;
  std::string error;
  std::array<double, 3> global_shift = {0.0, 0.0, 0.0};
  std::vector<float> vertices;
  std::vector<uint32_t> line_indices;
  uint64_t polyline_count = 0;
  bool bounds_valid = false;
  std::array<float, 3> bounds_min = {0.0f, 0.0f, 0.0f};  ///< local
  std::array<float, 3> bounds_max = {0.0f, 0.0f, 0.0f};
  std::vector<std::string> layers;  ///< distinct layer names, first-seen order
};

/// Packs `polylines` for the GPU. `shift`: a preferred global shift (e.g. that of a cloud already
/// in the scene, so both line up), used when the first finite vertex lies within the global-shift
/// threshold of it; otherwise, or when null, the usual auto shift from that vertex.
PolylineGpuBuffers pack_polylines_for_gpu(const std::vector<Polyline3D>& polylines,
                                          const std::array<double, 3>* shift = nullptr);

/// Auto-detects DXF or SHP by file extension.
VectorLoadResult load_vector_polylines(
    const std::string& path,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Auto-detects DXF, SHP, or CSV by file extension.
bool save_vector_polylines(
    const std::vector<Polyline3D>& polylines,
    const std::string& path,
    const std::string& crs_wkt = "",
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

} // namespace cnori
