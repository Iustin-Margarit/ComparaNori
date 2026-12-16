#pragma once

#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <string>
#include <vector>

namespace cnori {

enum class PointCloudFormat {
  Auto  = 0,
  Ply   = 1,
  Ascii = 2, // .xyz, .txt, .csv, .pts, .asc
  Ptx   = 3, // Leica .ptx structured terrestrial laser scan
  Las   = 4,
  Laz   = 5,
  E57   = 6, // ASTM E2807 E57 multi-scan terrestrial laser scan
  Pcd   = 7, // PCL Point Cloud Data v0.7 (ascii, binary, binary_compressed)
};

struct LoadOptions {
  PointCloudFormat format = PointCloudFormat::Auto;
  bool auto_global_shift = true;
  /// H-11: PTX points are scanner-local; the registration matrix places them in the world frame
  /// (sensor_pose.hpp). false loads the scan in its scanner frame (then the pose is identity).
  bool apply_ptx_transform = true;
  bool skip_ptx_empty_points = true;
  char ascii_delimiter = 0; // 0 = auto-detect (comma, semicolon, tab, whitespace)
  int ascii_skip_lines = -1; // -1 = auto-detect header line
};

struct LoadResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  std::vector<PointCloud> clouds;
  double elapsed_ms = 0.0;
};

struct SaveOptions {
  PointCloudFormat format = PointCloudFormat::Auto;
  bool binary = true; // Applies to PLY
};

PointCloudFormat detect_format_from_path(const std::string& path) noexcept;

/// H-31: what a PLY header declares, read without touching the body.
struct PlyProbe {
  bool ok = false;
  std::string error;
  std::string format;          ///< "ascii", "binary_little_endian" or "binary_big_endian"
  uint64_t vertex_count = 0;
  uint64_t face_count = 0;     ///< count of the `face` element (0 when absent)
};

/// Reads only the header (at most `kPlyMaxHeaderBytes`). A file with faces is a mesh.
constexpr size_t kPlyMaxHeaderBytes = size_t{1} << 20;
PlyProbe probe_ply(const std::string& path);

LoadResult load_ply(
    const std::string& path,
    const LoadOptions& opts = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

bool save_ply(
    const PointCloud& cloud,
    const std::string& path,
    bool binary = true,
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

LoadResult load_ascii(
    const std::string& path,
    const LoadOptions& opts = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

bool save_ascii(
    const PointCloud& cloud,
    const std::string& path,
    char delimiter = ' ',
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

LoadResult load_ptx(
    const std::string& path,
    const LoadOptions& opts = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

bool save_ptx(
    const PointCloud& cloud,
    const std::string& path,
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

LoadResult load_las_laz(
    const std::string& path,
    const LoadOptions& opts = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

bool save_las_laz(
    const PointCloud& cloud,
    const std::string& path,
    bool compressed_laz = false,
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// ASTM E2807 E57 multi-scan terrestrial laser scan reader (CRC-32C paged binary + XML + CompressedVector).
LoadResult load_e57(
    const std::string& path,
    const LoadOptions& opts = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// ASTM E2807 E57 single-scan writer (preserves pose, global shift, intensity, RGB, normals, image metadata).
bool save_e57(
    const PointCloud& cloud,
    const std::string& path,
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// ASTM E2807 E57 multi-scan writer (writes multiple scans into one E57 container with poses & image metadata).
bool save_e57_multi(
    const std::vector<const PointCloud*>& clouds,
    const std::string& path,
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// PCL PCD v0.7 reader (supports ASCII, Binary, and Binary Compressed LZF).
LoadResult load_pcd(
    const std::string& path,
    const LoadOptions& opts = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// PCL PCD v0.7 writer (binary_compressed=true uses LZF, binary=true writes binary, else ASCII).
bool save_pcd(
    const PointCloud& cloud,
    const std::string& path,
    bool binary = true,
    bool compressed = false,
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Unified auto-detecting point cloud loader.
LoadResult load_point_cloud(
    const std::string& path,
    const LoadOptions& opts = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Unified auto-detecting point cloud saver.
bool save_point_cloud(
    const PointCloud& cloud,
    const std::string& path,
    const SaveOptions& opts = {},
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

} // namespace cnori
