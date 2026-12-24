#pragma once

#include "cnori/cow_column.hpp"
#include "cnori/platform.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cnori {

constexpr double kGlobalShiftThreshold = 10'000.0;

/// H-25: a compile-time constant, so constructing an AABB3f calls no function. With
/// `= std::numeric_limits<float>::infinity()` as the member initializers, `AABB3f box{}` inside an
/// AVX2 TU emitted a shareable AVX-encoded `infinity()` that baseline code could be linked to.
inline constexpr float kAabbEmptyInf = std::numeric_limits<float>::infinity();

struct AABB3f {
  float min_x = kAabbEmptyInf;
  float min_y = kAabbEmptyInf;
  float min_z = kAabbEmptyInf;
  float max_x = -kAabbEmptyInf;
  float max_y = -kAabbEmptyInf;
  float max_z = -kAabbEmptyInf;
  bool valid = false;

  void expand(float x, float y, float z) noexcept {
    if (std::isnan(x) || std::isnan(y) || std::isnan(z)) return;
    if (x < min_x) min_x = x;
    if (y < min_y) min_y = y;
    if (z < min_z) min_z = z;
    if (x > max_x) max_x = x;
    if (y > max_y) max_y = y;
    if (z > max_z) max_z = z;
    valid = true;
  }

  void merge(const AABB3f& other) noexcept {
    if (!other.valid) return;
    if (!valid) {
      *this = other;
      return;
    }
    if (other.min_x < min_x) min_x = other.min_x;
    if (other.min_y < min_y) min_y = other.min_y;
    if (other.min_z < min_z) min_z = other.min_z;
    if (other.max_x > max_x) max_x = other.max_x;
    if (other.max_y > max_y) max_y = other.max_y;
    if (other.max_z > max_z) max_z = other.max_z;
  }
};

struct AABB3d {
  double min_x = 0.0, min_y = 0.0, min_z = 0.0;
  double max_x = 0.0, max_y = 0.0, max_z = 0.0;
  bool valid = false;
};

/// Compact 20-byte GPU-ready point layout (meets <= 20 bytes/point SLA).
struct alignas(4) GpuPoint20 {
  float x;
  float y;
  float z;
  uint32_t rgba_u32; // R | (G << 8) | (B << 16) | (A << 24)
  float scalar;
};
static_assert(sizeof(GpuPoint20) == 20, "GpuPoint20 must stay tightly packed at 20 bytes");

struct ScalarField {
  std::string name;
  CowColumn<float> values;
  float min_val = 0.0f;
  float max_val = 0.0f;
  bool stats_valid = false;

  void recompute_stats() noexcept;
};

/// H-12: LAS/LAZ per-point fields beyond xyz / intensity / rgb / classification (8 bytes).
struct LasPointInfo {
  int16_t scan_angle = 0;        ///< units of 0.006 degree (LAS 1.4); legacy int8 degrees are converted
  uint16_t point_source_id = 0;
  uint8_t returns = 0x11;        ///< return number (bits 0-3) | number of returns << 4 (1 of 1)
  uint8_t flags = 0;             ///< bits 0-3: synthetic, key-point, withheld, overlap; 4: scan direction;
                                 ///< 5: edge of flight line; 6-7: scanner channel
  uint8_t user_data = 0;
  uint8_t reserved = 0;

  uint8_t return_number() const noexcept { return returns & 0x0Fu; }
  uint8_t number_of_returns() const noexcept { return returns >> 4; }
};
static_assert(sizeof(LasPointInfo) == 8, "LasPointInfo must stay 8 bytes");

/// A variable-length record kept verbatim (H-12: CRS records, written back on export).
struct LasVlr {
  std::string user_id;
  uint16_t record_id = 0;
  std::string description;
  std::vector<uint8_t> data;
};

/// H-12: LAS header facts an exporter needs to write the file back faithfully.
struct LasMetadata {
  int source_pdrf = -1;                 ///< point data record format of the source file (-1: not LAS)
  uint16_t global_encoding = 0;         ///< bit 0 (GPS time type) is carried to the export
  bool has_quantization = false;        ///< source scale / offset (reused on export when they fit)
  std::array<double, 3> scale = {0.0, 0.0, 0.0};
  std::array<double, 3> offset = {0.0, 0.0, 0.0};
  std::vector<LasVlr> crs_vlrs;         ///< LASF_Projection records (GeoKeys 34735-34737, WKT 2112)
  /// 11.0: how the source stored its 16-bit colour, so the export writes the same numbers back.
  /// Raw8: 0..255 in the 16-bit field (older PDAL / liblas files); Shift8: value << 8;
  /// Spec257: value * 257 (the LAS convention, and the default for any other source).
  enum class RgbEncoding : uint8_t { Spec257 = 0, Raw8 = 1, Shift8 = 2 };
  RgbEncoding rgb_encoding = RgbEncoding::Spec257;
  /// BL-105 / BL-049 / BL-051: what the source file had that this load does not hold, so that saving
  /// a LAS / LAZ copy can say it (bits of NotKept).
  enum NotKept : uint8_t { NirBand = 1, FineColor = 2, OtherRecords = 4 };
  uint8_t not_kept = 0;
  /// Display/filter shift subtracted from double gps_time when projected to float32 (0 when small).
  double gps_time_shift = 0.0;
};

struct ScanImageMetadata {
  std::string name;
  std::string guid;
  std::string representation; // "spherical" or "pinhole"
  uint32_t width = 0;
  uint32_t height = 0;
  std::array<double, 3> pose_origin = {0.0, 0.0, 0.0};
  std::array<double, 4> pose_rotation_quat = {1.0, 0.0, 0.0, 0.0}; // w, x, y, z
  double focal_length = 0.0;
  double pixel_width = 0.0;
  double pixel_height = 0.0;
};

struct SensorMetadata {
  bool has_pose = false;
  std::string scan_guid;
  std::array<double, 3> origin = {0.0, 0.0, 0.0};
  // Row-major 4x4 scanner -> world pose (H-11, sensor_pose.hpp): already applied to the points;
  // exporters that store local points + pose (E57, PTX) invert it. origin = scanner position (world).
  std::array<double, 16> transform = {
      1.0, 0.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0,
      0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, 0.0, 1.0};
  uint32_t grid_cols = 0;
  uint32_t grid_rows = 0;
  std::vector<ScanImageMetadata> images;
};

/// Returns true if any coordinate exceeds kGlobalShiftThreshold (requiring double3 shift).
inline bool needs_global_shift(double gx, double gy, double gz) noexcept {
  return std::abs(gx) > kGlobalShiftThreshold ||
         std::abs(gy) > kGlobalShiftThreshold ||
         std::abs(gz) > kGlobalShiftThreshold;
}

/// Computes a clean integer-rounded global shift offset for geospatial coordinates.
inline std::array<double, 3> compute_auto_global_shift(double gx, double gy, double gz) noexcept {
  if (!needs_global_shift(gx, gy, gz)) {
    return {0.0, 0.0, 0.0};
  }
  return {
      std::floor(gx / 100.0) * 100.0,
      std::floor(gy / 100.0) * 100.0,
      std::floor(gz / 100.0) * 100.0,
  };
}

/// Core Structure-of-Arrays (SoA) 64-byte cache-aligned Point Cloud container.
class PointCloud {
public:
  std::string name;
  std::string source_path;
  std::string crs_wkt;
  LasMetadata las_meta;

  // Double-precision geospatial offset: global_coord = local_float32 + global_shift
  std::array<double, 3> global_shift = {0.0, 0.0, 0.0};
  AABB3f bounds;
  SensorMetadata sensor;

  // Core SoA coordinates (always equal length = point_count())
  CowColumn<float> x;
  CowColumn<float> y;
  CowColumn<float> z;

  // Optional SoA attributes (empty when not present)
  CowColumn<uint8_t> r;
  CowColumn<uint8_t> g;
  CowColumn<uint8_t> b;

  CowColumn<float> nx;
  CowColumn<float> ny;
  CowColumn<float> nz;

  CowColumn<float> intensity;
  CowColumn<uint8_t> classification;

  // H-12: LAS/LAZ attributes (empty when the source has none). GPS time is exact (double).
  CowColumn<LasPointInfo> las_info;
  CowColumn<double> gps_time;

  // Dynamic named scalar fields (e.g., ReturnNumber, GpsTime, Roughness, C2C_Dist)
  std::vector<ScalarField> scalar_fields;

  // Optional per-point text labels (e.g., TargetIDs in sw1-pc.txt / sw2-pc.txt)
  std::vector<std::string> point_labels;

  /// Lock-free cache for non-constant built-in LAS scalar mask (reset on copy, preserved on move).
  struct BuiltinSfMaskCache {
    mutable std::atomic<uint16_t> bits{0};
    BuiltinSfMaskCache() noexcept = default;
    BuiltinSfMaskCache(const BuiltinSfMaskCache&) noexcept : bits(0) {}
    BuiltinSfMaskCache& operator=(const BuiltinSfMaskCache&) noexcept {
      bits.store(0, std::memory_order_relaxed);
      return *this;
    }
    BuiltinSfMaskCache(BuiltinSfMaskCache&& o) noexcept : bits(o.bits.load(std::memory_order_relaxed)) {}
    BuiltinSfMaskCache& operator=(BuiltinSfMaskCache&& o) noexcept {
      bits.store(o.bits.load(std::memory_order_relaxed), std::memory_order_relaxed);
      return *this;
    }
  };
  BuiltinSfMaskCache builtin_sf_mask_cache_;

  size_t size() const noexcept { return x.size(); }
  bool empty() const noexcept { return x.empty(); }

  bool has_rgb() const noexcept {
    return !r.empty() && r.size() == x.size() && g.size() == x.size() && b.size() == x.size();
  }
  bool has_normals() const noexcept {
    return !nx.empty() && nx.size() == x.size() && ny.size() == x.size() && nz.size() == x.size();
  }
  bool has_intensity() const noexcept { return !intensity.empty() && intensity.size() == x.size(); }
  bool has_classification() const noexcept {
    return !classification.empty() && classification.size() == x.size();
  }
  bool has_las_info() const noexcept { return !las_info.empty() && las_info.size() == x.size(); }
  bool has_gps_time() const noexcept { return !gps_time.empty() && gps_time.size() == x.size(); }
  bool has_labels() const noexcept { return !point_labels.empty() && point_labels.size() == x.size(); }

  void reserve_xyz(size_t cap) {
    x.reserve(cap);
    y.reserve(cap);
    z.reserve(cap);
  }

  void resize_xyz_uninitialized(size_t count) {
    x.resize_uninitialized(count);
    y.resize_uninitialized(count);
    z.resize_uninitialized(count);
  }

  void enable_rgb_uninitialized(size_t count) {
    r.resize_uninitialized(count);
    g.resize_uninitialized(count);
    b.resize_uninitialized(count);
  }

  void enable_normals_uninitialized(size_t count) {
    nx.resize_uninitialized(count);
    ny.resize_uninitialized(count);
    nz.resize_uninitialized(count);
  }

  void enable_intensity_uninitialized(size_t count) { intensity.resize_uninitialized(count); }

  void enable_classification_uninitialized(size_t count) { classification.resize_uninitialized(count); }

  /// Appends a field (readers and copies: the source's fields are kept one to one).
  ScalarField& add_scalar_field(const std::string& field_name, size_t count);
  /// The output field of an operator: a field of that name is replaced by a fresh one of `count`
  /// uninitialised values, otherwise one is appended. Fields are looked up by name, first match
  /// wins, so appending a second "PrimitiveID" on a re-run left every reader on the old values.
  /// Appending may move the other fields, as with `add_scalar_field`.
  ScalarField& replace_scalar_field(const std::string& field_name, size_t count);
  const ScalarField* find_scalar_field(const std::string& field_name) const noexcept;
  ScalarField* find_scalar_field(const std::string& field_name) noexcept;

  /// ADR-0002: marks every column read-only-shared. Called by CloudRegistry when a version is
  /// committed; any later write through a copy detaches (clones) only the column it touches.
  void freeze() noexcept {
    for (auto* c : {&x, &y, &z, &nx, &ny, &nz, &intensity}) c->freeze();
    for (auto* c : {&r, &g, &b, &classification}) c->freeze();
    las_info.freeze();
    gps_time.freeze();
    for (auto& sf : scalar_fields) sf.values.freeze();
  }

  /// Recomputes local AABB using runtime-dispatched SIMD reduction.
  void recompute_bounds() noexcept;

  /// Returns double-precision global AABB (local bounds + global_shift).
  AABB3d global_bounds() const noexcept;

  /// Returns estimated RAM footprint of all owned SoA buffers in bytes (H-27c: columns that view a
  /// memory-mapped file are not RAM the cloud owns; see `mapped_bytes`).
  size_t memory_bytes() const noexcept;
  /// Bytes of the columns that view a memory-mapped `.cnori` file (H-27c).
  size_t mapped_bytes() const noexcept;
};

} // namespace cnori
