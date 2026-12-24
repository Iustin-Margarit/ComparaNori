#pragma once
// BL-118: what the writers of LAS / PLY / E57 / PCD / XYZ share to keep a cloud's scalar fields:
// which fields to write, names a format can hold, and the LAS record fields (GPS time, returns,
// scan angle, ...) as named, typed columns that the readers turn back into the compact LAS columns.

#include "cnori/cloud_ops.hpp"
#include "cnori/point_cloud.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace cnori {

enum class LasColumnType : uint8_t { U8, U16, F32, F64 };

struct LasColumn {
  BuiltinScalarKind kind;
  const char* name;  ///< canonical name, as the UI lists it
  LasColumnType type;
  size_t size;  ///< bytes of one value
};

/// The LAS record column called exactly `name`, or null.
const LasColumn* find_las_column(std::string_view name) noexcept;

/// The LAS record columns of `cloud` that hold something: left out are all-default ones (GPS time
/// 0, 1 of 1 returns, ...) and those a scalar field of the same name replaces. `classification`
/// says whether classification counts as one (PLY and PCD have a standard column for it).
std::vector<LasColumn> las_columns_to_write(const PointCloud& cloud, bool classification);

/// Value of point `i` in column `c` (scan angle in degrees).
double las_column_value(const PointCloud& cloud, const LasColumn& c, size_t i) noexcept;
/// The same as `c.size` little-endian bytes.
void las_column_bytes(const PointCloud& cloud, const LasColumn& c, size_t i, uint8_t* out) noexcept;
/// The same as text (exact for GPS time); returns the length. `buf` holds at least 32 bytes.
int las_column_text(const PointCloud& cloud, const LasColumn& c, size_t i, char* buf) noexcept;

/// Where a reader stores the LAS record columns it finds (null pointers for absent ones).
struct LasColumnOut {
  LasPointInfo* info = nullptr;
  double* gps = nullptr;
  uint8_t* cls = nullptr;
};
/// Sizes the native columns of `kinds` for `n` points; every LasPointInfo starts at its default.
LasColumnOut make_las_column_out(const std::vector<BuiltinScalarKind>& kinds, size_t n, PointCloud& cloud);
/// Stores `v` for point `i`, clamped to the column's range (NaN keeps the default).
void store_las_value(const LasColumnOut& out, BuiltinScalarKind kind, size_t i, double v) noexcept;

/// Text formats have no types: a column called like a LAS record field goes back to its native
/// column only if every value fits it exactly; otherwise it stays a scalar field.
void adopt_las_scalar_fields(PointCloud& cloud);

/// Scalar fields with one value per point, in order (what every writer stores).
std::vector<const ScalarField*> scalar_fields_to_write(const PointCloud& cloud);

struct ColumnNameRules {
  /// Lower-case names the format's reader takes for a standard column: they get "scalar_" in front.
  std::vector<std::string> reserved;
  char separator = ' ';     ///< column separator; replaced by '_' in names (blanks too when ' ')
  bool xml_name = false;    ///< only letters, digits, '_', '-', '.' and no leading digit (E57)
  bool case_sensitive_reserved = false;
};
/// One name per entry of `fields`, unique, and different from every name in `taken`.
std::vector<std::string> scalar_column_names(const std::vector<const ScalarField*>& fields,
                                             const ColumnNameRules& rules,
                                             const std::vector<std::string>& taken);

/// Shortest-enough text of a float32 that reads back to the same value ("nan" for no value).
int float_text(float v, char* buf, size_t cap) noexcept;

} // namespace cnori
