#include "scalar_columns.hpp"

#include <fast_float/fast_float.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace cnori {

namespace {

constexpr LasColumn kLasColumns[] = {
    {BuiltinScalarKind::GpsTime, "GpsTime", LasColumnType::F64, 8},
    {BuiltinScalarKind::Classification, "Classification", LasColumnType::U8, 1},
    {BuiltinScalarKind::ReturnNumber, "ReturnNumber", LasColumnType::U8, 1},
    {BuiltinScalarKind::NumberOfReturns, "NumberOfReturns", LasColumnType::U8, 1},
    {BuiltinScalarKind::ScanAngle, "ScanAngle", LasColumnType::F32, 4},
    {BuiltinScalarKind::PointSourceID, "PointSourceID", LasColumnType::U16, 2},
    {BuiltinScalarKind::UserData, "UserData", LasColumnType::U8, 1},
};

constexpr double kScanAngleUnit = 0.006;  // degrees per LasPointInfo::scan_angle count

/// True when some point's value differs from the column's default.
bool column_in_use(const PointCloud& c, BuiltinScalarKind kind) noexcept {
  const size_t n = c.size();
  if (kind == BuiltinScalarKind::GpsTime) {
    if (!c.has_gps_time()) return false;
    const double* t = c.gps_time.data();
    return std::any_of(t, t + n, [](double v) { return v != 0.0; });
  }
  if (kind == BuiltinScalarKind::Classification) {
    if (!c.has_classification()) return false;
    const uint8_t* k = c.classification.data();
    return std::any_of(k, k + n, [](uint8_t v) { return v != 0; });
  }
  if (!c.has_las_info()) return false;
  const LasPointInfo* p = c.las_info.data();
  switch (kind) {
    case BuiltinScalarKind::ReturnNumber:
      return std::any_of(p, p + n, [](const LasPointInfo& v) { return v.return_number() != 1; });
    case BuiltinScalarKind::NumberOfReturns:
      return std::any_of(p, p + n, [](const LasPointInfo& v) { return v.number_of_returns() != 1; });
    case BuiltinScalarKind::ScanAngle:
      return std::any_of(p, p + n, [](const LasPointInfo& v) { return v.scan_angle != 0; });
    case BuiltinScalarKind::PointSourceID:
      return std::any_of(p, p + n, [](const LasPointInfo& v) { return v.point_source_id != 0; });
    case BuiltinScalarKind::UserData:
      return std::any_of(p, p + n, [](const LasPointInfo& v) { return v.user_data != 0; });
    default:
      return false;
  }
}

std::string lower(std::string_view s) {
  std::string out(s);
  for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return out;
}

/// "12", "nan", "inf": a header made of names must not look like a line of numbers.
bool is_numeric(const std::string& s) noexcept {
  double v = 0.0;
  const auto r = fast_float::from_chars(s.data(), s.data() + s.size(), v);
  return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}

} // namespace

const LasColumn* find_las_column(std::string_view name) noexcept {
  for (const LasColumn& c : kLasColumns) {
    if (name == c.name) return &c;
  }
  return nullptr;
}

std::vector<LasColumn> las_columns_to_write(const PointCloud& cloud, bool classification) {
  std::vector<LasColumn> out;
  for (const LasColumn& c : kLasColumns) {
    if (c.kind == BuiltinScalarKind::Classification && !classification) continue;
    const ScalarField* own = cloud.find_scalar_field(c.name);
    if (own && own->values.size() == cloud.size()) continue;
    if (column_in_use(cloud, c.kind)) out.push_back(c);
  }
  return out;
}

double las_column_value(const PointCloud& cloud, const LasColumn& c, size_t i) noexcept {
  switch (c.kind) {
    case BuiltinScalarKind::GpsTime: return cloud.gps_time.data()[i];
    case BuiltinScalarKind::Classification: return cloud.classification.data()[i];
    case BuiltinScalarKind::ReturnNumber: return cloud.las_info.data()[i].return_number();
    case BuiltinScalarKind::NumberOfReturns: return cloud.las_info.data()[i].number_of_returns();
    case BuiltinScalarKind::ScanAngle: return cloud.las_info.data()[i].scan_angle * kScanAngleUnit;
    case BuiltinScalarKind::PointSourceID: return cloud.las_info.data()[i].point_source_id;
    case BuiltinScalarKind::UserData: return cloud.las_info.data()[i].user_data;
    case BuiltinScalarKind::None: break;
  }
  return 0.0;
}

void las_column_bytes(const PointCloud& cloud, const LasColumn& c, size_t i, uint8_t* out) noexcept {
  const double v = las_column_value(cloud, c, i);
  switch (c.type) {
    case LasColumnType::U8: *out = static_cast<uint8_t>(v); break;
    case LasColumnType::U16: {
      const uint16_t u = static_cast<uint16_t>(v);
      std::memcpy(out, &u, 2);
      break;
    }
    case LasColumnType::F32: {
      const float f = static_cast<float>(v);
      std::memcpy(out, &f, 4);
      break;
    }
    case LasColumnType::F64: std::memcpy(out, &v, 8); break;
  }
}

int las_column_text(const PointCloud& cloud, const LasColumn& c, size_t i, char* buf) noexcept {
  const double v = las_column_value(cloud, c, i);
  switch (c.type) {
    case LasColumnType::U8:
    case LasColumnType::U16: return std::snprintf(buf, 32, "%u", static_cast<unsigned>(v));
    case LasColumnType::F32: return float_text(static_cast<float>(v), buf, 32);
    case LasColumnType::F64: break;
  }
  if (std::isnan(v)) return std::snprintf(buf, 32, "nan");
  return std::snprintf(buf, 32, "%.17g", v);
}

LasColumnOut make_las_column_out(const std::vector<BuiltinScalarKind>& kinds, size_t n, PointCloud& cloud) {
  LasColumnOut o;
  for (const BuiltinScalarKind k : kinds) {
    if (k == BuiltinScalarKind::None) continue;
    if (k == BuiltinScalarKind::GpsTime) {
      cloud.gps_time.resize_uninitialized(n);
      o.gps = cloud.gps_time.data();
      std::fill(o.gps, o.gps + n, 0.0);
    } else if (k == BuiltinScalarKind::Classification) {
      cloud.enable_classification_uninitialized(n);
      o.cls = cloud.classification.data();
      std::fill(o.cls, o.cls + n, uint8_t{0});
    } else if (!o.info) {
      cloud.las_info.resize_uninitialized(n);
      o.info = cloud.las_info.data();
      std::fill(o.info, o.info + n, LasPointInfo{});
    }
  }
  return o;
}

void store_las_value(const LasColumnOut& out, BuiltinScalarKind kind, size_t i, double v) noexcept {
  if (kind == BuiltinScalarKind::GpsTime) {
    if (out.gps) out.gps[i] = v;
    return;
  }
  if (std::isnan(v)) return;
  const auto clamped = [v](double hi) { return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0, hi))); };
  if (kind == BuiltinScalarKind::Classification) {
    if (out.cls) out.cls[i] = static_cast<uint8_t>(clamped(255.0));
    return;
  }
  if (!out.info) return;
  LasPointInfo& p = out.info[i];
  switch (kind) {
    case BuiltinScalarKind::ReturnNumber:
      p.returns = static_cast<uint8_t>((p.returns & 0xF0u) | clamped(15.0));
      break;
    case BuiltinScalarKind::NumberOfReturns:
      p.returns = static_cast<uint8_t>((p.returns & 0x0Fu) | (clamped(15.0) << 4));
      break;
    case BuiltinScalarKind::ScanAngle:
      p.scan_angle = static_cast<int16_t>(std::lround(std::clamp(v / kScanAngleUnit, -32768.0, 32767.0)));
      break;
    case BuiltinScalarKind::PointSourceID: p.point_source_id = static_cast<uint16_t>(clamped(65535.0)); break;
    case BuiltinScalarKind::UserData: p.user_data = static_cast<uint8_t>(clamped(255.0)); break;
    default: break;
  }
}

void adopt_las_scalar_fields(PointCloud& cloud) {
  const size_t n = cloud.size();
  if (n == 0) return;
  std::vector<BuiltinScalarKind> kinds;
  std::vector<size_t> from;
  for (size_t f = 0; f < cloud.scalar_fields.size(); ++f) {
    const ScalarField& sf = cloud.scalar_fields[f];
    const LasColumn* c = find_las_column(sf.name);
    if (!c || c->kind == BuiltinScalarKind::GpsTime || sf.values.size() != n) continue;
    if (c->kind == BuiltinScalarKind::Classification && cloud.has_classification()) continue;
    if (std::find(kinds.begin(), kinds.end(), c->kind) != kinds.end()) continue;
    const double hi = c->type == LasColumnType::U16 ? 65535.0
                      : c->kind == BuiltinScalarKind::ReturnNumber || c->kind == BuiltinScalarKind::NumberOfReturns
                          ? 15.0
                          : 255.0;
    const bool angle = c->kind == BuiltinScalarKind::ScanAngle;
    const float* v = sf.values.data();
    const bool fits = std::all_of(v, v + n, [&](float x) {
      if (!angle) return x >= 0.0f && x <= hi && x == std::floor(x);
      const double u = x / kScanAngleUnit;
      return std::abs(u) <= 32767.0 && std::abs(std::round(u) * kScanAngleUnit - x) <= 2e-5;
    });
    if (!fits) continue;
    kinds.push_back(c->kind);
    from.push_back(f);
  }
  if (kinds.empty()) return;
  const LasColumnOut out = make_las_column_out(kinds, n, cloud);
  for (size_t k = 0; k < kinds.size(); ++k) {
    const float* v = cloud.scalar_fields[from[k]].values.data();
    for (size_t i = 0; i < n; ++i) store_las_value(out, kinds[k], i, v[i]);
  }
  for (size_t k = from.size(); k-- > 0;) {
    cloud.scalar_fields.erase(cloud.scalar_fields.begin() + static_cast<std::ptrdiff_t>(from[k]));
  }
}

std::vector<const ScalarField*> scalar_fields_to_write(const PointCloud& cloud) {
  std::vector<const ScalarField*> out;
  out.reserve(cloud.scalar_fields.size());
  for (const ScalarField& sf : cloud.scalar_fields) {
    if (sf.values.size() == cloud.size()) out.push_back(&sf);
  }
  return out;
}

std::vector<std::string> scalar_column_names(const std::vector<const ScalarField*>& fields,
                                             const ColumnNameRules& rules,
                                             const std::vector<std::string>& taken) {
  std::vector<std::string> names;
  names.reserve(fields.size());
  const auto used = [&](const std::string& s) {
    return std::find(names.begin(), names.end(), s) != names.end() ||
           std::find(taken.begin(), taken.end(), s) != taken.end();
  };
  for (const ScalarField* sf : fields) {
    std::string base = sf->name.empty() ? std::string("scalar") : sf->name;
    for (char& ch : base) {
      const auto u = static_cast<unsigned char>(ch);
      const bool control = u < ' ' || u == 0x7f;
      const bool blank = ch == ' ' && rules.separator == ' ';
      const bool not_xml = rules.xml_name && !(u < 0x80 && (std::isalnum(u) || ch == '_' || ch == '-' || ch == '.'));
      if (control || blank || not_xml || ch == rules.separator) ch = '_';
    }
    if (rules.xml_name && !(std::isalpha(static_cast<unsigned char>(base[0])) || base[0] == '_')) base.insert(0, "_");
    const std::string key = rules.case_sensitive_reserved ? base : lower(base);
    if (std::find(rules.reserved.begin(), rules.reserved.end(), key) != rules.reserved.end() || is_numeric(base)) {
      base.insert(0, "scalar_");
    }
    std::string name = base;
    for (int n = 2; used(name); ++n) name = base + "_" + std::to_string(n);
    names.push_back(std::move(name));
  }
  return names;
}

int float_text(float v, char* buf, size_t cap) noexcept {
  if (std::isnan(v)) return std::snprintf(buf, cap, "nan");
  return std::snprintf(buf, cap, "%.9g", static_cast<double>(v));
}

} // namespace cnori
