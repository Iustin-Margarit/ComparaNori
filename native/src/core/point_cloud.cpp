#include "cnori/point_cloud.hpp"
#include "cnori/simd_kernels.hpp"
#include "cnori/simd_probe.hpp"

namespace cnori {

void ScalarField::recompute_stats() noexcept {
  // Read through const views: a non-const data() would detach (clone) a column shared with
  // another version (ADR-0002), and inside noexcept an allocation failure would terminate.
  const auto& v = values;
  const auto res = compute_minmax_f32(v.data(), v.size());
  min_val = res.min_val;
  max_val = res.max_val;
  stats_valid = res.valid;
}

ScalarField& PointCloud::add_scalar_field(const std::string& field_name, size_t count) {
  ScalarField sf;
  sf.name = field_name;
  sf.values.resize_uninitialized(count);
  scalar_fields.push_back(std::move(sf));
  return scalar_fields.back();
}

ScalarField& PointCloud::replace_scalar_field(const std::string& field_name, size_t count) {
  ScalarField* old = find_scalar_field(field_name);
  if (!old) return add_scalar_field(field_name, count);
  ScalarField fresh;  // a new column: the old one may be shared with another version (ADR-0002)
  fresh.name = field_name;
  fresh.values.resize_uninitialized(count);
  *old = std::move(fresh);
  return *old;
}

const ScalarField* PointCloud::find_scalar_field(const std::string& field_name) const noexcept {
  for (const auto& sf : scalar_fields) {
    if (sf.name == field_name) return &sf;
  }
  return nullptr;
}

ScalarField* PointCloud::find_scalar_field(const std::string& field_name) noexcept {
  for (auto& sf : scalar_fields) {
    if (sf.name == field_name) return &sf;
  }
  return nullptr;
}

void PointCloud::recompute_bounds() noexcept {
  const auto& cx = x;
  const auto& cy = y;
  const auto& cz = z;
  bounds = compute_bounds_soa(cx.data(), cy.data(), cz.data(), size());
}

AABB3d PointCloud::global_bounds() const noexcept {
  AABB3d gb{};
  if (!bounds.valid) return gb;
  gb.min_x = static_cast<double>(bounds.min_x) + global_shift[0];
  gb.min_y = static_cast<double>(bounds.min_y) + global_shift[1];
  gb.min_z = static_cast<double>(bounds.min_z) + global_shift[2];
  gb.max_x = static_cast<double>(bounds.max_x) + global_shift[0];
  gb.max_y = static_cast<double>(bounds.max_y) + global_shift[1];
  gb.max_z = static_cast<double>(bounds.max_z) + global_shift[2];
  gb.valid = true;
  return gb;
}

namespace {
/// Sums the columns' bytes: `mapped` selects the external (memory-mapped, H-27c) columns, else the
/// owned ones.
size_t column_bytes(const PointCloud& c, bool mapped) noexcept {
  size_t total = 0;
  const auto add = [&](const auto& col) {
    if (col.is_external() == mapped) total += col.byte_size();
  };
  add(c.x); add(c.y); add(c.z);
  add(c.r); add(c.g); add(c.b);
  add(c.nx); add(c.ny); add(c.nz);
  add(c.intensity); add(c.classification); add(c.las_info); add(c.gps_time);
  for (const auto& sf : c.scalar_fields) add(sf.values);
  return total;
}
}  // namespace

size_t PointCloud::mapped_bytes() const noexcept { return column_bytes(*this, true); }

size_t PointCloud::memory_bytes() const noexcept {
  size_t total = column_bytes(*this, false);
  for (const auto& lbl : point_labels) {
    total += sizeof(std::string) + lbl.capacity();
  }
  return total;
}

} // namespace cnori
