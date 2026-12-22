#include "cnori/cloud_ops.hpp"
#include "cnori/platform.hpp"
#include "cnori/simd_kernels.hpp"
#include "cnori/simd_probe.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>

namespace cnori {

namespace {

constexpr double kGpsTimeShiftThreshold = 100'000.0;
constexpr uint16_t kBuiltinMaskComputedBit = 1u << 15;

constexpr uint16_t kBitClassification = 1u << 0;
constexpr uint16_t kBitGpsTime = 1u << 1;
constexpr uint16_t kBitReturnNumber = 1u << 2;
constexpr uint16_t kBitNumberOfReturns = 1u << 3;
constexpr uint16_t kBitScanAngle = 1u << 4;
constexpr uint16_t kBitPointSourceID = 1u << 5;
constexpr uint16_t kBitUserData = 1u << 6;

std::string normalize_field_key(const std::string& name) {
  std::string k;
  k.reserve(name.size());
  for (unsigned char ch : name) {
    if (ch == '_' || ch == ' ' || ch == '-') continue;
    k.push_back(static_cast<char>(std::tolower(ch)));
  }
  return k;
}

MinMaxResult compute_minmax_view(const ScalarChannelView& view, size_t n) {
  if (n == 0 || !view.valid()) return MinMaxResult{};
  if (view.direct) return compute_minmax_f32(view.direct, n);

  auto& pool = ThreadPool::global();
  const uint32_t nb = static_cast<uint32_t>(std::max<size_t>(1, pool.block_count(n, 32768)));
  std::vector<float> bmin(nb, std::numeric_limits<float>::infinity());
  std::vector<float> bmax(nb, -std::numeric_limits<float>::infinity());
  std::vector<uint8_t> bvalid(nb, 0);

  pool.parallel_for(n, 32768, [&](size_t begin, size_t end, uint32_t widx) {
    float mn = std::numeric_limits<float>::infinity();
    float mx = -std::numeric_limits<float>::infinity();
    bool any = false;
    for (size_t i = begin; i < end; ++i) {
      const float v = view.at(i);
      if (!std::isfinite(v)) continue;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      any = true;
    }
    if (any) {
      bmin[widx] = mn;
      bmax[widx] = mx;
      bvalid[widx] = 1;
    }
  });

  MinMaxResult mm{};
  mm.min_val = std::numeric_limits<float>::infinity();
  mm.max_val = -std::numeric_limits<float>::infinity();
  for (uint32_t b = 0; b < nb; ++b) {
    if (!bvalid[b]) continue;
    if (bmin[b] < mm.min_val) mm.min_val = bmin[b];
    if (bmax[b] > mm.max_val) mm.max_val = bmax[b];
    mm.valid = true;
  }
  return mm;
}

uint16_t compute_non_constant_builtin_mask(const PointCloud& cloud) noexcept {
  const uint16_t cached = cloud.builtin_sf_mask_cache_.bits.load(std::memory_order_acquire);
  if (cached & kBuiltinMaskComputedBit) return static_cast<uint16_t>(cached & ~kBuiltinMaskComputedBit);

  const size_t n = cloud.size();
  uint16_t mask = 0;
  if (n >= 2) {
    if (cloud.has_classification()) {
      const uint8_t* cls = cloud.classification.data();
      const uint8_t c0 = cls[0];
      for (size_t i = 1; i < n; ++i) {
        if (cls[i] != c0) {
          mask |= kBitClassification;
          break;
        }
      }
    }
    if (cloud.has_gps_time()) {
      const double* gt = cloud.gps_time.data();
      double first = 0.0;
      bool have_first = false;
      for (size_t i = 0; i < n; ++i) {
        const double v = gt[i];
        if (!std::isfinite(v)) continue;
        if (!have_first) {
          first = v;
          have_first = true;
        } else if (v != first) {
          mask |= kBitGpsTime;
          break;
        }
      }
    }
    if (cloud.has_las_info()) {
      const LasPointInfo* li = cloud.las_info.data();
      const uint8_t rn0 = li[0].return_number();
      const uint8_t nr0 = li[0].number_of_returns();
      const int16_t sa0 = li[0].scan_angle;
      const uint16_t ps0 = li[0].point_source_id;
      const uint8_t ud0 = li[0].user_data;
      constexpr uint16_t kAllLasInfo =
          kBitReturnNumber | kBitNumberOfReturns | kBitScanAngle | kBitPointSourceID | kBitUserData;
      uint16_t li_mask = 0;
      for (size_t i = 1; i < n && li_mask != kAllLasInfo; ++i) {
        const LasPointInfo& p = li[i];
        if (!(li_mask & kBitReturnNumber) && p.return_number() != rn0) li_mask |= kBitReturnNumber;
        if (!(li_mask & kBitNumberOfReturns) && p.number_of_returns() != nr0) li_mask |= kBitNumberOfReturns;
        if (!(li_mask & kBitScanAngle) && p.scan_angle != sa0) li_mask |= kBitScanAngle;
        if (!(li_mask & kBitPointSourceID) && p.point_source_id != ps0) li_mask |= kBitPointSourceID;
        if (!(li_mask & kBitUserData) && p.user_data != ud0) li_mask |= kBitUserData;
      }
      mask |= li_mask;
    }
  }

  cloud.builtin_sf_mask_cache_.bits.store(
      static_cast<uint16_t>(mask | kBuiltinMaskComputedBit), std::memory_order_release);
  return mask;
}

} // namespace

double compute_gps_time_display_shift(const PointCloud& cloud) noexcept {
  if (!cloud.has_gps_time() || cloud.empty()) return 0.0;
  if (cloud.las_meta.gps_time_shift != 0.0) return cloud.las_meta.gps_time_shift;
  const double* t = cloud.gps_time.data();
  const size_t n = cloud.size();
  double min_t = std::numeric_limits<double>::infinity();
  double max_abs = 0.0;
  bool any = false;
  for (size_t i = 0; i < n; ++i) {
    const double v = t[i];
    if (!std::isfinite(v)) continue;
    if (v < min_t) min_t = v;
    const double a = std::abs(v);
    if (a > max_abs) max_abs = a;
    any = true;
  }
  if (!any || max_abs <= kGpsTimeShiftThreshold) return 0.0;
  return std::floor(min_t / 100.0) * 100.0;
}

BuiltinScalarKind parse_builtin_scalar_name(
    const std::string& name,
    std::string* out_canonical_name) noexcept {
  if (name.empty()) return BuiltinScalarKind::None;
  const std::string k = normalize_field_key(name);
  auto match = [&](BuiltinScalarKind kind, const char* canonical) {
    if (out_canonical_name) *out_canonical_name = canonical;
    return kind;
  };
  if (k == "classification") return match(BuiltinScalarKind::Classification, "Classification");
  if (k == "gpstime") return match(BuiltinScalarKind::GpsTime, "GpsTime");
  if (k == "returnnumber") return match(BuiltinScalarKind::ReturnNumber, "ReturnNumber");
  if (k == "numberofreturns") return match(BuiltinScalarKind::NumberOfReturns, "NumberOfReturns");
  if (k == "scanangle") return match(BuiltinScalarKind::ScanAngle, "ScanAngle");
  if (k == "pointsourceid") return match(BuiltinScalarKind::PointSourceID, "PointSourceID");
  if (k == "userdata") return match(BuiltinScalarKind::UserData, "UserData");
  return BuiltinScalarKind::None;
}

bool has_builtin_scalar(const PointCloud& cloud, BuiltinScalarKind kind) noexcept {
  switch (kind) {
    case BuiltinScalarKind::Classification:
      return cloud.has_classification();
    case BuiltinScalarKind::GpsTime:
      return cloud.has_gps_time();
    case BuiltinScalarKind::ReturnNumber:
    case BuiltinScalarKind::NumberOfReturns:
    case BuiltinScalarKind::ScanAngle:
    case BuiltinScalarKind::PointSourceID:
    case BuiltinScalarKind::UserData:
      return cloud.has_las_info();
    case BuiltinScalarKind::None:
      return false;
  }
  return false;
}

ScalarChannelView resolve_scalar_view(
    const PointCloud& cloud,
    const std::string& field_name,
    bool fallback_to_z) noexcept {
  ScalarChannelView v{};
  if (cloud.empty()) return v;

  if (field_name == "Elevation (Z)" || field_name == "Z" || field_name == "z") {
    v.direct = cloud.z.data();
    v.resolved_name = "Elevation (Z)";
    return v;
  }
  if (field_name == "Intensity" || field_name == "intensity" || field_name.empty()) {
    if (cloud.has_intensity()) {
      v.direct = cloud.intensity.data();
      v.resolved_name = "Intensity";
      return v;
    }
    if (!field_name.empty()) {
      if (const auto* sf = cloud.find_scalar_field(field_name)) {
        v.direct = sf->values.data();
        v.resolved_name = sf->name;
        return v;
      }
    }
    if (fallback_to_z) {
      v.direct = cloud.z.data();
      v.resolved_name = "Elevation (Z)";
    }
    return v;
  }
  // Explicit named scalar fields take precedence over built-in virtual fields of the same name.
  if (const auto* sf = cloud.find_scalar_field(field_name)) {
    v.direct = sf->values.data();
    v.resolved_name = sf->name;
    return v;
  }
  std::string canonical;
  const BuiltinScalarKind bk = parse_builtin_scalar_name(field_name, &canonical);
  if (bk != BuiltinScalarKind::None && has_builtin_scalar(cloud, bk)) {
    v.builtin = bk;
    v.cloud = &cloud;
    v.gps_shift = (bk == BuiltinScalarKind::GpsTime) ? compute_gps_time_display_shift(cloud) : 0.0;
    v.resolved_name = std::move(canonical);
    return v;
  }
  if (fallback_to_z) {
    v.direct = cloud.z.data();
    v.resolved_name = "Elevation (Z)";
  }
  return v;
}

void append_non_constant_builtin_scalar_names(
    const PointCloud& cloud,
    std::vector<std::string>& out) {
  const uint16_t mask = compute_non_constant_builtin_mask(cloud);
  if (mask == 0) return;
  auto push_unique = [&](const char* name) {
    for (const auto& existing : out) {
      if (existing == name) return;
    }
    out.emplace_back(name);
  };
  if (mask & kBitGpsTime) push_unique("GpsTime");
  if (mask & kBitClassification) push_unique("Classification");
  if (mask & kBitReturnNumber) push_unique("ReturnNumber");
  if (mask & kBitNumberOfReturns) push_unique("NumberOfReturns");
  if (mask & kBitScanAngle) push_unique("ScanAngle");
  if (mask & kBitPointSourceID) push_unique("PointSourceID");
  if (mask & kBitUserData) push_unique("UserData");
}

const float* resolve_scalar_channel(
    const PointCloud& cloud,
    const std::string& field_name,
    std::string* out_resolved_name) noexcept {
  if (cloud.empty()) return nullptr;

  if (field_name == "Elevation (Z)" || field_name == "Z" || field_name == "z") {
    if (out_resolved_name) *out_resolved_name = "Elevation (Z)";
    return cloud.z.data();
  }
  if (field_name == "Intensity" || field_name == "intensity" || field_name.empty()) {
    if (cloud.has_intensity()) {
      if (out_resolved_name) *out_resolved_name = "Intensity";
      return cloud.intensity.data();
    }
    if (out_resolved_name) *out_resolved_name = "Elevation (Z)";
    return cloud.z.data();
  }
  if (const auto* sf = cloud.find_scalar_field(field_name)) {
    if (out_resolved_name) *out_resolved_name = sf->name;
    return sf->values.data();
  }
  // Fallback to Z elevation
  if (out_resolved_name) *out_resolved_name = "Elevation (Z)";
  return cloud.z.data();
}

ScalarHistogramResult compute_scalar_histogram(
    const PointCloud& cloud,
    const std::string& field_name,
    uint32_t bin_count) {
  ScalarHistogramResult res{};
  const size_t n = cloud.size();
  if (n == 0) return res;

  const ScalarChannelView view = resolve_scalar_view(cloud, field_name, true);
  if (!view.valid()) return res;

  res.field_name = view.resolved_name;
  const uint32_t nbins = std::clamp<uint32_t>(bin_count, 8, 1024);
  res.bins.assign(nbins, 0);

  const auto mm = compute_minmax_view(view, n);
  if (!mm.valid) return res;

  res.min_val = mm.min_val;
  res.max_val = mm.max_val;
  const float range = mm.max_val - mm.min_val;
  const float inv_range = (range > 1e-12f) ? (static_cast<float>(nbins) / range) : 0.0f;

  auto& pool = ThreadPool::global();
  // H-26b: scratch per parallel_for block (there are more blocks than threads).
  const uint32_t num_threads = static_cast<uint32_t>(std::max<size_t>(1, pool.block_count(n, 32768)));
  std::vector<std::vector<uint32_t>> local_bins(num_threads, std::vector<uint32_t>(nbins, 0));
  std::vector<double> local_sum(num_threads, 0.0);
  std::vector<double> local_sq(num_threads, 0.0);
  std::vector<uint64_t> local_cnt(num_threads, 0);

  pool.parallel_for(n, 32768, [&](size_t begin, size_t end, uint32_t widx) {
    auto& lb = local_bins[widx];
    double s = 0.0, sq = 0.0;
    uint64_t cnt = 0;
    for (size_t i = begin; i < end; ++i) {
      const float v = view.at(i);
      if (!std::isfinite(v)) continue;
      s += v;
      sq += static_cast<double>(v) * static_cast<double>(v);
      ++cnt;
      uint32_t b = 0;
      if (inv_range > 0.0f) {
        const float f = (v - mm.min_val) * inv_range;
        b = static_cast<uint32_t>(std::clamp(f, 0.0f, static_cast<float>(nbins - 1)));
      }
      ++lb[b];
    }
    local_sum[widx] += s;
    local_sq[widx] += sq;
    local_cnt[widx] += cnt;
  });

  double sum = 0.0, sq = 0.0;
  uint64_t total = 0;
  for (uint32_t t = 0; t < num_threads; ++t) {
    sum += local_sum[t];
    sq += local_sq[t];
    total += local_cnt[t];
    for (uint32_t b = 0; b < nbins; ++b) {
      res.bins[b] += local_bins[t][b];
    }
  }

  if (total == 0) return res;
  res.total_count = total;
  res.mean = sum / static_cast<double>(total);
  const double var = std::max(0.0, (sq / static_cast<double>(total)) - res.mean * res.mean);
  res.std_dev = std::sqrt(var);

  // Otsu's between-class variance maximization to find optimal bimodal split threshold
  double total_weighted = 0.0;
  for (uint32_t b = 0; b < nbins; ++b) {
    total_weighted += static_cast<double>(b) * static_cast<double>(res.bins[b]);
  }
  double sum_b = 0.0;
  uint64_t w_b = 0;
  double max_var = -1.0;
  uint32_t best_bin_first = nbins / 2;
  uint32_t best_bin_last = nbins / 2;
  for (uint32_t b = 0; b < nbins; ++b) {
    w_b += res.bins[b];
    if (w_b == 0) continue;
    const uint64_t w_f = total - w_b;
    if (w_f == 0) break;
    sum_b += static_cast<double>(b) * static_cast<double>(res.bins[b]);
    const double m_b = sum_b / static_cast<double>(w_b);
    const double m_f = (total_weighted - sum_b) / static_cast<double>(w_f);
    const double diff = m_b - m_f;
    const double between = static_cast<double>(w_b) * static_cast<double>(w_f) * diff * diff;
    if (between > max_var * (1.0 + 1e-12)) {
      max_var = between;
      best_bin_first = b;
      best_bin_last = b;
    } else if (between >= max_var * (1.0 - 1e-12)) {
      best_bin_last = b;
    }
  }
  const float mid_bin = 0.5f * static_cast<float>(best_bin_first + best_bin_last);
  res.otsu_threshold = mm.min_val + ((mid_bin + 0.5f) / static_cast<float>(nbins)) * range;
  res.valid = true;
  return res;
}

void copy_cloud_subset(
    const PointCloud& src,
    const std::vector<uint32_t>& idx,
    PointCloud& dst,
    const CancellationToken* cancel,
    StageProgress* progress) {
  const size_t k = idx.size();
  dst.global_shift = src.global_shift;
  dst.crs_wkt = src.crs_wkt;
  dst.las_meta = src.las_meta;
  dst.sensor = src.sensor;
  // 11.0 review U-08: a subset is no longer the scanner's row x column grid (an exporter writing
  // an organized grid from it would be wrong); the pose and images still describe the scan.
  if (k != src.size()) {
    dst.sensor.grid_cols = 0;
    dst.sensor.grid_rows = 0;
  }
  dst.resize_xyz_uninitialized(k);

  const bool has_rgb = src.has_rgb();
  const bool has_norm = src.has_normals();
  const bool has_int = src.has_intensity();
  const bool has_cls = src.has_classification();
  const bool has_lbl = src.has_labels();
  const bool has_las = src.has_las_info();
  const bool has_gps = src.has_gps_time();

  if (has_las) dst.las_info.resize_uninitialized(k);
  if (has_gps) dst.gps_time.resize_uninitialized(k);
  if (has_rgb) dst.enable_rgb_uninitialized(k);
  if (has_norm) dst.enable_normals_uninitialized(k);
  if (has_int) dst.enable_intensity_uninitialized(k);
  if (has_cls) dst.enable_classification_uninitialized(k);
  if (has_lbl) dst.point_labels.resize(k);
  for (const auto& sf : src.scalar_fields) {
    dst.add_scalar_field(sf.name, k);
  }

  if (k > 0) {
    // Raw pointers taken once: a per-element CowColumn write costs an atomic load (BL-024).
    struct F32Col { const float* s; float* d; };
    struct U8Col { const uint8_t* s; uint8_t* d; };
    std::vector<F32Col> f32 = {{src.x.data(), dst.x.data()}, {src.y.data(), dst.y.data()}, {src.z.data(), dst.z.data()}};
    std::vector<U8Col> u8;
    // H-12: both LAS columns are 8-byte trivially copyable elements: gather them as raw u64.
    struct U64Col { const uint64_t* s; uint64_t* d; };
    std::vector<U64Col> u64;
    if (has_las) {
      u64.push_back({reinterpret_cast<const uint64_t*>(src.las_info.data()), reinterpret_cast<uint64_t*>(dst.las_info.data())});
    }
    if (has_gps) {
      u64.push_back({reinterpret_cast<const uint64_t*>(src.gps_time.data()), reinterpret_cast<uint64_t*>(dst.gps_time.data())});
    }
    if (has_rgb) u8.insert(u8.end(), {{src.r.data(), dst.r.data()}, {src.g.data(), dst.g.data()}, {src.b.data(), dst.b.data()}});
    if (has_norm) f32.insert(f32.end(), {{src.nx.data(), dst.nx.data()}, {src.ny.data(), dst.ny.data()}, {src.nz.data(), dst.nz.data()}});
    if (has_int) f32.push_back({src.intensity.data(), dst.intensity.data()});
    if (has_cls) u8.push_back({src.classification.data(), dst.classification.data()});
    for (size_t f = 0; f < src.scalar_fields.size(); ++f) {
      f32.push_back({src.scalar_fields[f].values.data(), dst.scalar_fields[f].values.data()});
    }
    const uint32_t* ix = idx.data();

    ThreadPool::global().parallel_for_steps(
        k, 32768, 65536,
        [&](size_t b, size_t e, uint32_t) {
          for (const auto& c : f32) {
            for (size_t i = b; i < e; ++i) c.d[i] = c.s[ix[i]];
          }
          for (const auto& c : u8) {
            for (size_t i = b; i < e; ++i) c.d[i] = c.s[ix[i]];
          }
          for (const auto& c : u64) {
            for (size_t i = b; i < e; ++i) c.d[i] = c.s[ix[i]];
          }
          if (has_lbl) {
            for (size_t i = b; i < e; ++i) dst.point_labels[i] = src.point_labels[ix[i]];
          }
        },
        cancel, progress);
    if (cancel && cancel->is_cancelled()) return;
  }

  dst.recompute_bounds();
  for (auto& sf : dst.scalar_fields) sf.recompute_stats();
}

ScalarFilterResult filter_cloud_by_scalar(
    const PointCloud& src,
    const std::string& field_name,
    float min_val,
    float max_val,
    bool split_outside,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  ScalarFilterResult res{};

  const size_t n = src.size();
  if (n == 0) {
    res.ok = true;
    res.inside.name = src.name + ".extract";
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  }

  const ScalarChannelView view = resolve_scalar_view(src, field_name, true);
  if (!view.valid()) {
    res.error = "Scalar channel not found: " + field_name;
    return res;
  }

  const float lo = std::min(min_val, max_val);
  const float hi = std::max(min_val, max_val);

  // Parallel index collection into thread-local chunks, then exact scatter
  auto& pool = ThreadPool::global();
  // H-26b: one index list per parallel_for block, concatenated in block order (keeps point order).
  const uint32_t nt = static_cast<uint32_t>(std::max<size_t>(1, pool.block_count(n, 32768)));
  std::vector<std::vector<uint32_t>> t_in(nt), t_out(nt);
  StageProgress classify(progress, "Filtering by scalar", n, 0.0f, 0.4f);
  classify.begin();

  pool.parallel_for(
      n,
      32768,
      [&](size_t b, size_t e, uint32_t widx) {
        auto& vin = t_in[widx];
        auto& vout = t_out[widx];
        vin.reserve((e - b) / 2);
        if (split_outside) vout.reserve((e - b) / 2);

        for (size_t i = b; i < e; ++i) {
          if ((i & 65535u) == 0) {
            if (cancel && cancel->is_cancelled()) return;
            classify.add(65536);
          }
          const float v = view.at(i);
          if (v >= lo && v <= hi) {
            vin.push_back(static_cast<uint32_t>(i));
          } else if (split_outside) {
            vout.push_back(static_cast<uint32_t>(i));
          }
        }
      },
      cancel);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Scalar filter cancelled";
    return res;
  }

  size_t total_in = 0, total_out = 0;
  for (uint32_t t = 0; t < nt; ++t) {
    total_in += t_in[t].size();
    total_out += t_out[t].size();
  }

  std::vector<uint32_t> idx_in;
  idx_in.reserve(total_in);
  for (uint32_t t = 0; t < nt; ++t) {
    idx_in.insert(idx_in.end(), t_in[t].begin(), t_in[t].end());
  }

  StageProgress gather(progress, "Copying points", total_in + (split_outside ? total_out : 0), 0.4f, 1.0f);
  res.inside.name = src.name + ".extract";
  copy_cloud_subset(src, idx_in, res.inside, cancel, &gather);

  if (split_outside) {
    std::vector<uint32_t> idx_out;
    idx_out.reserve(total_out);
    for (uint32_t t = 0; t < nt; ++t) {
      idx_out.insert(idx_out.end(), t_out[t].begin(), t_out[t].end());
    }
    res.outside.name = src.name + ".extract.outside";
    copy_cloud_subset(src, idx_out, res.outside, cancel, &gather);
    res.has_outside = true;
  }
  if (cancel && cancel->is_cancelled()) {
    res = ScalarFilterResult{};
    res.cancelled = true;
    res.error = "Scalar filter cancelled";
    return res;
  }

  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

PointCloud clone_cloud(const PointCloud& src, const std::string& new_name) {
  PointCloud dst = src;
  dst.name = new_name.empty() ? (src.name + " (Clone)") : new_name;
  return dst;
}

PointCloud merge_clouds(
    const std::vector<std::shared_ptr<const PointCloud>>& clouds,
    const std::string& merged_name) {
  PointCloud out;
  out.name = merged_name;
  if (clouds.empty()) return out;

  size_t total = 0;
  bool any_rgb = false;
  bool any_int = false;
  bool any_cls = false;
  bool any_las = false;
  bool any_gps = false;
  bool any_lbl = false;
  bool all_norm = true;
  std::vector<std::string> field_names;  // BL-052: union of the scalar fields, in first-seen order

  for (const auto& c : clouds) {
    if (!c || c->empty()) continue;
    any_lbl = any_lbl || c->has_labels();
    for (const auto& sf : c->scalar_fields) {
      if (std::find(field_names.begin(), field_names.end(), sf.name) == field_names.end()) field_names.push_back(sf.name);
    }
    total += c->size();
    any_rgb = any_rgb || c->has_rgb();
    any_int = any_int || c->has_intensity();
    any_cls = any_cls || c->has_classification();
    any_las = any_las || c->has_las_info();
    any_gps = any_gps || c->has_gps_time();
    all_norm = all_norm && c->has_normals();
  }
  if (total == 0) return out;

  // Use first non-empty cloud's Global Shift as the unified reference shift
  for (const auto& c : clouds) {
    if (c && !c->empty()) {
      out.global_shift = c->global_shift;
      out.crs_wkt = c->crs_wkt;
      out.las_meta = c->las_meta;
      // The GPS clock (week seconds or adjusted standard time) is that of the first cloud with times.
      if (any_gps && !c->has_gps_time()) {
        for (const auto& g : clouds) {
          if (!g || g->empty() || !g->has_gps_time()) continue;
          out.las_meta.global_encoding =
              static_cast<uint16_t>((out.las_meta.global_encoding & ~1u) | (g->las_meta.global_encoding & 1u));
          out.las_meta.gps_time_shift = compute_gps_time_display_shift(*g);
          break;
        }
      }
      break;
    }
  }

  out.resize_xyz_uninitialized(total);
  if (any_rgb) out.enable_rgb_uninitialized(total);
  if (any_int) out.enable_intensity_uninitialized(total);
  if (any_cls) out.enable_classification_uninitialized(total);
  if (any_las) out.las_info.resize_uninitialized(total);
  if (any_gps) out.gps_time.resize_uninitialized(total);
  if (all_norm) out.enable_normals_uninitialized(total);
  if (any_lbl) out.point_labels.resize(total);
  for (const auto& name : field_names) out.add_scalar_field(name, total);

  size_t off = 0;
  for (const auto& c : clouds) {
    if (!c || c->empty()) continue;
    const size_t n = c->size();
    const double dx = c->global_shift[0] - out.global_shift[0];
    const double dy = c->global_shift[1] - out.global_shift[1];
    const double dz = c->global_shift[2] - out.global_shift[2];
    const bool same_shift = (dx == 0.0 && dy == 0.0 && dz == 0.0);

    if (same_shift) {
      std::memcpy(out.x.data() + off, c->x.data(), n * sizeof(float));
      std::memcpy(out.y.data() + off, c->y.data(), n * sizeof(float));
      std::memcpy(out.z.data() + off, c->z.data(), n * sizeof(float));
    } else {
      for (size_t i = 0; i < n; ++i) {
        out.x[off + i] = static_cast<float>(static_cast<double>(c->x[i]) + dx);
        out.y[off + i] = static_cast<float>(static_cast<double>(c->y[i]) + dy);
        out.z[off + i] = static_cast<float>(static_cast<double>(c->z[i]) + dz);
      }
    }

    if (any_rgb) {
      if (c->has_rgb()) {
        std::memcpy(out.r.data() + off, c->r.data(), n);
        std::memcpy(out.g.data() + off, c->g.data(), n);
        std::memcpy(out.b.data() + off, c->b.data(), n);
      } else {
        std::memset(out.r.data() + off, 210, n);
        std::memset(out.g.data() + off, 210, n);
        std::memset(out.b.data() + off, 210, n);
      }
    }
    if (any_int) {
      if (c->has_intensity()) {
        std::memcpy(out.intensity.data() + off, c->intensity.data(), n * sizeof(float));
      } else {
        std::memset(out.intensity.data() + off, 0, n * sizeof(float));
      }
    }
    if (any_cls) {
      if (c->has_classification()) {
        std::memcpy(out.classification.data() + off, c->classification.data(), n);
      } else {
        std::memset(out.classification.data() + off, 0, n);
      }
    }
    if (any_las) {
      if (c->has_las_info()) {
        std::memcpy(out.las_info.data() + off, c->las_info.data(), n * sizeof(LasPointInfo));
      } else {
        std::fill(out.las_info.data() + off, out.las_info.data() + off + n, LasPointInfo{});
      }
    }
    if (any_gps) {
      if (c->has_gps_time()) {
        std::memcpy(out.gps_time.data() + off, c->gps_time.data(), n * sizeof(double));
      } else {
        std::fill(out.gps_time.data() + off, out.gps_time.data() + off + n, 0.0);
      }
    }
    if (all_norm) {
      std::memcpy(out.nx.data() + off, c->nx.data(), n * sizeof(float));
      std::memcpy(out.ny.data() + off, c->ny.data(), n * sizeof(float));
      std::memcpy(out.nz.data() + off, c->nz.data(), n * sizeof(float));
    }
    if (any_lbl && c->has_labels()) {
      std::copy(c->point_labels.begin(), c->point_labels.end(), out.point_labels.begin() + static_cast<std::ptrdiff_t>(off));
    }
    for (auto& dst : out.scalar_fields) {
      const ScalarField* sf = c->find_scalar_field(dst.name);
      if (sf && sf->values.size() == n) {
        std::memcpy(dst.values.data() + off, sf->values.data(), n * sizeof(float));
      } else {
        std::fill(dst.values.data() + off, dst.values.data() + off + n, std::numeric_limits<float>::quiet_NaN());
      }
    }
    off += n;
  }

  out.recompute_bounds();
  for (auto& sf : out.scalar_fields) sf.recompute_stats();
  return out;
}

void apply_transform_to_cloud(PointCloud& cloud, const double m[16]) {
  if (cloud.empty() || !m) return;

  float mf[16];
  for (int i = 0; i < 16; ++i) mf[i] = static_cast<float>(m[i]);

  // Parallel AVX2+FMA3 4x4 affine transform across all CPU cores
  ThreadPool::global().parallel_for(cloud.size(), 65536, [&](size_t b, size_t e, uint32_t) {
    transform_points_soa(
        cloud.x.data() + b,
        cloud.y.data() + b,
        cloud.z.data() + b,
        e - b,
        mf);
  });

  // Also rotate normals (upper-left 3x3) if present
  if (cloud.has_normals()) {
    float rmat[16] = {
        mf[0], mf[1], mf[2], 0.0f,
        mf[4], mf[5], mf[6], 0.0f,
        mf[8], mf[9], mf[10], 0.0f,
        0.0f,  0.0f,  0.0f,  1.0f};
    ThreadPool::global().parallel_for(cloud.size(), 65536, [&](size_t b, size_t e, uint32_t) {
      transform_points_soa(
          cloud.nx.data() + b,
          cloud.ny.data() + b,
          cloud.nz.data() + b,
          e - b,
          rmat);
    });
  }

  cloud.recompute_bounds();
}

} // namespace cnori
