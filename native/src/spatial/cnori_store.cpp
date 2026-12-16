// H-27 / ADR-0003: `.cnori` v2 writer and reader (format described in cnori/cnori_store.hpp).

#include "cnori/cnori_store.hpp"
#include "cnori_v2_format.hpp"

#include "cnori/checked_parse.hpp"
#include "cnori/checksum.hpp"
#include "cnori/file_io.hpp"
#include "cnori/platform.hpp"
#include "cnori/simd_probe.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

namespace cnori {

namespace {

constexpr char kV1Magic[8] = {'C', 'N', 'O', 'R', 'I', '0', '1', '\0'};
constexpr uint32_t kMetaVersion = 1;
constexpr uint64_t kMaxMetaBytes = uint64_t{1} << 31;
constexpr uint64_t kStagePoints = uint64_t{4} << 20;  // writer staging: <= 32 MiB per slice

using CnoriV2Header = cnori_v2::Header;
using CnoriColumnRecord = cnori_v2::ColumnRecord;
using cnori_v2::elem_bytes_of;
using cnori_v2::kMaxColumns;
using cnori_v2::kV2Magic;

constexpr uint64_t align_up(uint64_t v, uint64_t a) noexcept { return (v + a - 1) / a * a; }

// ------------------------------------------------------------------------------------------------
// Metadata blob
// ------------------------------------------------------------------------------------------------

class BlobWriter {
public:
  template <typename T>
  void put(T v) {
    raw(&v, sizeof(T));
  }
  void str(const std::string& s) {
    put<uint32_t>(static_cast<uint32_t>(s.size()));
    raw(s.data(), s.size());
  }
  void bytes(const std::vector<uint8_t>& b) {
    put<uint32_t>(static_cast<uint32_t>(b.size()));
    raw(b.data(), b.size());
  }
  template <size_t N>
  void f64s(const std::array<double, N>& a) {
    for (double d : a) put<double>(d);
  }
  void raw(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    buf.insert(buf.end(), b, b + n);
  }
  std::vector<uint8_t> buf;
};

/// Bounds-checked reader: any read past the end clears `ok()` and yields zeros / empty values.
class BlobReader {
public:
  BlobReader(const uint8_t* p, uint64_t n) : p_(p), n_(n) {}
  bool ok() const noexcept { return ok_; }
  bool at_end() const noexcept { return ok_ && pos_ == n_; }

  template <typename T>
  T get() {
    T v{};
    take(&v, sizeof(T));
    return v;
  }
  std::string str() {
    const uint32_t len = get<uint32_t>();
    std::string s;
    if (!ok_ || len > n_ - pos_) {
      ok_ = false;
      return s;
    }
    s.assign(reinterpret_cast<const char*>(p_ + pos_), len);
    pos_ += len;
    return s;
  }
  std::vector<uint8_t> bytes() {
    const uint32_t len = get<uint32_t>();
    std::vector<uint8_t> b;
    if (!ok_ || len > n_ - pos_) {
      ok_ = false;
      return b;
    }
    b.assign(p_ + pos_, p_ + pos_ + len);
    pos_ += len;
    return b;
  }
  template <size_t N>
  void f64s(std::array<double, N>& a) {
    for (double& d : a) d = get<double>();
  }
  /// False (and not ok) if `count` items of at least `min_bytes` each cannot fit in what is left:
  /// a hostile count never reaches an allocation.
  bool fits(uint64_t count, uint64_t min_bytes) {
    if (ok_ && min_bytes > 0 && count > (n_ - pos_) / min_bytes) ok_ = false;
    return ok_;
  }

private:
  void take(void* dst, size_t k) {
    if (!ok_ || k > n_ - pos_) {
      ok_ = false;
      std::memset(dst, 0, k);
      return;
    }
    std::memcpy(dst, p_ + pos_, k);
    pos_ += k;
  }
  const uint8_t* p_;
  uint64_t n_;
  uint64_t pos_ = 0;
  bool ok_ = true;
};

} // namespace

uint32_t cnori_v2::elem_bytes_of(CnoriColumnKind k) noexcept {
  switch (k) {
    case CnoriColumnKind::R:
    case CnoriColumnKind::G:
    case CnoriColumnKind::B:
    case CnoriColumnKind::Classification: return 1;
    case CnoriColumnKind::LasInfo:
    case CnoriColumnKind::GpsTime: return 8;
    case CnoriColumnKind::X:
    case CnoriColumnKind::Y:
    case CnoriColumnKind::Z:
    case CnoriColumnKind::NX:
    case CnoriColumnKind::NY:
    case CnoriColumnKind::NZ:
    case CnoriColumnKind::Intensity:
    case CnoriColumnKind::ScalarField: return 4;
  }
  return 0;  // unknown kind
}

std::vector<uint8_t> cnori_v2::write_meta(const PointCloud& c, const uint32_t* order) {
  BlobWriter w;
  w.put<uint32_t>(kMetaVersion);
  w.str(c.crs_wkt);

  const LasMetadata& lm = c.las_meta;
  w.put<int32_t>(lm.source_pdrf);
  w.put<uint16_t>(lm.global_encoding);
  w.put<uint8_t>(lm.has_quantization ? 1 : 0);
  w.f64s(lm.scale);
  w.f64s(lm.offset);
  w.put<uint32_t>(static_cast<uint32_t>(lm.crs_vlrs.size()));
  for (const LasVlr& v : lm.crs_vlrs) {
    w.str(v.user_id);
    w.put<uint16_t>(v.record_id);
    w.str(v.description);
    w.bytes(v.data);
  }

  const SensorMetadata& s = c.sensor;
  w.put<uint8_t>(s.has_pose ? 1 : 0);
  w.str(s.scan_guid);
  w.f64s(s.origin);
  w.f64s(s.transform);
  w.put<uint32_t>(s.grid_cols);
  w.put<uint32_t>(s.grid_rows);
  w.put<uint32_t>(static_cast<uint32_t>(s.images.size()));
  for (const ScanImageMetadata& im : s.images) {
    w.str(im.name);
    w.str(im.guid);
    w.str(im.representation);
    w.put<uint32_t>(im.width);
    w.put<uint32_t>(im.height);
    w.f64s(im.pose_origin);
    w.f64s(im.pose_rotation_quat);
    w.put<double>(im.focal_length);
    w.put<double>(im.pixel_width);
    w.put<double>(im.pixel_height);
  }

  w.put<uint32_t>(static_cast<uint32_t>(c.scalar_fields.size()));
  for (const ScalarField& sf : c.scalar_fields) w.str(sf.name);

  // Labels in node order, like every column.
  w.put<uint8_t>(c.has_labels() ? 1 : 0);
  if (c.has_labels()) {
    for (size_t i = 0; i < c.point_labels.size(); ++i) w.str(c.point_labels[order ? order[i] : i]);
  }
  return std::move(w.buf);
}

cnori_v2::Header cnori_v2::make_header(uint64_t n, uint32_t node_count, uint32_t max_depth, uint32_t column_count,
                                       const std::array<double, 3>& global_shift, const AABB3f& lb,
                                       const float root_min[3], float root_size, float scalar_min, float scalar_max) {
  Header hdr{};
  std::memcpy(hdr.magic, kV2Magic, 8);
  hdr.version = kCnoriV2Version;
  hdr.header_bytes = sizeof(Header);
  hdr.total_points = n;
  hdr.node_count = node_count;
  hdr.max_depth = max_depth;
  hdr.column_count = column_count;
  for (int k = 0; k < 3; ++k) hdr.global_shift[k] = global_shift[static_cast<size_t>(k)];
  const float bounds[6] = {lb.min_x, lb.min_y, lb.min_z, lb.max_x, lb.max_y, lb.max_z};
  std::memcpy(hdr.local_bounds, bounds, sizeof(bounds));
  std::memcpy(hdr.root_min, root_min, sizeof(hdr.root_min));
  hdr.root_size = root_size;
  hdr.scalar_min = scalar_min;
  hdr.scalar_max = scalar_max;
  return hdr;
}

void cnori_v2::plan_layout(Header& hdr, std::vector<ColumnRecord>& recs, uint64_t meta_bytes) {
  hdr.meta_offset = sizeof(Header);
  hdr.meta_bytes = meta_bytes;
  hdr.columns_offset = align_up(hdr.meta_offset + hdr.meta_bytes, 8);
  hdr.nodes_offset = align_up(hdr.columns_offset + uint64_t{hdr.column_count} * sizeof(ColumnRecord), 8);
  hdr.node_crc_offset = align_up(hdr.nodes_offset + uint64_t{hdr.node_count} * sizeof(OctreeNodeRecord), 8);
  hdr.data_offset = align_up(hdr.node_crc_offset + uint64_t{hdr.node_count} * 4, 64);
  uint64_t data_end = hdr.data_offset;
  for (ColumnRecord& r : recs) {
    r.elem_bytes = elem_bytes_of(static_cast<CnoriColumnKind>(r.kind));
    r.offset = align_up(data_end, 64);
    r.bytes = uint64_t{r.elem_bytes} * hdr.total_points;
    data_end = r.offset + r.bytes;
  }
  hdr.file_bytes = data_end;
}

std::vector<uint8_t> cnori_v2::seal_tables(Header& hdr, const std::vector<uint8_t>& meta,
                                           const std::vector<ColumnRecord>& recs, const OctreeNodeRecord* nodes,
                                           const uint32_t* node_crc) {
  std::vector<uint8_t> tables(static_cast<size_t>(hdr.data_offset - hdr.meta_offset), 0);
  auto put = [&](uint64_t file_off, const void* src, size_t len) {
    if (len) std::memcpy(tables.data() + (file_off - hdr.meta_offset), src, len);
  };
  put(hdr.meta_offset, meta.data(), meta.size());
  put(hdr.columns_offset, recs.data(), recs.size() * sizeof(ColumnRecord));
  put(hdr.nodes_offset, nodes, size_t{hdr.node_count} * sizeof(OctreeNodeRecord));
  put(hdr.node_crc_offset, node_crc, size_t{hdr.node_count} * 4);
  hdr.tables_crc = crc32c(tables.data(), tables.size());
  hdr.header_crc = 0;
  hdr.header_crc = crc32c(&hdr, sizeof(hdr));
  return tables;
}

namespace {

/// Parses the metadata blob into `c`; `sf_names` receives the scalar-field names in column order.
bool read_meta(const uint8_t* p, uint64_t n, uint64_t total_points, PointCloud& c, std::vector<std::string>& sf_names,
               std::string& err) {
  BlobReader r(p, n);
  if (r.get<uint32_t>() != kMetaVersion) {
    err = "unsupported metadata version";
    return false;
  }
  c.crs_wkt = r.str();

  LasMetadata& lm = c.las_meta;
  lm.source_pdrf = r.get<int32_t>();
  lm.global_encoding = r.get<uint16_t>();
  lm.has_quantization = r.get<uint8_t>() != 0;
  r.f64s(lm.scale);
  r.f64s(lm.offset);
  const uint32_t vlr_count = r.get<uint32_t>();
  if (!r.fits(vlr_count, 14)) {
    err = "VLR count exceeds the metadata";
    return false;
  }
  lm.crs_vlrs.resize(vlr_count);
  for (LasVlr& v : lm.crs_vlrs) {
    v.user_id = r.str();
    v.record_id = r.get<uint16_t>();
    v.description = r.str();
    v.data = r.bytes();
  }

  SensorMetadata& s = c.sensor;
  s.has_pose = r.get<uint8_t>() != 0;
  s.scan_guid = r.str();
  r.f64s(s.origin);
  r.f64s(s.transform);
  s.grid_cols = r.get<uint32_t>();
  s.grid_rows = r.get<uint32_t>();
  const uint32_t image_count = r.get<uint32_t>();
  if (!r.fits(image_count, 12 + 8 + 8 * (3 + 4 + 3))) {
    err = "scan image count exceeds the metadata";
    return false;
  }
  s.images.resize(image_count);
  for (ScanImageMetadata& im : s.images) {
    im.name = r.str();
    im.guid = r.str();
    im.representation = r.str();
    im.width = r.get<uint32_t>();
    im.height = r.get<uint32_t>();
    r.f64s(im.pose_origin);
    r.f64s(im.pose_rotation_quat);
    im.focal_length = r.get<double>();
    im.pixel_width = r.get<double>();
    im.pixel_height = r.get<double>();
  }

  const uint32_t sf_count = r.get<uint32_t>();
  if (!r.fits(sf_count, 4)) {
    err = "scalar field count exceeds the metadata";
    return false;
  }
  sf_names.resize(sf_count);
  for (std::string& name : sf_names) name = r.str();

  if (r.get<uint8_t>() != 0) {
    if (!r.fits(total_points, 4)) {
      err = "label count exceeds the metadata";
      return false;
    }
    c.point_labels.resize(static_cast<size_t>(total_points));
    for (std::string& l : c.point_labels) l = r.str();
  }
  if (!r.at_end()) {
    err = r.ok() ? "trailing bytes after the metadata" : "metadata is truncated";
    return false;
  }
  return true;
}

// ------------------------------------------------------------------------------------------------
// Columns
// ------------------------------------------------------------------------------------------------

/// One column as the writer sees it: element `i` of the cloud is at `base + i * elem`.
struct WriteColumn {
  CnoriColumnKind kind;
  const uint8_t* base;
  float stat_min = 0.0f;
  float stat_max = 0.0f;
  uint32_t flags = 0;
};

template <typename T>
void gather(const uint8_t* base, const uint32_t* ids, uint8_t* dst, uint32_t cnt) noexcept {
  const T* src = reinterpret_cast<const T*>(base);
  for (uint32_t k = 0; k < cnt; ++k) std::memcpy(dst + size_t{k} * sizeof(T), src + ids[k], sizeof(T));
}

void gather_any(uint32_t elem, const uint8_t* base, const uint32_t* ids, uint8_t* dst, uint32_t cnt) noexcept {
  switch (elem) {
    case 1: gather<uint8_t>(base, ids, dst, cnt); break;
    case 4: gather<uint32_t>(base, ids, dst, cnt); break;
    default: gather<uint64_t>(base, ids, dst, cnt); break;
  }
}

std::vector<WriteColumn> write_columns(const PointCloud& c) {
  std::vector<WriteColumn> cols;
  auto add = [&](CnoriColumnKind k, const void* p) { cols.push_back({k, static_cast<const uint8_t*>(p)}); };
  add(CnoriColumnKind::X, c.x.data());
  add(CnoriColumnKind::Y, c.y.data());
  add(CnoriColumnKind::Z, c.z.data());
  if (c.has_rgb()) {
    add(CnoriColumnKind::R, c.r.data());
    add(CnoriColumnKind::G, c.g.data());
    add(CnoriColumnKind::B, c.b.data());
  }
  if (c.has_normals()) {
    add(CnoriColumnKind::NX, c.nx.data());
    add(CnoriColumnKind::NY, c.ny.data());
    add(CnoriColumnKind::NZ, c.nz.data());
  }
  if (c.has_intensity()) add(CnoriColumnKind::Intensity, c.intensity.data());
  if (c.has_classification()) add(CnoriColumnKind::Classification, c.classification.data());
  if (c.has_las_info()) add(CnoriColumnKind::LasInfo, c.las_info.data());
  if (c.has_gps_time()) add(CnoriColumnKind::GpsTime, c.gps_time.data());
  for (const ScalarField& sf : c.scalar_fields) {
    WriteColumn wc{CnoriColumnKind::ScalarField, reinterpret_cast<const uint8_t*>(sf.values.data())};
    // Stats are always stored valid, so a save does not depend on whether they were computed.
    MinMaxResult mm;
    mm.min_val = sf.min_val;
    mm.max_val = sf.max_val;
    mm.valid = sf.stats_valid;
    if (!sf.stats_valid) mm = compute_minmax_f32(sf.values.data(), sf.values.size());
    wc.stat_min = mm.min_val;
    wc.stat_max = mm.max_val;
    wc.flags = mm.valid ? 1u : 0u;
    cols.push_back(wc);
  }
  return cols;
}

void set_error(std::string* err, const std::string& msg) {
  if (err) *err = msg;
}

} // namespace

// ------------------------------------------------------------------------------------------------
// Writer
// ------------------------------------------------------------------------------------------------

bool octree_indexes_cloud(const OctreeIndex& octree, const PointCloud& cloud) noexcept {
  return !octree.is_mmap_backed && octree.source && octree.total_points == cloud.size() &&
         octree.order_size() == cloud.size() && octree.source->x.shares_storage_with(cloud.x) &&
         octree.source->y.shares_storage_with(cloud.y) && octree.source->z.shares_storage_with(cloud.z);
}

bool save_cnori(const PointCloud& cloud, const OctreeIndex* octree, const std::string& path, std::string* err,
                const CancellationToken* cancel, ProgressReporter* progress) {
  const uint64_t n = cloud.size();
  if (n == 0) {
    set_error(err, "Cannot save an empty point cloud as .cnori");
    return false;
  }
  if (n > std::numeric_limits<uint32_t>::max()) {
    set_error(err, ".cnori v2 stores at most 2^32 - 1 points per cloud");
    return false;
  }
  for (const ScalarField& sf : cloud.scalar_fields) {
    if (sf.values.size() != n) {
      set_error(err, "Scalar field '" + sf.name + "' does not have one value per point");
      return false;
    }
  }

  // The node order: the given octree's, or one built here (point positions changed since).
  OctreeBuildResult built;
  float write_from = 0.0f;
  if (!octree || !octree_indexes_cloud(*octree, cloud)) {
    ProgressReporter sub = sub_progress(progress, 0.0f, 0.4f);
    built = build_morton_octree(cloud, {}, cancel, progress ? &sub : nullptr);
    if (!built.ok || !built.octree) {
      if (built.cancelled || (cancel && cancel->is_cancelled())) {
        set_error(err, kWriteCancelled);
      } else {
        set_error(err, "Octree build for .cnori failed: " + built.error);
      }
      return false;
    }
    octree = built.octree.get();
    write_from = 0.4f;
  }
  const OctreeIndex& oct = *octree;
  // nullptr: the identity order (H-27c, a cloud opened from v2 is already in node order).
  const uint32_t* order = oct.identity_order ? nullptr : oct.point_order.data();
  const uint32_t node_count = static_cast<uint32_t>(oct.nodes.size());

  // Every non-empty node's points are the next slots in node order (the builder's layout).
  std::vector<uint64_t> first(node_count, 0);
  {
    uint64_t expect = 0;
    for (uint32_t i = 0; i < node_count; ++i) {
      const OctreeNodeRecord& nd = oct.nodes[i];
      first[i] = expect;
      if (nd.point_count == 0) continue;
      if (nd.payload_byte_offset != expect * sizeof(GpuPoint20)) {
        set_error(err, "Octree node layout is not contiguous; cannot write .cnori");
        return false;
      }
      expect += nd.point_count;
    }
    if (expect != n) {
      set_error(err, "Octree does not cover the cloud; cannot write .cnori");
      return false;
    }
  }

  const std::vector<WriteColumn> cols = write_columns(cloud);
  if (cols.size() > kMaxColumns) {  // the reader refuses such a file: do not write it
    set_error(err, "Too many scalar fields for .cnori (" + std::to_string(cloud.scalar_fields.size()) + ")");
    return false;
  }
  const std::vector<uint8_t> meta = cnori_v2::write_meta(cloud, order);

  CnoriV2Header hdr = cnori_v2::make_header(n, node_count, oct.max_depth, static_cast<uint32_t>(cols.size()),
                                            cloud.global_shift, oct.local_bounds, oct.root_min, oct.root_size,
                                            oct.scalar_min, oct.scalar_max);
  std::vector<CnoriColumnRecord> recs(cols.size());
  for (size_t c = 0; c < cols.size(); ++c) {
    recs[c].kind = static_cast<uint32_t>(cols[c].kind);
    recs[c].stat_min = cols[c].stat_min;
    recs[c].stat_max = cols[c].stat_max;
    recs[c].flags = cols[c].flags;
  }
  cnori_v2::plan_layout(hdr, recs, meta.size());
  uint64_t data_bytes = 0;
  for (const CnoriColumnRecord& r : recs) data_bytes += r.bytes;

  StagedFile staged(path);
  std::ofstream ofs(staged.temp_path(), std::ios::binary | std::ios::trunc);
  if (!ofs) {
    set_error(err, "Failed to open .cnori file for writing: " + path);
    return false;
  }

  WriteProgress wp(cancel, progress, "Writing .cnori", data_bytes, write_from, 1.0f);
  wp.begin();

  // Placeholder for the header and tables: written last, once the node checksums are known.
  {
    const std::vector<char> zeros(static_cast<size_t>(hdr.data_offset), 0);
    ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  }
  uint64_t pos = hdr.data_offset;
  uint64_t done = 0;

  std::vector<uint32_t> node_crc(node_count, 0);
  std::vector<uint8_t> stage;
  std::vector<uint32_t> batch;  // nodes of the current slice
  for (size_t c = 0; c < cols.size(); ++c) {
    const CnoriColumnRecord& r = recs[c];
    const uint32_t elem = r.elem_bytes;
    const WriteColumn& wc = cols[c];
    if (r.offset > pos) {
      const char pad[64] = {};
      ofs.write(pad, static_cast<std::streamsize>(r.offset - pos));
      pos = r.offset;
    }
    uint64_t batch_points = 0;
    auto flush = [&]() {
      if (batch.empty()) return;
      const uint64_t base_slot = first[batch.front()];
      stage.resize(static_cast<size_t>(batch_points * elem));
      ThreadPool::global().parallel_for(batch.size(), 1, [&](size_t b, size_t e, uint32_t) {
        for (size_t k = b; k < e; ++k) {
          const uint32_t nid = batch[k];
          const uint32_t cnt = oct.nodes[nid].point_count;
          uint8_t* dst = stage.data() + (first[nid] - base_slot) * elem;
          if (order) {
            gather_any(elem, wc.base, order + first[nid], dst, cnt);
          } else {
            std::memcpy(dst, wc.base + first[nid] * elem, size_t{cnt} * elem);
          }
          node_crc[nid] = crc32c(dst, size_t{cnt} * elem, node_crc[nid]);
        }
      });
      ofs.write(reinterpret_cast<const char*>(stage.data()), static_cast<std::streamsize>(stage.size()));
      pos += stage.size();
      done += stage.size();
      batch.clear();
      batch_points = 0;
    };
    for (uint32_t nid = 0; nid < node_count; ++nid) {
      const uint32_t cnt = oct.nodes[nid].point_count;
      if (cnt == 0) continue;
      if (batch_points + cnt > kStagePoints && !batch.empty()) {
        flush();
        if (!wp.poll(done)) {
          set_error(err, kWriteCancelled);
          return false;
        }
      }
      batch.push_back(nid);
      batch_points += cnt;
    }
    flush();
    if (!wp.poll(done)) {
      set_error(err, kWriteCancelled);
      return false;
    }
  }
  if (pos != hdr.file_bytes) {
    set_error(err, "Internal error: .cnori column layout mismatch");
    return false;
  }

  // Tables region [meta_offset, data_offset): meta, column table, node table, node CRCs.
  const std::vector<uint8_t> tables = cnori_v2::seal_tables(hdr, meta, recs, oct.nodes.data(), node_crc.data());

  ofs.seekp(0);
  ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  ofs.write(reinterpret_cast<const char*>(tables.data()), static_cast<std::streamsize>(tables.size()));
  ofs.close();
  if (!ofs) {
    set_error(err, "Failed while writing .cnori: " + path);
    return false;
  }
  return wp.commit(staged, err);
}

// ------------------------------------------------------------------------------------------------
// Reader
// ------------------------------------------------------------------------------------------------

namespace {

CnoriOpenResult open_v2(const std::shared_ptr<MappedFile>& mapping, const std::string& path,
                        const CancellationToken* cancel, ProgressReporter* progress, bool defer_node_checks) {
  const MappedFile& mf = *mapping;
  CnoriOpenResult res;
  res.format_version = 2;
  const uint8_t* file = mf.data();
  const uint64_t size = mf.size();
  auto fail = [&](const std::string& why) {
    res.error = "Corrupt .cnori (" + why + "): " + path;
    return std::move(res);
  };

  if (size < sizeof(CnoriV2Header)) return fail("truncated header");
  CnoriV2Header hdr{};
  std::memcpy(&hdr, file, sizeof(hdr));
  if (hdr.version != kCnoriV2Version) {
    res.error = "Unsupported .cnori format version: " + std::to_string(hdr.version);
    return res;
  }
  if (hdr.header_bytes != sizeof(CnoriV2Header)) return fail("header size");
  {
    CnoriV2Header h = hdr;
    h.header_crc = 0;
    if (crc32c(&h, sizeof(h)) != hdr.header_crc) return fail("header checksum mismatch");
  }
  if (hdr.file_bytes != size) return fail("file size does not match the header (truncated or extended)");
  const uint64_t n = hdr.total_points;
  if (n == 0 || n > std::numeric_limits<uint32_t>::max()) return fail("point count");
  if (hdr.column_count < 3 || hdr.column_count > kMaxColumns) return fail("column count");  // x, y, z at least

  // Sections in order, inside [header, data_offset), and the data inside the file.
  uint64_t cols_bytes = 0, nodes_bytes = 0, crc_bytes = 0;
  if (!checked_mul(hdr.column_count, sizeof(CnoriColumnRecord), cols_bytes) ||
      !checked_mul(hdr.node_count, sizeof(OctreeNodeRecord), nodes_bytes) || !checked_mul(hdr.node_count, 4, crc_bytes)) {
    return fail("table sizes");
  }
  if (hdr.meta_offset != sizeof(CnoriV2Header) || hdr.meta_bytes > kMaxMetaBytes ||
      !range_ok(hdr.meta_offset, hdr.meta_bytes, hdr.columns_offset) ||
      !range_ok(hdr.columns_offset, cols_bytes, hdr.nodes_offset) ||
      !range_ok(hdr.nodes_offset, nodes_bytes, hdr.node_crc_offset) ||
      !range_ok(hdr.node_crc_offset, crc_bytes, hdr.data_offset) || hdr.data_offset > size ||
      hdr.node_count == 0 || hdr.columns_offset % 8 != 0 || hdr.nodes_offset % 8 != 0 || hdr.node_crc_offset % 4 != 0) {
    return fail("section offsets");
  }
  if (crc32c(file + hdr.meta_offset, static_cast<size_t>(hdr.data_offset - hdr.meta_offset)) != hdr.tables_crc) {
    return fail("table checksum mismatch");
  }

  // Column table.
  std::vector<CnoriColumnRecord> recs(hdr.column_count);
  std::memcpy(recs.data(), file + hdr.columns_offset, static_cast<size_t>(cols_bytes));
  std::array<int, 16> seen{};  // index by kind; -1 / count
  size_t sf_columns = 0;
  // Columns are laid out in table order, 64-aligned and disjoint (as the writer lays them out), so
  // the cloud allocated below is never larger than the file's data section: aliased columns would
  // let a small file request gigabytes.
  uint64_t prev_end = hdr.data_offset;
  for (size_t c = 0; c < recs.size(); ++c) {
    const CnoriColumnRecord& r = recs[c];
    const auto kind = static_cast<CnoriColumnKind>(r.kind);
    const uint32_t elem = r.kind < seen.size() ? elem_bytes_of(kind) : 0;
    uint64_t bytes = 0;
    if (elem == 0 || r.elem_bytes != elem) return fail("unknown column kind " + std::to_string(r.kind));
    if (!checked_mul(n, elem, bytes) || r.bytes != bytes || r.offset < prev_end || r.offset % 64 != 0 ||
        !range_ok(r.offset, bytes, size)) {
      return fail("column " + std::to_string(c) + " range");
    }
    prev_end = r.offset + bytes;
    if (kind == CnoriColumnKind::ScalarField) {
      ++sf_columns;
    } else if (seen[r.kind]++ != 0) {
      return fail("duplicate column kind " + std::to_string(r.kind));
    }
  }
  auto has = [&](CnoriColumnKind k) { return seen[static_cast<size_t>(k)] != 0; };
  if (!has(CnoriColumnKind::X) || !has(CnoriColumnKind::Y) || !has(CnoriColumnKind::Z)) {
    return fail("missing x / y / z column");
  }
  if (has(CnoriColumnKind::R) != has(CnoriColumnKind::G) || has(CnoriColumnKind::R) != has(CnoriColumnKind::B) ||
      has(CnoriColumnKind::NX) != has(CnoriColumnKind::NY) || has(CnoriColumnKind::NX) != has(CnoriColumnKind::NZ)) {
    return fail("partial RGB or normal columns");
  }

  // Metadata.
  PointCloud cloud;
  std::vector<std::string> sf_names;
  {
    std::string why;
    if (!read_meta(file + hdr.meta_offset, hdr.meta_bytes, n, cloud, sf_names, why)) return fail(why);
    if (sf_names.size() != sf_columns) return fail("scalar field names do not match the columns");
  }

  // Node table: links point forward, non-empty nodes tile [0, n) contiguously in node order.
  auto tree = std::make_shared<OctreeIndex>();
  tree->nodes.resize(hdr.node_count);
  std::memcpy(tree->nodes.data(), file + hdr.nodes_offset, static_cast<size_t>(nodes_bytes));
  std::vector<uint32_t> node_crc(hdr.node_count);
  std::memcpy(node_crc.data(), file + hdr.node_crc_offset, static_cast<size_t>(crc_bytes));
  std::vector<uint64_t> first(hdr.node_count, 0);
  {
    uint64_t expect = 0;
    for (uint32_t i = 0; i < hdr.node_count; ++i) {
      const OctreeNodeRecord& nd = tree->nodes[i];
      const bool children_ok =
          nd.child_count <= 8 && (nd.child_count == 0 || (nd.first_child_index > i &&
                                                          uint64_t{nd.first_child_index} + nd.child_count <= hdr.node_count));
      first[i] = expect;
      if (!children_ok) return fail("node " + std::to_string(i) + " links");
      if (nd.point_count == 0) continue;
      if (nd.payload_byte_offset != expect * sizeof(GpuPoint20) || nd.point_count > n - expect) {
        return fail("node " + std::to_string(i) + " point range");
      }
      expect += nd.point_count;
    }
    if (expect != n) return fail("nodes do not cover every point");
  }

  // Every node's CRC over its slices of every column (in table order). A full open verifies them
  // all now, in parallel, reading the bytes once from the mapping (nothing is copied). A deferred
  // open (BL-076) leaves them to the octree (each node on first read) and `finish_cnori_open`.
  std::vector<CnoriNodeVerifier::Column> vcols;
  vcols.reserve(recs.size());
  for (const CnoriColumnRecord& r : recs) vcols.push_back({r.offset, r.elem_bytes});
  std::vector<uint32_t> counts(hdr.node_count);
  for (uint32_t i = 0; i < hdr.node_count; ++i) counts[i] = tree->nodes[i].point_count;
  auto verifier = std::make_shared<CnoriNodeVerifier>(mapping, file, std::move(vcols), std::move(first),
                                                      std::move(counts), std::move(node_crc));
  if (!defer_node_checks) {
    bool cancelled = false;
    int64_t bad_node = -1;
    if (!verifier->verify_all(cancel, progress, &cancelled, &bad_node)) {
      if (cancelled) {
        res.cancelled = true;
        res.error = "Opening .cnori cancelled";
        return res;
      }
      return fail("checksum mismatch in node " + std::to_string(bad_node));
    }
  }

  // H-27c: the cloud's columns are read-only views of the mapping (the file is in node order, so
  // slot k is point k). A write copies only the column it touches; the views keep the mapping
  // alive, so the cloud outlives this function and a later save may replace the file.
  {
    const std::shared_ptr<const void> keep = mapping;
    const size_t count = static_cast<size_t>(n);
    const auto view = [&](auto& col, const CnoriColumnRecord& r) {
      using T = typename std::remove_reference_t<decltype(col)>::value_type;
      col = CowColumn<T>::external(keep, reinterpret_cast<const T*>(file + r.offset), count);
    };
    cloud.scalar_fields.reserve(sf_columns);
    size_t sf = 0;
    for (const CnoriColumnRecord& r : recs) {
      switch (static_cast<CnoriColumnKind>(r.kind)) {
        case CnoriColumnKind::X: view(cloud.x, r); break;
        case CnoriColumnKind::Y: view(cloud.y, r); break;
        case CnoriColumnKind::Z: view(cloud.z, r); break;
        case CnoriColumnKind::R: view(cloud.r, r); break;
        case CnoriColumnKind::G: view(cloud.g, r); break;
        case CnoriColumnKind::B: view(cloud.b, r); break;
        case CnoriColumnKind::NX: view(cloud.nx, r); break;
        case CnoriColumnKind::NY: view(cloud.ny, r); break;
        case CnoriColumnKind::NZ: view(cloud.nz, r); break;
        case CnoriColumnKind::Intensity: view(cloud.intensity, r); break;
        case CnoriColumnKind::Classification: view(cloud.classification, r); break;
        case CnoriColumnKind::LasInfo: view(cloud.las_info, r); break;
        case CnoriColumnKind::GpsTime: view(cloud.gps_time, r); break;
        case CnoriColumnKind::ScalarField: {
          ScalarField f;
          f.name = sf_names[sf++];
          view(f.values, r);
          f.min_val = r.stat_min;
          f.max_val = r.stat_max;
          f.stats_valid = (r.flags & 1u) != 0;
          cloud.scalar_fields.push_back(std::move(f));
          break;
        }
      }
    }
  }
  tree->identity_order = true;  // no 4 B/pt order array

  if (!defer_node_checks) {
    for (ScalarField& f : cloud.scalar_fields) {
      if (!f.stats_valid) f.recompute_stats();
    }
  }
  cloud.name = utf8_stem(path);
  cloud.source_path = path;
  cloud.global_shift = {hdr.global_shift[0], hdr.global_shift[1], hdr.global_shift[2]};
  cloud.bounds.min_x = hdr.local_bounds[0];
  cloud.bounds.min_y = hdr.local_bounds[1];
  cloud.bounds.min_z = hdr.local_bounds[2];
  cloud.bounds.max_x = hdr.local_bounds[3];
  cloud.bounds.max_y = hdr.local_bounds[4];
  cloud.bounds.max_z = hdr.local_bounds[5];
  cloud.bounds.valid = true;

  tree->name = cloud.name;
  tree->source_path = path;
  tree->total_points = n;
  tree->max_depth = hdr.max_depth;
  tree->global_shift = cloud.global_shift;
  tree->local_bounds = cloud.bounds;
  std::memcpy(tree->root_min, hdr.root_min, sizeof(hdr.root_min));
  tree->root_size = hdr.root_size;
  tree->scalar_min = hdr.scalar_min;
  tree->scalar_max = hdr.scalar_max;
  tree->has_rgb = cloud.has_rgb();
  tree->has_intensity = cloud.has_intensity();
  // The octree reads the cloud's own columns (shared, copy-on-write), exactly as after a build.
  auto snapshot = std::make_shared<PointCloud>();
  snapshot->x = cloud.x;
  snapshot->y = cloud.y;
  snapshot->z = cloud.z;
  if (tree->has_rgb) {
    snapshot->r = cloud.r;
    snapshot->g = cloud.g;
    snapshot->b = cloud.b;
  }
  if (tree->has_intensity) snapshot->intensity = cloud.intensity;
  snapshot->freeze();
  tree->source = std::move(snapshot);

  if (defer_node_checks) {
    tree->verifier = verifier;
    res.verifier = std::move(verifier);
  }
  res.cloud = std::move(cloud);
  res.has_cloud = true;
  res.octree = std::move(tree);
  res.ok = true;
  return res;
}

} // namespace

CnoriOpenResult open_cnori(const std::string& path, const CancellationToken* cancel, ProgressReporter* progress,
                           const CnoriOpenOptions& opts) {
  const double t0 = now_seconds();
  char magic[8] = {};
  {
    std::ifstream in(utf8_path(path), std::ios::binary);
    if (!in) {
      CnoriOpenResult res;
      res.error = "Failed to open .cnori file: " + path;
      return res;
    }
    in.read(magic, 8);
    if (in.gcount() != 8) {
      CnoriOpenResult res;
      res.error = "Invalid or truncated .cnori file: " + path;
      return res;
    }
  }
  CnoriOpenResult res;
  if (std::memcmp(magic, kV1Magic, 8) == 0) {
    OctreeBuildResult v1 = open_cnori_cache(path);
    res.format_version = 1;
    res.ok = v1.ok;
    res.error = v1.error;
    res.octree = std::move(v1.octree);
  } else if (std::memcmp(magic, kV2Magic, 8) == 0) {
    auto mf = std::make_shared<MappedFile>();
    std::string map_err;
    if (!mf->open(path, &map_err)) {
      res.error = map_err;
      return res;
    }
    res = open_v2(mf, path, cancel, progress, opts.defer_node_checks);
  } else {
    res.error = "Invalid .cnori magic header: " + path;
  }
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

CnoriOpenResult finish_cnori_open(CnoriOpenResult&& opened, const CancellationToken* cancel, ProgressReporter* progress) {
  CnoriOpenResult res = std::move(opened);
  if (!res.ok || !res.verifier) return res;
  const double t0 = now_seconds();
  bool cancelled = false;
  int64_t bad_node = -1;
  const bool intact = res.verifier->verify_all(cancel, progress, &cancelled, &bad_node);
  res.elapsed_ms += (now_seconds() - t0) * 1000.0;
  if (!intact) {
    // The octree keeps its verifier: its damaged nodes stay hidden for as long as it is shown.
    const std::string path = res.cloud.source_path;
    res.ok = false;
    res.has_cloud = false;
    res.cloud = PointCloud{};
    res.cancelled = cancelled;
    res.error = cancelled ? "Verifying .cnori cancelled"
                          : "Corrupt .cnori (checksum mismatch in node " + std::to_string(bad_node) + "): " + path;
    return res;
  }
  for (ScalarField& f : res.cloud.scalar_fields) {
    if (!f.stats_valid) f.recompute_stats();
  }
  res.verifier.reset();
  return res;
}

// ------------------------------------------------------------------------------------------------
// BL-076: per-node integrity checks
// ------------------------------------------------------------------------------------------------

CnoriNodeVerifier::CnoriNodeVerifier(std::shared_ptr<const void> keep_alive, const uint8_t* file,
                                     std::vector<Column> columns, std::vector<uint64_t> first,
                                     std::vector<uint32_t> counts, std::vector<uint32_t> crcs)
    : keep_alive_(std::move(keep_alive)),
      file_(file),
      columns_(std::move(columns)),
      first_(std::move(first)),
      counts_(std::move(counts)),
      crcs_(std::move(crcs)),
      state_(new std::atomic<uint8_t>[counts_.size()]) {
  for (size_t i = 0; i < counts_.size(); ++i) state_[i].store(kUnknown, std::memory_order_relaxed);
}

uint8_t CnoriNodeVerifier::check(uint32_t i) const noexcept {
  const uint8_t known = state_[i].load(std::memory_order_acquire);
  if (known != kUnknown) return known;
  uint32_t crc = 0;
  const size_t cnt = counts_[i];
  for (const Column& c : columns_) crc = crc32c(file_ + c.offset + first_[i] * c.elem_bytes, cnt * c.elem_bytes, crc);
  const uint8_t st = crc == crcs_[i] ? kIntact : kDamaged;
  state_[i].store(st, std::memory_order_release);  // two racing checks store the same outcome
  return st;
}

bool CnoriNodeVerifier::verify_node(uint32_t node_id) const noexcept {
  if (node_id >= counts_.size()) return false;
  if (all_intact_.load(std::memory_order_acquire)) return true;
  return check(node_id) == kIntact;
}

bool CnoriNodeVerifier::verify_all(const CancellationToken* cancel, ProgressReporter* progress, bool* cancelled,
                                   int64_t* bad_node) const {
  if (cancelled) *cancelled = false;
  if (bad_node) *bad_node = -1;
  if (all_intact()) return true;
  uint64_t total = 0;
  for (const uint32_t c : counts_) total += c;
  std::atomic<int64_t> bad{-1};
  StageProgress stage(progress, "Verifying .cnori", total);
  stage.begin();
  ThreadPool::global().parallel_for(
      counts_.size(), 1,
      [&](size_t b, size_t e, uint32_t) {
        // BL-091: a bulk check does not keep the whole file resident; tiles fault back what
        // they draw.
        MappedColumnReleaser release(file_, columns_);
        for (size_t i = b; i < e; ++i) {
          if ((cancel && cancel->is_cancelled()) || bad.load(std::memory_order_relaxed) >= 0) return;
          if (check(static_cast<uint32_t>(i)) != kIntact) {
            int64_t none = -1;
            bad.compare_exchange_strong(none, static_cast<int64_t>(i));
            return;
          }
          stage.add(counts_[i]);
          release.add(first_[i], counts_[i]);
        }
      },
      cancel);
  if (bad.load() >= 0) {
    if (bad_node) *bad_node = bad.load();
    return false;
  }
  if (cancel && cancel->is_cancelled()) {
    if (cancelled) *cancelled = true;
    return false;
  }
  stage.finish();
  all_intact_.store(true, std::memory_order_release);
  return true;
}

V1Conversion cloud_from_v1_octree(const OctreeIndex& v1) {
  V1Conversion out;
  const uint64_t n = v1.total_points;
  if (!v1.is_mmap_backed || n == 0 || n > std::numeric_limits<uint32_t>::max()) {
    out.error = "Not a v1 .cnori octree";
    return out;
  }
  PointCloud& c = out.cloud;
  c.name = v1.name;
  c.source_path = v1.source_path;
  c.global_shift = v1.global_shift;
  c.bounds = v1.local_bounds;
  c.resize_xyz_uninitialized(static_cast<size_t>(n));
  if (v1.has_rgb) c.enable_rgb_uninitialized(static_cast<size_t>(n));
  if (v1.has_intensity) c.enable_intensity_uninitialized(static_cast<size_t>(n));

  // The payload must be tiled by the nodes in order, the layout the v2 writer needs.
  uint64_t expect = 0;
  for (uint32_t i = 0; i < v1.nodes.size(); ++i) {
    const OctreeNodeRecord& nd = v1.nodes[i];
    if (nd.point_count == 0) continue;
    if (nd.payload_byte_offset != expect * sizeof(GpuPoint20) || v1.node_point_count(i) != nd.point_count) {
      out.error = "v1 .cnori payload is not laid out node by node";
      return out;
    }
    expect += nd.point_count;
  }
  if (expect != n) {
    out.error = "v1 .cnori nodes do not cover the payload";
    return out;
  }
  float* px = c.x.data();
  float* py = c.y.data();
  float* pz = c.z.data();
  uint8_t* pr = v1.has_rgb ? c.r.data() : nullptr;
  uint8_t* pg = v1.has_rgb ? c.g.data() : nullptr;
  uint8_t* pb = v1.has_rgb ? c.b.data() : nullptr;
  float* pi = v1.has_intensity ? c.intensity.data() : nullptr;
  ThreadPool::global().parallel_for(v1.nodes.size(), 1, [&](size_t b, size_t e, uint32_t) {
    std::vector<GpuPoint20> scratch;
    for (size_t i = b; i < e; ++i) {
      uint32_t cnt = 0;
      const GpuPoint20* p = v1.node_points(static_cast<uint32_t>(i), cnt, scratch);
      const uint64_t s0 = v1.nodes[i].payload_byte_offset / sizeof(GpuPoint20);
      for (uint32_t k = 0; k < cnt; ++k) {
        const size_t s = static_cast<size_t>(s0 + k);
        px[s] = p[k].x;
        py[s] = p[k].y;
        pz[s] = p[k].z;
        if (pr) {
          pr[s] = static_cast<uint8_t>(p[k].rgba_u32 & 0xFFu);
          pg[s] = static_cast<uint8_t>((p[k].rgba_u32 >> 8) & 0xFFu);
          pb[s] = static_cast<uint8_t>((p[k].rgba_u32 >> 16) & 0xFFu);
        }
        if (pi) pi[s] = p[k].scalar;
      }
    }
  });

  auto tree = std::make_shared<OctreeIndex>();
  tree->name = v1.name;
  tree->source_path = v1.source_path;
  tree->total_points = n;
  tree->max_depth = v1.max_depth;
  tree->global_shift = v1.global_shift;
  tree->local_bounds = v1.local_bounds;
  std::memcpy(tree->root_min, v1.root_min, sizeof(tree->root_min));
  tree->root_size = v1.root_size;
  tree->scalar_min = v1.scalar_min;
  tree->scalar_max = v1.scalar_max;
  tree->has_rgb = v1.has_rgb;
  tree->has_intensity = v1.has_intensity;
  tree->nodes = v1.nodes;
  tree->point_order.resize_uninitialized(static_cast<size_t>(n));
  uint32_t* ord = tree->point_order.data();
  for (uint32_t i = 0; i < n; ++i) ord[i] = i;
  auto snapshot = std::make_shared<PointCloud>();
  snapshot->x = c.x;
  snapshot->y = c.y;
  snapshot->z = c.z;
  if (v1.has_rgb) {
    snapshot->r = c.r;
    snapshot->g = c.g;
    snapshot->b = c.b;
  }
  if (v1.has_intensity) snapshot->intensity = c.intensity;
  snapshot->freeze();
  tree->source = std::move(snapshot);
  out.octree = std::move(tree);
  out.ok = true;
  return out;
}

} // namespace cnori
