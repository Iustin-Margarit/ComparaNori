#include "cnori/checked_parse.hpp"
#include "cnori/cloud_ops.hpp"
#include "cnori/file_io.hpp"
#include "cnori/io.hpp"
#include "cnori/mapped_streambuf.hpp"
#include "cnori/platform.hpp"
#include "cnori/point_batch_reader.hpp"
#include "batch_reader_impl.hpp"
#include "scalar_columns.hpp"

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4267 4244 4100 4127)
#endif
#include <lazperf/decoder.hpp>
#include <lazperf/decompressor.hpp>
#include <lazperf/header.hpp>
#include <lazperf/lazperf.hpp>
#include <lazperf/readers.hpp>
#include <lazperf/streams.hpp>
#include <lazperf/vlr.hpp>
#include <lazperf/writers.hpp>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <memory>
#include <vector>

namespace cnori {

namespace {

template <typename T>
inline T read_le(const uint8_t* p) noexcept {
  T v{};
  std::memcpy(&v, p, sizeof(T));
  return v;
}

struct LasFormatLayout {
  bool valid = false;
  bool is_las14_fmt = false;
  bool has_rgb = false;
  size_t rgb_offset = 0;
  size_t class_offset = 15;
  size_t min_record_len = 20;
  bool has_gps = false;
  size_t gps_offset = 0;
};

LasFormatLayout get_las_layout(int pdrf) noexcept {
  LasFormatLayout l{};
  switch (pdrf) {
    case 0:
      l = {true, false, false, 0, 15, 20, false, 0};
      break;
    case 1:
      l = {true, false, false, 0, 15, 28, true, 20};
      break;
    case 2:
      l = {true, false, true, 20, 15, 26, false, 0};
      break;
    case 3:
      l = {true, false, true, 28, 15, 34, true, 20};
      break;
    case 6:
      l = {true, true, false, 0, 16, 30, true, 22};
      break;
    case 7:
      l = {true, true, true, 30, 16, 36, true, 22};
      break;
    case 8:
      l = {true, true, true, 30, 16, 38, true, 22};
      break;
    default:
      break;
  }
  return l;
}

/// LAS 1.4 scan angle unit (degrees per count); legacy files store whole degrees in an int8.
constexpr double kScanAngleUnitDeg = 0.006;

inline int16_t legacy_scan_angle_to_units(int8_t deg) noexcept {
  return static_cast<int16_t>(std::lround(static_cast<double>(deg) / kScanAngleUnitDeg));
}

/// Collects LASF_Projection records (VLRs, and EVLRs for LAS 1.4) with every length checked
/// against the file (H-12 / H-13). A record that does not fit ends the walk; the file still loads.
/// `others` is set when the file has records that an export leaves out (BL-105). Not counted: the
/// ones read into the cloud or written anew, and the copies and logs that liblas and PDAL add.
std::vector<LasVlr> read_crs_vlrs(const uint8_t* d, size_t size, bool& others) {
  std::vector<LasVlr> out;
  const uint16_t header_size = read_le<uint16_t>(d + 94);
  const uint32_t vlr_count = read_le<uint32_t>(d + 100);
  const auto take = [&](uint64_t off, uint64_t data_len, size_t hdr_len) {
    const uint8_t* h = d + off;
    LasVlr v;
    const char* uid = reinterpret_cast<const char*>(h + 2);
    v.user_id.assign(uid, strnlen(uid, 16));
    v.record_id = read_le<uint16_t>(h + 18);
    const char* desc = reinterpret_cast<const char*>(h + hdr_len - 32);
    v.description.assign(desc, strnlen(desc, 32));
    if (v.user_id == "LASF_Projection") {
      v.data.assign(h + hdr_len, h + hdr_len + data_len);
      out.push_back(std::move(v));
    } else if (v.user_id != "laszip encoded" && v.user_id != "liblas" && v.user_id != "PDAL" &&
               !(v.user_id == "LASF_Spec" && v.record_id == 4)) {
      others = true;
    }
  };
  uint64_t off = header_size;
  for (uint32_t i = 0; i < vlr_count; ++i) {
    if (!range_ok(off, 54, size)) break;
    const uint16_t len = read_le<uint16_t>(d + off + 20);
    if (!range_ok(off + 54, len, size)) break;
    take(off, len, 54);
    off += 54u + len;
  }
  // LAS 1.4 EVLRs: start offset at byte 235, count at 243.
  if (d[25] >= 4 && header_size >= 375 && size >= 375) {
    uint64_t eoff = read_le<uint64_t>(d + 235);
    const uint32_t ecount = read_le<uint32_t>(d + 243);
    for (uint32_t i = 0; i < ecount && eoff != 0; ++i) {
      if (!range_ok(eoff, 60, size)) break;
      const uint64_t len = read_le<uint64_t>(d + eoff + 20);
      if (!range_ok(eoff + 60, len, size)) break;
      take(eoff, len, 60);
      eoff += 60u + len;
    }
  }
  return out;
}

/// BL-118 / BL-051: one named per-point field stored after the standard record ("extra bytes").
struct LasExtraDim {
  std::string name;
  uint8_t type = 9;        ///< LAS 1.4 data_type 1..10 (one value; arrays become one dim per element)
  size_t rec_offset = 0;   ///< byte offset in the point record
  bool has_no_data = false;
  uint8_t no_data[8] = {}; ///< stored as uint64 / int64 / double, by the type's class
  bool scaled = false;     ///< apply scale and offset (else the stored value as is, -0 included)
  double scale = 1.0;
  double offset = 0.0;
};

constexpr size_t kExtraDescriptorBytes = 192;
constexpr size_t kMaxExtraDims = 65535 / kExtraDescriptorBytes;  // what one VLR can describe

/// Byte size of an extra-bytes data_type 1..10; 0 for any other.
size_t las_extra_type_size(uint8_t t) noexcept {
  constexpr size_t kSize[11] = {0, 1, 1, 2, 2, 4, 4, 8, 8, 4, 8};
  return t <= 10 ? kSize[t] : 0;
}

/// The extra dimensions described by the first LASF_Spec / 4 record (VLR or 1.4 EVLR). Every
/// descriptor is checked against the bytes a point record really has after its standard part; the
/// walk ends at the first one that does not fit. Undescribed bytes are ignored, as before.
std::vector<LasExtraDim> read_extra_dims(const uint8_t* d, size_t size, size_t base_len, size_t rec_len) {
  std::vector<LasExtraDim> dims;
  uint64_t at = 0, len = 0;
  const uint16_t header_size = read_le<uint16_t>(d + 94);
  const uint32_t vlr_count = read_le<uint32_t>(d + 100);
  const auto is_eb = [&](uint64_t off) {
    char uid[17] = {};
    std::memcpy(uid, d + off + 2, 16);
    return std::strcmp(uid, "LASF_Spec") == 0 && read_le<uint16_t>(d + off + 18) == 4;
  };
  uint64_t off = header_size;
  for (uint32_t i = 0; i < vlr_count && at == 0; ++i) {
    if (!range_ok(off, 54, size)) break;
    const uint16_t l = read_le<uint16_t>(d + off + 20);
    if (!range_ok(off + 54, l, size)) break;
    if (is_eb(off)) {
      at = off + 54;
      len = l;
    }
    off += 54u + l;
  }
  if (at == 0 && d[25] >= 4 && header_size >= 375 && size >= 375) {
    uint64_t eoff = read_le<uint64_t>(d + 235);
    const uint32_t ecount = read_le<uint32_t>(d + 243);
    for (uint32_t i = 0; i < ecount && eoff != 0 && at == 0; ++i) {
      if (!range_ok(eoff, 60, size)) break;
      const uint64_t l = read_le<uint64_t>(d + eoff + 20);
      if (!range_ok(eoff + 60, l, size)) break;
      if (is_eb(eoff)) {
        at = eoff + 60;
        len = l;
      }
      eoff += 60u + l;
    }
  }
  if (at == 0) return dims;

  const auto unique_name = [&](std::string base) {
    // These names mean the cloud's own channels elsewhere in the program.
    if (base == "Intensity" || base == "X" || base == "Y" || base == "Z") base += " (extra)";
    std::string name = base;
    for (int n = 2; std::any_of(dims.begin(), dims.end(), [&](const LasExtraDim& e) { return e.name == name; }); ++n) {
      name = base + "_" + std::to_string(n);
    }
    return name;
  };
  size_t pos = base_len;
  const size_t count = static_cast<size_t>(std::min<uint64_t>(len / kExtraDescriptorBytes, kMaxExtraDims));
  for (size_t k = 0; k < count; ++k) {
    const uint8_t* e = d + at + k * kExtraDescriptorBytes;
    const uint8_t type = e[2];
    const uint8_t options = e[3];
    if (type == 0) {  // undocumented bytes: `options` is how many
      if (options > rec_len - pos) break;
      pos += options;
      continue;
    }
    if (type > 30) break;  // reserved: its size is unknown, so nothing after it can be located
    const uint8_t elem_type = static_cast<uint8_t>((type - 1) % 10 + 1);
    const size_t elems = static_cast<size_t>((type - 1) / 10) + 1;  // 11..30: two or three values
    const size_t bytes = las_extra_type_size(elem_type);
    if (bytes * elems > rec_len - pos) break;
    const char* raw = reinterpret_cast<const char*>(e + 4);
    std::string base(raw, strnlen(raw, 32));
    for (char& ch : base) {
      if (static_cast<unsigned char>(ch) < ' ' || ch == 0x7f) ch = '_';
    }
    while (!base.empty() && base.back() == ' ') base.pop_back();
    if (base.empty()) base = "Extra_" + std::to_string(k + 1);
    for (size_t j = 0; j < elems; ++j) {
      LasExtraDim x;
      x.name = unique_name(elems == 1 ? base : base + std::to_string(j));
      x.type = elem_type;
      x.rec_offset = pos;
      x.has_no_data = (options & 0x01u) != 0;
      std::memcpy(x.no_data, e + 40 + j * 8, 8);
      if ((options & 0x08u) != 0) {
        const double sc = read_le<double>(e + 112 + j * 8);
        if (std::isfinite(sc) && sc != 0.0) x.scale = sc;
      }
      if ((options & 0x10u) != 0) {
        const double of = read_le<double>(e + 136 + j * 8);
        if (std::isfinite(of)) x.offset = of;
      }
      x.scaled = x.scale != 1.0 || x.offset != 0.0;
      dims.push_back(std::move(x));
      pos += bytes;
    }
  }
  return dims;
}

/// The value of `x` in the point record `rec`; NaN for the field's "no data" value.
inline float decode_extra_dim(const uint8_t* rec, const LasExtraDim& x) noexcept {
  const uint8_t* p = rec + x.rec_offset;
  double v = 0.0;
  bool none = false;
  switch (x.type) {
    case 1: case 3: case 5: case 7: {
      const uint64_t u = x.type == 1 ? *p : x.type == 3 ? read_le<uint16_t>(p) : x.type == 5 ? read_le<uint32_t>(p) : read_le<uint64_t>(p);
      none = x.has_no_data && u == read_le<uint64_t>(x.no_data);
      v = static_cast<double>(u);
      break;
    }
    case 2: case 4: case 6: case 8: {
      const int64_t i = x.type == 2 ? static_cast<int8_t>(*p) : x.type == 4 ? read_le<int16_t>(p) : x.type == 6 ? read_le<int32_t>(p) : read_le<int64_t>(p);
      none = x.has_no_data && i == read_le<int64_t>(x.no_data);
      v = static_cast<double>(i);
      break;
    }
    default:
      v = x.type == 9 ? static_cast<double>(read_le<float>(p)) : read_le<double>(p);
      none = x.has_no_data && v == read_le<double>(x.no_data);
      break;
  }
  if (none) return std::numeric_limits<float>::quiet_NaN();
  return static_cast<float>(x.scaled ? v * x.scale + x.offset : v);
}

// A LAZ file cannot plausibly hold more points than this per byte of point data (real files
// compress to roughly 2-10 bytes per point); a larger header count is corrupt (H-13).
constexpr uint64_t kMaxLazPointsPerByte = 256;

struct ParallelLazChunk {
  uint64_t byte_offset = 0;
  uint32_t point_count = 0;
  size_t out_start_index = 0;
  uint32_t byte_len = 0;
};

bool parse_laz_chunk_table(
    const uint8_t* file_data,
    size_t file_size,
    const lazperf::header14& hdr,
    const lazperf::laz_vlr& laz_vlr,
    uint64_t total_points,
    std::vector<ParallelLazChunk>& out_chunks) {
  out_chunks.clear();
  if (!range_ok(hdr.point_offset, 8, file_size)) return false;

  const int64_t chunk_table_offset = read_le<int64_t>(file_data + hdr.point_offset);
  if (chunk_table_offset < static_cast<int64_t>(hdr.point_offset) + 8 ||
      !range_ok(static_cast<uint64_t>(chunk_table_offset), 8, file_size)) {
    return false;
  }

  const uint8_t* tbl = file_data + static_cast<size_t>(chunk_table_offset);
  const uint32_t version = read_le<uint32_t>(tbl);
  const uint32_t chunk_count = read_le<uint32_t>(tbl + 4);
  if (version != 0) return false;
  if (chunk_count == 0) return total_points == 0;
  // Each chunk holds at least one byte of point data: a larger count is corrupt.
  if (chunk_count > static_cast<uint64_t>(chunk_table_offset) - hdr.point_offset) return false;

  // Stream bytes from chunk table payload using lazperf's InCbStream
  size_t cursor = static_cast<size_t>(chunk_table_offset) + 8;
  auto cb = [&](unsigned char* dst, size_t len) {
    const size_t avail = (cursor < file_size) ? (file_size - cursor) : 0;
    const size_t take = std::min(len, avail);
    if (take > 0) {
      std::memcpy(dst, file_data + cursor, take);
      cursor += take;
    }
    if (take < len) {
      std::memset(dst + take, 0, len - take);
    }
  };

  lazperf::InCbStream stream(cb);
  lazperf::decoders::arithmetic<lazperf::InCbStream> decoder(stream);
  lazperf::decompressors::integer decomp(32, 2);
  decoder.readInitBytes();
  decomp.init();

  uint32_t prev_count = 0;
  uint32_t prev_offset = 0;
  uint64_t rem_points = total_points;
  uint64_t running_byte_offset = static_cast<uint64_t>(hdr.point_offset) + 8;
  size_t running_point_idx = 0;

  out_chunks.reserve(chunk_count);
  for (uint32_t i = 0; i < chunk_count; ++i) {
    uint32_t count = 0;
    if (laz_vlr.chunk_size == lazperf::VariableChunkSize) {
      count = decomp.decompress(decoder, prev_count, 0);
      prev_count = count;
    } else {
      if (rem_points < laz_vlr.chunk_size) {
        count = static_cast<uint32_t>(rem_points);
        rem_points = 0;
      } else {
        count = laz_vlr.chunk_size;
        rem_points -= laz_vlr.chunk_size;
      }
    }
    const uint32_t byte_len = decomp.decompress(decoder, prev_offset, 1);
    prev_offset = byte_len;

    // H-13: every chunk lies inside the point data (before the chunk table), and the counts add
    // up exactly to the header's point count.
    uint64_t chunk_end = 0;
    if (byte_len == 0 || !checked_add(running_byte_offset, byte_len, chunk_end) ||
        chunk_end > static_cast<uint64_t>(chunk_table_offset)) {
      return false;
    }
    if (count > total_points - running_point_idx) return false;
    out_chunks.push_back(ParallelLazChunk{running_byte_offset, count, running_point_idx, byte_len});
    running_byte_offset = chunk_end;
    running_point_idx += count;
  }

  return running_point_idx == total_points;
}

inline void decode_las_record(
    const uint8_t* rec,
    size_t out_idx,
    const LasFormatLayout& layout,
    const double scale[3],
    const double eff_offset[3], // header.offset - global_shift
    float* out_x,
    float* out_y,
    float* out_z,
    float* out_int,
    uint8_t* out_cls,
    uint16_t* out_r16,
    uint16_t* out_g16,
    uint16_t* out_b16,
    LasPointInfo* out_info,
    double* out_gps) noexcept {
  const int32_t ix = read_le<int32_t>(rec);
  const int32_t iy = read_le<int32_t>(rec + 4);
  const int32_t iz = read_le<int32_t>(rec + 8);

  out_x[out_idx] = static_cast<float>(static_cast<double>(ix) * scale[0] + eff_offset[0]);
  out_y[out_idx] = static_cast<float>(static_cast<double>(iy) * scale[1] + eff_offset[1]);
  out_z[out_idx] = static_cast<float>(static_cast<double>(iz) * scale[2] + eff_offset[2]);

  const uint16_t inten = read_le<uint16_t>(rec + 12);
  out_int[out_idx] = static_cast<float>(inten);

  const uint8_t raw_cls = rec[layout.class_offset];
  out_cls[out_idx] = layout.is_las14_fmt ? raw_cls : static_cast<uint8_t>(raw_cls & 0x1Fu);

  // H-12: returns, flags, scan angle, user data, point source id.
  LasPointInfo info;
  if (layout.is_las14_fmt) {
    info.returns = rec[14];                        // return number 0-3, number of returns 4-7
    const uint8_t b15 = rec[15];                   // class flags 0-3, channel 4-5, scan dir 6, edge 7
    info.flags = static_cast<uint8_t>((b15 & 0x0Fu) | ((b15 >> 2) & 0x30u) | ((b15 << 2) & 0xC0u));
    info.user_data = rec[17];
    info.scan_angle = read_le<int16_t>(rec + 18);
    info.point_source_id = read_le<uint16_t>(rec + 20);
  } else {
    const uint8_t b14 = rec[14];                   // return 0-2, returns 3-5, scan dir 6, edge 7
    info.returns = static_cast<uint8_t>((b14 & 0x07u) | (((b14 >> 3) & 0x07u) << 4));
    info.flags = static_cast<uint8_t>(((raw_cls >> 5) & 0x07u) | ((b14 >> 2) & 0x30u));
    info.scan_angle = legacy_scan_angle_to_units(static_cast<int8_t>(rec[16]));
    info.user_data = rec[17];
    info.point_source_id = read_le<uint16_t>(rec + 18);
  }
  out_info[out_idx] = info;
  if (layout.has_gps) out_gps[out_idx] = read_le<double>(rec + layout.gps_offset);

  if (layout.has_rgb) {
    out_r16[out_idx] = read_le<uint16_t>(rec + layout.rgb_offset);
    out_g16[out_idx] = read_le<uint16_t>(rec + layout.rgb_offset + 2);
    out_b16[out_idx] = read_le<uint16_t>(rec + layout.rgb_offset + 4);
  }
}

/// Largest colour value, stopping at the first one above 255: that is all the 8- / 16-bit choice needs.
uint16_t las_rgb_max(const uint16_t* r16, const uint16_t* g16, const uint16_t* b16, size_t n) noexcept {
  uint16_t max_val = 0;
  for (size_t i = 0; i < n; ++i) {
    const uint16_t m = std::max({r16[i], g16[i], b16[i]});
    if (m > max_val) {
      max_val = m;
      if (max_val > 255) break;
    }
  }
  return max_val;
}

/// 11.0: true when every colour value is a multiple of 256 (8-bit colour stored as `value << 8`).
bool las_rgb_low_bytes_zero(const uint16_t* r16, const uint16_t* g16, const uint16_t* b16, size_t n) {
  std::atomic<bool> all_zero{true};
  ThreadPool::global().parallel_for(n, 65536, [&](size_t b, size_t e, uint32_t /*w*/) {
    uint16_t acc = 0;
    for (size_t i = b; i < e; ++i) acc = static_cast<uint16_t>(acc | r16[i] | g16[i] | b16[i]);
    if ((acc & 0xFFu) != 0) all_zero.store(false, std::memory_order_relaxed);
  });
  return all_zero.load();
}

/// True when 8 bits hold every 16-bit colour written as value * 257 (BL-049).
bool las_rgb_is_8bit_x257(const uint16_t* r16, const uint16_t* g16, const uint16_t* b16, size_t n) {
  std::atomic<bool> all{true};
  ThreadPool::global().parallel_for(n, 65536, [&](size_t b, size_t e, uint32_t /*w*/) {
    if (!all.load(std::memory_order_relaxed)) return;
    unsigned diff = 0;
    const auto uneven = [](uint16_t v) { return static_cast<unsigned>((v >> 8) ^ (v & 0xFFu)); };
    for (size_t i = b; i < e; ++i) diff |= uneven(r16[i]) | uneven(g16[i]) | uneven(b16[i]);
    if (diff != 0) all.store(false, std::memory_order_relaxed);
  });
  return all.load();
}

/// Stores colour in `cloud` as 8 bits: `value >> 8` for a 16-bit file, else the value.
void narrow_las_rgb16(
    const uint16_t* r16, const uint16_t* g16, const uint16_t* b16, size_t n, bool is_16bit, PointCloud& cloud) {
  cloud.enable_rgb_uninitialized(n);
  uint8_t* pr = cloud.r.data();
  uint8_t* pg = cloud.g.data();
  uint8_t* pb = cloud.b.data();
  ThreadPool::global().parallel_for(n, 65536, [&](size_t b, size_t e, uint32_t /*w*/) {
    if (is_16bit) {
      for (size_t i = b; i < e; ++i) {
        pr[i] = static_cast<uint8_t>(r16[i] >> 8);
        pg[i] = static_cast<uint8_t>(g16[i] >> 8);
        pb[i] = static_cast<uint8_t>(b16[i] >> 8);
      }
    } else {
      for (size_t i = b; i < e; ++i) {
        pr[i] = static_cast<uint8_t>(r16[i]);
        pg[i] = static_cast<uint8_t>(g16[i]);
        pb[i] = static_cast<uint8_t>(b16[i]);
      }
    }
  });
}

/// H-27b1: what `load_las_laz` and `LasBatchReader` share: the mapped file, the validated header,
/// the decode parameters and the cloud's metadata (a cloud with no points).
struct LasSource {
  MappedFile mf;  // declared first: the stream and the lazperf reader below point into it
  // BL-095: lazperf reads the header through a windowed stream (MSVC's streambuf cannot address
  // more than 2 GiB at once; lazperf's own mem_file failed on files of 2-4 GiB modulo 4 GiB).
  std::unique_ptr<MappedStreambuf> sbuf;
  std::unique_ptr<std::istream> stream;
  std::unique_ptr<lazperf::reader::generic_file> reader;
  LasFormatLayout layout;
  int pdrf = 0;
  bool compressed = false;
  uint64_t total_points = 0;
  size_t rec_len = 0;
  size_t point_offset = 0;
  int eb_count = 0;
  double scale[3]{};
  double eff_offset[3]{};  // header offset - global shift
  std::vector<LasExtraDim> extra;        // named fields after the standard record
  std::vector<ParallelLazChunk> chunks;  // LAZ only
  PointCloud proto;
};

/// Opens and validates a LAS / LAZ file. Every check runs before any point is decoded (H-13).
bool open_las_source(const std::string& path, const LoadOptions& opts, LasSource& s, std::string& err) {
  std::string map_err;
  if (!s.mf.open(path, &map_err)) {
    err = map_err;
    return false;
  }
  if (s.mf.size() < 227 || std::memcmp(s.mf.data(), "LASF", 4) != 0) {
    err = "Invalid LAS/LAZ file (missing LASF magic header): " + path;
    return false;
  }

  // H-13: lazperf sizes its chunk table from the file without checking it; reject a count that
  // cannot fit in the file before handing it the bytes.
  {
    const uint8_t* d = s.mf.data();
    const uint32_t point_offset = read_le<uint32_t>(d + 96);
    if ((d[104] & 0xC0u) != 0 && range_ok(point_offset, 8, s.mf.size())) {
      const int64_t tbl = read_le<int64_t>(d + point_offset);
      if (tbl > 0 && range_ok(static_cast<uint64_t>(tbl), 8, s.mf.size()) &&
          read_le<uint32_t>(d + tbl + 4) > s.mf.size()) {
        err = "Corrupt LAZ chunk table: " + path;
        return false;
      }
    }
  }

  try {
    s.sbuf = std::make_unique<MappedStreambuf>(reinterpret_cast<const char*>(s.mf.data()), s.mf.size());
    s.stream = std::make_unique<std::istream>(s.sbuf.get());
    s.reader = std::make_unique<lazperf::reader::generic_file>(*s.stream);

    const lazperf::header14& hdr = s.reader->header();
    s.total_points = s.reader->pointCount();
    s.pdrf = hdr.pointFormat();
    // Note: lazperf::reader::basic_file::validateHeader() masks bit 7 off hdr.point_format_id,
    // so check the parsed LASzip VLR and raw LAS header byte 104 for compression.
    s.compressed = s.reader->lazVlr().valid() || ((s.mf.data()[104] & 0xC0u) != 0);
    s.layout = get_las_layout(s.pdrf);

    if (!s.layout.valid || hdr.point_record_length < s.layout.min_record_len) {
      err = "Unsupported LAS/LAZ point data record format: " + std::to_string(s.pdrf);
      return false;
    }

    PointCloud& cloud = s.proto;
    cloud.name = utf8_stem(path);
    cloud.source_path = path;

    // H-12: CRS records (GeoKeys and OGC WKT, in VLRs or 1.4 EVLRs) are kept verbatim for export;
    // the WKT also becomes the cloud's CRS string.
    bool other_records = false;
    cloud.las_meta.crs_vlrs = read_crs_vlrs(s.mf.data(), s.mf.size(), other_records);
    if (other_records) cloud.las_meta.not_kept |= LasMetadata::OtherRecords;
    if (s.pdrf == 8) cloud.las_meta.not_kept |= LasMetadata::NirBand;
    for (const auto& v : cloud.las_meta.crs_vlrs) {
      if (v.record_id != 2112 || v.data.empty()) continue;
      size_t wlen = v.data.size();
      while (wlen > 0 && v.data[wlen - 1] == 0) --wlen;
      cloud.crs_wkt.assign(reinterpret_cast<const char*>(v.data.data()), wlen);
      break;
    }
    cloud.las_meta.source_pdrf = s.pdrf;
    cloud.las_meta.global_encoding = hdr.global_encoding;
    cloud.las_meta.has_quantization = true;
    cloud.las_meta.scale = {hdr.scale.x, hdr.scale.y, hdr.scale.z};
    cloud.las_meta.offset = {hdr.offset.x, hdr.offset.y, hdr.offset.z};

    // Automatic double[3] Global Shift from LAS bounding box / offset
    if (opts.auto_global_shift) {
      const double ref_x = std::isfinite(hdr.minx) && hdr.minx <= hdr.maxx ? hdr.minx : hdr.offset.x;
      const double ref_y = std::isfinite(hdr.miny) && hdr.miny <= hdr.maxy ? hdr.miny : hdr.offset.y;
      const double ref_z = std::isfinite(hdr.minz) && hdr.minz <= hdr.maxz ? hdr.minz : hdr.offset.z;
      cloud.global_shift = compute_auto_global_shift(ref_x, ref_y, ref_z);
    }

    s.rec_len = hdr.point_record_length;
    s.point_offset = hdr.point_offset;
    s.eb_count = hdr.ebCount();
    s.extra = read_extra_dims(s.mf.data(), s.mf.size(), s.layout.min_record_len, s.rec_len);
    s.scale[0] = hdr.scale.x;
    s.scale[1] = hdr.scale.y;
    s.scale[2] = hdr.scale.z;
    s.eff_offset[0] = hdr.offset.x - cloud.global_shift[0];
    s.eff_offset[1] = hdr.offset.y - cloud.global_shift[1];
    s.eff_offset[2] = hdr.offset.z - cloud.global_shift[2];

    if (s.total_points == 0) return true;

    // H-13: validate the point count against the file before allocating for it.
    if (!range_ok(hdr.point_offset, 0, s.mf.size())) {
      err = "Invalid LAS/LAZ point data offset: " + path;
      return false;
    }
    const uint64_t data_bytes = s.mf.size() - hdr.point_offset;
    if (!s.compressed) {
      uint64_t need = 0;
      if (!checked_mul(s.total_points, hdr.point_record_length, need) || need > data_bytes) {
        err = "Truncated LAS point data payload: " + path;
        return false;
      }
    } else {
      if (s.total_points / kMaxLazPointsPerByte > data_bytes) {
        err = "LAZ point count is implausible for the file size: " + path;
        return false;
      }
      // The LASzip items describe the record the decoder writes; a header record length that
      // disagrees is corrupt (and a huge one makes every point decode tens of KB of "extra bytes").
      uint64_t item_bytes = 0;
      for (const auto& item : s.reader->lazVlr().items) item_bytes += item.size;
      if (!s.reader->lazVlr().valid() || item_bytes != hdr.point_record_length) {
        err = "LAZ record length does not match its LASzip items: " + path;
        return false;
      }
    }
    if (s.total_points > SIZE_MAX / 32) {
      err = "LAS/LAZ point count too large: " + path;
      return false;
    }
    if (s.compressed) {
      // lazperf itself requires a chunk table; one that does not match the header (point
      // counts, chunk extents) is corrupt, and its sequential reader would walk off the table.
      const lazperf::laz_vlr laz_vlr = s.reader->lazVlr();
      if (!parse_laz_chunk_table(s.mf.data(), s.mf.size(), hdr, laz_vlr, s.total_points, s.chunks) ||
          s.chunks.empty()) {
        err = "Corrupt LAZ chunk table: " + path;
        return false;
      }
    }
    return true;
  } catch (const std::exception& ex) {
    err = std::string("LAS/LAZ decode error: ") + ex.what();
    return false;
  }
}

/// Output columns of a decode (null for absent ones).
struct LasOut {
  float* x = nullptr;
  float* y = nullptr;
  float* z = nullptr;
  float* intensity = nullptr;
  uint8_t* cls = nullptr;
  uint16_t* r16 = nullptr;
  uint16_t* g16 = nullptr;
  uint16_t* b16 = nullptr;
  LasPointInfo* info = nullptr;
  double* gps = nullptr;
  std::vector<float*> extra;  // one per LasSource::extra
};

inline void decode_extra_dims(const LasSource& s, const LasOut& o, const uint8_t* rec, size_t i) noexcept {
  for (size_t f = 0; f < s.extra.size(); ++f) o.extra[f][i] = decode_extra_dim(rec, s.extra[f]);
}

/// Uncompressed: decodes records [begin, end) into `o` at index (record - begin), in parallel.
void decode_las_records(
    const LasSource& s, uint64_t begin, uint64_t end, const LasOut& o, const CancellationToken* cancel) {
  const size_t rec_len = s.rec_len;
  const uint8_t* pbase = s.mf.data() + s.point_offset + static_cast<size_t>(begin) * rec_len;
  ThreadPool::global().parallel_for(
      static_cast<size_t>(end - begin),
      32768,
      [&](size_t b, size_t e, uint32_t /*w*/) {
        // Locals, not loads through `s` / `o`: MSVC assumes the output stores may alias them.
        const LasFormatLayout layout = s.layout;
        const double scale[3] = {s.scale[0], s.scale[1], s.scale[2]};
        const double eff_offset[3] = {s.eff_offset[0], s.eff_offset[1], s.eff_offset[2]};
        const LasOut out = o;
        const bool has_extra = !s.extra.empty();
        for (size_t i = b; i < e; ++i) {
          if ((i & 65535u) == 0 && cancel && cancel->is_cancelled()) return;
          decode_las_record(
              pbase + i * rec_len, i, layout, scale, eff_offset,
              out.x, out.y, out.z, out.intensity, out.cls, out.r16, out.g16, out.b16, out.info, out.gps);
          if (has_extra) decode_extra_dims(s, out, pbase + i * rec_len, i);
        }
      },
      cancel);
}

/// BL-077: while alive, lazperf InCbStreams constructed on this thread read `src` instead of
/// calling their callback (native/patches/lazperf-direct-input.patch).
class LazDirectSourceScope {
 public:
  explicit LazDirectSourceScope(lazperf::InCbDirectSource& src) noexcept : prev_(lazperf::inCbDirectSource()) {
    lazperf::inCbDirectSource() = &src;
  }
  ~LazDirectSourceScope() { lazperf::inCbDirectSource() = prev_; }
  LazDirectSourceScope(const LazDirectSourceScope&) = delete;
  LazDirectSourceScope& operator=(const LazDirectSourceScope&) = delete;

 private:
  lazperf::InCbDirectSource* prev_;
};

/// The callback a chunk decompressor is built with. With the direct source in place it is
/// never called; if it is (a lazperf change bypassing the patch), the load fails loudly
/// instead of silently decoding through a per-byte callback again.
void laz_callback_must_not_run(unsigned char* /*dst*/, size_t /*len*/) {
  throw std::logic_error("LAZ chunk decoder bypassed its direct source");
}

/// LAZ: decodes chunks [cb, ce) into `o`, each point at index (its record index - out_base),
/// one chunk per task.
void decode_laz_chunks(
    const LasSource& s, size_t cb, size_t ce, uint64_t out_base, const LasOut& o, const CancellationToken* cancel) {
  ThreadPool::global().parallel_for(
      ce - cb,
      1,
      [&](size_t b, size_t e, uint32_t /*w*/) {
        std::vector<char> rec_buf(s.rec_len);
        for (size_t c = cb + b; c < cb + e; ++c) {
          if (cancel && cancel->is_cancelled()) return;
          const auto& ch = s.chunks[c];
          if (ch.point_count == 0) continue;

          // lazperf's chunk_decompressor reads its source with no length; feed the decoder
          // from exactly this chunk instead, zero-filling past its end (H-13). BL-077: the
          // decoder reads the mapped chunk directly (patched lazperf), not through a
          // std::function call per byte. `direct` outlives `decomp`, which points at it.
          lazperf::InCbDirectSource direct{s.mf.data() + ch.byte_offset, static_cast<size_t>(ch.byte_len), 0};
          lazperf::las_decompressor::ptr decomp;
          {
            const LazDirectSourceScope scope(direct);
            decomp = lazperf::build_las_decompressor(
                laz_callback_must_not_run, s.pdrf, static_cast<size_t>(s.eb_count));
          }
          const size_t base = static_cast<size_t>(ch.out_start_index - out_base);
          for (uint32_t k = 0; k < ch.point_count; ++k) {
            if ((k & 16383u) == 0 && cancel && cancel->is_cancelled()) return;
            decomp->decompress(rec_buf.data());
            decode_las_record(
                reinterpret_cast<const uint8_t*>(rec_buf.data()), base + k, s.layout, s.scale, s.eff_offset,
                o.x, o.y, o.z, o.intensity, o.cls, o.r16, o.g16, o.b16, o.info, o.gps);
            if (!s.extra.empty()) decode_extra_dims(s, o, reinterpret_cast<const uint8_t*>(rec_buf.data()), base + k);
          }
        }
      },
      cancel);
}

/// Sizes the columns of `cloud` for `n` points of `s` and returns where to decode them; colour
/// goes to the 16-bit scratch vectors.
LasOut prepare_las_columns(
    const LasSource& s, size_t n, PointCloud& cloud,
    std::vector<uint16_t>& r16, std::vector<uint16_t>& g16, std::vector<uint16_t>& b16) {
  cloud.resize_xyz_uninitialized(n);
  cloud.enable_intensity_uninitialized(n);
  cloud.enable_classification_uninitialized(n);
  cloud.las_info.resize_uninitialized(n);
  if (s.layout.has_gps) cloud.gps_time.resize_uninitialized(n);
  if (s.layout.has_rgb) {
    r16.resize(n);
    g16.resize(n);
    b16.resize(n);
  }
  for (const LasExtraDim& x : s.extra) cloud.add_scalar_field(x.name, n);
  LasOut o;
  for (auto& sf : cloud.scalar_fields) o.extra.push_back(sf.values.data());
  o.x = cloud.x.data();
  o.y = cloud.y.data();
  o.z = cloud.z.data();
  o.intensity = cloud.intensity.data();
  o.cls = cloud.classification.data();
  o.info = cloud.las_info.data();
  o.gps = s.layout.has_gps ? cloud.gps_time.data() : nullptr;
  if (s.layout.has_rgb) {
    o.r16 = r16.data();
    o.g16 = g16.data();
    o.b16 = b16.data();
  }
  return o;
}

/// H-27b1: batches of a LAS / LAZ file (see point_batch_reader.hpp).
class LasBatchReader final : public PointBatchReader {
public:
  explicit LasBatchReader(std::unique_ptr<LasSource> s) : s_(std::move(s)) {
    schema_.intensity = true;
    schema_.classification = true;
    schema_.las_info = true;
    schema_.gps_time = s_->layout.has_gps;
    schema_.rgb = s_->layout.has_rgb;
    for (const LasExtraDim& x : s_->extra) schema_.scalar_fields.push_back(x.name);
    pending_ = s_->layout.has_rgb && s_->total_points > 0;
  }

  size_t scan_count() const override { return 1; }
  const PointCloud& prototype(size_t /*s*/) const override { return s_->proto; }
  const PointBatchSchema& schema(size_t /*s*/) const override { return schema_; }
  uint64_t record_count(size_t /*s*/) const override { return s_->total_points; }
  bool rgb_pending() const override { return pending_; }

  void rewind() override {
    cursor_ = 0;
    chunk_cursor_ = 0;
    pass_max_ = 0;
    error_.clear();
    cancelled_ = false;
    if (decided_) pending_ = false;  // the colour depth changes only between passes
  }

  bool header_bounds(size_t /*s*/, AABB3f& b) const override {
    const LasSource& s = *s_;
    if (!s.reader || s.total_points == 0) return false;
    const lazperf::header14& h = s.reader->header();
    const double mins[3] = {h.minx, h.miny, h.minz};
    const double maxs[3] = {h.maxx, h.maxy, h.maxz};
    const double offs[3] = {h.offset.x, h.offset.y, h.offset.z};
    float lo[3], hi[3];
    for (int a = 0; a < 3; ++a) {
      if (!std::isfinite(mins[a]) || !std::isfinite(maxs[a]) || mins[a] > maxs[a] || s.scale[a] == 0.0) return false;
      // Snap to the nearest grid step, then decode as decode_las_record does. Writers that take
      // the extents before quantizing store values up to half a step off, on either side.
      const double qa = std::round((mins[a] - offs[a]) / s.scale[a]);
      const double qb = std::round((maxs[a] - offs[a]) / s.scale[a]);
      constexpr double kI32Min = -2147483648.0, kI32Max = 2147483647.0;
      if (!(qa >= kI32Min && qa <= kI32Max && qb >= kI32Min && qb <= kI32Max)) return false;
      const float fa = static_cast<float>(static_cast<double>(static_cast<int32_t>(qa)) * s.scale[a] + s.eff_offset[a]);
      const float fb = static_cast<float>(static_cast<double>(static_cast<int32_t>(qb)) * s.scale[a] + s.eff_offset[a]);
      lo[a] = std::min(fa, fb);
      hi[a] = std::max(fa, fb);
    }
    b.min_x = lo[0];
    b.min_y = lo[1];
    b.min_z = lo[2];
    b.max_x = hi[0];
    b.max_y = hi[1];
    b.max_z = hi[2];
    b.valid = true;
    return true;
  }

  bool resolve_rgb_depth(const CancellationToken* cancel) override {
    if (!pending_) return true;
    if (!decided_) {
      const uint64_t cursor = cursor_;
      const size_t chunk_cursor = chunk_cursor_;
      const uint16_t pass_max = pass_max_;
      cursor_ = 0;
      chunk_cursor_ = 0;
      pass_max_ = 0;
      PointBatch scratch;
      while (!decided_ && next(scratch, size_t{1} << 20, cancel)) {
      }
      cursor_ = cursor;
      chunk_cursor_ = chunk_cursor;
      pass_max_ = pass_max;
      if (!decided_) return false;  // error or cancel (error() / cancelled() say which)
    }
    pending_ = false;
    return true;
  }

  bool next(PointBatch& out, size_t max_points, const CancellationToken* cancel) override {
    error_.clear();
    cancelled_ = false;
    const LasSource& s = *s_;
    if (cursor_ >= s.total_points) return false;
    if (max_points == 0) max_points = 1;

    const uint64_t begin = cursor_;
    uint64_t end = 0;
    size_t ce = chunk_cursor_;
    if (!s.compressed) {
      end = begin + std::min<uint64_t>(max_points, s.total_points - begin);
    } else {
      uint64_t cnt = 0;
      while (ce < s.chunks.size() && (cnt == 0 || cnt + s.chunks[ce].point_count <= max_points)) {
        cnt += s.chunks[ce++].point_count;
      }
      // BL-067: chunks decode one per task, so a batch of 20 chunks on 12 threads ran a second
      // wave with 4 threads idle. Take a whole multiple of the thread count when more fit.
      const size_t waves = laz_batch_chunks(ce - chunk_cursor_, ThreadPool::global().thread_count());
      while (ce - chunk_cursor_ > waves) cnt -= s.chunks[--ce].point_count;
      end = begin + cnt;
    }
    const size_t k = static_cast<size_t>(end - begin);

    PointCloud& c = out.cloud;
    c = PointCloud{};
    c.global_shift = s.proto.global_shift;
    try {
      const LasOut o = prepare_las_columns(s, k, c, r16_, g16_, b16_);
      if (!s.compressed) {
        decode_las_records(s, begin, end, o, cancel);
        // BL-091: a streaming pass does not keep the records it has decoded resident.
        s.mf.release_pages(s.point_offset + static_cast<size_t>(begin) * s.rec_len,
                           static_cast<size_t>(end - begin) * s.rec_len);
      } else {
        decode_laz_chunks(s, chunk_cursor_, ce, begin, o, cancel);
        if (ce > chunk_cursor_) {
          const ParallelLazChunk& a = s.chunks[chunk_cursor_];
          const ParallelLazChunk& z = s.chunks[ce - 1];
          s.mf.release_pages(static_cast<size_t>(a.byte_offset),
                             static_cast<size_t>(z.byte_offset + z.byte_len - a.byte_offset));
        }
      }
    } catch (const std::exception& ex) {
      error_ = std::string("LAS/LAZ decode error: ") + ex.what();
      return false;
    }
    if (cancel && cancel->is_cancelled()) {
      cancelled_ = true;
      error_ = "LAS/LAZ load cancelled";
      return false;
    }

    if (s.layout.has_rgb) {
      // Only while the depth is open: a decided pass does not need the scan (review F-05).
      if (pending_ && !decided_) pass_max_ = std::max(pass_max_, las_rgb_max(r16_.data(), g16_.data(), b16_.data(), k));
      if (!pending_) narrow_las_rgb16(r16_.data(), g16_.data(), b16_.data(), k, rgb16_, c);
    }
    out.scan = 0;
    out.first_record = begin;
    out.record_count = k;
    cursor_ = end;
    chunk_cursor_ = ce;

    // A value above 255 decides 16-bit at once; a pass from record 0 to the end decides as well.
    if (pending_ && !decided_ && (pass_max_ > 255 || cursor_ == s.total_points)) {
      decided_ = true;
      rgb16_ = pass_max_ > 255;
    }
    return true;
  }

private:
  std::unique_ptr<LasSource> s_;
  PointBatchSchema schema_;
  uint64_t cursor_ = 0;
  size_t chunk_cursor_ = 0;
  bool pending_ = false;
  bool decided_ = false;
  bool rgb16_ = false;
  uint16_t pass_max_ = 0;
  std::vector<uint16_t> r16_, g16_, b16_;
};

} // namespace

std::unique_ptr<PointBatchReader> open_las_batch_reader(
    const std::string& path, const LoadOptions& opts, std::string& err) {
  auto s = std::make_unique<LasSource>();
  if (!open_las_source(path, opts, *s, err)) return nullptr;
  return std::make_unique<LasBatchReader>(std::move(s));
}

LoadResult load_las_laz(
    const std::string& path,
    const LoadOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t_start = now_seconds();
  LoadResult res;

  LasSource s;
  if (!open_las_source(path, opts, s, res.error)) return res;
  PointCloud cloud = std::move(s.proto);

  if (s.total_points == 0) {
    res.ok = true;
    res.clouds.push_back(std::move(cloud));
    res.elapsed_ms = (now_seconds() - t_start) * 1000.0;
    return res;
  }

  try {
    const size_t n = static_cast<size_t>(s.total_points);
    std::vector<uint16_t> r16, g16, b16;
    const LasOut o = prepare_las_columns(s, n, cloud, r16, g16, b16);

    if (!s.compressed) {
      if (progress) progress->report(0.1f, "Decoding LAS points (parallel mmap)", true);
      decode_las_records(s, 0, n, o, cancel);
    } else {
      if (progress) progress->report(0.1f, "Decompressing LAZ chunks (parallel)", true);
      decode_laz_chunks(s, 0, s.chunks.size(), 0, o, cancel);
    }

    if (cancel && cancel->is_cancelled()) {
      res.cancelled = true;
      res.error = "LAS/LAZ load cancelled";
      return res;
    }

    if (s.layout.has_rgb) {
      const bool is_16bit = las_rgb_max(r16.data(), g16.data(), b16.data(), n) > 255;
      narrow_las_rgb16(r16.data(), g16.data(), b16.data(), n, is_16bit, cloud);
      cloud.las_meta.rgb_encoding = !is_16bit ? LasMetadata::RgbEncoding::Raw8
                                   : las_rgb_low_bytes_zero(r16.data(), g16.data(), b16.data(), n)
                                       ? LasMetadata::RgbEncoding::Shift8
                                       : LasMetadata::RgbEncoding::Spec257;
      if (cloud.las_meta.rgb_encoding == LasMetadata::RgbEncoding::Spec257 &&
          !las_rgb_is_8bit_x257(r16.data(), g16.data(), b16.data(), n)) {
        cloud.las_meta.not_kept |= LasMetadata::FineColor;
      }
    }

    if (s.layout.has_gps && n > 0) {
      cloud.las_meta.gps_time_shift = compute_gps_time_display_shift(cloud);
    }

    cloud.recompute_bounds();
    for (auto& sf : cloud.scalar_fields) sf.recompute_stats();
    if (progress) progress->report(1.0f, "LAS/LAZ loaded", true);

    res.ok = true;
    res.clouds.push_back(std::move(cloud));
    res.elapsed_ms = (now_seconds() - t_start) * 1000.0;
    return res;
  } catch (const std::exception& ex) {
    res.ok = false;
    res.error = std::string("LAS/LAZ decode error: ") + ex.what();
    return res;
  }
}

namespace {

/// What the exporter writes (H-12): chosen from the data, not a fixed PDRF 0/2 at 0.1 mm.
struct LasWritePlan {
  bool las14 = false;
  int pdrf = 0;
  uint16_t rec_len = 20;   // with the extra bytes
  uint16_t base_len = 20;  // the standard record alone
  std::vector<const float*> extra;  // BL-118: scalar fields written as float32 extra bytes
  bool rgb = false;
  bool gps = false;
  bool info = false;
  bool cls = false;
  bool intensity = false;
  double scale[3] = {1e-4, 1e-4, 1e-4};
  double offset[3] = {0.0, 0.0, 0.0};
  double local_to_off[3] = {0.0, 0.0, 0.0};  // global_shift - offset
};

uint16_t las_record_length(int pdrf) noexcept {
  switch (pdrf) {
    case 1: return 28;
    case 2: return 26;
    case 3: return 34;
    case 6: return 30;
    case 7: return 36;
    default: return 20;
  }
}

constexpr double kMaxQuantized = 2147483000.0;  // int32 range with a little margin

/// Encodes point i. Returns false (point skipped) if it does not fit the int32 grid.
bool encode_las_point(const PointCloud& c, size_t i, const LasWritePlan& p, uint8_t* rec, int32_t q[3]) noexcept {
  const float lc[3] = {c.x.data()[i], c.y.data()[i], c.z.data()[i]};
  for (int a = 0; a < 3; ++a) {
    const double v = (static_cast<double>(lc[a]) + p.local_to_off[a]) / p.scale[a];
    if (!(std::abs(v) <= kMaxQuantized)) return false;  // also false for NaN / Inf
    q[a] = static_cast<int32_t>(std::llround(v));
  }
  std::memset(rec, 0, p.rec_len);
  std::memcpy(rec + 0, &q[0], 4);
  std::memcpy(rec + 4, &q[1], 4);
  std::memcpy(rec + 8, &q[2], 4);
  const uint16_t inten = p.intensity
      ? static_cast<uint16_t>(std::clamp(std::round(c.intensity.data()[i]), 0.0f, 65535.0f))
      : 0;
  std::memcpy(rec + 12, &inten, 2);
  const uint8_t cls = p.cls ? c.classification.data()[i] : 0;
  const LasPointInfo info = p.info ? c.las_info.data()[i] : LasPointInfo{};
  const uint8_t rn = info.return_number();
  const uint8_t nr = info.number_of_returns();
  const uint8_t fl = info.flags;
  size_t rgb_off = 0;
  size_t gps_off = 0;
  if (p.las14) {
    rec[14] = static_cast<uint8_t>((rn & 0x0Fu) | (nr << 4));
    rec[15] = static_cast<uint8_t>((fl & 0x0Fu) | ((fl & 0xC0u) >> 2) | ((fl & 0x30u) << 2));
    rec[16] = cls;
    rec[17] = info.user_data;
    std::memcpy(rec + 18, &info.scan_angle, 2);
    std::memcpy(rec + 20, &info.point_source_id, 2);
    gps_off = 22;
    rgb_off = 30;
  } else {
    rec[14] = static_cast<uint8_t>((rn & 0x07u) | ((nr & 0x07u) << 3) | ((fl & 0x30u) << 2));
    rec[15] = static_cast<uint8_t>((cls & 0x1Fu) | ((fl & 0x07u) << 5));
    const long deg = std::lround(static_cast<double>(info.scan_angle) * kScanAngleUnitDeg);
    rec[16] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(deg, -90L, 90L)));
    rec[17] = info.user_data;
    std::memcpy(rec + 18, &info.point_source_id, 2);
    gps_off = 20;
    rgb_off = p.gps ? 28 : 20;
  }
  if (p.gps) {
    const double t = c.gps_time.data()[i];
    std::memcpy(rec + gps_off, &t, 8);
  }
  if (p.rgb) {
    // 11.0: write colour back the way the source stored it (see LasMetadata::RgbEncoding).
    const auto enc = c.las_meta.rgb_encoding;
    const uint32_t mul = enc == LasMetadata::RgbEncoding::Raw8 ? 1u : enc == LasMetadata::RgbEncoding::Shift8 ? 256u : 257u;
    const uint16_t r16 = static_cast<uint16_t>(static_cast<uint32_t>(c.r.data()[i]) * mul);
    const uint16_t g16 = static_cast<uint16_t>(static_cast<uint32_t>(c.g.data()[i]) * mul);
    const uint16_t b16 = static_cast<uint16_t>(static_cast<uint32_t>(c.b.data()[i]) * mul);
    std::memcpy(rec + rgb_off, &r16, 2);
    std::memcpy(rec + rgb_off + 2, &g16, 2);
    std::memcpy(rec + rgb_off + 4, &b16, 2);
  }
  for (size_t f = 0; f < p.extra.size(); ++f) std::memcpy(rec + p.base_len + 4 * f, p.extra[f] + i, 4);
  return true;
}

/// Extra-bytes field names: at most 31 bytes (cut between UTF-8 characters), all different.
std::vector<std::string> las_extra_names(const std::vector<const ScalarField*>& fields) {
  constexpr size_t kMax = 31;
  const auto cut = [](std::string s, size_t max) {
    if (s.size() > max) {
      while (max > 0 && (static_cast<unsigned char>(s[max]) & 0xC0u) == 0x80u) --max;
      s.resize(max);
    }
    return s;
  };
  std::vector<std::string> names;
  for (const ScalarField* sf : fields) {
    const std::string base = sf->name.empty() ? std::string("scalar") : sf->name;
    std::string name = cut(base, kMax);
    for (int n = 2; std::find(names.begin(), names.end(), name) != names.end(); ++n) {
      const std::string tail = "_" + std::to_string(n);
      name = cut(base, kMax - tail.size()) + tail;
    }
    names.push_back(std::move(name));
  }
  return names;
}

/// The LAS 1.4 "Extra Bytes" record describing `names` as float32 fields (NaN = no value).
LasVlr las_extra_bytes_vlr(const std::vector<std::string>& names) {
  LasVlr v;
  v.user_id = "LASF_Spec";
  v.record_id = 4;
  v.description = "Extra Bytes Record";
  v.data.assign(names.size() * kExtraDescriptorBytes, 0);
  for (size_t f = 0; f < names.size(); ++f) {
    uint8_t* e = v.data.data() + f * kExtraDescriptorBytes;
    e[2] = 9;  // float
    std::memcpy(e + 4, names[f].data(), names[f].size());
  }
  return v;
}

struct ChunkOut {
  std::vector<uint8_t> bytes;
  uint64_t count = 0;
  uint64_t by_return[15] = {};
  int64_t qmin[3] = {INT64_MAX, INT64_MAX, INT64_MAX};
  int64_t qmax[3] = {INT64_MIN, INT64_MIN, INT64_MIN};
};

void write_vlr(std::ostream& out, const LasVlr& v) {
  uint8_t h[54] = {};
  std::memcpy(h + 2, v.user_id.data(), std::min<size_t>(v.user_id.size(), 16));
  std::memcpy(h + 18, &v.record_id, 2);
  const uint16_t len = static_cast<uint16_t>(v.data.size());
  std::memcpy(h + 20, &len, 2);
  std::memcpy(h + 22, v.description.data(), std::min<size_t>(v.description.size(), 32));
  out.write(reinterpret_cast<const char*>(h), 54);
  if (!v.data.empty()) out.write(reinterpret_cast<const char*>(v.data.data()), static_cast<std::streamsize>(v.data.size()));
}

}  // namespace

bool save_las_laz(
    const PointCloud& cloud,
    const std::string& path,
    bool compressed_laz,
    std::string* err,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  try {
    StagedFile staged(path);
    std::ofstream ofs(staged.temp_path(), std::ios::binary | std::ios::trunc);
    if (!ofs) {
      if (err) *err = std::string("Failed to open ") + (compressed_laz ? "LAZ" : "LAS") + " file for writing: " + path;
      return false;
    }
    const size_t n = cloud.size();
    WriteProgress wp(cancel, progress, compressed_laz ? "Writing LAZ" : "Writing LAS", n);
    wp.begin();

    LasWritePlan plan;
    plan.rgb = cloud.has_rgb();
    plan.gps = cloud.has_gps_time();
    plan.info = cloud.has_las_info();
    plan.cls = cloud.has_classification();
    plan.intensity = cloud.has_intensity();

    // One pass: finite-point bounds, whether LAS 1.4 is needed, and the non-finite points to skip.
    const LasMetadata& meta = cloud.las_meta;
    std::atomic<bool> needs14{meta.source_pdrf >= 6 || n > UINT32_MAX};
    const size_t blocks = std::max<size_t>(1, ThreadPool::global().block_count(n, 65536));  // H-26b
    struct Scan {
      float mn[3] = {INFINITY, INFINITY, INFINITY};
      float mx[3] = {-INFINITY, -INFINITY, -INFINITY};
      size_t bad = 0;
    };
    std::vector<Scan> scans(blocks);
    ThreadPool::global().parallel_for(n, 65536, [&](size_t b, size_t e, uint32_t w) {
      Scan& sc = scans[w];
      const float* px = cloud.x.data();
      const float* py = cloud.y.data();
      const float* pz = cloud.z.data();
      bool need = false;
      for (size_t i = b; i < e; ++i) {
        const float v[3] = {px[i], py[i], pz[i]};
        if (!(std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]))) {
          ++sc.bad;
          continue;
        }
        for (int a = 0; a < 3; ++a) {
          sc.mn[a] = v[a] < sc.mn[a] ? v[a] : sc.mn[a];
          sc.mx[a] = v[a] > sc.mx[a] ? v[a] : sc.mx[a];
        }
        if (plan.cls && cloud.classification.data()[i] > 31) need = true;
        if (plan.info) {
          const LasPointInfo& li = cloud.las_info.data()[i];
          // return counts above 7, the overlap flag and scanner channels exist only in PDRF 6+
          // (and scan angles beyond the legacy +-90 degrees)
          if (li.return_number() > 7 || li.number_of_returns() > 7 || (li.flags & 0xC8u) != 0 ||
              li.scan_angle < -15000 || li.scan_angle > 15000 ||
              // BL-118: an angle that is not a whole degree (1.4 data that came through PLY, E57, ...)
              li.scan_angle != legacy_scan_angle_to_units(
                                   static_cast<int8_t>(std::lround(li.scan_angle * kScanAngleUnitDeg)))) {
            need = true;
          }
        }
      }
      if (need) needs14.store(true, std::memory_order_relaxed);
    });
    Scan all;
    for (const auto& sc : scans) {
      all.bad += sc.bad;
      for (int a = 0; a < 3; ++a) {
        all.mn[a] = std::min(all.mn[a], sc.mn[a]);
        all.mx[a] = std::max(all.mx[a], sc.mx[a]);
      }
    }
    const bool any_finite = all.bad < n;

    plan.las14 = needs14.load();
    plan.pdrf = plan.las14 ? (plan.rgb ? 7 : 6) : (plan.gps ? (plan.rgb ? 3 : 1) : (plan.rgb ? 2 : 0));
    plan.base_len = las_record_length(plan.pdrf);
    const std::vector<const ScalarField*> fields = scalar_fields_to_write(cloud);
    if (fields.size() > kMaxExtraDims) {
      if (err) {
        *err = "LAS/LAZ can store at most " + std::to_string(kMaxExtraDims) + " scalar fields; this cloud has " +
               std::to_string(fields.size()) + ": " + path;
      }
      return false;
    }
    for (const ScalarField* sf : fields) plan.extra.push_back(sf->values.data());
    const size_t eb_bytes = 4 * fields.size();
    plan.rec_len = static_cast<uint16_t>(plan.base_len + eb_bytes);

    // Scale / offset: the source's when every point fits its int32 grid, else 0.1 mm grown by 10x
    // per axis until the extent fits (never wraps).
    double gmin[3], gmax[3];
    for (int a = 0; a < 3; ++a) {
      gmin[a] = any_finite ? static_cast<double>(all.mn[a]) + cloud.global_shift[a] : cloud.global_shift[a];
      gmax[a] = any_finite ? static_cast<double>(all.mx[a]) + cloud.global_shift[a] : cloud.global_shift[a];
    }
    const auto fits = [&](int a, double scale, double off) {
      return scale > 0.0 && std::isfinite(scale) && std::isfinite(off) &&
             std::abs((gmin[a] - off) / scale) <= kMaxQuantized - 1.0 &&
             std::abs((gmax[a] - off) / scale) <= kMaxQuantized - 1.0;
    };
    bool reuse = meta.has_quantization;
    for (int a = 0; a < 3 && reuse; ++a) reuse = fits(a, meta.scale[a], meta.offset[a]);
    for (int a = 0; a < 3; ++a) {
      if (reuse) {
        plan.scale[a] = meta.scale[a];
        plan.offset[a] = meta.offset[a];
      } else {
        plan.offset[a] = std::round(0.5 * (gmin[a] + gmax[a]));
        double sc = 1e-4;
        while (!fits(a, sc, plan.offset[a]) && sc < 1e6) sc *= 10.0;
        plan.scale[a] = sc;
      }
      plan.local_to_off[a] = cloud.global_shift[a] - plan.offset[a];
    }

    // CRS: LAS 1.4 PDRF 6+ carries WKT (global encoding bit 4); legacy files get the source's
    // records verbatim (GeoKeys and/or WKT), or a WKT record when only a WKT string is known.
    std::vector<LasVlr> vlrs;
    bool wkt_written = false;
    const auto wkt_vlr = [&]() {
      LasVlr v;
      v.user_id = "LASF_Projection";
      v.record_id = 2112;
      v.description = "OGC WKT";
      v.data.assign(cloud.crs_wkt.begin(), cloud.crs_wkt.end());
      v.data.push_back(0);
      return v;
    };
    if (plan.las14 && !cloud.crs_wkt.empty()) {
      vlrs.push_back(wkt_vlr());
      wkt_written = true;
    } else if (!meta.crs_vlrs.empty()) {
      vlrs = meta.crs_vlrs;
      for (const auto& v : vlrs) wkt_written = wkt_written || v.record_id == 2112;
    } else if (!cloud.crs_wkt.empty()) {
      vlrs.push_back(wkt_vlr());
      wkt_written = true;
    }
    vlrs.erase(std::remove_if(vlrs.begin(), vlrs.end(), [](const LasVlr& v) { return v.data.size() > 65535; }), vlrs.end());
    // Review fix: the WKT bit describes what is actually written (a > 64 KB WKT record is dropped).
    wkt_written = false;
    for (const auto& v : vlrs) wkt_written = wkt_written || v.record_id == 2112;

    if (!fields.empty()) vlrs.push_back(las_extra_bytes_vlr(las_extra_names(fields)));

    const uint32_t chunk_size = lazperf::DefaultChunkSize;
    lazperf::laz_vlr lazvlr(plan.pdrf, static_cast<int>(eb_bytes), chunk_size);

    lazperf::header14 hdr;
    hdr.version.major = 1;
    hdr.version.minor = plan.las14 ? 4 : 2;
    hdr.header_size = static_cast<uint16_t>(plan.las14 ? lazperf::header14::Size : lazperf::header12::Size);
    hdr.global_encoding = static_cast<uint16_t>((meta.global_encoding & 0x1u) | (plan.las14 && wkt_written ? 0x10u : 0u));
    hdr.point_format_id = static_cast<uint8_t>(plan.pdrf | (compressed_laz ? 0x80 : 0));
    hdr.point_record_length = plan.rec_len;
    hdr.scale = lazperf::vector3(plan.scale[0], plan.scale[1], plan.scale[2]);
    hdr.offset = lazperf::vector3(plan.offset[0], plan.offset[1], plan.offset[2]);
    std::strncpy(hdr.system_identifier, "ComparaNori", sizeof(hdr.system_identifier) - 1);
    std::strncpy(hdr.generating_software, "ComparaNori", sizeof(hdr.generating_software) - 1);
    hdr.vlr_count = static_cast<uint32_t>(vlrs.size() + (compressed_laz ? 1 : 0));
    uint64_t point_offset = hdr.header_size;
    for (const auto& v : vlrs) point_offset += 54 + v.data.size();
    if (compressed_laz) point_offset += lazperf::vlr_header::Size + lazvlr.size();
    hdr.point_offset = static_cast<uint32_t>(point_offset);
    hdr.minx = hdr.maxx = hdr.miny = hdr.maxy = hdr.minz = hdr.maxz = 0.0;

    const auto write_header = [&]() {
      ofs.seekp(0);
      if (plan.las14) hdr.write(ofs);
      else static_cast<const lazperf::header12&>(hdr).write(ofs);
      for (const auto& v : vlrs) write_vlr(ofs, v);
      if (compressed_laz) {
        lazvlr.header().write(ofs);
        lazvlr.write(ofs);
      }
    };
    write_header();
    if (compressed_laz) {
      const int64_t placeholder = 0;  // chunk table offset, patched at the end
      ofs.write(reinterpret_cast<const char*>(&placeholder), 8);
    }

    // Points that cannot be written (non-finite) are skipped up front, so every LAZ chunk holds
    // exactly chunk_size points (fixed chunking, readable by every LAZ reader).
    std::vector<size_t> keep;
    if (all.bad > 0) {
      keep.reserve(n - all.bad);
      for (size_t i = 0; i < n; ++i) {
        if (std::isfinite(cloud.x.data()[i]) && std::isfinite(cloud.y.data()[i]) && std::isfinite(cloud.z.data()[i])) keep.push_back(i);
      }
    }
    const size_t m = all.bad > 0 ? keep.size() : n;
    const auto src_index = [&](size_t k) { return all.bad > 0 ? keep[k] : k; };

    // Chunks are encoded (and compressed) in parallel, a batch at a time, then written in order.
    const size_t num_chunks = (m + chunk_size - 1) / chunk_size;
    const size_t batch = std::max<size_t>(1, size_t{ThreadPool::global().thread_count()} * 2);
    std::vector<lazperf::chunk> chunk_table;
    std::vector<ChunkOut> outs(batch);
    uint64_t written = 0;
    uint64_t by_return[15] = {};
    int64_t qmin[3] = {INT64_MAX, INT64_MAX, INT64_MAX};
    int64_t qmax[3] = {INT64_MIN, INT64_MIN, INT64_MIN};
    std::atomic<bool> encode_failed{false};
    for (size_t c0 = 0; c0 < num_chunks; c0 += batch) {
      const size_t cn = std::min(batch, num_chunks - c0);
      ThreadPool::global().parallel_for(cn, 1, [&](size_t b, size_t e, uint32_t) {
        for (size_t j = b; j < e; ++j) {
          ChunkOut& co = outs[j];
          co = ChunkOut{};
          const size_t k0 = (c0 + j) * chunk_size;
          const size_t k1 = std::min(m, k0 + chunk_size);
          std::vector<uint8_t> rec_buf(plan.rec_len);
          uint8_t* const rec = rec_buf.data();
          int32_t q[3];
          lazperf::las_compressor::ptr comp;
          if (compressed_laz) {
            comp = lazperf::build_las_compressor(
                [&co](const unsigned char* p, size_t len) { co.bytes.insert(co.bytes.end(), p, p + len); }, plan.pdrf,
                eb_bytes);
          } else {
            co.bytes.reserve((k1 - k0) * plan.rec_len);
          }
          for (size_t k = k0; k < k1; ++k) {
            const size_t i = src_index(k);
            if (!encode_las_point(cloud, i, plan, rec, q)) {
              encode_failed.store(true);
              return;
            }
            if (compressed_laz) comp->compress(reinterpret_cast<const char*>(rec));
            else co.bytes.insert(co.bytes.end(), rec, rec + plan.rec_len);
            for (int a = 0; a < 3; ++a) {
              co.qmin[a] = std::min<int64_t>(co.qmin[a], q[a]);
              co.qmax[a] = std::max<int64_t>(co.qmax[a], q[a]);
            }
            const uint8_t rn = plan.info ? cloud.las_info.data()[i].return_number() : 1;
            if (rn >= 1 && rn <= 15) ++co.by_return[rn - 1];
            ++co.count;
          }
          if (compressed_laz) comp->done();
        }
      });
      if (encode_failed.load()) {
        if (err) *err = "LAS/LAZ export: a coordinate does not fit the int32 grid: " + path;
        return false;
      }
      for (size_t j = 0; j < cn; ++j) {
        const ChunkOut& co = outs[j];
        ofs.write(reinterpret_cast<const char*>(co.bytes.data()), static_cast<std::streamsize>(co.bytes.size()));
        if (compressed_laz) chunk_table.push_back({co.count, co.bytes.size()});
        written += co.count;
        for (int r = 0; r < 15; ++r) by_return[r] += co.by_return[r];
        for (int a = 0; a < 3; ++a) {
          qmin[a] = std::min(qmin[a], co.qmin[a]);
          qmax[a] = std::max(qmax[a], co.qmax[a]);
        }
      }
      if (!wp.poll(written)) {
        if (err) *err = kWriteCancelled;
        return false;
      }
    }

    if (compressed_laz) {
      const int64_t table_offset = static_cast<int64_t>(ofs.tellp());
      const uint32_t version = 0;
      const uint32_t count = static_cast<uint32_t>(chunk_table.size());
      ofs.write(reinterpret_cast<const char*>(&version), 4);
      ofs.write(reinterpret_cast<const char*>(&count), 4);
      lazperf::compress_chunk_table(
          [&ofs](const unsigned char* p, size_t len) { ofs.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(len)); },
          chunk_table, false);
      ofs.seekp(static_cast<std::streamoff>(point_offset));
      ofs.write(reinterpret_cast<const char*>(&table_offset), 8);
    }

    // Final header: counts, returns and the bounds of the written grid values.
    if (written > 0) {
      hdr.minx = static_cast<double>(qmin[0]) * plan.scale[0] + plan.offset[0];
      hdr.maxx = static_cast<double>(qmax[0]) * plan.scale[0] + plan.offset[0];
      hdr.miny = static_cast<double>(qmin[1]) * plan.scale[1] + plan.offset[1];
      hdr.maxy = static_cast<double>(qmax[1]) * plan.scale[1] + plan.offset[1];
      hdr.minz = static_cast<double>(qmin[2]) * plan.scale[2] + plan.offset[2];
      hdr.maxz = static_cast<double>(qmax[2]) * plan.scale[2] + plan.offset[2];
    }
    if (plan.las14) {
      hdr.point_count_14 = written;
      for (int r = 0; r < 15; ++r) hdr.points_by_return_14[r] = by_return[r];
      hdr.point_count = 0;  // legacy counts are zero for PDRF 6-10
    } else {
      hdr.point_count = static_cast<uint32_t>(written);
      for (int r = 0; r < 5; ++r) hdr.points_by_return[r] = static_cast<uint32_t>(by_return[r]);
    }
    write_header();
    ofs.close();
    if (!ofs) {
      if (err) *err = "Failed while writing LAS/LAZ: " + path;
      return false;
    }
    return wp.commit(staged, err);
  } catch (const std::exception& ex) {
    if (err) *err = std::string("LAS/LAZ write error: ") + ex.what();
    return false;
  }
}

} // namespace cnori
