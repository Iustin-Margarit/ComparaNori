#pragma once
// `.cnori` v2 on-disk records and the writer steps shared by `save_cnori` and the streaming
// ingest (H-27b2), so both write the same bytes. Layout: see cnori/cnori_store.hpp. Not a public
// header.

#include "cnori/cnori_store.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace cnori::cnori_v2 {

constexpr char kV2Magic[8] = {'C', 'N', 'O', 'R', 'I', '0', '2', '\0'};
constexpr uint32_t kMaxColumns = 4096;

struct Header {
  char magic[8];
  uint32_t version;
  uint32_t header_bytes;
  uint64_t file_bytes;
  uint64_t total_points;
  uint32_t node_count;
  uint32_t max_depth;
  uint32_t column_count;
  uint32_t flags;
  double global_shift[3];
  float local_bounds[6];
  float root_min[3];
  float root_size;
  float scalar_min;
  float scalar_max;
  uint64_t meta_offset;
  uint64_t meta_bytes;
  uint64_t columns_offset;
  uint64_t nodes_offset;
  uint64_t node_crc_offset;
  uint64_t data_offset;
  uint32_t tables_crc;  // CRC-32C of bytes [header_bytes, data_offset)
  uint32_t header_crc;  // CRC-32C of this header with header_crc = 0
  uint8_t reserved[80];
};
static_assert(sizeof(Header) == 256, "the .cnori v2 header must stay 256 bytes");

struct ColumnRecord {
  uint32_t kind;
  uint32_t elem_bytes;
  uint64_t offset;  // absolute file offset
  uint64_t bytes;   // elem_bytes * total_points
  float stat_min;
  float stat_max;
  uint32_t flags;  // bit 0: stat_min / stat_max valid (scalar fields)
  uint32_t reserved;
};
static_assert(sizeof(ColumnRecord) == 40, "a .cnori v2 column record must stay 40 bytes");

uint32_t elem_bytes_of(CnoriColumnKind k) noexcept;

/// The metadata blob of `c` (CRS, LAS facts, sensor, scalar-field names, labels). `order[slot]` is
/// the cloud point stored at `slot` (labels are written in node order); nullptr is the identity.
std::vector<uint8_t> write_meta(const PointCloud& c, const uint32_t* order);

/// A header with every field but the offsets and CRCs, for `n` points and these octree facts.
Header make_header(uint64_t n, uint32_t node_count, uint32_t max_depth, uint32_t column_count,
                   const std::array<double, 3>& global_shift, const AABB3f& local_bounds, const float root_min[3],
                   float root_size, float scalar_min, float scalar_max);

/// Sets the section offsets of `hdr` and each record's `elem_bytes`, `offset` and `bytes`
/// (`kind`, stats and flags must be set), and `hdr.file_bytes`.
void plan_layout(Header& hdr, std::vector<ColumnRecord>& recs, uint64_t meta_bytes);

/// The bytes [meta_offset, data_offset): metadata, column table, node table, node CRCs. Sets
/// `hdr.tables_crc` and `hdr.header_crc`; write the header at 0 and these bytes right after it.
std::vector<uint8_t> seal_tables(Header& hdr, const std::vector<uint8_t>& meta, const std::vector<ColumnRecord>& recs,
                                 const OctreeNodeRecord* nodes, const uint32_t* node_crc);

} // namespace cnori::cnori_v2
