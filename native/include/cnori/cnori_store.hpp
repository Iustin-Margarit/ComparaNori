#pragma once

// H-27 / ADR-0003: `.cnori` v2, the canonical columnar store.
//
// File layout (little-endian; every section start 8-aligned, every column 64-aligned):
//   [CnoriV2Header, 256 B]
//   [metadata blob]          CRS WKT, LAS header facts + CRS VLRs, sensor pose + scan images,
//                            scalar-field names, per-point labels
//   [column table]           one CnoriColumnRecord per attribute column
//   [node table]             OctreeNodeRecord per node (same record as the in-memory octree)
//   [node checksums]         u32 CRC-32C per node over its slices of every column, in table order
//   [column data]            each column a contiguous array over ALL points in node order, so node
//                            n's points are [first_n, first_n + count_n) in every column
// The header carries a CRC of itself and a CRC of everything between the header and the data.
//
// Octree node order is the file's point order (as in PotreeConverter / Entwine output): saving
// writes the points node by node, and opening returns the cloud in that order with an octree whose
// `point_order` is the identity (no rebuild, sequential copies, spatially coherent memory).
// Every attribute and label moves with its point; a cloud's original (acquisition) order is NOT
// kept, so a reopened cloud must never be indexed as a scan grid (`sensor.grid_cols / rows` stay
// as information only).
// Coordinates stay float32 local + double[3] global shift, bit-exact; see ADR-0003
// "Implementation notes (H-27a)" for why xyz is not stored as node-quantized int32.
//
// Writes are atomic (StagedFile: temporary sibling, then one rename). Readers check magic,
// version, both table CRCs and every offset / size against the file before reading, and each
// node's CRC while copying it.

#include "cnori/octree.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace cnori {

constexpr uint32_t kCnoriV2Version = 2;

/// Column kinds of a `.cnori` v2 file. Values are part of the format: never renumber.
enum class CnoriColumnKind : uint32_t {
  X = 1, Y = 2, Z = 3,
  R = 4, G = 5, B = 6,
  NX = 7, NY = 8, NZ = 9,
  Intensity = 10,
  Classification = 11,
  LasInfo = 12,
  GpsTime = 13,
  ScalarField = 14,
  // 15: reserved (an early H-27 draft used it for a source-index column; never written).
};

struct CnoriOpenResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  uint32_t format_version = 0;
  /// v2: the full cloud, every attribute, in node order. v1: empty (a v1 file holds only the
  /// render payload, so it opens view-only as before).
  PointCloud cloud;
  bool has_cloud = false;
  /// v2: an in-memory octree over `cloud` (identity `point_order`, its `source` shares the
  /// cloud's columns). v1: the mmap-backed octree.
  std::shared_ptr<OctreeIndex> octree;
  /// BL-076: set only by a deferred open (`CnoriOpenOptions::defer_node_checks`). The node data
  /// is not verified yet: the octree checks each node on first read, and `finish_cnori_open`
  /// verifies the rest before the cloud may be used.
  std::shared_ptr<CnoriNodeVerifier> verifier;
  double elapsed_ms = 0.0;
};

struct CnoriOpenOptions {
  /// BL-076: check the header, the tables and the node structure now, and the node data later
  /// (each node on first read through the octree; all of it in `finish_cnori_open`). The first
  /// frame then reads the root tiles only instead of the whole file. Ignored for v1 files.
  bool defer_node_checks = false;
};

/// Opens a `.cnori` file of either version.
CnoriOpenResult open_cnori(const std::string& path, const CancellationToken* cancel = nullptr,
                           ProgressReporter* progress = nullptr, const CnoriOpenOptions& opts = {});

/// BL-076: completes a deferred open. Verifies every node not verified yet; on success the cloud
/// is ready for operators (`verifier` is cleared and missing scalar-field statistics computed).
/// On a checksum mismatch it fails and the cloud must be dropped; the octree keeps hiding the
/// damaged nodes. A result that was not deferred is returned unchanged.
CnoriOpenResult finish_cnori_open(CnoriOpenResult&& opened, const CancellationToken* cancel = nullptr,
                                  ProgressReporter* progress = nullptr);

/// Writes `cloud` with every attribute as `.cnori` v2, in the node order of `octree`.
/// `octree` must index `cloud`: an in-memory octree built from it (same point count; its
/// `point_order` lists cloud point ids), or nullptr to build one here. Atomic: on failure or
/// cancel an existing file at `path` is left untouched.
bool save_cnori(const PointCloud& cloud, const OctreeIndex* octree, const std::string& path,
                std::string* err = nullptr, const CancellationToken* cancel = nullptr,
                ProgressReporter* progress = nullptr);

/// True if `octree` was built from these exact point positions (it shares `cloud`'s x / y / z
/// columns), so its node order can be reused for `save_cnori`.
bool octree_indexes_cloud(const OctreeIndex& octree, const PointCloud& cloud) noexcept;

/// The points of an mmap-backed v1 `.cnori` octree as a cloud in payload order (x / y / z, RGB
/// when the file had it, the payload scalar as intensity when the file had intensity), plus an
/// in-memory octree over it with the same nodes. Lets a v1 file be re-saved as v2 (the v1 payload
/// never held more than this). `ok` is false (with `error`) for a payload whose nodes do not tile
/// it contiguously.
struct V1Conversion {
  bool ok = false;
  std::string error;
  PointCloud cloud;
  std::shared_ptr<OctreeIndex> octree;
};
V1Conversion cloud_from_v1_octree(const OctreeIndex& v1);

} // namespace cnori
