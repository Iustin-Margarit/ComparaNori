#pragma once
// H-27b2 / ADR-0003 stage 3: streaming ingest of a point cloud file into `.cnori` v2.
//
// The file is read in batches (PointBatchReader) five times, and never held whole in RAM:
//   1. bounds and value ranges (this pass also settles the LAS colour depth);
//   2. a histogram of the Morton cells at a level L (the smallest whose largest cell fits a
//      bucket), from which every octree node above L is replayed: its point count, whether it
//      splits, and where each level-L cell's points fall in its sequence;
//   3. every point's row is spilled to a temporary file, grouped into buckets of whole level-L
//      cells sized by the RAM budget;
//   4. per bucket: sort, remove the ancestors' LOD picks, split the level-L subtrees (the
//      builder's own code), giving the node structure below L;
//   5. per bucket again: every point is written straight to its slot in the output file.
// Then a pass over the written file computes the node CRCs, and the tables are written.
//
// The result is byte-identical to `load -> build_morton_octree -> save_cnori` of the same scan
// (tested node by node and byte by byte). Peak RAM is about one bucket plus one batch; a single
// level-L cell larger than the budget makes its bucket exceed it (`stats.over_budget`).

#include "cnori/octree.hpp"
#include "cnori/point_batch_reader.hpp"
#include "cnori/thread_pool.hpp"

#include <cstdint>
#include <string>

namespace cnori {

struct CnoriIngestOptions {
  OctreeBuildOptions octree{};    ///< must match the options a whole-file save would use
  size_t ram_budget_bytes = 0;    ///< 0: the global CacheBudget limit
  size_t batch_points = size_t{1} << 20;
  uint64_t bucket_points = 0;     ///< tests: force the bucket capacity in points (0: from the budget)
  /// BL-092 tests: pretend the output's volume has this many bytes free (0: ask the OS).
  uint64_t free_disk_bytes = 0;
  /// BL-068: build the cell histogram on the bounds the header states (LAS / LAZ) and check them
  /// in the same pass, saving the separate bounds pass when they are exact. Off: always 3 passes.
  bool use_header_bounds = true;
};

/// BL-092: disk bytes an ingest of `points` rows of `row_bytes` needs at its peak: the spill file
/// and the output exist together while the columns are written (~2 x row bytes per point), plus
/// the node tables and metadata (bounded here by 1/32 of a copy) and 64 MiB of slack.
uint64_t ingest_disk_bytes(uint64_t points, uint32_t row_bytes) noexcept;

struct CnoriIngestStats {
  uint64_t points = 0;
  uint32_t level = 0;             ///< L: nodes above it are replayed from the histogram
  uint32_t buckets = 0;
  uint64_t bucket_capacity = 0;   ///< points per bucket the budget allows
  uint64_t largest_bucket = 0;    ///< points in the largest bucket
  uint64_t spill_bytes = 0;
  uint32_t node_count = 0;
  bool over_budget = false;       ///< a level-L cell alone exceeds the bucket capacity
  bool header_bounds_used = false; ///< BL-068: the header's bounds were exact; no bounds pass ran
};

struct CnoriIngestResult {
  bool ok = false;
  bool cancelled = false;
  bool empty_input = false;       ///< the scan holds no valid point (nothing was written)
  std::string error;
  CnoriIngestStats stats;
  double elapsed_ms = 0.0;
};

/// Ingests scan `scan` of `reader` into a `.cnori` v2 file at `out_path` (atomic: on failure or
/// cancel an existing file there is left untouched). The reader is rewound as needed. The spill
/// file is a hidden sibling of `out_path` and is always removed.
CnoriIngestResult ingest_cnori(PointBatchReader& reader, size_t scan, const std::string& out_path,
                               const CnoriIngestOptions& opts = {}, const CancellationToken* cancel = nullptr,
                               ProgressReporter* progress = nullptr);

/// Bytes one point takes in each `.cnori` v2 column of a scan with this schema (the in-RAM size of
/// a loaded point, near enough, and the spill row size).
uint32_t ingest_row_bytes(const PointBatchSchema& schema);

/// H-27b3: what the app needs to choose between a whole-file load and a streaming ingest.
struct PointFileProbe {
  bool ok = false;
  std::string error;
  /// The format has a batch reader (LAS, LAZ, vertex-only PLY, E57). False: load it whole.
  bool streamable = false;
  std::vector<uint64_t> scan_records;   ///< records each scan declares
  std::vector<uint32_t> scan_row_bytes; ///< ingest_row_bytes of each scan
  /// Sum over scans of records x row bytes.
  uint64_t estimated_bytes = 0;
};

/// Reads only headers. A file of a streamable format that its batch reader rejects gives
/// `ok == false` with the reader's error (the whole-file loader would reject it too).
PointFileProbe probe_point_file(const std::string& path, const LoadOptions& load_opts);

/// Opens `in_path` with `open_point_batch_reader` and ingests scan `scan`.
CnoriIngestResult ingest_file_to_cnori(const std::string& in_path, const LoadOptions& load_opts, size_t scan,
                                       const std::string& out_path, const CnoriIngestOptions& opts = {},
                                       const CancellationToken* cancel = nullptr, ProgressReporter* progress = nullptr);

} // namespace cnori
