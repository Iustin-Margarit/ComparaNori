#pragma once
// H-27b1: streaming point readers (ADR-0003 stage 3).
//
// A PointBatchReader reads a point cloud file in batches of a bounded number of points, so a file
// larger than RAM can be ingested (H-27b2) without ever holding the whole cloud. Each format's
// whole-file loader (`load_las_laz`, `load_ply`, `load_e57`) and its batch reader share the header
// parsing, validation and per-record decoding code. The contract, tested per format on
// third-party files: concatenating every batch of a scan, then recomputing bounds and scalar-field
// stats, gives exactly the cloud the whole-file loader returns, bit for bit.

#include "cnori/io.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cnori {

/// The columns every batch of a scan carries (`PointCloud::has_*` cannot say this for an empty cloud).
struct PointBatchSchema {
  bool rgb = false;             ///< see PointBatchReader::rgb_pending()
  bool normals = false;
  bool intensity = false;
  bool classification = false;
  bool las_info = false;
  bool gps_time = false;
  std::vector<std::string> scalar_fields;  ///< in the order of `PointCloud::scalar_fields`
};

struct PointBatch {
  size_t scan = 0;              ///< scan index (E57); 0 for single-cloud formats
  uint64_t first_record = 0;    ///< index in the scan of the batch's first file record
  uint64_t record_count = 0;    ///< file records the batch consumed (E57 drops invalid ones)
  /// The points, in file order, with the scan's global shift. Metadata lives in prototype().
  PointCloud cloud;
};

class PointBatchReader {
public:
  virtual ~PointBatchReader() = default;
  PointBatchReader(const PointBatchReader&) = delete;
  PointBatchReader& operator=(const PointBatchReader&) = delete;

  /// Clouds in the file (E57 scans; 1 otherwise). Batches come scan by scan and never span two.
  virtual size_t scan_count() const = 0;
  /// Scan `s` without points: name, source path, CRS, LAS facts, sensor pose and images. LAS and
  /// PLY know the `global_shift` at open; E57 takes it from the scan's first valid point, so it
  /// is final once a batch of that scan held a point. Every batch carries its own shift too.
  virtual const PointCloud& prototype(size_t s) const = 0;
  virtual const PointBatchSchema& schema(size_t s) const = 0;
  /// Records the file declares for scan `s`. Fewer points can come out: invalid E57 records are
  /// dropped, and an ASCII PLY body may hold fewer lines than its header says.
  virtual uint64_t record_count(size_t s) const = 0;

  /// Reads the next batch of at most `max_points` file records (LAZ: whole chunks, at least
  /// one, so a batch can exceed `max_points` by less than one chunk). An E57 batch holds only
  /// the valid records, so it can be empty. Returns false at the end of the file, and on error
  /// or cancel (then `error()` is set, or `cancelled()` is true). A cancelled call leaves the
  /// reader where it was: the next call reads the same batch.
  virtual bool next(PointBatch& out, size_t max_points, const CancellationToken* cancel = nullptr) = 0;
  /// Starts again at the first record of the first scan.
  virtual void rewind() = 0;

  /// LAS / LAZ colour: the whole-file loader stores 16-bit colour as `value >> 8` when any
  /// channel of any point exceeds 255, else as is. While that is unknown, batches carry no RGB
  /// (`schema().rgb` stays true). A complete pass settles it, or `resolve_rgb_depth()`, which
  /// scans until the first value above 255 (a full read for files with 8-bit colour).
  virtual bool rgb_pending() const { return false; }
  /// BL-068: the scan's bounds in local float coordinates as its header states them, computed the
  /// way the decoder computes each point (so an exact header gives the decoded bounds bit for
  /// bit). False when the format has no such header. A hint only: the ingest checks it against
  /// the bounds it decodes and falls back to a separate bounds pass when they differ.
  virtual bool header_bounds(size_t /*s*/, AABB3f& /*local*/) const { return false; }
  virtual bool resolve_rgb_depth(const CancellationToken* /*cancel*/ = nullptr) { return true; }

  const std::string& error() const noexcept { return error_; }
  bool cancelled() const noexcept { return cancelled_; }

protected:
  PointBatchReader() = default;
  std::string error_;
  bool cancelled_ = false;
};

/// BL-067: of the `fit` LAZ chunks that fit a batch, how many to take so they decode in whole
/// waves on `threads` threads (one chunk per task): a whole multiple of `threads` when more than
/// one wave fits, otherwise all of them.
inline size_t laz_batch_chunks(size_t fit, size_t threads) noexcept {
  if (threads <= 1 || fit <= threads) return fit;
  return fit - fit % threads;
}

/// Opens a LAS / LAZ, PLY (vertex-only) or E57 file for batch reading. Validation is the same as
/// the whole-file loader's; returns null with `err` set when the file is rejected.
std::unique_ptr<PointBatchReader> open_point_batch_reader(
    const std::string& path, const LoadOptions& opts, std::string* err);

/// Appends `batch` to `dst` (both must carry the same columns). Test and tooling helper.
void append_point_batch(PointCloud& dst, const PointCloud& batch);

} // namespace cnori
