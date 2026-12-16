#include "cnori/checked_parse.hpp"
#include "cnori/file_io.hpp"
#include "cnori/octree.hpp"
#include "cnori/platform.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace cnori {

namespace {

constexpr char kCnoriMagic[8] = {'C', 'N', 'O', 'R', 'I', '0', '1', '\0'};

struct CnoriDiskHeader {
  char magic[8];
  uint32_t version;
  uint32_t flags; // bit 0: has_rgb, bit 1: has_intensity
  uint64_t total_points;
  uint32_t node_count;
  uint32_t max_depth;
  double global_shift[3];
  float local_bounds[6]; // minX, minY, minZ, maxX, maxY, maxZ
  float root_min[3];
  float root_size;
  float scalar_min;
  float scalar_max;
  uint64_t nodes_offset;
  uint64_t payload_offset;
  uint8_t reserved[104];
};
static_assert(sizeof(CnoriDiskHeader) == 224, "CnoriDiskHeader size check");

} // namespace

bool save_cnori_cache(const OctreeIndex& octree, const std::string& path, std::string* err,
                      const CancellationToken* cancel, ProgressReporter* progress) {
  // Staged: re-saving onto the file this octree is memory-mapped from used to truncate its own
  // source mid-read. Now the final rename fails cleanly on Windows and the original stays intact.
  StagedFile staged(path);
  std::ofstream ofs(staged.temp_path(), std::ios::binary | std::ios::trunc);
  if (!ofs) {
    if (err) *err = "Failed to open .cnori cache file for writing: " + path;
    return false;
  }

  CnoriDiskHeader hdr{};
  std::memcpy(hdr.magic, kCnoriMagic, 8);
  hdr.version = kCnoriFormatVersion;
  hdr.flags = (octree.has_rgb ? 1u : 0u) | (octree.has_intensity ? 2u : 0u);
  hdr.total_points = octree.total_points;
  hdr.node_count = static_cast<uint32_t>(octree.nodes.size());
  hdr.max_depth = octree.max_depth;
  hdr.global_shift[0] = octree.global_shift[0];
  hdr.global_shift[1] = octree.global_shift[1];
  hdr.global_shift[2] = octree.global_shift[2];
  hdr.local_bounds[0] = octree.local_bounds.min_x;
  hdr.local_bounds[1] = octree.local_bounds.min_y;
  hdr.local_bounds[2] = octree.local_bounds.min_z;
  hdr.local_bounds[3] = octree.local_bounds.max_x;
  hdr.local_bounds[4] = octree.local_bounds.max_y;
  hdr.local_bounds[5] = octree.local_bounds.max_z;
  hdr.root_min[0] = octree.root_min[0];
  hdr.root_min[1] = octree.root_min[1];
  hdr.root_min[2] = octree.root_min[2];
  hdr.root_size = octree.root_size;
  hdr.scalar_min = octree.scalar_min;
  hdr.scalar_max = octree.scalar_max;

  const uint64_t nodes_offset = sizeof(CnoriDiskHeader);
  const uint64_t nodes_bytes = static_cast<uint64_t>(octree.nodes.size()) * sizeof(OctreeNodeRecord);
  // Align payload blob to 64 bytes for clean mmap SIMD/DMA reads
  const uint64_t payload_offset = (nodes_offset + nodes_bytes + 63ull) & ~63ull;
  hdr.nodes_offset = nodes_offset;
  hdr.payload_offset = payload_offset;

  ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  if (!octree.nodes.empty()) {
    ofs.write(reinterpret_cast<const char*>(octree.nodes.data()), static_cast<std::streamsize>(nodes_bytes));
  }

  const uint64_t pad = payload_offset - (nodes_offset + nodes_bytes);
  if (pad > 0) {
    uint8_t zeros[64]{};
    ofs.write(reinterpret_cast<const char*>(zeros), static_cast<std::streamsize>(pad));
  }

  const uint64_t payload_bytes = octree.payload_byte_size();
  if (payload_bytes > 0) {
    WriteProgress wp(cancel, progress, "Writing .cnori cache", payload_bytes);
    wp.begin();
    if (octree.is_mmap_backed) {
      // 64 MiB slices: one poll + progress report each instead of one multi-GB write.
      constexpr uint64_t kSlice = 64ull << 20;
      const char* payload = reinterpret_cast<const char*>(octree.mapped_file.data() + octree.mapped_payload_base_offset);
      for (uint64_t off = 0; off < payload_bytes; off += kSlice) {
        if (!wp.poll(off)) {
          if (err) *err = kWriteCancelled;
          return false;
        }
        const uint64_t len = std::min(kSlice, payload_bytes - off);
        ofs.write(payload + off, static_cast<std::streamsize>(len));
      }
    } else {
      // H-08: the in-memory octree has no packed payload; pack node by node (payload offsets
      // are contiguous in node order) through a bounded staging buffer.
      constexpr uint64_t kStagePoints = uint64_t{4} << 20;  // ~80 MiB per staged slice
      std::vector<GpuPoint20> stage;
      std::vector<uint32_t> slice;  // nodes packed into the current slice
      uint64_t written = 0;
      uint64_t slice_points = 0;
      std::atomic<int64_t> unreadable{-1};
      auto flush = [&]() {
        stage.resize(static_cast<size_t>(slice_points));
        // Pack the slice's nodes in parallel; each lands at its own offset within the slice.
        const uint64_t base = written / sizeof(GpuPoint20);
        ThreadPool::global().parallel_for(slice.size(), 1, [&](size_t b, size_t e, uint32_t) {
          for (size_t k = b; k < e; ++k) {
            const auto& n = octree.nodes[slice[k]];
            // BL-076 review F-03: a node that fails its checksum copies nothing; never write a
            // zero-filled hole in its place.
            if (octree.copy_node_points(slice[k], stage.data() + (n.payload_byte_offset / sizeof(GpuPoint20) - base)) !=
                n.point_count) {
              int64_t none = -1;
              unreadable.compare_exchange_strong(none, static_cast<int64_t>(slice[k]));
            }
          }
        });
        if (unreadable.load() >= 0) return false;
        ofs.write(reinterpret_cast<const char*>(stage.data()), static_cast<std::streamsize>(stage.size() * sizeof(GpuPoint20)));
        written += slice_points * sizeof(GpuPoint20);
        slice.clear();
        slice_points = 0;
        return true;
      };
      const auto unreadable_error = [&] {
        if (err) *err = "Octree node " + std::to_string(unreadable.load()) + " could not be read (damaged file); cannot write .cnori cache";
        return false;
      };
      for (uint32_t nid = 0; nid < octree.nodes.size(); ++nid) {
        const auto& n = octree.nodes[nid];
        if (n.point_count == 0) continue;
        if (n.payload_byte_offset != written + slice_points * sizeof(GpuPoint20) || octree.node_point_count(nid) != n.point_count) {
          if (err) *err = "Octree payload layout is inconsistent; cannot write .cnori cache";
          return false;
        }
        if (slice_points + n.point_count > kStagePoints && !slice.empty()) {
          if (!wp.poll(written)) {
            if (err) *err = kWriteCancelled;
            return false;
          }
          if (!flush()) return unreadable_error();
        }
        slice.push_back(nid);
        slice_points += n.point_count;
      }
      if (!slice.empty() && !flush()) return unreadable_error();
      if (written != payload_bytes) {
        if (err) *err = "Octree payload size mismatch while writing .cnori cache";
        return false;
      }
    }
    wp.finish();
  }

  ofs.close();
  if (!ofs) {
    if (err) *err = "Failed while writing .cnori cache: " + path;
    return false;
  }
  if (cancel && cancel->is_cancelled()) {
    if (err) *err = kWriteCancelled;
    return false;
  }
  return staged.commit(err);
}

OctreeBuildResult open_cnori_cache(const std::string& path) {
  const double t_start = now_seconds();
  OctreeBuildResult res;

  auto tree = std::make_shared<OctreeIndex>();
  std::string map_err;
  if (!tree->mapped_file.open(path, &map_err)) {
    res.error = map_err;
    return res;
  }

  if (tree->mapped_file.size() < sizeof(CnoriDiskHeader)) {
    res.error = "Invalid or truncated .cnori cache file: " + path;
    return res;
  }

  CnoriDiskHeader hdr{};
  std::memcpy(&hdr, tree->mapped_file.data(), sizeof(hdr));
  if (std::memcmp(hdr.magic, kCnoriMagic, 8) != 0) {
    res.error = "Invalid .cnori magic header: " + path;
    return res;
  }
  if (hdr.version != kCnoriFormatVersion) {
    res.error = "Unsupported .cnori format version: " + std::to_string(hdr.version);
    return res;
  }

  // H-08 review: every offset and size is checked overflow-safe against the file before use.
  const uint64_t file_size = tree->mapped_file.size();
  const uint64_t nodes_bytes = static_cast<uint64_t>(hdr.node_count) * sizeof(OctreeNodeRecord);
  uint64_t payload_bytes = 0;
  if (!checked_mul(hdr.total_points, sizeof(GpuPoint20), payload_bytes) ||
      !range_ok(hdr.nodes_offset, nodes_bytes, file_size) || !range_ok(hdr.payload_offset, payload_bytes, file_size)) {
    res.error = "Truncated .cnori node table or payload: " + path;
    return res;
  }

  tree->name = path_to_utf8(utf8_path(path).stem());
  tree->source_path = path;
  tree->total_points = hdr.total_points;
  tree->max_depth = hdr.max_depth;
  tree->has_rgb = (hdr.flags & 1u) != 0;
  tree->has_intensity = (hdr.flags & 2u) != 0;
  tree->global_shift = {hdr.global_shift[0], hdr.global_shift[1], hdr.global_shift[2]};
  tree->local_bounds.min_x = hdr.local_bounds[0];
  tree->local_bounds.min_y = hdr.local_bounds[1];
  tree->local_bounds.min_z = hdr.local_bounds[2];
  tree->local_bounds.max_x = hdr.local_bounds[3];
  tree->local_bounds.max_y = hdr.local_bounds[4];
  tree->local_bounds.max_z = hdr.local_bounds[5];
  tree->local_bounds.valid = hdr.total_points > 0;
  tree->root_min[0] = hdr.root_min[0];
  tree->root_min[1] = hdr.root_min[1];
  tree->root_min[2] = hdr.root_min[2];
  tree->root_size = hdr.root_size;
  tree->scalar_min = hdr.scalar_min;
  tree->scalar_max = hdr.scalar_max;

  tree->nodes.resize(hdr.node_count);
  if (hdr.node_count > 0) {
    std::memcpy(tree->nodes.data(), tree->mapped_file.data() + hdr.nodes_offset, static_cast<size_t>(nodes_bytes));
  }
  // Each node's points lie inside the payload, and child links only point forward inside the
  // table (so traversal cannot cycle); the points sum to the header's total.
  uint64_t point_sum = 0;
  for (uint32_t i = 0; i < hdr.node_count; ++i) {
    const OctreeNodeRecord& n = tree->nodes[i];
    const uint64_t bytes = uint64_t{n.point_count} * sizeof(GpuPoint20);
    const bool payload_ok = n.point_count == 0 || (n.payload_byte_offset % sizeof(GpuPoint20) == 0 &&
                                                   range_ok(n.payload_byte_offset, bytes, payload_bytes));
    const bool children_ok = n.child_count <= 8 &&
                             (n.child_count == 0 || (n.first_child_index > i &&
                                                     uint64_t{n.first_child_index} + n.child_count <= hdr.node_count));
    point_sum += n.point_count;
    if (!payload_ok || !children_ok || point_sum > hdr.total_points) {
      res.error = "Corrupt .cnori node table (node " + std::to_string(i) + "): " + path;
      return res;
    }
  }

  tree->is_mmap_backed = true;
  tree->mapped_payload_base_offset = hdr.payload_offset;

  res.ok = true;
  res.octree = std::move(tree);
  res.elapsed_ms = (now_seconds() - t_start) * 1000.0;
  return res;
}

} // namespace cnori
