#pragma once

#include "cnori/platform.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <filesystem>
#include <string>
#include <vector>

namespace cnori {

/// High-performance Triangle Mesh container with double[3] Global Shift,
/// SoA vertices, optional vertex colors/normals/scalar fields, and watertight pseudonormals.
class TriangleMesh {
public:
  std::string name;
  std::string source_path;
  std::array<double, 3> global_shift = {0.0, 0.0, 0.0};
  AABB3f bounds;

  // Vertex SoA arrays (length = vertex_count())
  AlignedBuffer<float> vx;
  AlignedBuffer<float> vy;
  AlignedBuffer<float> vz;

  // Optional vertex normals (angle-weighted pseudonormals when computed)
  AlignedBuffer<float> vnx;
  AlignedBuffer<float> vny;
  AlignedBuffer<float> vnz;

  // Optional vertex RGB colors
  AlignedBuffer<uint8_t> vr;
  AlignedBuffer<uint8_t> vg;
  AlignedBuffer<uint8_t> vb;

  // Optional per-vertex scalar fields
  std::vector<ScalarField> scalar_fields;

  // Contiguous triangle index triplets (length = 3 * triangle_count())
  std::vector<uint32_t> indices;

  // Per-triangle unit face normals (length = 3 * triangle_count(), interleaved xyz)
  std::vector<float> face_normals;

  // Per-half-edge / edge pseudonormals for watertight signed C2M distance (3 edges * 3 floats per tri)
  // Edge 0 = (v0, v1), Edge 1 = (v1, v2), Edge 2 = (v2, v0)
  std::vector<float> edge_pseudonormals;

  size_t vertex_count() const noexcept { return vx.size(); }
  size_t triangle_count() const noexcept { return indices.size() / 3; }
  bool empty() const noexcept { return vx.empty() || indices.size() < 3; }

  bool has_normals() const noexcept {
    return !vnx.empty() && vnx.size() == vx.size() && vny.size() == vx.size() && vnz.size() == vx.size();
  }
  bool has_rgb() const noexcept {
    return !vr.empty() && vr.size() == vx.size() && vg.size() == vx.size() && vb.size() == vx.size();
  }

  void resize_vertices(size_t count) {
    vx.resize_uninitialized(count);
    vy.resize_uninitialized(count);
    vz.resize_uninitialized(count);
  }

  void enable_normals(size_t count) {
    vnx.resize_uninitialized(count);
    vny.resize_uninitialized(count);
    vnz.resize_uninitialized(count);
  }

  void enable_rgb(size_t count) {
    vr.resize_uninitialized(count);
    vg.resize_uninitialized(count);
    vb.resize_uninitialized(count);
  }

  void recompute_bounds() noexcept;
  AABB3d global_bounds() const noexcept;

  /// Computes unit face normals, angle-weighted vertex pseudonormals, and edge pseudonormals
  /// (Baerentzen & Aanaes 2005) for exact watertight signed point-to-mesh distance & smooth shading.
  void compute_normals_and_pseudonormals();

  /// Computes total mesh surface area and signed enclosed volume (exact for closed manifold meshes).
  void compute_area_and_volume(double& out_surface_area, double& out_signed_volume) const noexcept;

  /// ADR-0002: called when a mesh version is committed (scalar-field columns become shared COW).
  void freeze() noexcept {
    for (auto& sf : scalar_fields) sf.values.freeze();
  }

  /// Uniform area-weighted random point sampling directly on mesh triangles (preserving Global Shift, normals, RGB).
  /// Area-weighted uniform sampling. A cancelled call returns an empty cloud.
  PointCloud sample_points(size_t point_count, uint32_t seed = 42u, const CancellationToken* cancel = nullptr,
                           ProgressReporter* progress = nullptr) const;

  size_t memory_bytes() const noexcept;
};

struct MeshSummary {
  uint32_t id = 0;
  std::string name;
  std::string source_path;
  size_t vertex_count = 0;
  size_t triangle_count = 0;
  size_t memory_bytes = 0;
  double surface_area = 0.0;
  double signed_volume = 0.0;
  std::array<double, 3> global_shift = {0.0, 0.0, 0.0};
  AABB3f local_bounds;
  AABB3d global_bounds;
  bool has_normals = false;
  bool has_rgb = false;
  std::vector<std::string> scalar_field_names;
};

struct MeshLoadResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  TriangleMesh mesh;
  size_t skipped_parts = 0;  ///< BL-037: glTF parts that are not plain triangles (lines, points, strips, fans)
  double elapsed_ms = 0.0;
};

/// Loads OBJ, STL (binary & ASCII), PLY Mesh, or glTF / GLB mesh with automatic double[3] Global Shift.
MeshLoadResult load_triangle_mesh(
    const std::string& path,
    bool auto_global_shift = true,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

namespace detail {
/// Resolves a glTF external buffer URI against the .gltf's folder (ADR-0001 §4a "Sidecar files").
/// Fails closed: false for absolute/rooted/`..`/`:` URIs, anything resolving outside the folder,
/// or any filesystem error. Exposed for tests.
bool resolve_gltf_sidecar(const std::string& gltf_path, const std::string& uri, std::filesystem::path& out, std::string& err);

/// BL-031: total byte length of a GLB container (12-byte header + JSON chunk + BIN chunk, each
/// chunk 4-byte aligned with an 8-byte header), or nullopt when it does not fit the format's uint32
/// length fields (> 4 GiB). Exposed for tests.
std::optional<uint32_t> glb_container_length(uint64_t json_bytes, uint64_t bin_bytes);

/// BL-081: the triangle count of a binary STL, or nullopt when it does not fit the format's uint32
/// field (it used to be cut to its low 32 bits). Exposed for tests.
std::optional<uint32_t> binary_stl_triangle_count(uint64_t triangles);

/// BL-084: estimated peak bytes of loading a mesh with `vertices` vertices and `indices` indices,
/// reached at the end of `compute_normals_and_pseudonormals`. Per vertex 48 B: float positions
/// (12) and normals (12) plus the double angle-weight accumulator (24). Per index 128 B, the worst
/// case of a triangle soup (non-indexed or instanced glTF: no shared vertices, so one edge-map
/// entry per index): the index (4), face normals (4), edge pseudonormals (12), the edge map's node
/// (48 B + a 16 B heap header) and its buckets (16 B each, up to 2 per entry after a power-of-two
/// rehash: 32), plus 12 B of margin. Review fix: the first estimate (56 B, 2/3 of an entry per
/// index) was 1.5x under the measured soup peak (`cnori_bench --mesh-ram`); a shared-vertex grid
/// measures ~65 B per index, so the bound is conservative there.
constexpr uint64_t mesh_load_peak_bytes(uint64_t vertices, uint64_t indices) noexcept {
  return vertices * 48u + indices * 128u;
}

/// BL-084: whether an instanced glTF of that size may be built on a machine with `total_ram_bytes`
/// of physical RAM: its load peak must fit in three quarters of it (the rest is left to the OS
/// and the app). An unknown RAM size (0) allows it; the fixed vertex / index caps still apply.
/// Exposed for tests.
constexpr bool gltf_instancing_fits_ram(uint64_t vertices, uint64_t indices, uint64_t total_ram_bytes) noexcept {
  return total_ram_bytes == 0 || mesh_load_peak_bytes(vertices, indices) <= total_ram_bytes / 4 * 3;
}
}  // namespace detail

/// Saves TriangleMesh to OBJ, STL (binary or ASCII), PLY Mesh, or GLB (glTF 2.0 binary).
bool save_triangle_mesh(
    const TriangleMesh& mesh,
    const std::string& path,
    bool binary = true,
    std::string* err = nullptr,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

/// Helper to build a synthetic analytical unit sphere or box mesh (useful for metrology tests & demos).
TriangleMesh make_icosphere_mesh(float radius, int subdivisions = 3, std::array<double, 3> shift = {0.0, 0.0, 0.0});
TriangleMesh make_plane_mesh(float width, float height, int segs_x = 4, int segs_y = 4);

} // namespace cnori
