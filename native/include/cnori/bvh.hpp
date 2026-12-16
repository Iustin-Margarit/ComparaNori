#pragma once

#include "cnori/mesh.hpp"
#include "cnori/thread_pool.hpp"

#include <cstdint>
#include <vector>

namespace cnori {

struct MeshClosestHit {
  bool hit = false;
  uint32_t triangle_index = 0;
  float dist2 = 0.0f;
  float signed_distance = 0.0f;
  float closest_x = 0.0f;
  float closest_y = 0.0f;
  float closest_z = 0.0f;
  float normal_x = 0.0f;
  float normal_y = 0.0f;
  float normal_z = 1.0f;
};

struct MeshRayHit {
  bool hit = false;
  uint32_t triangle_index = 0;
  float t = 0.0f;
  float u = 0.0f;
  float v = 0.0f;
  float hit_x = 0.0f;
  float hit_y = 0.0f;
  float hit_z = 0.0f;
};

/// Cache-friendly 32-byte Surface Area Heuristic (SAH) Bounding Volume Hierarchy
/// for high-speed ray-triangle and exact signed closest-point-on-triangle queries.
class MeshBvh {
public:
  struct alignas(32) Node {
    float min_x = 0.0f, min_y = 0.0f, min_z = 0.0f;
    uint32_t left_or_first = 0; // Internal: left child node; Leaf: first tri index in tri_order_
    float max_x = 0.0f, max_y = 0.0f, max_z = 0.0f;
    uint32_t count = 0;         // 0 = internal node; >0 = leaf triangle count
  };
  static_assert(sizeof(Node) == 32, "MeshBvh::Node must remain 32 bytes (half cache line)");

  void build(const TriangleMesh& mesh, const CancellationToken* cancel = nullptr);

  bool empty() const noexcept { return nodes_.empty(); }
  size_t node_count() const noexcept { return nodes_.size(); }
  size_t triangle_count() const noexcept { return tri_order_.size(); }

  /// Finds exact closest point & watertight signed distance on the mesh (using Baerentzen-Aanaes pseudonormals).
  /// Pass `max_dist2` to prune distant subtrees cleanly.
  MeshClosestHit closest_point(
      const TriangleMesh& mesh,
      float qx, float qy, float qz,
      float max_dist2 = 1e30f) const noexcept;

  /// Möller-Trumbore ray-triangle intersection accelerated by SAH BVH.
  MeshRayHit intersect_ray(
      const TriangleMesh& mesh,
      float ox, float oy, float oz,
      float dx, float dy, float dz,
      float t_min = 0.0f,
      float t_max = 1e30f) const noexcept;

private:
  struct TriPacked {
    float ax, ay, az;
    float abx, aby, abz;
    float acx, acy, acz;
    uint32_t orig_tri_idx;
  };

  static constexpr uint32_t kLeafMaxTris = 8;

  std::vector<Node> nodes_;
  std::vector<uint32_t> tri_order_;
  std::vector<TriPacked> packed_tris_; // Reordered contiguous triangles matching tri_order_

  // Precomputed centroids & AABBs during build only
  struct BuildTri {
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;
    float cx, cy, cz;
    uint32_t idx;
  };

  void build_into_node(uint32_t nid, std::vector<BuildTri>& tris, uint32_t start, uint32_t count, uint32_t depth);
};

} // namespace cnori
