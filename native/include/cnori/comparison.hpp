#pragma once

#include "cnori/bvh.hpp"
#include "cnori/mesh.hpp"
#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cnori {

struct DistanceStatsResult {
  bool ok = false;
  bool cancelled = false;
  std::string error;
  std::string primary_scalar_field;
  std::vector<std::string> scalar_fields_added;
  uint64_t valid_count = 0;
  double min_val = 0.0;
  double max_val = 0.0;
  double mean = 0.0;
  double std_dev = 0.0;
  double rms = 0.0;
  double elapsed_ms = 0.0;
};

// -----------------------------------------------------------------------------
// 6.4 Cloud-to-Cloud (C2C) Distance
// -----------------------------------------------------------------------------
enum class C2CLocalModel : uint8_t {
  None = 0,
  LeastSquaresPlane = 1,
  Triangulation2D5 = 2,
  Quadric = 3,
};

struct C2COptions {
  C2CLocalModel local_model = C2CLocalModel::None;
  uint32_t k_neighbors = 12;
  float max_distance = 0.0f; // 0 = no clamp/limit
  bool split_xyz = false;
};

DistanceStatsResult compute_c2c_distance(
    const PointCloud& reference,
    PointCloud& compared,
    const C2COptions& opts = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

// -----------------------------------------------------------------------------
// 6.5 Cloud-to-Mesh (C2M) Signed Distance
// -----------------------------------------------------------------------------
struct C2MOptions {
  bool signed_distance = true;
  float max_distance = 0.0f; // 0 = unlimited
  bool flip_normals = false;
};

DistanceStatsResult compute_c2m_distance(
    const TriangleMesh& mesh,
    const MeshBvh& bvh,
    PointCloud& compared,
    const C2MOptions& opts = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

// -----------------------------------------------------------------------------
// 6.6 M3C2 Distance Algorithm (Lague et al., 2013)
// -----------------------------------------------------------------------------
struct M3C2Options {
  float normal_scale = 0.5f;         // D: diameter for normal estimation sphere
  float proj_scale = 0.5f;           // d: cylinder projection diameter
  float max_depth = 2.0f;            // half-length of projection cylinder
  float registration_error = 0.0f;   // reg: registration uncertainty for LoD95%
  bool use_cloud1_normals = false;
  std::array<float, 3> preferred_orientation = {0.0f, 0.0f, 1.0f};
  uint32_t min_points_per_cloud = 1;
};

DistanceStatsResult compute_m3c2_distance(
    PointCloud& cloud1,
    const PointCloud& cloud2,
    const M3C2Options& opts = {},
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

} // namespace cnori
