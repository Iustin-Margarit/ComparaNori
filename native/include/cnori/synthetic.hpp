#pragma once

#include "cnori/point_cloud.hpp"
#include "cnori/thread_pool.hpp"

#include <cstddef>
#include <cstdint>

namespace cnori {

struct SyntheticSceneOptions {
  size_t point_count = 1'000'000;
  uint32_t seed = 42;
  bool include_rgb = true;
  bool include_intensity = true;
  bool include_normals = false;
  bool include_classification = true;
  // Optional geospatial offset (e.g., UTM coordinates) to stress-test Global Shift
  std::array<double, 3> global_origin = {0.0, 0.0, 0.0};
};

/// Multi-threaded realistic terrain + building + sphere + tree/noise synthetic generator.
PointCloud generate_synthetic_scene(
    const SyntheticSceneOptions& opts,
    const CancellationToken* cancel = nullptr,
    ProgressReporter* progress = nullptr);

} // namespace cnori
