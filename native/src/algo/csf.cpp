#include "cnori/gis_lidar.hpp"
#include "cnori/platform.hpp"
#include "cnori/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <vector>

namespace cnori {

namespace {

PointCloud extract_cloud_subset(
    const PointCloud& src,
    const std::vector<size_t>& indices,
    const std::string& suffix,
    uint8_t asprs_class) {
  PointCloud out;
  out.name = src.name + suffix;
  out.source_path = src.source_path;
  out.crs_wkt = src.crs_wkt;
  out.las_meta = src.las_meta;
  out.global_shift = src.global_shift;
  out.sensor = src.sensor;

  const size_t n = indices.size();
  // 11.0 review U-08: a subset is no longer the scanner's grid.
  if (n != src.size()) {
    out.sensor.grid_cols = 0;
    out.sensor.grid_rows = 0;
  }
  out.resize_xyz_uninitialized(n);
  const bool has_rgb = src.has_rgb();
  const bool has_nrm = src.has_normals();
  const bool has_int = src.has_intensity();
  if (has_rgb) out.enable_rgb_uninitialized(n);
  if (has_nrm) out.enable_normals_uninitialized(n);
  if (has_int) out.enable_intensity_uninitialized(n);
  out.enable_classification_uninitialized(n);
  // H-12: ground extraction keeps the LAS attributes (returns, GPS time, ...).
  const bool has_las = src.has_las_info();
  const bool has_gps = src.has_gps_time();
  if (has_las) out.las_info.resize_uninitialized(n);
  if (has_gps) out.gps_time.resize_uninitialized(n);
  if (has_las || has_gps) {
    const auto& cs = src;
    LasPointInfo* oli = has_las ? out.las_info.data() : nullptr;
    double* ogt = has_gps ? out.gps_time.data() : nullptr;
    for (size_t i = 0; i < n; ++i) {
      if (oli) oli[i] = cs.las_info[indices[i]];
      if (ogt) ogt[i] = cs.gps_time[indices[i]];
    }
  }

  for (const auto& sf : src.scalar_fields) {
    out.add_scalar_field(sf.name, n);
  }

  // Raw write pointers, taken once (CowColumn: avoid a per-element write check in the gather).
  float* ox = out.x.data();
  float* oy = out.y.data();
  float* oz = out.z.data();
  uint8_t* orr = has_rgb ? out.r.data() : nullptr;
  uint8_t* og = has_rgb ? out.g.data() : nullptr;
  uint8_t* ob = has_rgb ? out.b.data() : nullptr;
  float* onx = has_nrm ? out.nx.data() : nullptr;
  float* ony = has_nrm ? out.ny.data() : nullptr;
  float* onz = has_nrm ? out.nz.data() : nullptr;
  float* oint = has_int ? out.intensity.data() : nullptr;
  uint8_t* ocls = out.classification.data();
  std::vector<float*> osf(out.scalar_fields.size());
  for (size_t f = 0; f < osf.size(); ++f) osf[f] = out.scalar_fields[f].values.data();

  for (size_t i = 0; i < n; ++i) {
    const size_t s = indices[i];
    ox[i] = src.x[s];
    oy[i] = src.y[s];
    oz[i] = src.z[s];
    if (has_rgb) {
      orr[i] = src.r[s];
      og[i] = src.g[s];
      ob[i] = src.b[s];
    }
    if (has_nrm) {
      onx[i] = src.nx[s];
      ony[i] = src.ny[s];
      onz[i] = src.nz[s];
    }
    if (has_int) oint[i] = src.intensity[s];
    ocls[i] = asprs_class;
    for (size_t f = 0; f < osf.size(); ++f) osf[f][i] = src.scalar_fields[f].values[s];
  }
  for (auto& sf : out.scalar_fields) sf.recompute_stats();
  out.recompute_bounds();
  return out;
}

} // namespace

namespace {
/// Out of line so the cancel exits do not grow `run_csf` (keeps its hot loops' code generation).
CsfResult csf_cancelled() {
  CsfResult r;
  r.cancelled = true;
  r.error = "CSF cancelled";
  return r;
}
}  // namespace

CsfResult run_csf(
    const PointCloud& cloud,
    const CsfParams& params,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  CsfResult res;

  const size_t n = cloud.size();
  if (n == 0) {
    res.error = "CSF requires a non-empty point cloud";
    return res;
  }

  // Derive rigidness & slope_smooth from preset unless explicitly overridden
  int rigidness = params.rigidness;
  bool slope_smooth = params.slope_smooth;
  if (rigidness <= 0) {
    switch (params.preset) {
      case CsfScenePreset::SteepSlope: rigidness = 1; slope_smooth = true; break;
      case CsfScenePreset::Relief:     rigidness = 2; slope_smooth = true; break;
      case CsfScenePreset::Flat:       rigidness = 3; slope_smooth = false; break;
    }
  }
  if (params.override_slope_smooth) {
    slope_smooth = params.slope_smooth;
  }
  rigidness = std::clamp(rigidness, 1, 3);

  AABB3f bounds = cloud.bounds;
  if (!bounds.valid) {
    bounds = compute_bounds_soa(cloud.x.data(), cloud.y.data(), cloud.z.data(), n);
  }

  float res_xy = std::max(params.cloth_resolution, 1e-3f);
  const float span_x = std::max(bounds.max_x - bounds.min_x, res_xy);
  const float span_y = std::max(bounds.max_y - bounds.min_y, res_xy);

  // Guard grid memory budget (max ~4M cloth particles -> ~64 MB working set)
  constexpr double kMaxClothParticles = 4'000'000.0;
  const double est_cells = (static_cast<double>(span_x) / res_xy + 3.0) *
                           (static_cast<double>(span_y) / res_xy + 3.0);
  if (est_cells > kMaxClothParticles) {
    res_xy = static_cast<float>(res_xy * std::sqrt(est_cells / kMaxClothParticles));
  }

  const uint32_t cols = static_cast<uint32_t>(std::floor(span_x / res_xy)) + 3u;
  const uint32_t rows = static_cast<uint32_t>(std::floor(span_y / res_xy)) + 3u;
  const float origin_x = bounds.min_x - res_xy;
  const float origin_y = bounds.min_y - res_xy;
  const float inv_res = 1.0f / res_xy;
  const size_t num_particles = static_cast<size_t>(cols) * rows;

  if (progress) progress->report(0.05f, "CSF: Projecting cloud onto inverted cloth grid...");

  // Zhang et al. 2016: invert Z so ground becomes peaks (maximum z_inv)
  const float neg_inf = -std::numeric_limits<float>::infinity();
  std::vector<float> min_limit(num_particles, neg_inf);
  std::vector<uint8_t> has_pts(num_particles, 0u);

  float max_z_inv = neg_inf;
  for (size_t i = 0; i < n; ++i) {
    const float zi = -cloud.z[i];
    if (!std::isfinite(zi)) continue;
    if (zi > max_z_inv) max_z_inv = zi;
    const int c = std::clamp(static_cast<int>(std::round((cloud.x[i] - origin_x) * inv_res)), 0, static_cast<int>(cols) - 1);
    const int r = std::clamp(static_cast<int>(std::round((cloud.y[i] - origin_y) * inv_res)), 0, static_cast<int>(rows) - 1);
    const size_t idx = static_cast<size_t>(r) * cols + static_cast<size_t>(c);
    if (zi > min_limit[idx]) {
      min_limit[idx] = zi;
      has_pts[idx] = 1u;
    }
  }

  if (!std::isfinite(max_z_inv)) {
    res.error = "CSF encountered non-finite point coordinates";
    return res;
  }

  // Multi-source BFS to assign nearest terrain collision height to empty cloth nodes
  std::queue<uint32_t> bfs;
  std::vector<uint8_t> visited(num_particles, 0u);
  for (size_t idx = 0; idx < num_particles; ++idx) {
    if (has_pts[idx]) {
      visited[idx] = 1u;
      bfs.push(static_cast<uint32_t>(idx));
    }
  }
  constexpr int kDx[4] = {-1, 1, 0, 0};
  constexpr int kDy[4] = {0, 0, -1, 1};
  while (!bfs.empty()) {
    const uint32_t cur = bfs.front();
    bfs.pop();
    const int cx = static_cast<int>(cur % cols);
    const int cy = static_cast<int>(cur / cols);
    const float h = min_limit[cur];
    for (int d = 0; d < 4; ++d) {
      const int nx = cx + kDx[d];
      const int ny = cy + kDy[d];
      if (nx < 0 || ny < 0 || nx >= static_cast<int>(cols) || ny >= static_cast<int>(rows)) continue;
      const size_t nidx = static_cast<size_t>(ny) * cols + static_cast<size_t>(nx);
      if (!visited[nidx]) {
        visited[nidx] = 1u;
        min_limit[nidx] = h;
        bfs.push(static_cast<uint32_t>(nidx));
      }
    }
  }

  // Initialize cloth particles slightly above max inverted terrain height
  const float init_height = max_z_inv + 2.0f;
  AlignedBuffer<float> pos;
  AlignedBuffer<float> old_pos;
  AlignedBuffer<float> lim_buf;
  AlignedBuffer<uint8_t> movable;
  pos.resize_uninitialized(num_particles);
  old_pos.resize_uninitialized(num_particles);
  lim_buf.resize_uninitialized(num_particles);
  movable.resize_uninitialized(num_particles);

  for (size_t i = 0; i < num_particles; ++i) {
    pos[i] = init_height;
    old_pos[i] = init_height;
    lim_buf[i] = min_limit[i];
    movable[i] = 1u;
  }

  const float dt = std::clamp(params.time_step, 0.05f, 2.0f);
  const float damping = 0.99f;
  // Negative gravity pulls cloth downward in inverted-Z space toward min_limit (ground peaks)
  const float gravity_dt2 = -0.2f * dt * dt;

  // Zhang et al. (2016) spring constraint displacement factors indexed by rigidness (1..3)
  static constexpr float kDoubleMove[4] = {0.0f, 0.30f, 0.51f, 0.66f};
  static constexpr float kSingleMove[4] = {0.0f, 0.50f, 0.75f, 0.875f};
  const float double_m = kDoubleMove[rigidness];
  const float single_m = kSingleMove[rigidness];

  const int max_iters = std::clamp(params.max_iterations, 10, 2000);
  int iter = 0;

  auto relax_pair = [&](size_t a, size_t b) noexcept {
    const uint8_t ma = movable[a];
    const uint8_t mb = movable[b];
    if (ma && mb) {
      const float diff = (pos[b] - pos[a]) * double_m;
      pos[a] += diff;
      pos[b] -= diff;
    } else if (ma && !mb) {
      pos[a] += (pos[b] - pos[a]) * single_m;
    } else if (!ma && mb) {
      pos[b] += (pos[a] - pos[b]) * single_m;
    }
  };

  for (iter = 0; iter < max_iters; ++iter) {
    if (cancel && (iter & 7) == 0 && cancel->is_cancelled()) {
      res.cancelled = true;
      res.error = "CSF cancelled";
      return res;
    }

    // 1. SIMD AVX2+FMA3 Verlet gravity integration + terrain floor collision clamp
    csf_verlet_step_soa(
        pos.data(), old_pos.data(), lim_buf.data(), movable.data(),
        num_particles, damping, gravity_dt2);

    // 2. Internal cloth spring constraints (horizontal + vertical passes)
    for (uint32_t r = 0; r < rows; ++r) {
      const size_t row_off = static_cast<size_t>(r) * cols;
      for (uint32_t c = 0; c + 1 < cols; ++c) {
        relax_pair(row_off + c, row_off + c + 1);
      }
    }
    for (uint32_t r = 0; r + 1 < rows; ++r) {
      const size_t row_off = static_cast<size_t>(r) * cols;
      const size_t next_off = static_cast<size_t>(r + 1) * cols;
      for (uint32_t c = 0; c < cols; ++c) {
        relax_pair(row_off + c, next_off + c);
      }
    }

    // 3. Re-enforce collision floor & measure max movement for early convergence exit
    float max_diff = 0.0f;
    for (size_t i = 0; i < num_particles; ++i) {
      if (movable[i]) {
        if (pos[i] <= lim_buf[i]) {
          pos[i] = lim_buf[i];
          movable[i] = 0u;
        }
        const float d = std::fabs(pos[i] - old_pos[i]);
        if (d > max_diff) max_diff = d;
      }
    }

    if (progress && (iter % 25) == 0) {
      progress->report(0.10f + 0.70f * static_cast<float>(iter) / static_cast<float>(max_iters), "CSF: Simulating cloth...");
    }

    if (max_diff < 1e-4f && iter > 20) {
      ++iter;
      break;
    }
  }

  // Optional Zhang et al. steep-slope post-processing: pull movable edge particles toward adjacent
  // unmovable terrain along steep natural slopes (height difference < slope threshold)
  if (slope_smooth) {
    const float height_thresh = std::max(params.class_threshold * 0.6f, 0.3f);
    for (int pass = 0; pass < 3; ++pass) {
      bool changed = false;
      for (uint32_t r = 1; r + 1 < rows; ++r) {
        for (uint32_t c = 1; c + 1 < cols; ++c) {
          const size_t idx = static_cast<size_t>(r) * cols + c;
          if (!movable[idx] || !has_pts[idx]) continue;
          const size_t nbs[4] = {idx - 1, idx + 1, idx - cols, idx + cols};
          for (size_t nb : nbs) {
            if (!movable[nb]) {
              if (std::fabs(lim_buf[idx] - pos[nb]) < height_thresh) {
                pos[idx] = lim_buf[idx];
                movable[idx] = 0u;
                changed = true;
                break;
              }
            }
          }
        }
      }
      if (!changed) break;
    }
  }

  if (cancel && cancel->is_cancelled()) return csf_cancelled();
  if (progress) progress->report(0.85f, "CSF: Classifying ground vs off-ground...");

  // Un-invert cloth Z -> world-local Z
  std::vector<float> cloth_z(num_particles);
  for (size_t i = 0; i < num_particles; ++i) {
    cloth_z[i] = -pos[i];
  }

  // Bilinearly classify every point in parallel
  std::vector<uint8_t> is_ground(n, 0u);
  const float thresh = std::max(params.class_threshold, 1e-4f);
  ThreadPool::global().parallel_for(n, 4096, [&](size_t begin, size_t end, uint32_t) {
    if (cancel && cancel->is_cancelled()) return;
    for (size_t i = begin; i < end; ++i) {
      const float fx = (cloud.x[i] - origin_x) * inv_res;
      const float fy = (cloud.y[i] - origin_y) * inv_res;
      const int c0 = std::clamp(static_cast<int>(std::floor(fx)), 0, static_cast<int>(cols) - 2);
      const int r0 = std::clamp(static_cast<int>(std::floor(fy)), 0, static_cast<int>(rows) - 2);
      const float tx = std::clamp(fx - static_cast<float>(c0), 0.0f, 1.0f);
      const float ty = std::clamp(fy - static_cast<float>(r0), 0.0f, 1.0f);

      const size_t i00 = static_cast<size_t>(r0) * cols + static_cast<size_t>(c0);
      const float z00 = cloth_z[i00];
      const float z10 = cloth_z[i00 + 1];
      const float z01 = cloth_z[i00 + cols];
      const float z11 = cloth_z[i00 + cols + 1];
      const float z_top = z00 + (z10 - z00) * tx;
      const float z_bot = z01 + (z11 - z01) * tx;
      const float cz = z_top + (z_bot - z_top) * ty;

      if (std::fabs(cloud.z[i] - cz) <= thresh) {
        is_ground[i] = 1u;
      }
    }
  });

  if (cancel && cancel->is_cancelled()) return csf_cancelled();

  std::vector<size_t> ground_idx, off_idx;
  ground_idx.reserve(n / 2);
  off_idx.reserve(n / 2);
  for (size_t i = 0; i < n; ++i) {
    if (is_ground[i]) ground_idx.push_back(i);
    else off_idx.push_back(i);
  }

  res.ground_cloud = extract_cloud_subset(cloud, ground_idx, "_Ground", 2u);
  if (cancel && cancel->is_cancelled()) return csf_cancelled();
  res.off_ground_cloud = extract_cloud_subset(cloud, off_idx, "_OffGround", 1u);
  res.ground_count = ground_idx.size();
  res.off_ground_count = off_idx.size();
  res.cloth_cols = cols;
  res.cloth_rows = rows;
  res.iterations_run = iter;

  if (params.generate_cloth_mesh) {
    TriangleMesh mesh;
    mesh.name = cloud.name + "_CSF_Cloth";
    mesh.global_shift = cloud.global_shift;
    mesh.resize_vertices(num_particles);
    mesh.enable_rgb(num_particles);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < cols; ++c) {
        const size_t idx = static_cast<size_t>(r) * cols + c;
        mesh.vx[idx] = origin_x + static_cast<float>(c) * res_xy;
        mesh.vy[idx] = origin_y + static_cast<float>(r) * res_xy;
        mesh.vz[idx] = cloth_z[idx];
        mesh.vr[idx] = 175;
        mesh.vg[idx] = 195;
        mesh.vb[idx] = 140;
      }
    }
    mesh.indices.reserve(static_cast<size_t>(rows - 1) * (cols - 1) * 6);
    for (uint32_t r = 0; r + 1 < rows; ++r) {
      for (uint32_t c = 0; c + 1 < cols; ++c) {
        const uint32_t v00 = r * cols + c;
        const uint32_t v10 = v00 + 1;
        const uint32_t v01 = v00 + cols;
        const uint32_t v11 = v01 + 1;
        mesh.indices.push_back(v00);
        mesh.indices.push_back(v10);
        mesh.indices.push_back(v11);
        mesh.indices.push_back(v00);
        mesh.indices.push_back(v11);
        mesh.indices.push_back(v01);
      }
    }
    mesh.recompute_bounds();
    mesh.compute_normals_and_pseudonormals();
    res.cloth_mesh = std::move(mesh);
    res.has_cloth_mesh = true;
  }

  if (cancel && cancel->is_cancelled()) return csf_cancelled();
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

} // namespace cnori
