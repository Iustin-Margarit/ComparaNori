#include "cnori/interactive_tools.hpp"
#include "cnori/cloud_ops.hpp"
#include "cnori/platform.hpp"
#include "cnori/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>

namespace cnori {

namespace {

inline void mat4_mul_row_major(const double a[16], const double b[16], double out[16]) noexcept {
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      out[r * 4 + c] =
          a[r * 4 + 0] * b[0 * 4 + c] +
          a[r * 4 + 1] * b[1 * 4 + c] +
          a[r * 4 + 2] * b[2 * 4 + c] +
          a[r * 4 + 3] * b[3 * 4 + c];
    }
  }
}

inline bool invert_affine_row_major(const double m[16], double out[16]) noexcept {
  const double a00 = m[0], a01 = m[1], a02 = m[2], tx = m[3];
  const double a10 = m[4], a11 = m[5], a12 = m[6], ty = m[7];
  const double a20 = m[8], a21 = m[9], a22 = m[10], tz = m[11];

  const double c00 = a11 * a22 - a12 * a21;
  const double c01 = a12 * a20 - a10 * a22;
  const double c02 = a10 * a21 - a11 * a20;
  const double det = a00 * c00 + a01 * c01 + a02 * c02;
  if (std::fabs(det) < 1e-15) return false;
  const double inv_det = 1.0 / det;

  const double i00 = c00 * inv_det;
  const double i01 = (a02 * a21 - a01 * a22) * inv_det;
  const double i02 = (a01 * a12 - a02 * a11) * inv_det;
  const double i10 = c01 * inv_det;
  const double i11 = (a00 * a22 - a02 * a20) * inv_det;
  const double i12 = (a02 * a10 - a00 * a12) * inv_det;
  const double i20 = c02 * inv_det;
  const double i21 = (a01 * a20 - a00 * a21) * inv_det;
  const double i22 = (a00 * a11 - a01 * a10) * inv_det;

  out[0] = i00; out[1] = i01; out[2] = i02; out[3] = -(i00 * tx + i01 * ty + i02 * tz);
  out[4] = i10; out[5] = i11; out[6] = i12; out[7] = -(i10 * tx + i11 * ty + i12 * tz);
  out[8] = i20; out[9] = i21; out[10] = i22; out[11] = -(i20 * tx + i21 * ty + i22 * tz);
  out[12] = 0.0; out[13] = 0.0; out[14] = 0.0; out[15] = 1.0;
  return true;
}

inline void transform_point_row_major(
    const double m[16], double x, double y, double z,
    double& ox, double& oy, double& oz) noexcept {
  ox = m[0] * x + m[1] * y + m[2] * z + m[3];
  oy = m[4] * x + m[5] * y + m[6] * z + m[7];
  oz = m[8] * x + m[9] * y + m[10] * z + m[11];
}

inline void transform_dir_row_major(
    const double m[16], double x, double y, double z,
    double& ox, double& oy, double& oz) noexcept {
  ox = m[0] * x + m[1] * y + m[2] * z;
  oy = m[4] * x + m[5] * y + m[6] * z;
  oz = m[8] * x + m[9] * y + m[10] * z;
}

/// Multiplies column-major VP * row-major Model -> column-major MVP (float32 for SIMD).
inline void multiply_vp_col_by_model_row(
    const double vp_col[16], const double model_row[16], float out_col[16]) noexcept {
  for (int c = 0; c < 4; ++c) {
    const double m0 = model_row[0 * 4 + c];
    const double m1 = model_row[1 * 4 + c];
    const double m2 = model_row[2 * 4 + c];
    const double m3 = model_row[3 * 4 + c];
    for (int r = 0; r < 4; ++r) {
      const double v =
          vp_col[0 * 4 + r] * m0 +
          vp_col[1 * 4 + r] * m1 +
          vp_col[2 * 4 + r] * m2 +
          vp_col[3 * 4 + r] * m3;
      out_col[c * 4 + r] = static_cast<float>(v);
    }
  }
}

inline bool point_passes_clip_box(
    const OrientedClipBox& box, double wx, double wy, double wz) noexcept {
  double lx = 0.0, ly = 0.0, lz = 0.0;
  transform_point_row_major(box.inv_matrix_row_major.data(), wx, wy, wz, lx, ly, lz);
  const bool inside =
      std::fabs(lx) <= box.half_extents[0] &&
      std::fabs(ly) <= box.half_extents[1] &&
      std::fabs(lz) <= box.half_extents[2];
  return box.invert ? !inside : inside;
}

std::vector<uint8_t> pack_bitmask(const std::vector<uint8_t>& byte_mask) {
  const size_t n = byte_mask.size();
  std::vector<uint8_t> bits((n + 7u) / 8u, 0u);
  for (size_t i = 0; i < n; ++i) {
    if (byte_mask[i]) {
      bits[i >> 3u] |= static_cast<uint8_t>(1u << (i & 7u));
    }
  }
  return bits;
}

/// Andrew's monotone chain 2D convex hull for slice contour envelope extraction.
struct Pt2d {
  double u;
  double v;
};

std::vector<Pt2d> compute_convex_hull_2d(std::vector<Pt2d> pts) {
  if (pts.size() <= 3) return pts;
  std::sort(pts.begin(), pts.end(), [](const Pt2d& a, const Pt2d& b) {
    return (a.u < b.u) || (a.u == b.u && a.v < b.v);
  });
  // Deduplicate near-identical points
  std::vector<Pt2d> uniq;
  uniq.reserve(pts.size());
  for (const auto& p : pts) {
    if (uniq.empty() || std::fabs(p.u - uniq.back().u) > 1e-6 || std::fabs(p.v - uniq.back().v) > 1e-6) {
      uniq.push_back(p);
    }
  }
  if (uniq.size() <= 3) return uniq;

  auto cross = [](const Pt2d& o, const Pt2d& a, const Pt2d& b) {
    return (a.u - o.u) * (b.v - o.v) - (a.v - o.v) * (b.u - o.u);
  };

  std::vector<Pt2d> hull;
  hull.reserve(uniq.size() * 2);
  for (const auto& p : uniq) {
    while (hull.size() >= 2 && cross(hull[hull.size() - 2], hull.back(), p) <= 0.0) {
      hull.pop_back();
    }
    hull.push_back(p);
  }
  const size_t lower_size = hull.size() + 1;
  for (size_t idx = uniq.size(); idx-- > 0;) {
    const auto& p = uniq[idx];
    while (hull.size() >= lower_size && cross(hull[hull.size() - 2], hull.back(), p) <= 0.0) {
      hull.pop_back();
    }
    hull.push_back(p);
  }
  if (!hull.empty()) hull.pop_back();
  return hull;
}

void enrich_hit_from_cloud(const PointCloud& cloud, RayPickHit& hit) {
  const size_t n = cloud.size();
  if (n == 0) return;

  const float tx = hit.local_xyz[0];
  const float ty = hit.local_xyz[1];
  const float tz = hit.local_xyz[2];
  const float* px = cloud.x.data();
  const float* py = cloud.y.data();
  const float* pz = cloud.z.data();

  // Exact/near-exact parallel lookup in SoA cloud for the picked octree coordinate
  auto& pool = ThreadPool::global();
  const size_t nt = std::max<size_t>(1, pool.block_count(n, 65536));  // H-26b: per block
  std::vector<double> best_d2(nt, std::numeric_limits<double>::infinity());
  std::vector<uint32_t> best_idx(nt, 0u);

  pool.parallel_for(n, 65536, [&](size_t b, size_t e, uint32_t widx) {
    double ld2 = std::numeric_limits<double>::infinity();
    uint32_t lidx = 0u;
    for (size_t i = b; i < e; ++i) {
      const double dx = static_cast<double>(px[i] - tx);
      const double dy = static_cast<double>(py[i] - ty);
      const double dz = static_cast<double>(pz[i] - tz);
      const double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < ld2) {
        ld2 = d2;
        lidx = static_cast<uint32_t>(i);
      }
    }
    if (ld2 < best_d2[widx]) {
      best_d2[widx] = ld2;
      best_idx[widx] = lidx;
    }
  });

  double g_d2 = std::numeric_limits<double>::infinity();
  uint32_t g_idx = 0u;
  for (size_t t = 0; t < nt; ++t) {
    if (best_d2[t] < g_d2) {
      g_d2 = best_d2[t];
      g_idx = best_idx[t];
    }
  }

  if (g_d2 < 1e-4) {
    hit.point_index = g_idx;
    hit.has_cloud_attributes = true;
    if (cloud.has_rgb()) {
      hit.has_rgb = true;
      hit.rgb = {cloud.r[g_idx], cloud.g[g_idx], cloud.b[g_idx]};
    }
    if (cloud.has_normals()) {
      hit.has_normal = true;
      hit.normal = {cloud.nx[g_idx], cloud.ny[g_idx], cloud.nz[g_idx]};
    }
    if (cloud.has_intensity()) {
      hit.has_intensity = true;
      hit.intensity = cloud.intensity[g_idx];
    }
    if (cloud.has_classification()) {
      hit.has_classification = true;
      hit.classification = cloud.classification[g_idx];
    }
    if (cloud.has_labels()) {
      hit.label = cloud.point_labels[g_idx];
    }
    hit.scalar_fields.clear();
    hit.scalar_fields.reserve(cloud.scalar_fields.size());
    for (const auto& sf : cloud.scalar_fields) {
      if (g_idx < sf.values.size()) {
        hit.scalar_fields.emplace_back(sf.name, sf.values[g_idx]);
      }
    }
  }
}

void build_segment_outputs(
    const PointCloud& src,
    const std::vector<uint8_t>& mask,
    SegmentMode mode,
    SegmentCloudResult& res,
    const std::string& suffix_in,
    const std::string& suffix_out,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const size_t n = src.size();
  res.total_count = n;
  res.packed_bitmask = pack_bitmask(mask);

  std::vector<uint32_t> idx_in;
  std::vector<uint32_t> idx_out;
  const bool need_in = (mode == SegmentMode::KeepInside || mode == SegmentMode::SplitBoth);
  const bool need_out = (mode == SegmentMode::KeepOutside || mode == SegmentMode::SplitBoth);

  uint64_t sel_count = 0;
  for (size_t i = 0; i < n; ++i) {
    if (mask[i]) ++sel_count;
  }
  res.selected_count = sel_count;

  if (need_in) idx_in.reserve(static_cast<size_t>(sel_count));
  if (need_out) idx_out.reserve(static_cast<size_t>(n - sel_count));

  for (size_t i = 0; i < n; ++i) {
    if (mask[i]) {
      if (need_in) idx_in.push_back(static_cast<uint32_t>(i));
    } else {
      if (need_out) idx_out.push_back(static_cast<uint32_t>(i));
    }
  }

  StageProgress gather(progress, "Copying points", idx_in.size() + idx_out.size(), 0.5f, 1.0f);
  if (need_in) {
    res.inside.name = src.name + suffix_in;
    copy_cloud_subset(src, idx_in, res.inside, cancel, &gather);
    res.has_inside = true;
  }
  if (need_out) {
    res.outside.name = src.name + suffix_out;
    copy_cloud_subset(src, idx_out, res.outside, cancel, &gather);
    res.has_outside = true;
  }
}

} // namespace

RayPickHit pick_point_octree(
    const OctreeIndex& octree,
    const PointCloud* optional_cloud,
    const RayPickRequest& req) {
  const double t0 = now_seconds();
  RayPickHit best{};
  if (octree.nodes.empty() || octree.total_points == 0) {
    best.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return best;
  }

  // Normalize world ray direction
  const double rd_len = std::sqrt(
      req.ray_dir[0] * req.ray_dir[0] +
      req.ray_dir[1] * req.ray_dir[1] +
      req.ray_dir[2] * req.ray_dir[2]);
  if (rd_len < 1e-12) {
    best.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return best;
  }
  const double wd[3] = {req.ray_dir[0] / rd_len, req.ray_dir[1] / rd_len, req.ray_dir[2] / rd_len};
  const double wo[3] = {req.ray_origin[0], req.ray_origin[1], req.ray_origin[2]};

  // Invert cloud model matrix so we traverse octree bounding spheres in cloud-local space
  double inv_model[16];
  if (!invert_affine_row_major(req.model_matrix_row_major.data(), inv_model)) {
    best.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return best;
  }

  double lo[3], ld_raw[3];
  transform_point_row_major(inv_model, wo[0], wo[1], wo[2], lo[0], lo[1], lo[2]);
  transform_dir_row_major(inv_model, wd[0], wd[1], wd[2], ld_raw[0], ld_raw[1], ld_raw[2]);
  const double ld_scale = std::sqrt(ld_raw[0] * ld_raw[0] + ld_raw[1] * ld_raw[1] + ld_raw[2] * ld_raw[2]);
  if (ld_scale < 1e-12) {
    best.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return best;
  }
  const double ld[3] = {ld_raw[0] / ld_scale, ld_raw[1] / ld_scale, ld_raw[2] / ld_scale};

  // Approximate linear scale factor from local to world for bounding-sphere cone radius test
  const double local_to_world_scale = 1.0 / ld_scale;
  const bool is_ortho = (req.ortho_radius > 0.0);
  const double cone_tan = std::max(req.cone_tan_half_angle, 1e-5);
  const double ortho_r_local = req.ortho_radius * ld_scale;

  struct NodeCand {
    uint32_t node_id;
    double t_near_world;
    bool operator>(const NodeCand& o) const noexcept { return t_near_world > o.t_near_world; }
  };

  auto node_ray_test = [&](uint32_t nid, double& out_t_near_world) -> bool {
    const auto& node = octree.nodes[nid];
    if (node.subtree_points == 0) return false;
    const double ocx = static_cast<double>(node.center[0]) - lo[0];
    const double ocy = static_cast<double>(node.center[1]) - lo[1];
    const double ocz = static_cast<double>(node.center[2]) - lo[2];
    const double proj_local = ocx * ld[0] + ocy * ld[1] + ocz * ld[2];
    const double proj_world = proj_local * local_to_world_scale;
    const double r_local = static_cast<double>(node.radius);
    const double r_world = r_local * local_to_world_scale;

    if (proj_world + r_world < req.min_t || proj_world - r_world > req.max_t) {
      return false;
    }

    const double clamped_t_local = std::max(0.0, proj_local);
    const double dx = ocx - clamped_t_local * ld[0];
    const double dy = ocy - clamped_t_local * ld[1];
    const double dz = ocz - clamped_t_local * ld[2];
    const double dist2_local = dx * dx + dy * dy + dz * dz;

    const double pick_r_local = is_ortho
        ? ortho_r_local
        : std::max(0.0, (proj_local + r_local)) * cone_tan;
    const double total_r = r_local + pick_r_local;
    if (dist2_local > total_r * total_r) {
      return false;
    }

    out_t_near_world = std::max(req.min_t, proj_world - r_world);
    return true;
  };

  std::priority_queue<NodeCand, std::vector<NodeCand>, std::greater<NodeCand>> pq;
  double root_t = 0.0;
  if (node_ray_test(0u, root_t)) {
    pq.push(NodeCand{0u, root_t});
  }

  double best_score = std::numeric_limits<double>::infinity();
  double best_world_t = req.max_t;
  const bool has_hint = (req.hint_depth_t > 0.0);
  // BL-074: the absolute origin of the frame the model matrix maps into.
  const std::array<double, 3> origin = req.world_origin.value_or(octree.global_shift);
  std::vector<float> scratch;  // H-08: node coordinates gathered on demand

  while (!pq.empty()) {
    const NodeCand cur = pq.top();
    pq.pop();

    // Front-to-back pruning: if we already have a hit and this node starts significantly behind it
    if (best.hit && !has_hint && cur.t_near_world > best_world_t * 1.02 + 1e-4) {
      break;
    }

    ++best.visited_nodes;
    const auto& node = octree.nodes[cur.node_id];

    uint32_t pt_count = 0;
    const float* pts = octree.node_xyz(cur.node_id, pt_count, scratch);
    if (pts && pt_count > 0) {
      for (uint32_t i = 0; i < pt_count; ++i) {
        const struct { float x, y, z; } pt{pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]};
        double wx = 0.0, wy = 0.0, wz = 0.0;
        transform_point_row_major(req.model_matrix_row_major.data(), pt.x, pt.y, pt.z, wx, wy, wz);

        if (req.use_clip_box && !point_passes_clip_box(req.clip_box, wx, wy, wz)) {
          continue;
        }

        const double vx = wx - wo[0];
        const double vy = wy - wo[1];
        const double vz = wz - wo[2];
        const double t = vx * wd[0] + vy * wd[1] + vz * wd[2];
        if (t < req.min_t || t > req.max_t) continue;

        const double px = vx - t * wd[0];
        const double py = vy - t * wd[1];
        const double pz = vz - t * wd[2];
        const double perp2 = px * px + py * py + pz * pz;
        const double max_r = is_ortho ? req.ortho_radius : (t * cone_tan);
        if (perp2 > max_r * max_r) continue;

        const double perp = std::sqrt(perp2);
        const double norm_perp = perp / std::max(max_r, 1e-9);

        // Score balances foreground proximity (ray_t) and ray-axis centrality (norm_perp)
        double score = t + norm_perp * max_r * 2.5;
        if (has_hint) {
          score = std::fabs(t - req.hint_depth_t) * 2.0 + norm_perp * max_r * 3.0;
        }

        if (score < best_score) {
          best_score = score;
          best_world_t = t;
          best.hit = true;
          best.node_id = cur.node_id;
          best.point_index = i;
          best.local_xyz = {pt.x, pt.y, pt.z};
          best.world_xyz = {wx, wy, wz};
          best.global_xyz = {
              wx + origin[0],
              wy + origin[1],
              wz + origin[2]};
          best.ray_t = t;
          best.perp_distance = perp;
        }
      }
    }

    // Enqueue children that intersect the pick cone
    for (uint8_t c = 0; c < node.child_count; ++c) {
      const uint32_t cid = node.first_child_index + c;
      if (cid >= octree.nodes.size()) continue;
      double ct = 0.0;
      if (node_ray_test(cid, ct)) {
        pq.push(NodeCand{cid, ct});
      }
    }
  }

  if (best.hit) {
    // H-08: colour and scalar are packed for the winning point only.
    GpuPoint20 pt{};
    if (octree.node_point(best.node_id, best.point_index, pt)) {
      best.has_rgb = ((pt.rgba_u32 >> 24u) & 0xFFu) > 0u;
      best.rgb = {static_cast<uint8_t>(pt.rgba_u32 & 0xFFu), static_cast<uint8_t>((pt.rgba_u32 >> 8u) & 0xFFu),
                  static_cast<uint8_t>((pt.rgba_u32 >> 16u) & 0xFFu)};
      best.scalar = pt.scalar;
    }
  }
  if (best.hit && optional_cloud) {
    enrich_hit_from_cloud(*optional_cloud, best);
  }

  best.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return best;
}

ElevationProfileResult sample_elevation_profile(
    const OctreeIndex& octree,
    const std::array<double, 16>& model_matrix_row_major,
    const std::vector<std::array<double, 3>>& polyline_world,
    double corridor_width,
    uint32_t num_bins,
    const std::optional<std::array<double, 3>>& world_origin) {
  const double t0 = now_seconds();
  ElevationProfileResult res{};
  res.global_z_shift = world_origin ? (*world_origin)[2] : octree.global_shift[2];

  if (octree.nodes.empty() || polyline_world.size() < 2) {
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  }

  const uint32_t nbins = std::clamp<uint32_t>(num_bins, 8, 512);
  const double half_w = std::max(corridor_width * 0.5, 1e-4);

  struct Segment {
    double ax, ay, az;
    double bx, by, bz;
    double dx, dy;
    double len2d;
    double len3d;
    double cum_start;
  };

  std::vector<Segment> segs;
  segs.reserve(polyline_world.size() - 1);
  double total_len = 0.0;
  for (size_t i = 0; i + 1 < polyline_world.size(); ++i) {
    const auto& a = polyline_world[i];
    const auto& b = polyline_world[i + 1];
    const double dx = b[0] - a[0];
    const double dy = b[1] - a[1];
    const double dz = b[2] - a[2];
    const double len2d = std::hypot(dx, dy);
    const double len3d = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (len3d < 1e-9) continue;
    segs.push_back(Segment{a[0], a[1], a[2], b[0], b[1], b[2], dx, dy, len2d, len3d, total_len});
    total_len += len3d;
  }
  if (segs.empty() || total_len <= 1e-9) {
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  }

  res.total_length = total_len;
  res.bins.resize(nbins);
  std::vector<double> sum_z(nbins, 0.0);
  std::vector<double> sum_x(nbins, 0.0);
  std::vector<double> sum_y(nbins, 0.0);
  for (uint32_t b = 0; b < nbins; ++b) {
    res.bins[b].distance = (static_cast<double>(b) + 0.5) / static_cast<double>(nbins) * total_len;
    res.bins[b].min_z = std::numeric_limits<double>::infinity();
    res.bins[b].max_z = -std::numeric_limits<double>::infinity();
  }

  // Approximate scale factor of model matrix for bounding-sphere pruning
  const double sx = std::sqrt(
      model_matrix_row_major[0] * model_matrix_row_major[0] +
      model_matrix_row_major[4] * model_matrix_row_major[4] +
      model_matrix_row_major[8] * model_matrix_row_major[8]);
  const double sy = std::sqrt(
      model_matrix_row_major[1] * model_matrix_row_major[1] +
      model_matrix_row_major[5] * model_matrix_row_major[5] +
      model_matrix_row_major[9] * model_matrix_row_major[9]);
  const double sz = std::sqrt(
      model_matrix_row_major[2] * model_matrix_row_major[2] +
      model_matrix_row_major[6] * model_matrix_row_major[6] +
      model_matrix_row_major[10] * model_matrix_row_major[10]);
  const double max_scale = std::max({sx, sy, sz, 1e-6});

  auto sphere_near_polyline = [&](double cx, double cy, double r) -> bool {
    const double pad = r + half_w;
    const double pad2 = pad * pad;
    for (const auto& s : segs) {
      const double denom = s.dx * s.dx + s.dy * s.dy;
      double u = 0.0;
      if (denom > 1e-12) {
        u = std::clamp(((cx - s.ax) * s.dx + (cy - s.ay) * s.dy) / denom, 0.0, 1.0);
      }
      const double px = s.ax + u * s.dx;
      const double py = s.ay + u * s.dy;
      const double d2 = (cx - px) * (cx - px) + (cy - py) * (cy - py);
      if (d2 <= pad2) return true;
    }
    return false;
  };

  // Traverse octree with spatial pruning
  std::vector<uint32_t> stack;
  stack.push_back(0u);
  const double half_w2 = half_w * half_w;
  const double inv_total = static_cast<double>(nbins) / total_len;
  std::vector<float> scratch;  // H-08: node coordinates gathered on demand

  while (!stack.empty()) {
    const uint32_t nid = stack.back();
    stack.pop_back();
    const auto& node = octree.nodes[nid];
    if (node.subtree_points == 0) continue;

    double wcx = 0.0, wcy = 0.0, wcz = 0.0;
    transform_point_row_major(
        model_matrix_row_major.data(),
        node.center[0], node.center[1], node.center[2],
        wcx, wcy, wcz);
    if (!sphere_near_polyline(wcx, wcy, static_cast<double>(node.radius) * max_scale)) {
      continue;
    }

    uint32_t cnt = 0;
    const float* pts = octree.node_xyz(nid, cnt, scratch);
    if (pts && cnt > 0) {
      for (uint32_t i = 0; i < cnt; ++i) {
        double wx = 0.0, wy = 0.0, wz = 0.0;
        transform_point_row_major(
            model_matrix_row_major.data(),
            pts[3 * i], pts[3 * i + 1], pts[3 * i + 2],
            wx, wy, wz);

        double best_d2 = half_w2 + 1.0;
        double best_dist = 0.0;
        for (const auto& s : segs) {
          const double denom = s.dx * s.dx + s.dy * s.dy;
          double u = 0.0;
          if (denom > 1e-12) {
            u = std::clamp(((wx - s.ax) * s.dx + (wy - s.ay) * s.dy) / denom, 0.0, 1.0);
          }
          const double px = s.ax + u * s.dx;
          const double py = s.ay + u * s.dy;
          const double d2 = (wx - px) * (wx - px) + (wy - py) * (wy - py);
          if (d2 < best_d2) {
            best_d2 = d2;
            best_dist = s.cum_start + u * s.len3d;
          }
        }

        if (best_d2 <= half_w2) {
          const uint32_t bi = static_cast<uint32_t>(
              std::clamp(best_dist * inv_total, 0.0, static_cast<double>(nbins - 1)));
          auto& bin = res.bins[bi];
          if (wz < bin.min_z) bin.min_z = wz;
          if (wz > bin.max_z) bin.max_z = wz;
          sum_z[bi] += wz;
          sum_x[bi] += wx;
          sum_y[bi] += wy;
          ++bin.count;
          ++res.total_samples;
        }
      }
    }

    for (uint8_t c = 0; c < node.child_count; ++c) {
      const uint32_t cid = node.first_child_index + c;
      if (cid < octree.nodes.size()) stack.push_back(cid);
    }
  }

  double g_min = std::numeric_limits<double>::infinity();
  double g_max = -std::numeric_limits<double>::infinity();
  for (uint32_t b = 0; b < nbins; ++b) {
    auto& bin = res.bins[b];
    if (bin.count > 0) {
      bin.mean_z = sum_z[b] / static_cast<double>(bin.count);
      bin.world_x = sum_x[b] / static_cast<double>(bin.count);
      bin.world_y = sum_y[b] / static_cast<double>(bin.count);
      if (bin.min_z < g_min) g_min = bin.min_z;
      if (bin.max_z > g_max) g_max = bin.max_z;
    } else {
      bin.min_z = 0.0;
      bin.mean_z = 0.0;
      bin.max_z = 0.0;
    }
  }

  if (res.total_samples > 0) {
    res.min_z = g_min;
    res.max_z = g_max;
    res.ok = true;
  }
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

ScalarFilterResult clip_cloud_by_box(
    const PointCloud& src,
    const OrientedClipBox& box,
    const std::array<double, 16>& cloud_model_row_major,
    bool split_outside,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  ScalarFilterResult res{};

  const size_t n = src.size();
  if (n == 0) {
    res.ok = true;
    res.inside.name = src.name + ".clipped";
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  }

  // Combined transform: local_point -> world (cloud_model) -> box_local (box.inv_matrix)
  double combined_d[16];
  mat4_mul_row_major(box.inv_matrix_row_major.data(), cloud_model_row_major.data(), combined_d);
  float combined_f[16];
  for (int i = 0; i < 16; ++i) combined_f[i] = static_cast<float>(combined_d[i]);
  const float half_f[3] = {
      static_cast<float>(box.half_extents[0]),
      static_cast<float>(box.half_extents[1]),
      static_cast<float>(box.half_extents[2])};

  std::vector<uint8_t> mask(n, 0u);
  StageProgress classify(progress, "Clipping", n, 0.0f, 0.5f);
  classify.begin();
  ThreadPool::global().parallel_for_steps(
      n,
      65536,
      65536,
      [&](size_t b, size_t e, uint32_t) {
        classify_clip_box_soa(
            src.x.data() + b,
            src.y.data() + b,
            src.z.data() + b,
            e - b,
            combined_f,
            half_f,
            mask.data() + b);
        if (box.invert) {
          for (size_t i = b; i < e; ++i) mask[i] = static_cast<uint8_t>(mask[i] ^ 1u);
        }
      },
      cancel, &classify);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Clip box extraction cancelled";
    return res;
  }

  std::vector<uint32_t> idx_in;
  std::vector<uint32_t> idx_out;
  idx_in.reserve(n / 2);
  if (split_outside) idx_out.reserve(n / 2);

  for (size_t i = 0; i < n; ++i) {
    if (mask[i]) {
      idx_in.push_back(static_cast<uint32_t>(i));
    } else if (split_outside) {
      idx_out.push_back(static_cast<uint32_t>(i));
    }
  }

  StageProgress gather(progress, "Copying points", idx_in.size() + idx_out.size(), 0.5f, 1.0f);
  res.inside.name = src.name + ".clipped";
  copy_cloud_subset(src, idx_in, res.inside, cancel, &gather);

  if (split_outside) {
    res.outside.name = src.name + ".clipped.outside";
    copy_cloud_subset(src, idx_out, res.outside, cancel, &gather);
    res.has_outside = true;
  }
  if (cancel && cancel->is_cancelled()) {
    res = ScalarFilterResult{};
    res.cancelled = true;
    res.error = "Clip box extraction cancelled";
    return res;
  }

  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

RepeatSliceResult repeat_slice_cloud(
    const PointCloud& src,
    const RepeatSliceOptions& opts,
    const std::array<double, 16>& cloud_model_row_major,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  RepeatSliceResult res{};

  if (src.empty()) {
    res.ok = true;
    res.elapsed_ms = (now_seconds() - t0) * 1000.0;
    return res;
  }

  const double ax_len = std::sqrt(
      opts.axis[0] * opts.axis[0] +
      opts.axis[1] * opts.axis[1] +
      opts.axis[2] * opts.axis[2]);
  if (ax_len < 1e-12 || opts.step <= 1e-6 || opts.thickness <= 1e-6) {
    res.error = "Invalid repeat-slice parameters (axis, step, and thickness must be positive)";
    return res;
  }

  const double nx = opts.axis[0] / ax_len;
  const double ny = opts.axis[1] / ax_len;
  const double nz = opts.axis[2] / ax_len;

  // Orthonormal basis (u, v, n) in slice plane for 2D contour extraction
  double ref_x = 0.0, ref_y = 0.0, ref_z = 1.0;
  if (std::fabs(nz) > 0.9) {
    ref_x = 1.0; ref_y = 0.0; ref_z = 0.0;
  }
  double ux = ny * ref_z - nz * ref_y;
  double uy = nz * ref_x - nx * ref_z;
  double uz = nx * ref_y - ny * ref_x;
  const double u_len = std::sqrt(ux * ux + uy * uy + uz * uz);
  ux /= u_len; uy /= u_len; uz /= u_len;
  const double vx = ny * uz - nz * uy;
  const double vy = nz * ux - nx * uz;
  const double vz = nx * uy - ny * ux;

  const double start = std::min(opts.start_offset, opts.end_offset);
  const double end = std::max(opts.start_offset, opts.end_offset);
  const uint32_t max_slices = 256;
  const uint32_t num_slices = std::min<uint32_t>(
      max_slices,
      static_cast<uint32_t>(std::floor((end - start) / opts.step)) + 1u);

  const double half_thick = opts.thickness * 0.5;
  const size_t n = src.size();

  // Optional outer clipping box pre-filter via AVX2
  std::vector<uint8_t> box_mask;
  if (opts.use_clip_box) {
    box_mask.resize(n, 0u);
    double comb_d[16];
    mat4_mul_row_major(opts.clip_box.inv_matrix_row_major.data(), cloud_model_row_major.data(), comb_d);
    float comb_f[16];
    for (int i = 0; i < 16; ++i) comb_f[i] = static_cast<float>(comb_d[i]);
    const float hf[3] = {
        static_cast<float>(opts.clip_box.half_extents[0]),
        static_cast<float>(opts.clip_box.half_extents[1]),
        static_cast<float>(opts.clip_box.half_extents[2])};
    StageProgress clip(progress, "Clipping", n, 0.0f, 0.2f);
    clip.begin();
    ThreadPool::global().parallel_for_steps(
        n, 65536, 65536,
        [&](size_t b, size_t e, uint32_t) {
          classify_clip_box_soa(src.x.data() + b, src.y.data() + b, src.z.data() + b, e - b, comb_f, hf, box_mask.data() + b);
          if (opts.clip_box.invert) {
            for (size_t i = b; i < e; ++i) box_mask[i] = static_cast<uint8_t>(box_mask[i] ^ 1u);
          }
        },
        cancel, &clip);
  }
  StageProgress assign(progress, "Assigning slices", n, opts.use_clip_box ? 0.2f : 0.0f, 0.6f);
  assign.begin();

  // Assign each point to matching slice(s) in a single pass
  std::vector<std::vector<uint32_t>> slice_indices(num_slices);
  const double* m = cloud_model_row_major.data();

  for (size_t i = 0; i < n; ++i) {
    if ((i & 65535u) == 0) {
      if (cancel && cancel->is_cancelled()) {
        res.cancelled = true;
        res.error = "Repeat-slice cancelled";
        return res;
      }
      assign.set(i);
    }
    if (opts.use_clip_box && !box_mask[i]) continue;

    double wx = 0.0, wy = 0.0, wz = 0.0;
    transform_point_row_major(m, src.x[i], src.y[i], src.z[i], wx, wy, wz);
    const double proj =
        (wx - opts.origin[0]) * nx +
        (wy - opts.origin[1]) * ny +
        (wz - opts.origin[2]) * nz;

    if (proj < start - half_thick || proj > end + half_thick) continue;

    const int s_lo = std::max<int>(0, static_cast<int>(std::ceil((proj - half_thick - start) / opts.step)));
    const int s_hi = std::min<int>(
        static_cast<int>(num_slices) - 1,
        static_cast<int>(std::floor((proj + half_thick - start) / opts.step)));
    for (int s = s_lo; s <= s_hi; ++s) {
      const double s_center = start + static_cast<double>(s) * opts.step;
      if (std::fabs(proj - s_center) <= half_thick) {
        slice_indices[static_cast<size_t>(s)].push_back(static_cast<uint32_t>(i));
      }
    }
  }

  size_t slice_points = 0;
  for (const auto& idxs : slice_indices) slice_points += idxs.size();
  StageProgress gather(progress, "Copying slices", slice_points, 0.6f, 1.0f);
  for (uint32_t s = 0; s < num_slices; ++s) {
    const auto& idxs = slice_indices[s];
    if (idxs.empty()) continue;

    const double offset = start + static_cast<double>(s) * opts.step;
    PointCloud slice_cloud;
    std::ostringstream oss;
    oss << src.name << ".slice_" << (s + 1);
    slice_cloud.name = oss.str();
    copy_cloud_subset(src, idxs, slice_cloud, cancel, &gather);
    if (cancel && cancel->is_cancelled()) {
      res = RepeatSliceResult{};
      res.cancelled = true;
      res.error = "Repeat-slice cancelled";
      return res;
    }
    res.slices.push_back(std::move(slice_cloud));

    if (opts.extract_contours) {
      std::vector<Pt2d> pts2d;
      pts2d.reserve(idxs.size());
      for (uint32_t idx : idxs) {
        double wx = 0.0, wy = 0.0, wz = 0.0;
        transform_point_row_major(m, src.x[idx], src.y[idx], src.z[idx], wx, wy, wz);
        const double rx = wx - opts.origin[0];
        const double ry = wy - opts.origin[1];
        const double rz = wz - opts.origin[2];
        pts2d.push_back(Pt2d{rx * ux + ry * uy + rz * uz, rx * vx + ry * vy + rz * vz});
      }
      const auto hull = compute_convex_hull_2d(std::move(pts2d));
      SliceContour sc{};
      sc.axis_offset = offset;
      sc.point_count = idxs.size();
      sc.world_points.reserve(hull.size());
      for (const auto& h : hull) {
        sc.world_points.push_back({
            opts.origin[0] + h.u * ux + h.v * vx + offset * nx,
            opts.origin[1] + h.u * uy + h.v * vy + offset * ny,
            opts.origin[2] + h.u * uz + h.v * vz + offset * nz});
      }
      res.contours.push_back(std::move(sc));
    }
  }

  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

SegmentCloudResult segment_cloud_polygon(
    const PointCloud& src,
    const std::array<double, 16>& vp_col_major,
    const std::array<double, 16>& cloud_model_row_major,
    const std::vector<float>& poly_ndc_x,
    const std::vector<float>& poly_ndc_y,
    bool depth_zero_to_one,
    SegmentMode mode,
    const OrientedClipBox* optional_clip_box,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  SegmentCloudResult res{};

  const size_t n = src.size();
  if (n == 0 || poly_ndc_x.size() < 3 || poly_ndc_x.size() != poly_ndc_y.size()) {
    res.error = n == 0 ? "Empty point cloud" : "Polygon requires at least 3 vertices";
    return res;
  }

  float mvp_col_f[16];
  multiply_vp_col_by_model_row(vp_col_major.data(), cloud_model_row_major.data(), mvp_col_f);

  float clip_comb_f[16] = {};
  float clip_half_f[3] = {};
  const bool has_clip = (optional_clip_box != nullptr);
  if (has_clip) {
    double comb_d[16];
    mat4_mul_row_major(optional_clip_box->inv_matrix_row_major.data(), cloud_model_row_major.data(), comb_d);
    for (int i = 0; i < 16; ++i) clip_comb_f[i] = static_cast<float>(comb_d[i]);
    clip_half_f[0] = static_cast<float>(optional_clip_box->half_extents[0]);
    clip_half_f[1] = static_cast<float>(optional_clip_box->half_extents[1]);
    clip_half_f[2] = static_cast<float>(optional_clip_box->half_extents[2]);
  }

  std::vector<uint8_t> mask(n, 0u);
  StageProgress classify(progress, "Selecting points", n, 0.0f, 0.5f);
  classify.begin();
  ThreadPool::global().parallel_for_steps(
      n,
      65536,
      65536,
      [&](size_t b, size_t e, uint32_t) {
        classify_screen_polygon_soa(
            src.x.data() + b,
            src.y.data() + b,
            src.z.data() + b,
            e - b,
            mvp_col_f,
            poly_ndc_x.data(),
            poly_ndc_y.data(),
            poly_ndc_x.size(),
            depth_zero_to_one,
            mask.data() + b);
        if (has_clip) {
          std::vector<uint8_t> cmask(e - b, 0u);
          classify_clip_box_soa(
              src.x.data() + b, src.y.data() + b, src.z.data() + b,
              e - b, clip_comb_f, clip_half_f, cmask.data());
          for (size_t i = 0; i < e - b; ++i) {
            const uint8_t pass = optional_clip_box->invert ? static_cast<uint8_t>(cmask[i] ^ 1u) : cmask[i];
            mask[b + i] = static_cast<uint8_t>(mask[b + i] & pass);
          }
        }
      },
      cancel, &classify);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Polygon segmentation cancelled";
    return res;
  }

  build_segment_outputs(src, mask, mode, res, ".seg_in", ".seg_out", cancel, progress);
  if (cancel && cancel->is_cancelled()) {
    res = SegmentCloudResult{};
    res.cancelled = true;
    res.error = "Polygon segmentation cancelled";
    return res;
  }
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

SegmentCloudResult segment_cloud_brush(
    const PointCloud& src,
    const std::vector<SphereBrushStroke>& strokes,
    const std::array<double, 16>& cloud_model_row_major,
    SegmentMode mode,
    const OrientedClipBox* optional_clip_box,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  SegmentCloudResult res{};

  const size_t n = src.size();
  if (n == 0 || strokes.empty()) {
    res.error = n == 0 ? "Empty point cloud" : "No brush strokes provided";
    return res;
  }

  double inv_model[16];
  if (!invert_affine_row_major(cloud_model_row_major.data(), inv_model)) {
    res.error = "Singular cloud transform matrix";
    return res;
  }

  // Approximate inverse scale factor for sphere radius in local space
  const double isx = std::sqrt(inv_model[0] * inv_model[0] + inv_model[4] * inv_model[4] + inv_model[8] * inv_model[8]);
  const double isy = std::sqrt(inv_model[1] * inv_model[1] + inv_model[5] * inv_model[5] + inv_model[9] * inv_model[9]);
  const double isz = std::sqrt(inv_model[2] * inv_model[2] + inv_model[6] * inv_model[6] + inv_model[10] * inv_model[10]);
  const double inv_scale = (isx + isy + isz) / 3.0;

  struct LocalStroke {
    float center[3];
    float radius;
    bool erase;
  };
  std::vector<LocalStroke> local_strokes;
  local_strokes.reserve(strokes.size());
  for (const auto& s : strokes) {
    double lx = 0.0, ly = 0.0, lz = 0.0;
    transform_point_row_major(inv_model, s.center_world[0], s.center_world[1], s.center_world[2], lx, ly, lz);
    local_strokes.push_back(LocalStroke{
        {static_cast<float>(lx), static_cast<float>(ly), static_cast<float>(lz)},
        static_cast<float>(s.radius * inv_scale),
        s.erase});
  }

  float clip_comb_f[16] = {};
  float clip_half_f[3] = {};
  const bool has_clip = (optional_clip_box != nullptr);
  if (has_clip) {
    double comb_d[16];
    mat4_mul_row_major(optional_clip_box->inv_matrix_row_major.data(), cloud_model_row_major.data(), comb_d);
    for (int i = 0; i < 16; ++i) clip_comb_f[i] = static_cast<float>(comb_d[i]);
    clip_half_f[0] = static_cast<float>(optional_clip_box->half_extents[0]);
    clip_half_f[1] = static_cast<float>(optional_clip_box->half_extents[1]);
    clip_half_f[2] = static_cast<float>(optional_clip_box->half_extents[2]);
  }

  std::vector<uint8_t> mask(n, 0u);
  StageProgress classify(progress, "Selecting points", n, 0.0f, 0.5f);
  classify.begin();
  ThreadPool::global().parallel_for_steps(
      n,
      65536,
      65536,
      [&](size_t b, size_t e, uint32_t) {
        const size_t chunk = e - b;
        std::vector<uint8_t> tmp(chunk, 0u);
        for (const auto& st : local_strokes) {
          classify_sphere_brush_soa(
              src.x.data() + b, src.y.data() + b, src.z.data() + b,
              chunk, st.center, st.radius, tmp.data());
          if (st.erase) {
            for (size_t i = 0; i < chunk; ++i) {
              if (tmp[i]) mask[b + i] = 0u;
            }
          } else {
            for (size_t i = 0; i < chunk; ++i) {
              mask[b + i] |= tmp[i];
            }
          }
        }
        if (has_clip) {
          classify_clip_box_soa(
              src.x.data() + b, src.y.data() + b, src.z.data() + b,
              chunk, clip_comb_f, clip_half_f, tmp.data());
          for (size_t i = 0; i < chunk; ++i) {
            const uint8_t pass = optional_clip_box->invert ? static_cast<uint8_t>(tmp[i] ^ 1u) : tmp[i];
            mask[b + i] = static_cast<uint8_t>(mask[b + i] & pass);
          }
        }
      },
      cancel, &classify);

  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Brush segmentation cancelled";
    return res;
  }

  build_segment_outputs(src, mask, mode, res, ".brush_in", ".brush_out", cancel, progress);
  if (cancel && cancel->is_cancelled()) {
    res = SegmentCloudResult{};
    res.cancelled = true;
    res.error = "Brush segmentation cancelled";
    return res;
  }
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

} // namespace cnori
