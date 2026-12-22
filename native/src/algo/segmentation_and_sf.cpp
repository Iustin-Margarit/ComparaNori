#include "cnori/cloud_ops.hpp"
#include "cnori/processing.hpp"
#include "cnori/kdtree.hpp"
#include "cnori/platform.hpp"
#include "cnori/simd_probe.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <unordered_map>

namespace cnori {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct VoxelKey {
  int64_t gx, gy, gz;
  bool operator==(const VoxelKey& o) const noexcept {
    return gx == o.gx && gy == o.gy && gz == o.gz;
  }
};

struct VoxelKeyHash {
  size_t operator()(const VoxelKey& k) const noexcept {
    uint64_t h = static_cast<uint64_t>(k.gx) * 73856093ULL ^
                 static_cast<uint64_t>(k.gy) * 19349663ULL ^
                 static_cast<uint64_t>(k.gz) * 83492791ULL;
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33);
    return static_cast<size_t>(h);
  }
};

void hsv_to_rgb_u8(float h_deg, float s, float v, uint8_t& r, uint8_t& g, uint8_t& b) noexcept {
  float h = std::fmod(h_deg, 360.0f);
  if (h < 0.0f) h += 360.0f;
  const float c = v * s;
  const float x = c * (1.0f - std::fabs(std::fmod(h / 60.0f, 2.0f) - 1.0f));
  const float m = v - c;
  float rf = 0, gf = 0, bf = 0;
  if (h < 60.0f) { rf = c; gf = x; bf = 0; }
  else if (h < 120.0f) { rf = x; gf = c; bf = 0; }
  else if (h < 180.0f) { rf = 0; gf = c; bf = x; }
  else if (h < 240.0f) { rf = 0; gf = x; bf = c; }
  else if (h < 300.0f) { rf = x; gf = 0; bf = c; }
  else { rf = c; gf = 0; bf = x; }
  r = static_cast<uint8_t>(std::clamp((rf + m) * 255.0f, 0.0f, 255.0f));
  g = static_cast<uint8_t>(std::clamp((gf + m) * 255.0f, 0.0f, 255.0f));
  b = static_cast<uint8_t>(std::clamp((bf + m) * 255.0f, 0.0f, 255.0f));
}

struct UnionFind {
  std::vector<uint32_t> parent;
  std::vector<uint32_t> rank;
  explicit UnionFind(size_t n) : parent(n), rank(n, 0u) {
    std::iota(parent.begin(), parent.end(), 0u);
  }
  uint32_t find(uint32_t x) noexcept {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
  void unite(uint32_t a, uint32_t b) noexcept {
    a = find(a);
    b = find(b);
    if (a == b) return;
    if (rank[a] < rank[b]) std::swap(a, b);
    parent[b] = a;
    if (rank[a] == rank[b]) ++rank[a];
  }
};

} // namespace

// =============================================================================
// 5.5A Connected Components (3D Voxel Spatial Hash + 26-Neighbor Union-Find)
// =============================================================================

SegmentationGroupResult extract_connected_components(
    const PointCloud& src,
    const ConnectedComponentsOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  SegmentationGroupResult res{};
  auto cancelled = [&]() {
    res = SegmentationGroupResult{};
    res.cancelled = true;
    res.error = "Connected components cancelled";
    return std::move(res);
  };

  const size_t n = src.size();
  if (n == 0 || opts.voxel_size <= 1e-6f) {
    res.error = n == 0 ? "Empty point cloud" : "Voxel size must be positive";
    return res;
  }

  const double inv_v = 1.0 / static_cast<double>(opts.voxel_size);
  std::unordered_map<VoxelKey, uint32_t, VoxelKeyHash> voxel_id_map;
  voxel_id_map.reserve(std::min<size_t>(n, 500'000));

  std::vector<VoxelKey> voxel_keys;
  std::vector<uint32_t> pt_voxel(n, 0u);

  StageProgress voxelize(progress, "Voxelizing", n, 0.0f, 0.35f);
  voxelize.begin();
  for (size_t i = 0; i < n; ++i) {
    if ((i & 65535u) == 0) {
      if (cancel && cancel->is_cancelled()) return cancelled();
      voxelize.set(i);
    }
    const VoxelKey key{
        static_cast<int64_t>(std::floor(static_cast<double>(src.x[i]) * inv_v)),
        static_cast<int64_t>(std::floor(static_cast<double>(src.y[i]) * inv_v)),
        static_cast<int64_t>(std::floor(static_cast<double>(src.z[i]) * inv_v))};
    auto [it, inserted] = voxel_id_map.emplace(key, static_cast<uint32_t>(voxel_keys.size()));
    if (inserted) voxel_keys.push_back(key);
    pt_voxel[i] = it->second;
  }

  const size_t num_voxels = voxel_keys.size();
  UnionFind uf(num_voxels);

  // Link all 26-connected neighboring occupied voxels (only check 13 forward half-space neighbors!)
  StageProgress link(progress, "Linking voxels", num_voxels, 0.35f, 0.6f);
  for (size_t vid = 0; vid < num_voxels; ++vid) {
    if ((vid & 65535u) == 0) {
      if (cancel && cancel->is_cancelled()) return cancelled();
      link.set(vid);
    }
    const auto& k = voxel_keys[vid];
    for (int dz = -1; dz <= 1; ++dz) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (dx == 0 && dy == 0 && dz == 0) continue;
          const auto it = voxel_id_map.find(VoxelKey{k.gx + dx, k.gy + dy, k.gz + dz});
          if (it != voxel_id_map.end() && it->second > vid) {
            uf.unite(static_cast<uint32_t>(vid), it->second);
          }
        }
      }
    }
  }

  // Count points per component root and rank largest-first
  std::unordered_map<uint32_t, std::vector<uint32_t>> comp_pts;
  StageProgress group(progress, "Grouping components", n, 0.6f, 0.75f);
  for (size_t i = 0; i < n; ++i) {
    if ((i & 65535u) == 0) {
      if (cancel && cancel->is_cancelled()) return cancelled();
      group.set(i);
    }
    const uint32_t root = uf.find(pt_voxel[i]);
    comp_pts[root].push_back(static_cast<uint32_t>(i));
  }

  std::vector<std::vector<uint32_t>> kept_comps;
  kept_comps.reserve(comp_pts.size());
  for (auto& kv : comp_pts) {
    if (kv.second.size() >= opts.min_points) {
      kept_comps.push_back(std::move(kv.second));
    }
  }
  std::sort(kept_comps.begin(), kept_comps.end(), [](const auto& a, const auto& b) {
    return a.size() > b.size();
  });

  res.region_count = static_cast<uint32_t>(kept_comps.size());
  res.labeled_cloud = clone_cloud(src, src.name + ".components");
  auto& sf_comp = res.labeled_cloud.replace_scalar_field("ComponentID", n);
  std::fill(sf_comp.values.data(), sf_comp.values.data() + n, -1.0f);

  if (opts.auto_color) {
    if (!res.labeled_cloud.has_rgb()) res.labeled_cloud.enable_rgb_uninitialized(n);
    // Neutral dark slate for unassigned tiny noise fragments
    std::fill(res.labeled_cloud.r.data(), res.labeled_cloud.r.data() + n, static_cast<uint8_t>(75));
    std::fill(res.labeled_cloud.g.data(), res.labeled_cloud.g.data() + n, static_cast<uint8_t>(85));
    std::fill(res.labeled_cloud.b.data(), res.labeled_cloud.b.data() + n, static_cast<uint8_t>(99));
  }

  StageProgress label(progress, "Labelling components", n, 0.75f, 1.0f);
  for (size_t cid = 0; cid < kept_comps.size(); ++cid) {
    if (cancel && cancel->is_cancelled()) return cancelled();
    const auto& idxs = kept_comps[cid];
    res.assigned_points += idxs.size();
    label.set(res.assigned_points);
    uint8_t cr = 200, cg = 200, cb = 200;
    if (opts.auto_color) {
      // Golden-angle hue spacing for crisp perceptual separation across components
      const float hue = std::fmod(static_cast<float>(cid) * 137.507764f, 360.0f);
      hsv_to_rgb_u8(hue, 0.78f, 0.95f, cr, cg, cb);
    }
    for (uint32_t p : idxs) {
      sf_comp.values[p] = static_cast<float>(cid + 1);
      if (opts.auto_color) {
        res.labeled_cloud.r[p] = cr;
        res.labeled_cloud.g[p] = cg;
        res.labeled_cloud.b[p] = cb;
      }
    }
    if (opts.split_clouds && cid < opts.max_split_clouds) {
      PointCloud sub;
      sub.name = src.name + ".CC_" + std::to_string(cid + 1);
      copy_cloud_subset(res.labeled_cloud, idxs, sub, cancel);
      if (cancel && cancel->is_cancelled()) return cancelled();
      res.split_clouds.push_back(std::move(sub));
    }
  }

  sf_comp.recompute_stats();
  if (cancel && cancel->is_cancelled()) return cancelled();
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

// =============================================================================
// 5.5B Smooth Surface Region Growing (Leica Cyclone TLS Facade Parity)
// =============================================================================

SegmentationGroupResult region_grow_smooth_surfaces(
    const PointCloud& src,
    const RegionGrowOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  SegmentationGroupResult res{};
  auto cancelled = [&]() {
    res = SegmentationGroupResult{};
    res.cancelled = true;
    res.error = "Region growing cancelled";
    return std::move(res);
  };

  const size_t n = src.size();
  if (n < 3 || opts.search_radius <= 1e-6f) {
    res.error = "Invalid cloud or search radius for region growing";
    return res;
  }

  res.labeled_cloud = clone_cloud(src, src.name + ".smooth_regions");
  if (!res.labeled_cloud.has_normals()) {
    NormalEstimationOptions nopts{};
    nopts.model = NormalModel::Plane;
    nopts.use_knn = false;
    nopts.radius = std::max(opts.search_radius, 0.1f);
    nopts.orient = NormalOrientMode::MinimumSpanningTree;
    ProgressReporter normals_progress = sub_progress(progress, 0.0f, 0.4f);
    const auto nr = estimate_normals(res.labeled_cloud, nopts, cancel, &normals_progress);
    if (nr.cancelled) return cancelled();
    if (!nr.ok) {
      res.error = nr.error;
      return res;
    }
  }

  // Const view for reads (positions stay shared with the source, ADR-0002).
  const PointCloud& lc = res.labeled_cloud;
  StageProgress kd(progress, "Building KD-tree", n, 0.4f, 0.5f);
  const auto tree_ptr = shared_kdtree(lc, cancel, &kd);  // H-14: positions shared with the source
  const KdTree3f& tree = *tree_ptr;
  if (cancel && cancel->is_cancelled()) return cancelled();

  const float r2 = opts.search_radius * opts.search_radius;
  const float cos_thresh = std::cos(static_cast<float>(opts.normal_angle_deg * (kPi / 180.0)));
  const float max_dist = std::max(opts.max_plane_dist, 1e-5f);
  const float max_diam2 = (opts.max_diameter > 0.0f) ? (opts.max_diameter * opts.max_diameter) : 0.0f;

  std::vector<uint8_t> visited(n, 0u);
  size_t visited_count = 0;
  StageProgress grow(progress, "Growing regions", n, 0.5f, 0.9f);
  std::vector<std::vector<uint32_t>> regions;
  std::vector<uint32_t> nb;
  nb.reserve(128);

  auto grow_from_seed = [&](uint32_t seed) -> std::vector<uint32_t> {
    std::vector<uint32_t> reg;
    std::queue<uint32_t> q;
    visited[seed] = 1u;
    ++visited_count;
    q.push(seed);
    reg.push_back(seed);

    double cx = lc.x[seed];
    double cy = lc.y[seed];
    double cz = lc.z[seed];
    double rnx = lc.nx[seed];
    double rny = lc.ny[seed];
    double rnz = lc.nz[seed];
    const float sx0 = lc.x[seed];
    const float sy0 = lc.y[seed];
    const float sz0 = lc.z[seed];

    size_t pops = 0;
    while (!q.empty()) {
      // A single region can span the whole cloud: poll inside it (the caller checks the token).
      if ((++pops & 4095u) == 0) {
        if (cancel && cancel->is_cancelled()) return reg;
        grow.set(visited_count);
      }
      const uint32_t cur = q.front();
      q.pop();
      const float cnx = lc.nx[cur];
      const float cny = lc.ny[cur];
      const float cnz = lc.nz[cur];

      const uint32_t cnt = tree.radius_search(
          lc.x[cur], lc.y[cur], lc.z[cur],
          r2, nb);

      const double inv_cnt = 1.0 / static_cast<double>(reg.size());
      const double mean_x = cx * inv_cnt, mean_y = cy * inv_cnt, mean_z = cz * inv_cnt;
      const double rn_len = std::sqrt(rnx * rnx + rny * rny + rnz * rnz);
      const double unx = (rn_len > 1e-9) ? (rnx / rn_len) : cnx;
      const double uny = (rn_len > 1e-9) ? (rny / rn_len) : cny;
      const double unz = (rn_len > 1e-9) ? (rnz / rn_len) : cnz;

      for (uint32_t j = 0; j < cnt; ++j) {
        const uint32_t v = nb[j];
        if (visited[v]) continue;

        // 1. Optional max diameter constraint from seed
        if (max_diam2 > 0.0f) {
          const float ddx = lc.x[v] - sx0;
          const float ddy = lc.y[v] - sy0;
          const float ddz = lc.z[v] - sz0;
          if (ddx * ddx + ddy * ddy + ddz * ddz > max_diam2) continue;
        }

        // 2. Normal angle tolerance (both against local neighbor and running surface normal)
        const float vnx = lc.nx[v];
        const float vny = lc.ny[v];
        const float vnz = lc.nz[v];
        const float dot_local = std::fabs(cnx * vnx + cny * vny + cnz * vnz);
        if (dot_local < cos_thresh) continue;

        // 3. Thickness / orthogonal distance to running local surface plane
        const double pd = std::fabs(
            (lc.x[v] - mean_x) * unx +
            (lc.y[v] - mean_y) * uny +
            (lc.z[v] - mean_z) * unz);
        if (pd > max_dist) continue;

        visited[v] = 1u;
        ++visited_count;
        q.push(v);
        reg.push_back(v);
        cx += lc.x[v];
        cy += lc.y[v];
        cz += lc.z[v];
        // Align sign of running normal sum consistently
        const double sign = (vnx * unx + vny * uny + vnz * unz >= 0.0) ? 1.0 : -1.0;
        rnx += sign * vnx;
        rny += sign * vny;
        rnz += sign * vnz;
      }
    }
    return reg;
  };

  if (opts.seed_point_index >= 0 && static_cast<size_t>(opts.seed_point_index) < n) {
    auto reg = grow_from_seed(static_cast<uint32_t>(opts.seed_point_index));
    if (cancel && cancel->is_cancelled()) return cancelled();
    if (reg.size() >= opts.min_points) regions.push_back(std::move(reg));
  } else {
    for (size_t i = 0; i < n; ++i) {
      if ((i & 4095u) == 0) {
        if (cancel && cancel->is_cancelled()) return cancelled();
        grow.set(visited_count);
      }
      if (visited[i]) continue;
      auto reg = grow_from_seed(static_cast<uint32_t>(i));
      if (cancel && cancel->is_cancelled()) return cancelled();
      if (reg.size() >= opts.min_points) {
        regions.push_back(std::move(reg));
      }
    }
  }
  report_progress(progress, 0.9f, "Labelling regions");

  std::sort(regions.begin(), regions.end(), [](const auto& a, const auto& b) {
    return a.size() > b.size();
  });

  res.region_count = static_cast<uint32_t>(regions.size());
  auto& sf_reg = res.labeled_cloud.replace_scalar_field("RegionID", n);
  std::fill(sf_reg.values.data(), sf_reg.values.data() + n, -1.0f);

  if (opts.auto_color) {
    if (!res.labeled_cloud.has_rgb()) res.labeled_cloud.enable_rgb_uninitialized(n);
    std::fill(res.labeled_cloud.r.data(), res.labeled_cloud.r.data() + n, static_cast<uint8_t>(75));
    std::fill(res.labeled_cloud.g.data(), res.labeled_cloud.g.data() + n, static_cast<uint8_t>(85));
    std::fill(res.labeled_cloud.b.data(), res.labeled_cloud.b.data() + n, static_cast<uint8_t>(99));
  }

  for (size_t rid = 0; rid < regions.size(); ++rid) {
    if (cancel && cancel->is_cancelled()) return cancelled();
    const auto& idxs = regions[rid];
    res.assigned_points += idxs.size();
    uint8_t cr = 200, cg = 200, cb = 200;
    if (opts.auto_color) {
      const float hue = std::fmod(static_cast<float>(rid) * 137.507764f + 25.0f, 360.0f);
      hsv_to_rgb_u8(hue, 0.80f, 0.96f, cr, cg, cb);
    }
    for (uint32_t p : idxs) {
      sf_reg.values[p] = static_cast<float>(rid + 1);
      if (opts.auto_color) {
        res.labeled_cloud.r[p] = cr;
        res.labeled_cloud.g[p] = cg;
        res.labeled_cloud.b[p] = cb;
      }
    }
    if (opts.split_clouds && rid < opts.max_split_clouds) {
      PointCloud sub;
      sub.name = src.name + ".Surface_" + std::to_string(rid + 1);
      copy_cloud_subset(res.labeled_cloud, idxs, sub, cancel);
      if (cancel && cancel->is_cancelled()) return cancelled();
      res.split_clouds.push_back(std::move(sub));
    }
  }

  sf_reg.recompute_stats();
  if (cancel && cancel->is_cancelled()) return cancelled();
  res.ok = true;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

// =============================================================================
// 5.6A Scalar Field Calculator (Vectorized Expression + Spatial Smooth/Gradient)
// =============================================================================

namespace {

enum class TokKind { Number, Ident, StringLit, Op, LParen, RParen, Comma, End };
struct Token {
  TokKind kind = TokKind::End;
  std::string text;
  double num = 0.0;
};

std::vector<Token> tokenize_expr(const std::string& src, std::string& err) {
  std::vector<Token> out;
  size_t i = 0;
  const size_t n = src.size();
  while (i < n) {
    if (std::isspace(static_cast<unsigned char>(src[i]))) { ++i; continue; }
    const char c = src[i];
    if (std::isdigit(static_cast<unsigned char>(c)) || (c == '.' && i + 1 < n && std::isdigit(static_cast<unsigned char>(src[i + 1])))) {
      const char* start = src.c_str() + i;
      char* end = nullptr;
      const double v = std::strtod(start, &end);
      i = static_cast<size_t>(end - src.c_str());
      out.push_back(Token{TokKind::Number, "", v});
      continue;
    }
    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
      size_t j = i;
      while (j < n && (std::isalnum(static_cast<unsigned char>(src[j])) || src[j] == '_')) ++j;
      out.push_back(Token{TokKind::Ident, src.substr(i, j - i), 0.0});
      i = j;
      continue;
    }
    if (c == '"' || c == '\'') {
      const char q = c;
      ++i;
      size_t j = i;
      while (j < n && src[j] != q) ++j;
      if (j >= n) { err = "Unterminated string literal"; return {}; }
      out.push_back(Token{TokKind::StringLit, src.substr(i, j - i), 0.0});
      i = j + 1;
      continue;
    }
    if (c == '(') { out.push_back(Token{TokKind::LParen, "(", 0.0}); ++i; continue; }
    if (c == ')') { out.push_back(Token{TokKind::RParen, ")", 0.0}); ++i; continue; }
    if (c == ',') { out.push_back(Token{TokKind::Comma, ",", 0.0}); ++i; continue; }
    if (c == '+' || c == '-' || c == '*' || c == '/' || c == '^') {
      out.push_back(Token{TokKind::Op, std::string(1, c), 0.0});
      ++i;
      continue;
    }
    err = std::string("Unexpected character in expression: ") + c;
    return {};
  }
  out.push_back(Token{TokKind::End, "", 0.0});
  return out;
}

std::string to_lower_str(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool resolve_variable_array(const PointCloud& cloud, const std::string& name, std::vector<float>& dst) {
  const size_t n = cloud.size();
  const std::string lo = to_lower_str(name);
  dst.resize(n);

  if (lo == "x") { std::copy(cloud.x.data(), cloud.x.data() + n, dst.data()); return true; }
  if (lo == "y") { std::copy(cloud.y.data(), cloud.y.data() + n, dst.data()); return true; }
  if (lo == "z") { std::copy(cloud.z.data(), cloud.z.data() + n, dst.data()); return true; }
  if (lo == "gx") {
    const double s = cloud.global_shift[0];
    for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(static_cast<double>(cloud.x[i]) + s);
    return true;
  }
  if (lo == "gy") {
    const double s = cloud.global_shift[1];
    for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(static_cast<double>(cloud.y[i]) + s);
    return true;
  }
  if (lo == "gz") {
    const double s = cloud.global_shift[2];
    for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(static_cast<double>(cloud.z[i]) + s);
    return true;
  }
  if (lo == "r") {
    if (cloud.has_rgb()) for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(cloud.r[i]);
    else std::fill(dst.begin(), dst.end(), 0.0f);
    return true;
  }
  if (lo == "g") {
    if (cloud.has_rgb()) for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(cloud.g[i]);
    else std::fill(dst.begin(), dst.end(), 0.0f);
    return true;
  }
  if (lo == "b") {
    if (cloud.has_rgb()) for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(cloud.b[i]);
    else std::fill(dst.begin(), dst.end(), 0.0f);
    return true;
  }
  if (lo == "nx") {
    if (cloud.has_normals()) std::copy(cloud.nx.data(), cloud.nx.data() + n, dst.data());
    else std::fill(dst.begin(), dst.end(), 0.0f);
    return true;
  }
  if (lo == "ny") {
    if (cloud.has_normals()) std::copy(cloud.ny.data(), cloud.ny.data() + n, dst.data());
    else std::fill(dst.begin(), dst.end(), 0.0f);
    return true;
  }
  if (lo == "nz") {
    if (cloud.has_normals()) std::copy(cloud.nz.data(), cloud.nz.data() + n, dst.data());
    else std::fill(dst.begin(), dst.end(), 1.0f);
    return true;
  }
  if (lo == "intensity") {
    if (cloud.has_intensity()) std::copy(cloud.intensity.data(), cloud.intensity.data() + n, dst.data());
    else std::fill(dst.begin(), dst.end(), 0.0f);
    return true;
  }
  if (lo == "classification") {
    if (cloud.has_classification()) for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(cloud.classification[i]);
    else std::fill(dst.begin(), dst.end(), 0.0f);
    return true;
  }
  // H-12: LAS attributes (accept both snake_case and camelCase names shown in the UI).
  if (lo == "return_number" || lo == "returnnumber" ||
      lo == "number_of_returns" || lo == "numberofreturns" ||
      lo == "scan_angle" || lo == "scanangle" ||
      lo == "point_source_id" || lo == "pointsourceid" ||
      lo == "user_data" || lo == "userdata") {
    const bool is_ret = (lo == "return_number" || lo == "returnnumber");
    const bool is_nret = (lo == "number_of_returns" || lo == "numberofreturns");
    const bool is_ang = (lo == "scan_angle" || lo == "scanangle");
    const bool is_ps = (lo == "point_source_id" || lo == "pointsourceid");
    if (!cloud.has_las_info()) {
      std::fill(dst.begin(), dst.end(), (is_ret || is_nret) ? 1.0f : 0.0f);
      return true;
    }
    const LasPointInfo* li = cloud.las_info.data();
    for (size_t i = 0; i < n; ++i) {
      const LasPointInfo& p = li[i];
      dst[i] = is_ret  ? static_cast<float>(p.return_number())
             : is_nret ? static_cast<float>(p.number_of_returns())
             : is_ang  ? static_cast<float>(p.scan_angle * 0.006)
             : is_ps   ? static_cast<float>(p.point_source_id)
                       : static_cast<float>(p.user_data);
    }
    return true;
  }
  if (lo == "gps_time" || lo == "gpstime") {
    if (!cloud.has_gps_time() || n == 0) {
      std::fill(dst.begin(), dst.end(), 0.0f);
      return true;
    }
    const double shift = compute_gps_time_display_shift(cloud);
    const double* t = cloud.gps_time.data();
    for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(t[i] - shift);
    return true;
  }
  if (lo == "pi") {
    std::fill(dst.begin(), dst.end(), static_cast<float>(kPi));
    return true;
  }

  // Case-insensitive match against named ScalarFields
  for (const auto& sf : cloud.scalar_fields) {
    if (sf.name == name || to_lower_str(sf.name) == lo) {
      std::copy(sf.values.data(), sf.values.data() + n, dst.data());
      return true;
    }
  }
  return false;
}

constexpr const char* kSfCalcCancelled = "Scalar field calculator cancelled";
/// A spatial operator (KD-tree + neighbourhood pass) costs about this many vectorised arithmetic ops.
constexpr double kSpatialOpWeight = 20.0;

bool is_spatial_fn(const std::string& lower_name) {
  return lower_name == "gaussian_smooth" || lower_name == "gradient";
}

class VectorExprParser {
public:
  VectorExprParser(const PointCloud& cloud, const std::vector<Token>& toks, const CancellationToken* cancel,
                   ProgressReporter* progress)
      : cloud_(cloud), toks_(toks), cancel_(cancel), progress_(progress) {
    // Progress = finished op weight / total op weight (counted from the tokens up front).
    for (size_t i = 0; i < toks_.size(); ++i) {
      const bool call = toks_[i].kind == TokKind::Ident && i + 1 < toks_.size() && toks_[i + 1].kind == TokKind::LParen;
      if (call) total_weight_ += is_spatial_fn(to_lower_str(toks_[i].text)) ? kSpatialOpWeight : 1.0;
      else if (toks_[i].kind == TokKind::Op) total_weight_ += 1.0;
    }
    report_progress(progress_, 0.0f, "Evaluating expression");
  }

  std::vector<float> parse(std::string& err) {
    auto v = parse_add_sub(err);
    if (!err.empty()) return {};
    if (peek().kind != TokKind::End) {
      err = "Unexpected trailing token: " + peek().text;
      return {};
    }
    return v;
  }

private:
  const PointCloud& cloud_;
  const std::vector<Token>& toks_;
  const CancellationToken* cancel_;
  ProgressReporter* progress_;
  double total_weight_ = 1.0;
  double done_weight_ = 0.0;
  size_t pos_ = 0;

  float fraction(double weight) const { return static_cast<float>(std::min(1.0, weight / total_weight_)); }

  /// Called after every operator: advances progress, and unwinds the parse once cancelled.
  bool op_done(double weight, std::string& err) {
    done_weight_ += weight;
    report_progress(progress_, fraction(done_weight_), "Evaluating expression");
    if (cancel_ && cancel_->is_cancelled()) {
      err = kSfCalcCancelled;
      return false;
    }
    return true;
  }

  const Token& peek() const noexcept { return toks_[std::min(pos_, toks_.size() - 1)]; }
  const Token& consume() noexcept { return toks_[std::min(pos_++, toks_.size() - 1)]; }

  std::vector<float> parse_add_sub(std::string& err) {
    auto lhs = parse_mul_div(err);
    if (!err.empty()) return {};
    while (peek().kind == TokKind::Op && (peek().text == "+" || peek().text == "-")) {
      const char op = consume().text[0];
      auto rhs = parse_mul_div(err);
      if (!err.empty()) return {};
      const size_t n = lhs.size();
      ThreadPool::global().parallel_for(n, 65536, [&](size_t b, size_t e, uint32_t) {
        if (op == '+') for (size_t i = b; i < e; ++i) lhs[i] += rhs[i];
        else           for (size_t i = b; i < e; ++i) lhs[i] -= rhs[i];
      }, cancel_);
      if (!op_done(1.0, err)) return {};
    }
    return lhs;
  }

  std::vector<float> parse_mul_div(std::string& err) {
    auto lhs = parse_pow(err);
    if (!err.empty()) return {};
    while (peek().kind == TokKind::Op && (peek().text == "*" || peek().text == "/")) {
      const char op = consume().text[0];
      auto rhs = parse_pow(err);
      if (!err.empty()) return {};
      const size_t n = lhs.size();
      ThreadPool::global().parallel_for(n, 65536, [&](size_t b, size_t e, uint32_t) {
        if (op == '*') {
          for (size_t i = b; i < e; ++i) lhs[i] *= rhs[i];
        } else {
          for (size_t i = b; i < e; ++i) lhs[i] = (std::fabs(rhs[i]) > 1e-12f) ? (lhs[i] / rhs[i]) : 0.0f;
        }
      }, cancel_);
      if (!op_done(1.0, err)) return {};
    }
    return lhs;
  }

  std::vector<float> parse_pow(std::string& err) {
    auto lhs = parse_unary(err);
    if (!err.empty()) return {};
    if (peek().kind == TokKind::Op && peek().text == "^") {
      consume();
      auto rhs = parse_pow(err);
      if (!err.empty()) return {};
      const size_t n = lhs.size();
      ThreadPool::global().parallel_for(n, 32768, [&](size_t b, size_t e, uint32_t) {
        for (size_t i = b; i < e; ++i) lhs[i] = std::pow(lhs[i], rhs[i]);
      }, cancel_);
      if (!op_done(1.0, err)) return {};
    }
    return lhs;
  }

  std::vector<float> parse_unary(std::string& err) {
    if (peek().kind == TokKind::Op && peek().text == "-") {
      consume();
      auto v = parse_unary(err);
      if (!err.empty()) return {};
      for (float& x : v) x = -x;
      if (!op_done(1.0, err)) return {};
      return v;
    }
    if (peek().kind == TokKind::Op && peek().text == "+") {
      consume();
      auto v = parse_unary(err);
      if (!err.empty() || !op_done(1.0, err)) return {};
      return v;
    }
    return parse_primary(err);
  }

  std::vector<float> parse_primary(std::string& err) {
    const size_t n = cloud_.size();
    const Token t = peek();

    if (t.kind == TokKind::Number) {
      consume();
      return std::vector<float>(n, static_cast<float>(t.num));
    }
    if (t.kind == TokKind::LParen) {
      consume();
      auto v = parse_add_sub(err);
      if (!err.empty()) return {};
      if (peek().kind != TokKind::RParen) { err = "Expected ')'"; return {}; }
      consume();
      return v;
    }
    if (t.kind == TokKind::StringLit) {
      consume();
      std::vector<float> arr;
      if (!resolve_variable_array(cloud_, t.text, arr)) {
        err = "Unknown scalar field: " + t.text;
        return {};
      }
      return arr;
    }
    if (t.kind == TokKind::Ident) {
      consume();
      // Function call?
      if (peek().kind == TokKind::LParen) {
        consume();
        std::vector<std::vector<float>> args;
        if (peek().kind != TokKind::RParen) {
          for (;;) {
            args.push_back(parse_add_sub(err));
            if (!err.empty()) return {};
            if (peek().kind == TokKind::Comma) { consume(); continue; }
            break;
          }
        }
        if (peek().kind != TokKind::RParen) { err = "Expected ')' after function args"; return {}; }
        consume();
        const std::string fn = to_lower_str(t.text);
        auto out = eval_function(fn, std::move(args), err);
        if (!err.empty() || !op_done(is_spatial_fn(fn) ? 0.0 : 1.0, err)) return {};
        return out;
      }

      std::vector<float> arr;
      if (!resolve_variable_array(cloud_, t.text, arr)) {
        err = "Unknown variable or scalar field: " + t.text;
        return {};
      }
      return arr;
    }

    err = "Unexpected token in expression";
    return {};
  }

  std::vector<float> eval_function(
      const std::string& fn,
      std::vector<std::vector<float>> args,
      std::string& err) {
    const size_t n = cloud_.size();
    auto require_args = [&](size_t k) -> bool {
      if (args.size() != k) {
        err = "Function '" + fn + "' expects " + std::to_string(k) + " argument(s)";
        return false;
      }
      return true;
    };

    if (fn == "sqrt" || fn == "abs" || fn == "sin" || fn == "cos" || fn == "tan" ||
        fn == "exp" || fn == "log" || fn == "log10" || fn == "floor" || fn == "ceil") {
      if (!require_args(1)) return {};
      auto& a = args[0];
      ThreadPool::global().parallel_for(n, 32768, [&](size_t b, size_t e, uint32_t) {
        for (size_t i = b; i < e; ++i) {
          const float v = a[i];
          if (fn == "sqrt") a[i] = std::sqrt(std::max(0.0f, v));
          else if (fn == "abs") a[i] = std::fabs(v);
          else if (fn == "sin") a[i] = std::sin(v);
          else if (fn == "cos") a[i] = std::cos(v);
          else if (fn == "tan") a[i] = std::tan(v);
          else if (fn == "exp") a[i] = std::exp(v);
          else if (fn == "log") a[i] = std::log(std::max(1e-12f, v));
          else if (fn == "log10") a[i] = std::log10(std::max(1e-12f, v));
          else if (fn == "floor") a[i] = std::floor(v);
          else if (fn == "ceil") a[i] = std::ceil(v);
        }
      });
      return std::move(a);
    }

    if (fn == "min" || fn == "max") {
      if (!require_args(2)) return {};
      auto& a = args[0];
      const auto& b = args[1];
      ThreadPool::global().parallel_for(n, 65536, [&](size_t beg, size_t end, uint32_t) {
        if (fn == "min") for (size_t i = beg; i < end; ++i) a[i] = std::min(a[i], b[i]);
        else             for (size_t i = beg; i < end; ++i) a[i] = std::max(a[i], b[i]);
      });
      return std::move(a);
    }

    if (fn == "clamp") {
      if (!require_args(3)) return {};
      auto& a = args[0];
      const auto& lo = args[1];
      const auto& hi = args[2];
      ThreadPool::global().parallel_for(n, 65536, [&](size_t beg, size_t end, uint32_t) {
        for (size_t i = beg; i < end; ++i) a[i] = std::clamp(a[i], lo[i], hi[i]);
      });
      return std::move(a);
    }

    if (fn == "normalize") {
      if (!require_args(1)) return {};
      auto& a = args[0];
      const auto mm = compute_minmax_f32(a.data(), n);
      const float rng = mm.max_val - mm.min_val;
      const float inv = (rng > 1e-12f) ? (1.0f / rng) : 0.0f;
      ThreadPool::global().parallel_for(n, 65536, [&](size_t beg, size_t end, uint32_t) {
        for (size_t i = beg; i < end; ++i) a[i] = (a[i] - mm.min_val) * inv;
      });
      return std::move(a);
    }

    // Spatial Operators: gaussian_smooth(expr, sigma) and gradient(expr, radius)
    if (fn == "gaussian_smooth" || fn == "gradient") {
      if (!require_args(2)) return {};
      const auto& src_vals = args[0];
      const float param = std::max(1e-4f, args[1].empty() ? 0.25f : args[1][0]);

      // This operator owns [done, done + weight] of the bar: KD-tree first fifth, neighbourhood pass the rest.
      const float f0 = fraction(done_weight_);
      const float f1 = fraction(done_weight_ + kSpatialOpWeight);
      StageProgress kd(progress_, "Building KD-tree", n, f0, f0 + (f1 - f0) * 0.2f);
      const auto tree_ptr = shared_kdtree(cloud_, cancel_, &kd);  // H-14
      const KdTree3f& tree = *tree_ptr;
      std::vector<float> out(n, 0.0f);
      StageProgress pass(progress_, fn == "gradient" ? "Gradient" : "Gaussian smoothing", n, f0 + (f1 - f0) * 0.2f, f1);
      done_weight_ += kSpatialOpWeight;

      if (fn == "gaussian_smooth") {
        const float radius = param * 2.5f;
        const float r2 = radius * radius;
        const float inv_2s2 = 1.0f / (2.0f * param * param);
        ThreadPool::global().parallel_for(n, 2048, [&](size_t beg, size_t end, uint32_t) {
          std::vector<uint32_t> nb;
          std::vector<float> d2;
          nb.reserve(64); d2.reserve(64);
          for (size_t i = beg; i < end; ++i) {
            if ((i & 2047u) == 0) {
              if (cancel_ && cancel_->is_cancelled()) return;
              pass.add(2048);
            }
            const uint32_t cnt = tree.radius_search(cloud_.x[i], cloud_.y[i], cloud_.z[i], r2, nb, &d2);
            double wsum = 0.0, vsum = 0.0;
            for (uint32_t j = 0; j < cnt; ++j) {
              const double w = std::exp(-static_cast<double>(d2[j]) * inv_2s2);
              wsum += w;
              vsum += w * src_vals[nb[j]];
            }
            out[i] = (wsum > 1e-12) ? static_cast<float>(vsum / wsum) : src_vals[i];
          }
        }, cancel_);
      } else {
        // Spatial gradient magnitude ||grad(f)|| via local neighborhood slope average
        const float r2 = param * param;
        ThreadPool::global().parallel_for(n, 2048, [&](size_t beg, size_t end, uint32_t) {
          std::vector<uint32_t> nb;
          std::vector<float> d2;
          nb.reserve(64); d2.reserve(64);
          for (size_t i = beg; i < end; ++i) {
            if ((i & 2047u) == 0) {
              if (cancel_ && cancel_->is_cancelled()) return;
              pass.add(2048);
            }
            const uint32_t cnt = tree.radius_search(cloud_.x[i], cloud_.y[i], cloud_.z[i], r2, nb, &d2);
            double gx_num = 0, gy_num = 0, gz_num = 0;
            double wx_den = 0, wy_den = 0, wz_den = 0;
            const float f0 = src_vals[i];
            for (uint32_t j = 0; j < cnt; ++j) {
              if (d2[j] < 1e-10f) continue;
              const uint32_t p = nb[j];
              const double df = static_cast<double>(src_vals[p] - f0);
              const double dx = static_cast<double>(cloud_.x[p] - cloud_.x[i]);
              const double dy = static_cast<double>(cloud_.y[p] - cloud_.y[i]);
              const double dz = static_cast<double>(cloud_.z[p] - cloud_.z[i]);
              const double inv_d2 = 1.0 / static_cast<double>(d2[j]);
              gx_num += df * dx * inv_d2;
              gy_num += df * dy * inv_d2;
              gz_num += df * dz * inv_d2;
              wx_den += dx * dx * inv_d2;
              wy_den += dy * dy * inv_d2;
              wz_den += dz * dz * inv_d2;
            }
            const double gx = (wx_den > 1e-6) ? (gx_num / wx_den) : 0.0;
            const double gy = (wy_den > 1e-6) ? (gy_num / wy_den) : 0.0;
            const double gz = (wz_den > 1e-6) ? (gz_num / wz_den) : 0.0;
            out[i] = static_cast<float>(std::sqrt(gx * gx + gy * gy + gz * gz));
          }
        }, cancel_);
      }
      return out;
    }

    err = "Unknown function: " + fn;
    return {};
  }
};

} // namespace

SfCalcResult evaluate_sf_expression(
    PointCloud& cloud,
    const std::string& expression,
    const std::string& output_field_name,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  SfCalcResult res{};

  if (cloud.empty() || expression.empty()) {
    res.error = cloud.empty() ? "Empty point cloud" : "Expression is empty";
    return res;
  }

  std::string err;
  const auto tokens = tokenize_expr(expression, err);
  if (!err.empty()) {
    res.error = err;
    return res;
  }

  VectorExprParser parser(cloud, tokens, cancel, progress);
  auto values = parser.parse(err);
  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = kSfCalcCancelled;
    return res;
  }
  if (!err.empty()) {
    res.error = err;
    return res;
  }
  if (cancel && cancel->is_cancelled()) {
    res.cancelled = true;
    res.error = "Scalar field calculator cancelled";
    return res;
  }

  const std::string out_name = output_field_name.empty() ? "SF_Calc" : output_field_name;
  // `values` is already evaluated, so an expression may read the field it overwrites ("SF * 2").
  auto& sf = cloud.replace_scalar_field(out_name, cloud.size());
  std::copy(values.begin(), values.end(), sf.values.data());
  sf.recompute_stats();

  res.ok = true;
  res.field_name = sf.name;
  res.min_val = sf.min_val;
  res.max_val = sf.max_val;
  res.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return res;
}

} // namespace cnori
