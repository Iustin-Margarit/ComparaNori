// BL-112: what operators write. A re-run replaces its output fields (a second field of the same
// name was appended and every lookup kept finding the old one); octree subsampling and merging keep
// all attributes (BL-052).

#include "cnori/cloud_ops.hpp"
#include "cnori/octree.hpp"
#include "cnori/processing.hpp"
#include "cnori/reconstruction.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr float kStale = -777.0f;

size_t count_fields(const cnori::PointCloud& c, const std::string& name) {
  return static_cast<size_t>(std::count_if(c.scalar_fields.begin(), c.scalar_fields.end(),
                                           [&](const cnori::ScalarField& f) { return f.name == name; }));
}

/// Adds the field an earlier run would have left behind, filled with a value no operator writes.
void add_stale(cnori::PointCloud& c, const std::string& name) {
  auto& sf = c.add_scalar_field(name, c.size());
  std::fill(sf.values.data(), sf.values.data() + c.size(), kStale);
  sf.recompute_stats();
}

/// Exactly one field `name`, freshly written: finite, no value of the earlier run, stats current.
void check_replaced(const cnori::PointCloud& c, const std::string& name) {
  INFO("field " << name);
  REQUIRE(count_fields(c, name) == 1);
  const cnori::ScalarField* sf = c.find_scalar_field(name);
  REQUIRE(sf->values.size() == c.size());
  size_t stale = 0, bad = 0;
  for (size_t i = 0; i < c.size(); ++i) {
    if (sf->values[i] == kStale) ++stale;
    if (!std::isfinite(sf->values[i])) ++bad;
  }
  CHECK(stale == 0);
  CHECK(bad == 0);
  CHECK(sf->stats_valid);
  CHECK(sf->min_val > kStale);
}

/// Two 20 x 20 planar patches (0.2 m grid), 10 m apart: horizontal, then vertical (normal +X).
cnori::PointCloud two_walls() {
  cnori::PointCloud c;
  c.name = "walls";
  c.resize_xyz_uninitialized(800);
  c.enable_normals_uninitialized(800);
  size_t k = 0;
  for (int v = 0; v < 20; ++v) {
    for (int u = 0; u < 20; ++u, ++k) {
      c.x[k] = static_cast<float>(u) * 0.2f;
      c.y[k] = static_cast<float>(v) * 0.2f;
      c.z[k] = 0.0f;
      c.nx[k] = 0.0f; c.ny[k] = 0.0f; c.nz[k] = 1.0f;
    }
  }
  for (int v = 0; v < 20; ++v) {
    for (int u = 0; u < 20; ++u, ++k) {
      c.x[k] = 14.0f;
      c.y[k] = static_cast<float>(u) * 0.2f;
      c.z[k] = static_cast<float>(v) * 0.2f;
      c.nx[k] = 1.0f; c.ny[k] = 0.0f; c.nz[k] = 0.0f;
    }
  }
  c.recompute_bounds();
  return c;
}

/// `n` scattered points with every attribute, each a function of the point's index.
cnori::PointCloud full_cloud(size_t n) {
  cnori::PointCloud c;
  c.name = "full";
  c.global_shift = {500'000.0, 4'000'000.0, 100.0};
  c.resize_xyz_uninitialized(n);
  c.enable_rgb_uninitialized(n);
  c.enable_normals_uninitialized(n);
  c.enable_intensity_uninitialized(n);
  c.enable_classification_uninitialized(n);
  c.las_info.resize_uninitialized(n);
  c.gps_time.resize_uninitialized(n);
  auto& id = c.add_scalar_field("Id", n);
  c.point_labels.resize(n);
  for (size_t i = 0; i < n; ++i) {
    c.x[i] = static_cast<float>((i * 37) % 101);
    c.y[i] = static_cast<float>((i * 53) % 103);
    c.z[i] = static_cast<float>((i * 71) % 107);
    c.r[i] = static_cast<uint8_t>(i % 251);
    c.g[i] = static_cast<uint8_t>(i % 241);
    c.b[i] = static_cast<uint8_t>(i % 239);
    c.nx[i] = 0.0f; c.ny[i] = 0.0f; c.nz[i] = 1.0f;
    c.intensity[i] = 1000.0f + static_cast<float>(i);
    c.classification[i] = static_cast<uint8_t>(i % 7);
    c.las_info[i] = cnori::LasPointInfo{};
    c.las_info[i].point_source_id = static_cast<uint16_t>(i % 1000);
    c.gps_time[i] = static_cast<double>(i) * 0.25;
    id.values[i] = static_cast<float>(i);
    c.point_labels[i] = "P" + std::to_string(i);
  }
  id.recompute_stats();
  c.recompute_bounds();
  return c;
}

/// Every attribute of point `k` of `s` is the one of the source point its "Id" names.
void check_point(const cnori::PointCloud& s, size_t k, const cnori::PointCloud& src) {
  const cnori::ScalarField* id = s.find_scalar_field("Id");
  REQUIRE(id != nullptr);
  const size_t i = static_cast<size_t>(id->values[k]);
  REQUIRE(i < src.size());
  REQUIRE((s.x[k] == src.x[i] && s.y[k] == src.y[i] && s.z[k] == src.z[i]));
  REQUIRE((s.r[k] == src.r[i] && s.g[k] == src.g[i] && s.b[k] == src.b[i]));
  REQUIRE(s.nz[k] == src.nz[i]);
  REQUIRE(s.intensity[k] == src.intensity[i]);
  REQUIRE(s.classification[k] == src.classification[i]);
  REQUIRE(s.las_info[k].point_source_id == src.las_info[i].point_source_id);
  REQUIRE(s.gps_time[k] == src.gps_time[i]);
  REQUIRE(s.point_labels[k] == src.point_labels[i]);
}

}  // namespace

TEST_CASE("BL-112: a scalar expression replaces its output field and may read it", "[bl112]") {
  cnori::PointCloud c = two_walls();
  REQUIRE(cnori::evaluate_sf_expression(c, "X", "Calc").ok);
  const auto before = std::make_shared<cnori::PointCloud>(c);  // another version sharing the column
  before->freeze();
  cnori::PointCloud next = *before;

  const auto r = cnori::evaluate_sf_expression(next, "Calc * 2 + 1", "Calc");
  REQUIRE(r.ok);
  REQUIRE(count_fields(next, "Calc") == 1);
  const auto* sf = next.find_scalar_field("Calc");
  for (size_t i = 0; i < next.size(); ++i) REQUIRE(sf->values[i] == next.x[i] * 2.0f + 1.0f);
  CHECK(sf->min_val == r.min_val);
  CHECK(sf->max_val == r.max_val);
  // ADR-0002: the earlier version keeps its values (undo).
  const auto* old = before->find_scalar_field("Calc");
  for (size_t i = 0; i < before->size(); ++i) REQUIRE(old->values[i] == before->x[i]);
}

TEST_CASE("BL-112: features and dip fields are replaced on a re-run", "[bl112]") {
  cnori::PointCloud c = two_walls();
  add_stale(c, "Roughness");
  add_stale(c, "Other");
  add_stale(c, "Verticality");
  REQUIRE(cnori::compute_geometric_features(
              c, 0.5f, cnori::GF_Roughness | cnori::GF_Verticality | cnori::GF_NeighborCount).ok);
  check_replaced(c, "Roughness");
  check_replaced(c, "Verticality");
  check_replaced(c, "NumberOfNeighbors");
  // Fields of other names are untouched.
  REQUIRE(count_fields(c, "Other") == 1);
  CHECK(c.find_scalar_field("Other")->values[5] == kStale);

  cnori::PointCloud d = two_walls();
  add_stale(d, "DipDir (deg)");
  add_stale(d, "Dip (deg)");
  cnori::NormalEstimationOptions o{};
  o.radius = 0.5f;
  o.convert_to_dip_hsv = true;
  REQUIRE(cnori::estimate_normals(d, o).ok);
  check_replaced(d, "Dip (deg)");
  check_replaced(d, "DipDir (deg)");
  CHECK(std::abs(d.find_scalar_field("Dip (deg)")->values[210]) < 1.0f);           // horizontal patch
  CHECK(std::abs(d.find_scalar_field("Dip (deg)")->values[610] - 90.0f) < 1.0f);  // vertical patch
}

TEST_CASE("BL-112: segmentation operators replace the labels of an earlier run", "[bl112]") {
  cnori::PointCloud c = two_walls();
  for (const char* f : {"ComponentID", "RegionID", "PrimitiveID", "PrimitiveDist", "FacetID", "Dip_Deg",
                        "DipDir_Deg", "BroomDist", "SurfaceID"}) {
    add_stale(c, f);
  }

  cnori::ConnectedComponentsOptions cc{};
  cc.voxel_size = 0.5f;
  cc.min_points = 50;
  const auto comp = cnori::extract_connected_components(c, cc);
  REQUIRE(comp.ok);
  REQUIRE(comp.region_count == 2);
  check_replaced(comp.labeled_cloud, "ComponentID");

  cnori::RegionGrowOptions rg{};
  rg.search_radius = 0.45f;
  rg.max_plane_dist = 0.05f;
  rg.min_points = 50;
  const auto reg = cnori::region_grow_smooth_surfaces(c, rg);
  REQUIRE(reg.ok);
  check_replaced(reg.labeled_cloud, "RegionID");

  cnori::RansacParams rp;
  rp.detect_spheres = false;
  rp.detect_cylinders = false;
  rp.min_support_points = 100;
  rp.bitmap_epsilon = 0.6f;
  const auto ran = cnori::detect_ransac_primitives(c, rp);
  REQUIRE(ran.ok);
  REQUIRE(ran.primitives.size() == 2);
  check_replaced(ran.labeled_cloud, "PrimitiveID");
  check_replaced(ran.labeled_cloud, "PrimitiveDist");

  cnori::FacetsParams fp;
  fp.min_points = 50;
  const auto fac = cnori::extract_facets(c, fp);
  REQUIRE(fac.ok);
  check_replaced(fac.labeled_cloud, "FacetID");
  check_replaced(fac.labeled_cloud, "Dip_Deg");
  check_replaced(fac.labeled_cloud, "DipDir_Deg");

  const auto broom = cnori::run_virtual_broom(c, cnori::VirtualBroomParams{});
  REQUIRE(broom.ok);
  REQUIRE(broom.clean_cloud.size() > 0);
  check_replaced(broom.clean_cloud, "BroomDist");
  if (!broom.removed_cloud.empty()) check_replaced(broom.removed_cloud, "BroomDist");

  cnori::LabelConnectedSurfacesParams sp;
  sp.max_gap = 0.45f;
  const auto surf = cnori::label_connected_surfaces(c, sp);
  REQUIRE(surf.ok);
  REQUIRE(surf.surfaces.size() == 2);
  check_replaced(surf.labeled_cloud, "SurfaceID");
}

TEST_CASE("BL-052: octree subsampling keeps every attribute of the cloud", "[bl052]") {
  const auto src = full_cloud(20'000);
  const auto oct = cnori::build_morton_octree(src, {512, 256, 6});
  REQUIRE(oct.ok);
  REQUIRE(oct.octree->max_depth >= 1);
  const auto sub = cnori::subsample_octree_level(*oct.octree, 1, nullptr, nullptr, &src);
  REQUIRE(sub.ok);
  size_t expected = 0;
  for (const auto& nd : oct.octree->nodes) {
    if (nd.level <= 1) expected += nd.point_count;
  }
  REQUIRE(expected > 0);
  REQUIRE(expected < src.size());
  REQUIRE(sub.cloud.size() == expected);
  CHECK(sub.cloud.global_shift == src.global_shift);
  CHECK(sub.cloud.name == oct.octree->name + ".octree_L1");
  REQUIRE(sub.cloud.has_normals());
  REQUIRE(sub.cloud.has_classification());
  REQUIRE(sub.cloud.has_las_info());
  REQUIRE(sub.cloud.has_gps_time());
  REQUIRE(sub.cloud.has_labels());
  REQUIRE(count_fields(sub.cloud, "Id") == 1);
  for (size_t k = 0; k < sub.cloud.size(); ++k) check_point(sub.cloud, k, src);

  // A cloud that moved since the octree was built is not the one the octree indexes.
  cnori::PointCloud moved = src;
  moved.x[0] = moved.x[0] + 1.0f;
  const auto tiles = cnori::subsample_octree_level(*oct.octree, 1, nullptr, nullptr, &moved);
  REQUIRE(tiles.ok);
  CHECK(tiles.cloud.size() == expected);
  CHECK(tiles.cloud.scalar_fields.empty());

  cnori::CancellationToken token;
  token.cancel();
  const auto stopped = cnori::subsample_octree_level(*oct.octree, 1, &token, nullptr, &src);
  CHECK(stopped.cancelled);
  CHECK_FALSE(stopped.ok);
  CHECK(stopped.cloud.empty());
}

TEST_CASE("BL-052: tiles showing a LAS field are not subsampled into the intensity", "[bl052]") {
  const auto src = full_cloud(5'000);
  cnori::OctreeBuildOptions o;
  o.scalar_field = "Classification";
  const auto oct = cnori::build_morton_octree(src, o);
  REQUIRE(oct.ok);
  REQUIRE(oct.octree->scalar_name() == "Classification");
  // Without the cloud, the octree has no intensity to give: none is better than class numbers.
  const auto sub = cnori::subsample_octree_level(*oct.octree, 64);
  REQUIRE(sub.ok);
  REQUIRE(sub.cloud.size() == src.size());
  CHECK_FALSE(sub.cloud.has_intensity());
  // With it, the real intensity is there.
  const auto full = cnori::subsample_octree_level(*oct.octree, 64, nullptr, nullptr, &src);
  REQUIRE(full.ok);
  REQUIRE(full.cloud.size() == src.size());
  for (size_t k = 0; k < full.cloud.size(); ++k) check_point(full.cloud, k, src);
}

TEST_CASE("BL-052: merging keeps scalar fields and labels", "[bl052]") {
  const auto a = std::make_shared<cnori::PointCloud>(full_cloud(300));
  cnori::PointCloud plain = two_walls();
  add_stale(plain, "Height");
  const auto b = std::make_shared<cnori::PointCloud>(std::move(plain));

  const auto m = cnori::merge_clouds({a, b}, "m");
  REQUIRE(m.size() == a->size() + b->size());
  REQUIRE(m.scalar_fields.size() == 2);
  REQUIRE(m.has_labels());
  const auto* id = m.find_scalar_field("Id");
  const auto* height = m.find_scalar_field("Height");
  REQUIRE(id != nullptr);
  REQUIRE(height != nullptr);
  for (size_t i = 0; i < m.size(); ++i) {
    const bool first = i < a->size();
    REQUIRE((first ? id->values[i] == static_cast<float>(i) : std::isnan(id->values[i])));
    REQUIRE((first ? std::isnan(height->values[i]) : height->values[i] == kStale));
    REQUIRE(m.point_labels[i] == (first ? "P" + std::to_string(i) : std::string()));
  }
  // The points without a value do not count in the range.
  CHECK(id->stats_valid);
  CHECK(id->min_val == 0.0f);
  CHECK(id->max_val == 299.0f);
  CHECK(height->min_val == kStale);
  CHECK(height->max_val == kStale);
}

TEST_CASE("BL-052: a merge led by a cloud without GPS time keeps the other's clock", "[bl052]") {
  cnori::PointCloud flight = full_cloud(100);
  flight.las_meta.global_encoding = 1;  // adjusted standard GPS time
  for (size_t i = 0; i < flight.size(); ++i) flight.gps_time[i] = 300'000'000.0 + static_cast<double>(i) * 0.5;
  const auto g = std::make_shared<cnori::PointCloud>(std::move(flight));
  const auto w = std::make_shared<cnori::PointCloud>(two_walls());
  const auto m = cnori::merge_clouds({w, g}, "m");
  REQUIRE(m.has_gps_time());
  CHECK((m.las_meta.global_encoding & 1u) == 1u);
  const auto view = cnori::resolve_scalar_view(m, "GpsTime", false);
  REQUIRE(view.valid());
  // float32 steps by 32 s at 3e8: without the shift, half-second samples collapse.
  CHECK(view.at(w->size() + 1) - view.at(w->size()) == 0.5f);
}
