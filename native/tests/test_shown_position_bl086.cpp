// BL-086: operations on two or more entities use the position the scene shows (the entity transform
// that is not baked yet), also at survey coordinates and with a rotation. The Node-API side of every
// operation is covered by tests/shown_position_bl086.test.ts.

#include "cnori/cloud_ops.hpp"
#include "cnori/comparison.hpp"
#include "cnori/registration.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <memory>

using Catch::Approx;

namespace {

constexpr std::array<double, 3> kUtm = {456700.0, 5428900.0, 300.0};

/// Rotate 90 degrees about Z, then translate (row-major, acts on local coordinates).
constexpr std::array<double, 16> kMoved = {0, -1, 0, 12.5, 1, 0, 0, -3.25, 0, 0, 1, 4, 0, 0, 0, 1};

/// An L-shaped, bumpy patch: no rotation maps it onto itself.
std::shared_ptr<const cnori::PointCloud> make_patch(const std::array<double, 3>& shift, int n = 40) {
  auto c = std::make_shared<cnori::PointCloud>();
  c->name = "patch";
  c->global_shift = shift;
  std::vector<std::array<float, 3>> pts;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      if (i > n / 3 && j > n / 2) continue;
      const float x = static_cast<float>(i) * 0.25f, y = static_cast<float>(j) * 0.25f;
      pts.push_back({x, y, 0.4f * std::sin(x) + 0.2f * std::cos(1.7f * y)});
    }
  }
  c->resize_xyz_uninitialized(pts.size());
  c->enable_normals_uninitialized(pts.size());
  for (size_t i = 0; i < pts.size(); ++i) {
    c->x[i] = pts[i][0];
    c->y[i] = pts[i][1];
    c->z[i] = pts[i][2];
    c->nx[i] = 1.0f;
    c->ny[i] = 0.0f;
    c->nz[i] = 0.0f;
  }
  c->recompute_bounds();
  c->freeze();
  return c;
}

} // namespace

TEST_CASE("BL-086: placed_as_shown puts the points where the scene shows them", "[bl086]") {
  for (const auto& shift : {std::array<double, 3>{0.0, 0.0, 0.0}, kUtm}) {
    const auto src = make_patch(shift);
    const auto placed = cnori::placed_as_shown(src, kMoved);
    REQUIRE(placed != src);
    REQUIRE(placed->size() == src->size());
    double worst = 0.0;
    for (size_t i = 0; i < src->size(); ++i) {
      // The scene draws transform * local + shift.
      const double ex = -static_cast<double>(src->y[i]) + 12.5 + shift[0];
      const double ey = static_cast<double>(src->x[i]) - 3.25 + shift[1];
      const double ez = static_cast<double>(src->z[i]) + 4.0 + shift[2];
      worst = std::max({worst, std::abs(placed->x[i] + placed->global_shift[0] - ex),
                        std::abs(placed->y[i] + placed->global_shift[1] - ey),
                        std::abs(placed->z[i] + placed->global_shift[2] - ez)});
    }
    CHECK(worst < 1e-4);
    CHECK(placed->nx[0] == Approx(0.0f).margin(1e-6));  // normals turn with the points
    CHECK(placed->ny[0] == Approx(1.0f));
    CHECK(src->x[0] == 0.0f);  // the committed version is untouched
    CHECK(src->nx[0] == 1.0f);
  }
}

TEST_CASE("BL-086: without an entity transform the version itself is used", "[bl086]") {
  const auto src = make_patch(kUtm);
  CHECK(cnori::placed_as_shown(src, std::nullopt) == src);
  CHECK(cnori::placed_as_shown(nullptr, kMoved) == nullptr);
  const std::array<double, 16> move = {1, 0, 0, 5, 0, 1, 0, 6, 0, 0, 1, 7, 0, 0, 0, 1};
  CHECK(cnori::shown_global_matrix(std::nullopt, kUtm, move) == move);
  const auto empty = std::make_shared<const cnori::PointCloud>();
  CHECK(cnori::placed_as_shown(empty, kMoved)->empty());
}

TEST_CASE("BL-124: a mesh is moved from where the scene shows it", "[bl086][bl124]") {
  cnori::TriangleMesh mesh;
  const float v[4][3] = {{10, 0, 5}, {12, 0, 5}, {10, 3, 5}, {10, 0, 9}};
  for (const auto& p : v) {
    mesh.vx.push_back(p[0]);
    mesh.vy.push_back(p[1]);
    mesh.vz.push_back(p[2]);
  }
  for (const uint32_t i : {0u, 2u, 1u, 0u, 1u, 3u, 1u, 2u, 3u, 2u, 0u, 3u}) mesh.indices.push_back(i);
  mesh.global_shift = kUtm;
  mesh.recompute_bounds();
  const std::array<double, 16> move = {0, 1, 0, 30, -1, 0, 0, 7, 0, 0, 1, -2, 0, 0, 0, 1};
  // Small translations around the origin, so the turn does not leave float range.
  const std::array<double, 16> near_origin = {1, 0, 0, 30, 0, 1, 0, 7, 0, 0, 1, -2, 0, 0, 0, 1};
  for (const auto& m : {near_origin, move}) {
    for (const cnori::EntityTransform& shown : {cnori::EntityTransform{kMoved}, cnori::EntityTransform{}}) {
      const cnori::TriangleMesh next = cnori::moved_mesh(mesh, shown, m);
      REQUIRE(next.vertex_count() == 4);
      const std::array<double, 16> e = shown.value_or(std::array<double, 16>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
      for (size_t i = 0; i < 4; ++i) {
        std::array<double, 3> g{};  // absolute = transform * local + shift, then the move
        for (size_t r = 0; r < 3; ++r) g[r] = e[r * 4] * v[i][0] + e[r * 4 + 1] * v[i][1] + e[r * 4 + 2] * v[i][2] + e[r * 4 + 3] + kUtm[r];
        const float* got[3] = {&next.vx[i], &next.vy[i], &next.vz[i]};
        for (size_t r = 0; r < 3; ++r) {
          const double want = m[r * 4] * g[0] + m[r * 4 + 1] * g[1] + m[r * 4 + 2] * g[2] + m[r * 4 + 3];
          CHECK(*got[r] + next.global_shift[r] == Approx(want).margin(1e-3).epsilon(0));
        }
      }
    }
  }
  CHECK(mesh.vx[0] == 10.0f);  // the source stays, for undo
}

TEST_CASE("BL-086: a cloud shown on top of its reference has zero distance to it", "[bl086]") {
  const auto ref = make_patch(kUtm);
  // `moved` holds data that only coincides with `ref` once the entity transform is applied.
  const std::array<double, 16> inverse = {0, 1, 0, 3.25, -1, 0, 0, 12.5, 0, 0, 1, -4, 0, 0, 0, 1};
  auto data = std::make_shared<cnori::PointCloud>(*ref);
  cnori::apply_transform_to_cloud(*data, inverse.data());
  const std::shared_ptr<const cnori::PointCloud> moved = data;

  cnori::PointCloud as_data = *moved;
  REQUIRE(cnori::compute_c2c_distance(*ref, as_data).ok);
  cnori::PointCloud as_shown = *cnori::placed_as_shown(moved, kMoved);
  const auto res = cnori::compute_c2c_distance(*ref, as_shown);
  REQUIRE(res.ok);
  CHECK(res.max_val < 1e-3);
  CHECK(as_data.find_scalar_field("C2C_Distance")->max_val > 1.0f);  // what the app reported before

  const auto merged = cnori::merge_clouds({ref, cnori::placed_as_shown(moved, kMoved)}, "m");
  CHECK(merged.size() == 2 * ref->size());
  CHECK(merged.global_bounds().max_x == Approx(ref->global_bounds().max_x).margin(1e-3));
  CHECK(merged.global_bounds().min_y == Approx(ref->global_bounds().min_y).margin(1e-3));
}
