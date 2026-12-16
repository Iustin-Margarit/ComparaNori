#include <catch2/catch_test_macros.hpp>
#include "cnori/simd_probe.hpp"
#include "cnori/system_info.hpp"

#include <cmath>
#include <limits>
#include <random>
#include <vector>

TEST_CASE("compute_minmax_f32 handles edge cases cleanly", "[simd][minmax]") {
  SECTION("empty and null input") {
    const auto r_null = cnori::compute_minmax_f32(nullptr, 0);
    REQUIRE_FALSE(r_null.valid);

    float dummy = 1.0f;
    const auto r_zero = cnori::compute_minmax_f32(&dummy, 0);
    REQUIRE_FALSE(r_zero.valid);
  }

  SECTION("single element") {
    const float v = -42.5f;
    const auto r = cnori::compute_minmax_f32(&v, 1);
    REQUIRE(r.valid);
    REQUIRE(r.min_val == -42.5f);
    REQUIRE(r.max_val == -42.5f);
  }

  SECTION("all NaNs returns invalid") {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> buf(37, qnan);
    const auto r_scalar = cnori::compute_minmax_f32_scalar(buf.data(), buf.size());
    REQUIRE_FALSE(r_scalar.valid);

    const auto r_disp = cnori::compute_minmax_f32(buf.data(), buf.size());
    REQUIRE_FALSE(r_disp.valid);
  }

  SECTION("mixed NaNs and infinities match scalar exactly") {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    std::vector<float> buf = {qnan, 3.5f, qnan, -10.0f, 42.0f, qnan, 1.0f, 2.0f, 3.0f, 4.0f, qnan};

    const auto r_scalar = cnori::compute_minmax_f32_scalar(buf.data(), buf.size());
    const auto r_disp = cnori::compute_minmax_f32(buf.data(), buf.size());
    REQUIRE(r_scalar.valid);
    REQUIRE(r_disp.valid);
    REQUIRE(r_disp.min_val == r_scalar.min_val);
    REQUIRE(r_disp.max_val == r_scalar.max_val);

    buf.push_back(pinf);
    const auto r_pinf_s = cnori::compute_minmax_f32_scalar(buf.data(), buf.size());
    const auto r_pinf_d = cnori::compute_minmax_f32(buf.data(), buf.size());
    REQUIRE(r_pinf_d.valid);
    REQUIRE(r_pinf_d.min_val == r_pinf_s.min_val);
    REQUIRE(std::isinf(r_pinf_d.max_val));
    REQUIRE(r_pinf_d.max_val > 0.0f);

    buf.push_back(ninf);
    const auto r_ninf_d = cnori::compute_minmax_f32(buf.data(), buf.size());
    REQUIRE(r_ninf_d.valid);
    REQUIRE(std::isinf(r_ninf_d.min_val));
    REQUIRE(r_ninf_d.min_val < 0.0f);
  }
}

TEST_CASE("SIMD AVX2 vs Scalar parity across unaligned tail sizes and large arrays", "[simd][parity]") {
  const std::vector<size_t> sizes = {0, 1, 2, 7, 8, 9, 13, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1023, 100003};
  std::mt19937 rng(1337);
  std::uniform_real_distribution<float> dist(-1e6f, 1e6f);

  for (size_t n : sizes) {
    std::vector<float> data(n);
    for (size_t i = 0; i < n; ++i) {
      data[i] = dist(rng);
    }
    // Inject a NaN in middle when n >= 5
    if (n >= 5) {
      data[n / 2] = std::numeric_limits<float>::quiet_NaN();
    }

    const auto ref = cnori::compute_minmax_f32_scalar(data.data(), data.size());
    const auto got = cnori::compute_minmax_f32(data.data(), data.size());

    REQUIRE(got.valid == ref.valid);
    if (ref.valid) {
      REQUIRE(got.min_val == ref.min_val);
      REQUIRE(got.max_val == ref.max_val);
    }
  }
}

TEST_CASE("generate_test_spiral_points fills bounded finite coordinates", "[simd][spiral]") {
  constexpr size_t kPts = 1024;
  std::vector<float> buf(kPts * 6, 0.0f);
  cnori::generate_test_spiral_points(buf.data(), kPts);

  const auto r = cnori::compute_minmax_f32(buf.data(), buf.size());
  REQUIRE(r.valid);
  REQUIRE(std::isfinite(r.min_val));
  REQUIRE(std::isfinite(r.max_val));
  REQUIRE(r.min_val >= -2.0f);
  REQUIRE(r.max_val <= 2.0f);
}
