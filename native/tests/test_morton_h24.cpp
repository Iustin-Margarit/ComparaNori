// H-24: Morton encoding without microcoded PDEP. The AVX2 magic-bits kernel and the BMI2 PDEP
// kernel must equal the scalar reference bit for bit (tails, unaligned input, NaN / Inf,
// out-of-bounds, flat axes), and PDEP is chosen only where it is hardware.

#include <catch2/catch_test_macros.hpp>

#include "cnori/simd_kernels.hpp"
#include "cnori/system_info.hpp"

#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {

using Encoder = void (*)(const float*, const float*, const float*, size_t, const cnori::AABB3f&, uint64_t*) noexcept;

struct Soa {
  std::vector<float> x, y, z;
};

// Points mostly inside `b`, with some outside, on the faces, NaN and +-Inf.
Soa make_points(size_t n, const cnori::AABB3f& b, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> ux(b.min_x, b.max_x), uy(b.min_y, b.max_y), uz(b.min_z, b.max_z);
  std::uniform_int_distribution<int> pick(0, 39);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  Soa s;
  s.x.resize(n);
  s.y.resize(n);
  s.z.resize(n);
  for (size_t i = 0; i < n; ++i) {
    s.x[i] = ux(rng);
    s.y[i] = uy(rng);
    s.z[i] = uz(rng);
    switch (pick(rng)) {
      case 0: s.x[i] = nan; break;
      case 1: s.y[i] = inf; break;
      case 2: s.z[i] = -inf; break;
      case 3: s.x[i] = b.max_x; s.y[i] = b.min_y; break;
      case 4: s.y[i] = b.max_y + 1000.0f; break;
      case 5: s.z[i] = b.min_z - 1.0f; break;
      case 6: s.x[i] = -0.0f; break;
      default: break;
    }
  }
  return s;
}

cnori::AABB3f box(float x0, float y0, float z0, float x1, float y1, float z1) {
  cnori::AABB3f b{};
  b.min_x = x0; b.min_y = y0; b.min_z = z0;
  b.max_x = x1; b.max_y = y1; b.max_z = z1;
  b.valid = true;
  return b;
}

void check_parity(Encoder enc, const char* name) {
  const cnori::AABB3f boxes[] = {
      box(-3.0f, -2.0f, -1.0f, 5.0f, 7.0f, 2.5f),
      box(0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f),               // flat z: scale 0
      box(-1000.0f, 50.0f, -0.25f, 1000.0f, 50.0f, 0.25f),   // flat y
      box(1e-30f, 1e-30f, 1e-30f, 2e-30f, 2e-30f, 2e-30f),   // tiny extent: scale 0
      box(-4e6f, -3e6f, -1e3f, 4e6f, 3e6f, 2e3f),            // large local extent
  };
  const size_t sizes[] = {0, 1, 7, 8, 9, 13, 15, 16, 17, 31, 63, 64, 65, 100'003};
  uint32_t seed = 1;
  for (const auto& b : boxes) {
    for (const size_t n : sizes) {
      // +1 so every input starts one float past a 32-byte boundary (unaligned loads).
      Soa s = make_points(n + 1, b, seed++);
      std::vector<uint64_t> ref(n + 1, 0xDEADu), got(n + 1, 0xDEADu);
      cnori::morton3d_encode_scalar(s.x.data() + 1, s.y.data() + 1, s.z.data() + 1, n, b, ref.data());
      enc(s.x.data() + 1, s.y.data() + 1, s.z.data() + 1, n, b, got.data());
      size_t mismatches = 0;
      for (size_t i = 0; i < n; ++i) mismatches += got[i] != ref[i];
      INFO(name << " n=" << n << " box min_x=" << b.min_x);
      REQUIRE(mismatches == 0);
      REQUIRE(got[n] == 0xDEADu); // no write past the end
      for (size_t i = 0; i < n; ++i) REQUIRE((ref[i] >> 63) == 0u);
    }
  }
}

} // namespace

TEST_CASE("H-24: scalar Morton reference: interleave layout and NaN", "[h24][simd]") {
  const auto b = box(0.0f, 0.0f, 0.0f, 2097151.0f, 2097151.0f, 2097151.0f); // scale 1: value = cell
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float xs[] = {1.0f, 0.0f, 0.0f, 2097151.0f, nan, 5.0f};
  const float ys[] = {0.0f, 1.0f, 0.0f, 2097151.0f, 0.0f, 6.0f};
  const float zs[] = {0.0f, 0.0f, 1.0f, 2097151.0f, 0.0f, 7.0f};
  uint64_t c[6]{};
  cnori::morton3d_encode_scalar(xs, ys, zs, 6, b, c);
  CHECK(c[0] == 1u);
  CHECK(c[1] == 2u);
  CHECK(c[2] == 4u);
  CHECK(c[3] == 0x7FFFFFFFFFFFFFFFull);
  CHECK(c[4] == 0u); // NaN -> cell 0 (was an undefined float -> uint cast)
  // x=101b, y=110b, z=111b -> bit 3k = x_k, 3k+1 = y_k, 3k+2 = z_k
  CHECK(c[5] == 0b111'110'101ull);
}

#if defined(_M_X64) || defined(__x86_64__)
TEST_CASE("H-24: AVX2 magic-bits Morton kernel equals the scalar reference", "[h24][simd][parity]") {
  if (!cnori::can_run_avx2_tus(cnori::get_system_info().isa)) SKIP("no AVX2 + FMA3 + BMI1/2 on this CPU");
  check_parity(&cnori::morton3d_encode_avx2, "avx2 magic bits");
}

TEST_CASE("H-24: AVX2 + PDEP Morton kernel equals the scalar reference", "[h24][simd][parity]") {
  const auto& isa = cnori::get_system_info().isa;
  if (!cnori::can_run_avx2_tus(isa)) SKIP("no AVX2 + FMA3 + BMI1/2 on this CPU");
  check_parity(&cnori::morton3d_encode_avx2_bmi2, "avx2 pdep");
}
#endif

TEST_CASE("H-24: dispatched Morton encode equals the scalar reference", "[h24][simd][parity]") {
  check_parity(&cnori::morton3d_encode, "dispatch");
}

TEST_CASE("H-24: PDEP only where it is hardware", "[h24][cpuid]") {
  using cnori::pdep_is_fast;
  CHECK(pdep_is_fast("GenuineIntel", 6));
  CHECK_FALSE(pdep_is_fast("AuthenticAMD", 0x15)); // Excavator
  CHECK_FALSE(pdep_is_fast("AuthenticAMD", 0x17)); // Zen 1 / Zen+ / Zen 2
  CHECK_FALSE(pdep_is_fast("HygonGenuine", 0x18)); // Dhyana (Zen 1)
  CHECK(pdep_is_fast("AuthenticAMD", 0x19));       // Zen 3 / Zen 4
  CHECK(pdep_is_fast("AuthenticAMD", 0x1A));       // Zen 5
  CHECK(pdep_is_fast("CentaurHauls", 7));

  cnori::IsaFlags isa{};
  CHECK(cnori::select_morton_kernel(isa) == cnori::MortonKernel::Scalar);
  isa.sse42 = true;
  CHECK(cnori::select_morton_kernel(isa) == cnori::MortonKernel::Scalar);
#if defined(_M_X64) || defined(__x86_64__)
  // H-24 review: the AVX2 TUs may contain compiler-emitted FMA3 / BMI1 / BMI2 instructions, so
  // AVX2 alone (a masked-CPUID VM) must not enter them.
  isa.avx = isa.avx2 = true;
  CHECK(cnori::select_morton_kernel(isa) == cnori::MortonKernel::Scalar);
  isa.fma3 = true;
  CHECK(cnori::select_morton_kernel(isa) == cnori::MortonKernel::Scalar);
  isa.bmi2 = true;
  CHECK(cnori::select_morton_kernel(isa) == cnori::MortonKernel::Scalar);  // no BMI1
  isa.fast_pdep = true;
  CHECK(cnori::select_morton_kernel(isa) == cnori::MortonKernel::Scalar);  // PDEP needs the TU too
  isa.fast_pdep = false;
  isa.bmi1 = true;  // Zen 2: everything present, PDEP microcoded
  CHECK(cnori::select_morton_kernel(isa) == cnori::MortonKernel::Avx2MagicBits);
  isa.fast_pdep = true;
  CHECK(cnori::select_morton_kernel(isa) == cnori::MortonKernel::Avx2Pdep);
  cnori::IsaFlags no_fma = isa;
  no_fma.fma3 = false;
  CHECK_FALSE(cnori::can_run_avx2_tus(no_fma));
  CHECK(cnori::select_morton_kernel(no_fma) == cnori::MortonKernel::Scalar);

  // This machine: the probe is consistent with the rule.
  const auto& sys = cnori::get_system_info();
  INFO("vendor " << sys.cpu_vendor << " family 0x" << std::hex << sys.cpu_family);
  CHECK(!sys.cpu_vendor.empty());
  CHECK(sys.isa.fast_pdep == (sys.isa.bmi2 && pdep_is_fast(sys.cpu_vendor, sys.cpu_family)));
  CHECK(cnori::active_morton_kernel() == cnori::select_morton_kernel(sys.isa));
#endif
}
