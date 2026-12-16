#include <catch2/catch_test_macros.hpp>
#include "cnori/system_info.hpp"

TEST_CASE("CPUID system info probe returns valid hardware data", "[core][cpuid]") {
  const cnori::SystemInfo& info = cnori::get_system_info();

  REQUIRE(!info.cpu_brand.empty());
  REQUIRE(info.logical_cores >= 1);
  REQUIRE(info.total_ram_bytes > 0);

#if defined(_M_X64) || defined(__x86_64__)
  // Every x86-64 CPU supports SSE2
  REQUIRE(info.isa.sse2 == true);
#endif

  REQUIRE(cnori::simd_level_to_string(info.simd_level) != nullptr);
}
