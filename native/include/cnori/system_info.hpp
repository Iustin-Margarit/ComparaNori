#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace cnori {

enum class SimdLevel : uint32_t {
  Scalar = 0,
  SSE42  = 1,
  AVX2   = 2,
  AVX512 = 3,
  NEON   = 4,
};

struct IsaFlags {
  bool sse2    = false;
  bool sse42   = false;
  bool avx     = false;
  bool avx2    = false;
  bool fma3    = false;
  bool bmi1    = false;
  bool bmi2    = false;
  /// H-24: PDEP/PEXT run at full speed. False where BMI2 is microcoded (AMD before Zen 3,
  /// i.e. family < 19h, and Hygon), where one 21-bit PDEP costs hundreds of cycles.
  bool fast_pdep = false;
  bool avx512f = false;
  bool neon    = false;
};

struct SystemInfo {
  std::string cpu_brand;
  /// CPUID leaf 0 vendor string ("GenuineIntel", "AuthenticAMD", "HygonGenuine", ...).
  std::string cpu_vendor;
  /// Display family (base family + extended family when the base is 0xF).
  uint32_t cpu_family = 0;
  uint32_t logical_cores = 1;
  uint64_t total_ram_bytes = 0;
  SimdLevel simd_level = SimdLevel::Scalar;
  IsaFlags isa;
};

const char* simd_level_to_string(SimdLevel level) noexcept;

/// H-24 review: the *_avx2.cpp TUs are compiled with /arch:AVX2 (MSVC may then emit FMA3 and
/// BMI1/BMI2 instructions anywhere in the TU) or -mavx2 -mfma -mbmi2. Dispatch into them only when
/// the CPU has every one of those, not just AVX2 (masked-CPUID VMs can expose AVX2 without BMI2).
inline bool can_run_avx2_tus(const IsaFlags& isa) noexcept {
  return isa.avx2 && isa.fma3 && isa.bmi1 && isa.bmi2;
}

/// H-24: whether BMI2 PDEP/PEXT are hardware (fast) on a CPU with BMI2. AMD Excavator (15h),
/// Zen 1/Zen+/Zen 2 (17h) and Hygon Dhyana (18h) implement them in microcode with a latency that
/// grows with the mask's popcount; Zen 3 (19h) and later, and every Intel BMI2 CPU, do not.
bool pdep_is_fast(std::string_view vendor, uint32_t family) noexcept;

/// Cached runtime hardware and CPUID/OSXSAVE feature probe (safe on all x86-64/ARM64 CPUs).
const SystemInfo& get_system_info() noexcept;

} // namespace cnori
