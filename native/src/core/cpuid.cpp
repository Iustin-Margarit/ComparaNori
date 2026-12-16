#include "cnori/system_info.hpp"

#include <array>
#include <cstring>
#include <thread>

#if defined(_WIN32)
  #include <windows.h>
  #include <intrin.h>
#elif defined(__linux__) || defined(__APPLE__)
  #include <unistd.h>
  #if defined(__x86_64__) || defined(__i386__)
    #include <cpuid.h>
  #endif
#endif

namespace cnori {

namespace {

uint64_t detect_total_ram_bytes() noexcept {
#if defined(_WIN32)
  MEMORYSTATUSEX statex{};
  statex.dwLength = sizeof(statex);
  if (GlobalMemoryStatusEx(&statex)) {
    return static_cast<uint64_t>(statex.ullTotalPhys);
  }
  return 0;
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long page_size = sysconf(_SC_PAGESIZE);
  if (pages > 0 && page_size > 0) {
    return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
  }
  return 0;
#else
  return 0;
#endif
}

#if defined(_M_X64) || defined(__x86_64__)

void cpuid_query(int leaf, int subleaf, std::array<int, 4>& regs) noexcept {
#if defined(_MSC_VER)
  __cpuidex(regs.data(), leaf, subleaf);
#else
  unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  __cpuid_count(static_cast<unsigned int>(leaf), static_cast<unsigned int>(subleaf), eax, ebx, ecx, edx);
  regs[0] = static_cast<int>(eax);
  regs[1] = static_cast<int>(ebx);
  regs[2] = static_cast<int>(ecx);
  regs[3] = static_cast<int>(edx);
#endif
}

uint64_t read_xcr0() noexcept {
#if defined(_MSC_VER)
  return _xgetbv(0);
#else
  unsigned int eax = 0, edx = 0;
  __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
  return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}

std::string trim_spaces(std::string s) {
  const auto first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const auto last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

SystemInfo probe_hardware() {
  SystemInfo info{};
  info.logical_cores = std::thread::hardware_concurrency();
  if (info.logical_cores == 0) info.logical_cores = 1;
  info.total_ram_bytes = detect_total_ram_bytes();

  std::array<int, 4> regs{};
  cpuid_query(0, 0, regs);
  const int max_leaf = regs[0];
  {
    char vendor[13]{};
    std::memcpy(vendor + 0, &regs[1], 4); // EBX
    std::memcpy(vendor + 4, &regs[3], 4); // EDX
    std::memcpy(vendor + 8, &regs[2], 4); // ECX
    info.cpu_vendor = vendor;
  }

  // Brand string via extended leaves 0x80000002..0x80000004
  cpuid_query(static_cast<int>(0x80000000u), 0, regs);
  const unsigned int max_ext_leaf = static_cast<unsigned int>(regs[0]);
  if (max_ext_leaf >= 0x80000004u) {
    char brand[49]{};
    for (unsigned int i = 0; i < 3; ++i) {
      cpuid_query(static_cast<int>(0x80000002u + i), 0, regs);
      std::memcpy(brand + i * 16, regs.data(), 16);
    }
    brand[48] = '\0';
    info.cpu_brand = trim_spaces(std::string(brand));
  } else {
    info.cpu_brand = "Unknown x86-64 CPU";
  }

  bool osxsave = false;
  if (max_leaf >= 1) {
    cpuid_query(1, 0, regs);
    const unsigned int eax1 = static_cast<unsigned int>(regs[0]);
    const unsigned int base_family = (eax1 >> 8) & 0xFu;
    info.cpu_family = base_family == 0xFu ? base_family + ((eax1 >> 20) & 0xFFu) : base_family;
    const unsigned int ecx = static_cast<unsigned int>(regs[2]);
    const unsigned int edx = static_cast<unsigned int>(regs[3]);
    info.isa.sse2  = (edx & (1u << 26)) != 0;
    info.isa.sse42 = (ecx & (1u << 20)) != 0;
    osxsave        = (ecx & (1u << 27)) != 0;
    const bool cpu_avx  = (ecx & (1u << 28)) != 0;
    const bool cpu_fma3 = (ecx & (1u << 12)) != 0;

    // Verify OS actually saves XMM + YMM state (bits 1 and 2 of XCR0)
    bool os_avx = false;
    bool os_avx512 = false;
    if (osxsave) {
      const uint64_t xcr0 = read_xcr0();
      os_avx    = (xcr0 & 0x06u) == 0x06u;
      os_avx512 = (xcr0 & 0xE6u) == 0xE6u;
    }

    info.isa.avx  = cpu_avx && os_avx;
    info.isa.fma3 = cpu_fma3 && os_avx;

    if (max_leaf >= 7) {
      cpuid_query(7, 0, regs);
      const unsigned int ebx7 = static_cast<unsigned int>(regs[1]);
      info.isa.avx2    = ((ebx7 & (1u << 5)) != 0) && os_avx;
      info.isa.bmi1    = (ebx7 & (1u << 3)) != 0;
      info.isa.bmi2    = (ebx7 & (1u << 8)) != 0;
      info.isa.fast_pdep = info.isa.bmi2 && pdep_is_fast(info.cpu_vendor, info.cpu_family);
      info.isa.avx512f = ((ebx7 & (1u << 16)) != 0) && os_avx512;
    }
  }

  if (info.isa.avx512f) {
    info.simd_level = SimdLevel::AVX512;
  } else if (info.isa.avx2) {
    info.simd_level = SimdLevel::AVX2;
  } else if (info.isa.sse42) {
    info.simd_level = SimdLevel::SSE42;
  } else {
    info.simd_level = SimdLevel::Scalar;
  }

  return info;
}

#elif defined(__aarch64__) || defined(_M_ARM64)

SystemInfo probe_hardware() {
  SystemInfo info{};
  info.cpu_brand = "ARM64 Processor";
  info.logical_cores = std::thread::hardware_concurrency();
  if (info.logical_cores == 0) info.logical_cores = 1;
  info.total_ram_bytes = detect_total_ram_bytes();
  info.isa.neon = true;
  info.simd_level = SimdLevel::NEON;
  return info;
}

#else

SystemInfo probe_hardware() {
  SystemInfo info{};
  info.cpu_brand = "Generic CPU";
  info.logical_cores = std::thread::hardware_concurrency();
  if (info.logical_cores == 0) info.logical_cores = 1;
  info.total_ram_bytes = detect_total_ram_bytes();
  info.simd_level = SimdLevel::Scalar;
  return info;
}

#endif

} // namespace

const char* simd_level_to_string(SimdLevel level) noexcept {
  switch (level) {
    case SimdLevel::Scalar: return "Scalar (SSE2 baseline)";
    case SimdLevel::SSE42:  return "SSE4.2";
    case SimdLevel::AVX2:   return "AVX2 + FMA3";
    case SimdLevel::AVX512: return "AVX-512";
    case SimdLevel::NEON:   return "ARM NEON";
    default:                return "Unknown";
  }
}

bool pdep_is_fast(std::string_view vendor, uint32_t family) noexcept {
  const bool amd_like = vendor == "AuthenticAMD" || vendor == "HygonGenuine";
  return !amd_like || family >= 0x19u;
}

const SystemInfo& get_system_info() noexcept {
  static const SystemInfo cached = probe_hardware();
  return cached;
}

} // namespace cnori
