#include "cnori/simd_probe.hpp"
#include "cnori/system_info.hpp"

namespace cnori {

MinMaxResult compute_minmax_f32(const float* data, size_t count) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
  static const bool use_avx2 = can_run_avx2_tus(get_system_info().isa);
  if (use_avx2) {
    return compute_minmax_f32_avx2(data, count);
  }
#endif
  return compute_minmax_f32_scalar(data, count);
}

} // namespace cnori
