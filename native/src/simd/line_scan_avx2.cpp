#include "cnori/line_scan.hpp"

#include <immintrin.h>

#if defined(_MSC_VER)
  #include <intrin.h>
#endif

namespace cnori {

namespace {

inline uint32_t popcnt32(uint32_t x) noexcept {
#if defined(_MSC_VER)
  return static_cast<uint32_t>(__popcnt(x));
#else
  return static_cast<uint32_t>(__builtin_popcount(x));
#endif
}

} // namespace

size_t count_newlines_avx2(const uint8_t* data, size_t len) noexcept {
  if (!data || len == 0) return 0;

  const __m256i nl = _mm256_set1_epi8('\n');
  size_t count = 0;
  size_t i = 0;

  for (; i + 128 <= len; i += 128) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 32));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 64));
    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 96));

    const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, nl)));
    const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, nl)));
    const uint32_t m2 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v2, nl)));
    const uint32_t m3 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v3, nl)));

    count += static_cast<size_t>(popcnt32(m0) + popcnt32(m1) + popcnt32(m2) + popcnt32(m3));
  }

  for (; i + 32 <= len; i += 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
    const uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, nl)));
    count += static_cast<size_t>(popcnt32(m));
  }

  for (; i < len; ++i) {
    count += (data[i] == '\n') ? 1u : 0u;
  }
  return count;
}

} // namespace cnori
