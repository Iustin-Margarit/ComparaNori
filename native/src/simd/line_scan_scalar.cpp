#include "cnori/line_scan.hpp"
#include "cnori/system_info.hpp"

#include <cstring>

namespace cnori {

size_t count_newlines_scalar(const uint8_t* data, size_t len) noexcept {
  if (!data || len == 0) return 0;
  size_t count = 0;
  for (size_t i = 0; i < len; ++i) {
    count += (data[i] == '\n') ? 1u : 0u;
  }
  return count;
}

size_t count_newlines(const uint8_t* data, size_t len) noexcept {
#if defined(_M_X64) || defined(__x86_64__)
  static const bool use_avx2 = can_run_avx2_tus(get_system_info().isa);
  if (use_avx2) {
    return count_newlines_avx2(data, len);
  }
#endif
  return count_newlines_scalar(data, len);
}

size_t find_next_newline(const uint8_t* data, size_t len, size_t pos) noexcept {
  if (!data || pos >= len) return len;
  const void* found = std::memchr(data + pos, '\n', len - pos);
  if (!found) return len;
  return static_cast<size_t>(static_cast<const uint8_t*>(found) - data);
}

} // namespace cnori
