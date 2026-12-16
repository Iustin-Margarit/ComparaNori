#pragma once

#include <cstddef>
#include <cstdint>

namespace cnori {

/// Counts '\n' bytes in [data, data + len) using portable scalar code.
size_t count_newlines_scalar(const uint8_t* data, size_t len) noexcept;

#if defined(_M_X64) || defined(__x86_64__)
/// Counts '\n' bytes in [data, data + len) using AVX2 32-byte SIMD comparisons.
size_t count_newlines_avx2(const uint8_t* data, size_t len) noexcept;
#endif

/// Runtime-dispatched optimal newline counter.
size_t count_newlines(const uint8_t* data, size_t len) noexcept;

/// Finds offset of next '\n' starting at `pos` (returns `len` if not found).
size_t find_next_newline(const uint8_t* data, size_t len, size_t pos) noexcept;

} // namespace cnori
