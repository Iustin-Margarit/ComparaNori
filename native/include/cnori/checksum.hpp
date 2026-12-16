#pragma once

// H-27: integrity checksums for the `.cnori` v2 store (ADR-0003 §2).

#include <cstddef>
#include <cstdint>

namespace cnori {

/// CRC-32C (Castagnoli, reflected polynomial 0x82F63B78), the checksum E57 and iSCSI use.
/// Chainable: `crc32c(b, nb, crc32c(a, na))` equals the CRC of `a` followed by `b`; start with 0.
/// Portable slicing-by-8 (no SSE4.2 instruction), so it needs no ISA dispatch.
uint32_t crc32c(const void* data, size_t len, uint32_t crc = 0) noexcept;

/// Bit-at-a-time reference implementation (tests compare the fast path against it).
uint32_t crc32c_reference(const void* data, size_t len, uint32_t crc = 0) noexcept;

} // namespace cnori
