#pragma once
// H-13: strict number parsing and overflow-checked size arithmetic for file parsers.
// Untrusted headers must never reach an allocation or an offset unchecked (AGENTS §2a #9).

#include <fast_float/fast_float.h>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <system_error>

namespace cnori {

/// Strict decimal uint64: digits only (optional leading '+'); "-1", overflow, junk and empty fail.
inline bool parse_u64(const std::string& t, uint64_t& out) noexcept {
  size_t i = (!t.empty() && t[0] == '+') ? 1 : 0;
  if (i >= t.size()) return false;
  uint64_t v = 0;
  for (; i < t.size(); ++i) {
    const char ch = t[i];
    if (ch < '0' || ch > '9') return false;
    const uint64_t d = static_cast<uint64_t>(ch - '0');
    if (v > (UINT64_MAX - d) / 10) return false;
    v = v * 10 + d;
  }
  out = v;
  return true;
}

/// Strict decimal int64 (optional sign); overflow, junk and empty fail.
inline bool parse_i64(const std::string& t, int64_t& out) noexcept {
  if (t.empty()) return false;
  const bool neg = t[0] == '-';
  uint64_t mag = 0;
  if (!parse_u64(neg ? t.substr(1) : t, mag)) return false;
  if (neg) {
    if (mag > static_cast<uint64_t>(INT64_MAX) + 1u) return false;
    out = mag == static_cast<uint64_t>(INT64_MAX) + 1u ? INT64_MIN : -static_cast<int64_t>(mag);
  } else {
    if (mag > static_cast<uint64_t>(INT64_MAX)) return false;
    out = static_cast<int64_t>(mag);
  }
  return true;
}

/// Strict finite double (whole token must parse; no NaN / Inf / overflow).
inline bool parse_f64(const std::string& t, double& out) noexcept {
  // fast_float: locale-independent (strtod would read "1.5" as 1 under a comma-decimal locale).
  if (t.empty()) return false;
  const char* b = t.data();
  const char* e = b + t.size();
  if (*b == '+') ++b;
  double v = 0.0;
  const auto r = fast_float::from_chars(b, e, v);
  if (r.ec != std::errc{} || r.ptr != e) return false;
  if (!(v == v) || v > std::numeric_limits<double>::max() || v < -std::numeric_limits<double>::max()) return false;
  out = v;
  return true;
}

/// a * b without wrap-around; false on overflow.
inline bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a != 0 && b > UINT64_MAX / a) return false;
  out = a * b;
  return true;
}

/// a + b without wrap-around; false on overflow.
inline bool checked_add(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (b > UINT64_MAX - a) return false;
  out = a + b;
  return true;
}

/// True when [offset, offset + len) lies inside a buffer of `size` bytes (overflow-safe).
inline bool range_ok(uint64_t offset, uint64_t len, uint64_t size) noexcept {
  return offset <= size && len <= size - offset;
}

}  // namespace cnori
