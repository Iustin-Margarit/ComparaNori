#include "cnori/sensor_pose.hpp"
#include "cnori/checked_parse.hpp"
#include "cnori/file_io.hpp"
#include "cnori/io.hpp"
#include "cnori/platform.hpp"
#include "cnori/point_batch_reader.hpp"
#include "batch_reader_impl.hpp"
#include "scalar_columns.hpp"

#include <fast_float/fast_float.h>

#include <algorithm>
#include <bit>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace cnori {

namespace {

// =============================================================================
// Shared Helpers (Quaternion <-> 4x4 Matrix, Castagnoli CRC-32C, Minimal XML DOM)
// =============================================================================

void quat_trans_to_mat4(
    double qw, double qx, double qy, double qz,
    double tx, double ty, double tz,
    std::array<double, 16>& m) noexcept {
  const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
  if (n > 1e-12) {
    qw /= n; qx /= n; qy /= n; qz /= n;
  } else {
    qw = 1.0; qx = qy = qz = 0.0;
  }
  const double xx = qx * qx, yy = qy * qy, zz = qz * qz;
  const double xy = qx * qy, xz = qx * qz, yz = qy * qz;
  const double wx = qw * qx, wy = qw * qy, wz = qw * qz;
  m = {
      1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),       tx,
      2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),       ty,
      2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy), tz,
      0.0,                   0.0,                   0.0,                   1.0};
}

void mat4_to_quat_trans(
    const std::array<double, 16>& m,
    double& qw, double& qx, double& qy, double& qz,
    double& tx, double& ty, double& tz) noexcept {
  tx = m[3];
  ty = m[7];
  tz = m[11];
  const double trace = m[0] + m[5] + m[10];
  if (trace > 0.0) {
    const double s = std::sqrt(trace + 1.0) * 2.0;
    qw = 0.25 * s;
    qx = (m[9] - m[6]) / s;
    qy = (m[2] - m[8]) / s;
    qz = (m[4] - m[1]) / s;
  } else if (m[0] > m[5] && m[0] > m[10]) {
    const double s = std::sqrt(1.0 + m[0] - m[5] - m[10]) * 2.0;
    qw = (m[9] - m[6]) / s;
    qx = 0.25 * s;
    qy = (m[1] + m[4]) / s;
    qz = (m[2] + m[8]) / s;
  } else if (m[5] > m[10]) {
    const double s = std::sqrt(1.0 + m[5] - m[0] - m[10]) * 2.0;
    qw = (m[2] - m[8]) / s;
    qx = (m[1] + m[4]) / s;
    qy = 0.25 * s;
    qz = (m[6] + m[9]) / s;
  } else {
    const double s = std::sqrt(1.0 + m[10] - m[0] - m[5]) * 2.0;
    qw = (m[4] - m[1]) / s;
    qx = (m[2] + m[8]) / s;
    qy = (m[6] + m[9]) / s;
    qz = 0.25 * s;
  }
  const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
  if (n > 1e-12) {
    qw /= n; qx /= n; qy /= n; qz /= n;
  } else {
    qw = 1.0; qx = qy = qz = 0.0;
  }
}

uint32_t crc32c_e57(const uint8_t* data, size_t len) noexcept {
  static const std::array<uint32_t, 256> kTable = []() {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int b = 0; b < 8; ++b) {
        c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc = kTable[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
  }
  return crc ^ 0xFFFFFFFFu;
}

std::string xml_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '&': out += "&amp;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '"': out += "&quot;"; break;
      default: out.push_back(c); break;
    }
  }
  return out;
}

std::string trim_ws(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

std::string strip_ns(const std::string& tag) {
  const size_t pos = tag.find(':');
  return (pos == std::string::npos) ? tag : tag.substr(pos + 1);
}

struct XmlNode {
  std::string tag;
  std::unordered_map<std::string, std::string> attrs;
  std::string text;
  std::vector<XmlNode> children;

  const XmlNode* find(const std::string& name) const noexcept {
    for (const auto& c : children) {
      if (c.tag == name || strip_ns(c.tag) == name) return &c;
    }
    return nullptr;
  }

  std::string attr(const std::string& k, const std::string& def = "") const {
    auto it = attrs.find(k);
    return (it != attrs.end()) ? it->second : def;
  }

  double text_double(double def = 0.0) const noexcept {
    const std::string t = trim_ws(text);
    if (t.empty()) return def;
    double v = def;
    auto res = fast_float::from_chars(t.data(), t.data() + t.size(), v);
    return (res.ec == std::errc()) ? v : def;
  }

  int64_t text_i64(int64_t def = 0) const noexcept {
    const std::string t = trim_ws(text);
    if (t.empty()) return def;
    int64_t v = def;
    return parse_i64(t, v) ? v : def;
  }
};

class XmlParser {
public:
  explicit XmlParser(const std::string& src) : s_(src) {}

  bool parse(XmlNode& root) {
    skip_misc();
    if (pos_ >= s_.size() || s_[pos_] != '<') return false;
    return parse_element(root);
  }

private:
  static constexpr size_t kMaxXmlDepth = 128;
  const std::string& s_;
  size_t pos_ = 0;
  size_t depth_ = 0;

  void skip_ws() {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
  }

  void skip_misc() {
    for (;;) {
      skip_ws();
      if (pos_ + 1 < s_.size() && s_[pos_] == '<' && s_[pos_ + 1] == '?') {
        const size_t end = s_.find("?>", pos_ + 2);
        pos_ = (end == std::string::npos) ? s_.size() : (end + 2);
      } else if (pos_ + 3 < s_.size() && s_.compare(pos_, 4, "<!--") == 0) {
        const size_t end = s_.find("-->", pos_ + 4);
        pos_ = (end == std::string::npos) ? s_.size() : (end + 3);
      } else {
        break;
      }
    }
  }

  std::string read_name() {
    const size_t start = pos_;
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == ':' || c == '.') {
        ++pos_;
      } else {
        break;
      }
    }
    return s_.substr(start, pos_ - start);
  }

  bool parse_element(XmlNode& node) {
    // H-13: the parser recurses per element; a deeply nested document would overflow the stack.
    if (depth_ >= kMaxXmlDepth) return false;
    struct DepthGuard {
      size_t& d;
      explicit DepthGuard(size_t& v) : d(v) { ++d; }
      ~DepthGuard() { --d; }
    } guard(depth_);
    if (pos_ >= s_.size() || s_[pos_] != '<') return false;
    ++pos_;
    node.tag = read_name();
    if (node.tag.empty()) return false;

    for (;;) {
      skip_ws();
      if (pos_ >= s_.size()) return false;
      if (s_[pos_] == '/' && pos_ + 1 < s_.size() && s_[pos_ + 1] == '>') {
        pos_ += 2;
        return true;
      }
      if (s_[pos_] == '>') {
        ++pos_;
        break;
      }
      std::string k = read_name();
      skip_ws();
      if (pos_ < s_.size() && s_[pos_] == '=') {
        ++pos_;
        skip_ws();
        if (pos_ < s_.size() && (s_[pos_] == '"' || s_[pos_] == '\'')) {
          const char q = s_[pos_++];
          const size_t vs = pos_;
          while (pos_ < s_.size() && s_[pos_] != q) ++pos_;
          node.attrs[k] = s_.substr(vs, pos_ - vs);
          if (pos_ < s_.size()) ++pos_;
        }
      } else if (k.empty()) {
        ++pos_;
      }
    }

    for (;;) {
      const size_t text_start = pos_;
      while (pos_ < s_.size() && s_[pos_] != '<') ++pos_;
      if (pos_ > text_start) {
        node.text.append(s_, text_start, pos_ - text_start);
      }
      if (pos_ >= s_.size()) return false;

      if (pos_ + 1 < s_.size() && s_[pos_ + 1] == '/') {
        pos_ += 2;
        (void)read_name();
        const size_t gt = s_.find('>', pos_);
        pos_ = (gt == std::string::npos) ? s_.size() : (gt + 1);
        return true;
      }
      if (pos_ + 3 < s_.size() && s_.compare(pos_, 4, "<!--") == 0) {
        const size_t end = s_.find("-->", pos_ + 4);
        pos_ = (end == std::string::npos) ? s_.size() : (end + 3);
        continue;
      }
      if (pos_ + 8 < s_.size() && s_.compare(pos_, 9, "<![CDATA[") == 0) {
        const size_t cs = pos_ + 9;
        const size_t ce = s_.find("]]>", cs);
        if (ce == std::string::npos) {
          pos_ = s_.size();
          return false;
        }
        node.text.append(s_, cs, ce - cs);
        pos_ = ce + 3;
        continue;
      }
      XmlNode child;
      if (!parse_element(child)) return false;
      node.children.push_back(std::move(child));
    }
  }
};

// =============================================================================
// ASTM E2807 E57 Paged Stream Reader & Writer (1024-byte pages, CRC-32C)
// =============================================================================

constexpr uint64_t kE57PageSize = 1024;
constexpr uint64_t kE57PayloadSize = 1020;

class E57PagedReader {
public:
  E57PagedReader(const uint8_t* data, size_t size, uint64_t page_size)
      : data_(data), size_(size), page_size_(page_size), payload_size_(page_size - 4) {}

  bool verify_all_crcs() const noexcept {
    if (page_size_ < 8 || (size_ % page_size_) != 0) return false;
    const size_t pages = size_ / static_cast<size_t>(page_size_);
    for (size_t p = 0; p < pages; ++p) {
      const uint8_t* page = data_ + p * static_cast<size_t>(page_size_);
      const uint32_t calc = crc32c_e57(page, static_cast<size_t>(payload_size_));
      const uint8_t* c = page + payload_size_;
      const uint32_t stored_be =
          (static_cast<uint32_t>(c[0]) << 24) |
          (static_cast<uint32_t>(c[1]) << 16) |
          (static_cast<uint32_t>(c[2]) << 8) |
          static_cast<uint32_t>(c[3]);
      if (calc != stored_be) return false;
    }
    return true;
  }

  uint64_t phys_to_logical(uint64_t phys) const noexcept {
    return (phys / page_size_) * payload_size_ + (phys % page_size_);
  }

  bool read_logical(uint64_t logical_offset, uint8_t* dst, size_t len) const noexcept {
    // A logical offset is never past the physical size; this also keeps the arithmetic below
    // from wrapping on a corrupt 64-bit offset (H-13).
    if (logical_offset > size_ || len > size_) return false;
    size_t done = 0;
    while (done < len) {
      const uint64_t cur = logical_offset + done;
      const uint64_t page_idx = cur / payload_size_;
      const uint64_t in_page = cur % payload_size_;
      const uint64_t phys = page_idx * page_size_ + in_page;
      const size_t avail = static_cast<size_t>(payload_size_ - in_page);
      const size_t take = std::min(len - done, avail);
      if (phys + take > size_) return false;
      std::memcpy(dst + done, data_ + phys, take);
      done += take;
    }
    return true;
  }

private:
  const uint8_t* data_;
  size_t size_;
  uint64_t page_size_;
  uint64_t payload_size_;
};

class E57PagedWriter {
public:
  uint64_t logical_pos() const noexcept { return logical_.size(); }

  uint64_t current_physical_offset() const noexcept {
    const uint64_t l = logical_.size();
    return (l / kE57PayloadSize) * kE57PageSize + (l % kE57PayloadSize);
  }

  void write(const void* src, size_t len) {
    const auto* b = static_cast<const uint8_t*>(src);
    logical_.insert(logical_.end(), b, b + len);
  }

  void write_zeros(size_t len) {
    logical_.insert(logical_.end(), len, 0u);
  }

  void patch(uint64_t logical_offset, const void* src, size_t len) {
    std::memcpy(logical_.data() + logical_offset, src, len);
  }

  bool flush_to_file(const std::string& path, std::string* err, const CancellationToken* cancel,
                     ProgressReporter* progress, float from, float to) {
    const uint64_t num_pages = (logical_.size() + kE57PayloadSize - 1) / kE57PayloadSize;
    const uint64_t total_phys = num_pages * kE57PageSize;
    // Patch filePhysicalLength at offset 16 inside the 48-byte E57FileHeader
    patch(16, &total_phys, sizeof(uint64_t));

    StagedFile staged(path);
    std::ofstream ofs(staged.temp_path(), std::ios::binary | std::ios::trunc);
    if (!ofs) {
      if (err) *err = "Failed to open E57 output file: " + path;
      return false;
    }

    WriteProgress wp(cancel, progress, "Writing E57 pages", num_pages, from, to);
    std::array<uint8_t, kE57PageSize> page{};
    for (uint64_t p = 0; p < num_pages; ++p) {
      if ((p & 1023u) == 0 && !wp.poll(p)) {  // 1,024 pages = 1 MiB
        if (err) *err = kWriteCancelled;
        return false;
      }
      page.fill(0u);
      const uint64_t loff = p * kE57PayloadSize;
      const size_t take = static_cast<size_t>(
          std::min<uint64_t>(kE57PayloadSize, logical_.size() - loff));
      if (take > 0) {
        std::memcpy(page.data(), logical_.data() + loff, take);
      }
      const uint32_t crc = crc32c_e57(page.data(), kE57PayloadSize);
      page[kE57PayloadSize + 0] = static_cast<uint8_t>((crc >> 24) & 0xFFu);
      page[kE57PayloadSize + 1] = static_cast<uint8_t>((crc >> 16) & 0xFFu);
      page[kE57PayloadSize + 2] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
      page[kE57PayloadSize + 3] = static_cast<uint8_t>(crc & 0xFFu);
      ofs.write(reinterpret_cast<const char*>(page.data()), static_cast<std::streamsize>(kE57PageSize));
    }
    ofs.close();
    if (!ofs) {
      if (err) *err = "Error writing E57 pages to: " + path;
      return false;
    }
    return wp.commit(staged, err);
  }

private:
  std::vector<uint8_t> logical_;
};

enum class E57FieldKind {
  Float32,
  Float64,
  Integer,
  ScaledInteger,
  Unsupported,  // String and other leaves: they own a bytestream, which is skipped
};

struct E57ProtoField {
  std::string name;
  bool extension = false;  // the element has a namespace prefix ("nor:normalX")
  E57FieldKind kind = E57FieldKind::Float64;
  int64_t minimum = 0;
  int64_t maximum = 0;
  double scale = 1.0;
  double offset = 0.0;
  uint32_t bit_width = 64;  // Integer / ScaledInteger: 0 = constant (no stored bits)
  bool has_float_range = false;  // Float with minimum / maximum attributes
  double float_min = 0.0;
  double float_max = 0.0;
};

/// ASTM E2807 bitPackCodec width: ceil(log2(max - min + 1)), 0 for a constant field.
uint32_t compute_bit_width(int64_t min_v, int64_t max_v) noexcept {
  if (max_v <= min_v) return 0;
  uint64_t r = static_cast<uint64_t>(max_v) - static_cast<uint64_t>(min_v);  // no signed overflow
  uint32_t bits = 0;
  while (r > 0) {
    ++bits;
    r >>= 1;
  }
  return bits;
}

/// H-11b: the leaves of a CompressedVector prototype in bytestream order: depth-first, document
/// order (nested Structures included). Absent attributes take the spec defaults: Float is double,
/// Integer / ScaledInteger span the full int64 range, scale 1, offset 0.
bool collect_e57_fields(const XmlNode& node, std::vector<E57ProtoField>& out, int depth) {
  if (depth > 16) return false;
  for (const auto& c : node.children) {
    const std::string t = c.attr("type");
    if (t == "Structure" || t == "Vector") {
      if (!collect_e57_fields(c, out, depth + 1)) return false;
      continue;
    }
    E57ProtoField f;
    f.name = strip_ns(c.tag);
    f.extension = c.tag.find(':') != std::string::npos;
    if (t == "Float") {
      f.kind = c.attr("precision", "double") == "single" ? E57FieldKind::Float32 : E57FieldKind::Float64;
      const std::string mn = c.attr("minimum"), mx = c.attr("maximum");
      if (!mn.empty() && !mx.empty() && parse_f64(mn, f.float_min) && parse_f64(mx, f.float_max)) f.has_float_range = true;
    } else if (t == "Integer" || t == "ScaledInteger") {
      f.kind = t == "Integer" ? E57FieldKind::Integer : E57FieldKind::ScaledInteger;
      const std::string kMin = std::to_string(std::numeric_limits<int64_t>::min());
      const std::string kMax = std::to_string(std::numeric_limits<int64_t>::max());
      if (!parse_i64(c.attr("minimum", kMin), f.minimum) || !parse_i64(c.attr("maximum", kMax), f.maximum) ||
          f.maximum < f.minimum) {
        return false;
      }
      if (f.kind == E57FieldKind::ScaledInteger &&
          (!parse_f64(c.attr("scale", "1.0"), f.scale) || !parse_f64(c.attr("offset", "0.0"), f.offset))) {
        return false;
      }
      f.bit_width = compute_bit_width(f.minimum, f.maximum);
    } else {
      f.kind = E57FieldKind::Unsupported;
    }
    out.push_back(std::move(f));
  }
  return true;
}

static_assert(std::endian::native == std::endian::little, "E57 bit unpacking assumes a little-endian host");

/// `w` bits (1..64) starting at bit `bit`, LSB first; the caller guarantees they are in `p`.
inline uint64_t extract_bits(const uint8_t* p, size_t nbytes, size_t bit, uint32_t w) noexcept {
  const size_t byte = bit >> 3;
  const uint32_t sh = static_cast<uint32_t>(bit & 7u);
  uint64_t lo = 0;
  std::memcpy(&lo, p + byte, std::min<size_t>(8, nbytes - byte));
  uint64_t v = lo >> sh;
  if (sh + w > 64) v |= static_cast<uint64_t>(p[byte + 8]) << (64 - sh);
  return w == 64 ? v : (v & ((uint64_t{1} << w) - 1u));
}

/// H-11b: one field's bytestream, decoded incrementally as its data packets arrive. Bit-packed
/// streams continue across packets, so a record may straddle two packets.
struct E57FieldDecoder {
  const E57ProtoField* f = nullptr;
  bool used = false;
  std::vector<uint8_t> buf;
  size_t bit_pos = 0;  // bits of `buf` already consumed

  uint32_t bits() const noexcept {
    switch (f->kind) {
      case E57FieldKind::Float32: return 32;
      case E57FieldKind::Float64: return 64;
      case E57FieldKind::Integer:
      case E57FieldKind::ScaledInteger: return f->bit_width;
      default: return 0;
    }
  }
  bool stored() const noexcept { return f->kind != E57FieldKind::Unsupported && bits() > 0; }
  uint64_t available() const noexcept {
    const uint32_t b = bits();
    return b == 0 ? std::numeric_limits<uint64_t>::max() : (uint64_t{buf.size()} * 8u - bit_pos) / b;
  }
  void decode(size_t k, double* out) noexcept {
    const uint32_t b = bits();
    if (f->kind == E57FieldKind::Float32) {
      for (size_t i = 0; i < k; ++i, bit_pos += 32) {
        float v = 0.0f;
        std::memcpy(&v, buf.data() + (bit_pos >> 3), 4);
        out[i] = static_cast<double>(v);
      }
      return;
    }
    if (f->kind == E57FieldKind::Float64) {
      for (size_t i = 0; i < k; ++i, bit_pos += 64) std::memcpy(&out[i], buf.data() + (bit_pos >> 3), 8);
      return;
    }
    const bool scaled = f->kind == E57FieldKind::ScaledInteger;
    for (size_t i = 0; i < k; ++i) {
      uint64_t u = 0;
      if (b > 0) {
        u = extract_bits(buf.data(), buf.size(), bit_pos, b);
        bit_pos += b;
      }
      // raw = minimum + u, in two's-complement wrap (exact for every in-range value)
      const auto raw = static_cast<int64_t>(static_cast<uint64_t>(f->minimum) + u);
      out[i] = scaled ? static_cast<double>(raw) * f->scale + f->offset : static_cast<double>(raw);
    }
  }
  /// Drops consumed bytes once they are most of the buffer (keeps it O(packet)).
  void compact() {
    const size_t drop = bit_pos >> 3;
    if (drop > 0 && drop * 2 >= buf.size()) {
      buf.erase(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(drop));
      bit_pos -= drop * 8;
    }
  }
};

// =============================================================================
// LZF Compressor & Decompressor (RFC-style clean implementation for PCD)
// =============================================================================

bool lzf_decompress(const uint8_t* in, size_t in_len, uint8_t* out, size_t out_len) noexcept {
  size_t ip = 0;
  size_t op = 0;
  while (ip < in_len) {
    const uint32_t ctrl = in[ip++];
    if (ctrl < 32u) {
      const size_t len = static_cast<size_t>(ctrl) + 1u;
      if (ip + len > in_len || op + len > out_len) return false;
      std::memcpy(out + op, in + ip, len);
      ip += len;
      op += len;
    } else {
      size_t len = ctrl >> 5;
      size_t ref = op - ((static_cast<size_t>(ctrl & 0x1Fu) << 8) + 1u);
      if (len == 7u) {
        if (ip >= in_len) return false;
        len += in[ip++];
      }
      if (ip >= in_len) return false;
      ref -= in[ip++];
      len += 2u;
      if (ref >= op || op + len > out_len) return false;
      for (size_t k = 0; k < len; ++k) {
        out[op++] = out[ref++];
      }
    }
  }
  return op == out_len;
}

/// `poll(done_bytes)` (optional) is called about every 1 MiB of input; returning false stops the
/// compression and sets `*stopped` (the output is then incomplete and must be discarded).
std::vector<uint8_t> lzf_compress(const uint8_t* in, size_t in_len,
                                  const std::function<bool(size_t)>* poll = nullptr, bool* stopped = nullptr) {
  std::vector<uint8_t> out;
  out.reserve(in_len + in_len / 16 + 32);
  if (in_len == 0) return out;

  constexpr uint32_t kHashBits = 14;
  constexpr uint32_t kHashSize = 1u << kHashBits;
  std::vector<uint32_t> htab(kHashSize, 0xFFFFFFFFu);

  auto emit_literals = [&](size_t start, size_t len) {
    size_t pos = start;
    while (len > 0) {
      const size_t chunk = std::min<size_t>(len, 32u);
      out.push_back(static_cast<uint8_t>(chunk - 1u));
      out.insert(out.end(), in + pos, in + pos + chunk);
      pos += chunk;
      len -= chunk;
    }
  };

  size_t ip = 0;
  size_t lit_start = 0;
  constexpr size_t kPollBytes = size_t{1} << 20;
  size_t next_poll = kPollBytes;

  while (ip + 3 < in_len) {
    if (poll && ip >= next_poll) {
      next_poll = ip + kPollBytes;
      if (!(*poll)(ip)) {
        if (stopped) *stopped = true;
        return {};
      }
    }
    const uint32_t v = (static_cast<uint32_t>(in[ip]) << 16) |
                       (static_cast<uint32_t>(in[ip + 1]) << 8) |
                       static_cast<uint32_t>(in[ip + 2]);
    const uint32_t h = ((v ^ (v >> 9)) * 2654435761u) >> (32 - kHashBits);
    const uint32_t ref = htab[h];
    htab[h] = static_cast<uint32_t>(ip);

    if (ref != 0xFFFFFFFFu && ip > ref && (ip - ref) <= 8192u &&
        in[ref] == in[ip] && in[ref + 1] == in[ip + 1] && in[ref + 2] == in[ip + 2]) {
      size_t maxlen = std::min<size_t>(in_len - ip, 264u);
      size_t mlen = 3;
      while (mlen < maxlen && in[ref + mlen] == in[ip + mlen]) ++mlen;

      if (ip > lit_start) {
        emit_literals(lit_start, ip - lit_start);
      }

      const size_t off = ip - ref - 1u;
      const size_t adj_len = mlen - 2u;
      if (adj_len < 7u) {
        out.push_back(static_cast<uint8_t>((adj_len << 5) | (off >> 8)));
      } else {
        out.push_back(static_cast<uint8_t>((7u << 5) | (off >> 8)));
        out.push_back(static_cast<uint8_t>(adj_len - 7u));
      }
      out.push_back(static_cast<uint8_t>(off & 0xFFu));

      ip += mlen;
      lit_start = ip;
    } else {
      ++ip;
    }
  }
  if (in_len > lit_start) {
    emit_literals(lit_start, in_len - lit_start);
  }
  return out;
}

std::string to_lower_str(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

} // namespace

// =============================================================================
// ASTM E2807 E57 Reader & Multi-Scan Writer
// =============================================================================

namespace {

/// H-27b1: one scan of an E57 file, set up from its XML node: metadata, the fields the reader
/// decodes and where its compressed vector lies. Shared by `load_e57` and `E57BatchReader`.
/// BL-118: a named field of an extension namespace: a LAS record column, or a scalar field.
struct E57ExtraField {
  int field = -1;  // index in E57Scan::fields
  BuiltinScalarKind las = BuiltinScalarKind::None;
  std::string name;  // scalar fields: unique in the scan
};

/// The point fields of the E57 standard (and of the normals extension), whatever their prefix.
bool is_standard_e57_field(const std::string& name) noexcept {
  static constexpr const char* kNames[] = {
      "cartesianX", "cartesianY", "cartesianZ", "cartesianInvalidState", "sphericalRange", "sphericalAzimuth",
      "sphericalElevation", "sphericalInvalidState", "rowIndex", "columnIndex", "returnIndex", "returnCount",
      "intensity", "isIntensityInvalid", "colorRed", "colorGreen", "colorBlue", "isColorInvalid", "timeStamp",
      "isTimeStampInvalid", "normalX", "normalY", "normalZ"};
  for (const char* n : kNames) {
    if (name == n) return true;
  }
  return false;
}

/// The LAS record column a field holds: the name and the type our writer uses must both match.
const LasColumn* e57_las_column(const E57ProtoField& f) noexcept {
  const LasColumn* c = find_las_column(f.name);
  if (!c) return nullptr;
  switch (c->type) {
    case LasColumnType::U8: return f.kind == E57FieldKind::Integer && f.minimum == 0 && f.maximum == 255 ? c : nullptr;
    case LasColumnType::U16: return f.kind == E57FieldKind::Integer && f.minimum == 0 && f.maximum == 65535 ? c : nullptr;
    case LasColumnType::F32: return f.kind == E57FieldKind::Float32 ? c : nullptr;
    case LasColumnType::F64: return f.kind == E57FieldKind::Float64 ? c : nullptr;
  }
  return nullptr;
}

struct E57Scan {
  PointCloud proto;  // metadata, no points
  PointBatchSchema schema;
  uint64_t record_count = 0;
  std::vector<E57ProtoField> fields;
  bool has_cart = false;
  bool has_rgb = false;
  bool has_nrm = false;
  int c0 = -1, c1 = -1, c2 = -1, finv = -1;
  int fcr = -1, fcg = -1, fcb = -1, fint = -1;
  int fnx = -1, fny = -1, fnz = -1;
  int fts = -1, ftsinv = -1;
  std::vector<E57ExtraField> extra;
  std::vector<BuiltinScalarKind> las_kinds;  // the LAS record columns among `extra`
  double rlo = 0, rhi = 255, glo = 0, ghi = 255, blo = 0, bhi = 255;
  uint64_t data_log = 0;  // logical offset of the first packet
  uint64_t sec_end = 0;   // logical end of the section, clamped to the file
  bool apply_pose = false;
  bool auto_shift = true;
};

struct E57Source {
  MappedFile mf;
  std::unique_ptr<E57PagedReader> reader;  // reads `mf`
  std::vector<E57Scan> scans;
  size_t child_count = 0;  // <data3D> children (progress)
};

enum class E57Setup { Ok, Skip, Error };

/// Sets up the scan of `scan_node` (the `scan_idx`-th one kept). Skip: the node has no points
/// this reader can decode, so it yields no cloud.
E57Setup setup_e57_scan(
    const XmlNode& scan_node, size_t scan_idx, const std::string& path, const std::string& base_stem,
    const E57PagedReader& reader, size_t file_size, const LoadOptions& opts,
    const std::unordered_map<std::string, std::vector<ScanImageMetadata>>& images_by_scan,
    const std::vector<ScanImageMetadata>& unattached_images, E57Scan& sc, std::string& err) {
  const XmlNode* pts_node = scan_node.find("points");
  if (!pts_node) return E57Setup::Skip;

  // H-13: XML numbers are parsed strictly; a malformed one rejects the file with a clear error.
  uint64_t cv_file_off = 0, record_count_u = 0;
  if (!parse_u64(pts_node->attr("fileOffset", "0"), cv_file_off) ||
      !parse_u64(pts_node->attr("recordCount", "0"), record_count_u) || cv_file_off >= file_size) {
    err = "Invalid E57 points fileOffset / recordCount: " + path;
    return E57Setup::Error;
  }
  const XmlNode* proto = pts_node->find("prototype");
  if (!proto || cv_file_off == 0) return E57Setup::Skip;

  // Prototype leaves in bytestream order (H-11b: nested structures, spec defaults, constants).
  std::vector<E57ProtoField>& fields = sc.fields;
  if (!collect_e57_fields(*proto, fields, 0)) {
    err = "Invalid E57 prototype: " + path;
    return E57Setup::Error;
  }

  // Read 32-byte CompressedVectorSectionHeader
  uint8_t cv_hdr[32]{};
  const uint64_t cv_log = reader.phys_to_logical(cv_file_off);
  if (!reader.read_logical(cv_log, cv_hdr, 32) || cv_hdr[0] != 1u) {
    err = "Invalid E57 CompressedVectorSectionHeader";
    return E57Setup::Error;
  }
  uint64_t sec_log_len = 0, data_phys_off = 0, index_phys_off = 0;
  std::memcpy(&sec_log_len, cv_hdr + 8, 8);
  std::memcpy(&data_phys_off, cv_hdr + 16, 8);
  std::memcpy(&index_phys_off, cv_hdr + 24, 8);
  (void)index_phys_off;  // index packets are skipped; data packets are read in order

  PointCloud& cloud = sc.proto;
  if (const auto* n = scan_node.find("name")) {
    cloud.name = trim_ws(n->text);
  }
  if (cloud.name.empty()) {
    cloud.name = base_stem + "_scan" + std::to_string(scan_idx);
  }
  cloud.source_path = path;
  if (const auto* g = scan_node.find("guid")) {
    cloud.sensor.scan_guid = trim_ws(g->text);
  }
  if (const auto* pose = scan_node.find("pose")) {
    double qw = 1.0, qx = 0.0, qy = 0.0, qz = 0.0;
    double tx = 0.0, ty = 0.0, tz = 0.0;
    if (const auto* rot = pose->find("rotation")) {
      if (const auto* w = rot->find("w")) qw = w->text_double(1.0);
      if (const auto* x = rot->find("x")) qx = x->text_double(0.0);
      if (const auto* y = rot->find("y")) qy = y->text_double(0.0);
      if (const auto* z = rot->find("z")) qz = z->text_double(0.0);
    }
    if (const auto* tr = pose->find("translation")) {
      if (const auto* x = tr->find("x")) tx = x->text_double(0.0);
      if (const auto* y = tr->find("y")) ty = y->text_double(0.0);
      if (const auto* z = tr->find("z")) tz = z->text_double(0.0);
    }
    cloud.sensor.has_pose = true;
    cloud.sensor.origin = {tx, ty, tz};
    quat_trans_to_mat4(qw, qx, qy, qz, tx, ty, tz, cloud.sensor.transform);
  }

  if (!cloud.sensor.scan_guid.empty()) {
    auto it = images_by_scan.find(cloud.sensor.scan_guid);
    if (it != images_by_scan.end()) {
      cloud.sensor.images = it->second;
    }
  }
  if (scan_idx == 0 && !unattached_images.empty()) {
    cloud.sensor.images.insert(cloud.sensor.images.end(), unattached_images.begin(), unattached_images.end());
  }

  // Which bytestreams this loader uses.
  auto field_index = [&](const char* name) -> int {
    for (size_t i = 0; i < fields.size(); ++i) {
      if (fields[i].name == name && fields[i].kind != E57FieldKind::Unsupported) return static_cast<int>(i);
    }
    return -1;
  };
  const int fx = field_index("cartesianX"), fy = field_index("cartesianY"), fz = field_index("cartesianZ");
  const int fr = field_index("sphericalRange"), fa = field_index("sphericalAzimuth"), fe = field_index("sphericalElevation");
  sc.has_cart = fx >= 0 && fy >= 0 && fz >= 0;
  const bool has_sph = !sc.has_cart && fr >= 0 && fa >= 0 && fe >= 0;
  if (!sc.has_cart && !has_sph) return E57Setup::Skip;
  sc.c0 = sc.has_cart ? fx : fr;
  sc.c1 = sc.has_cart ? fy : fa;
  sc.c2 = sc.has_cart ? fz : fe;
  sc.finv = field_index(sc.has_cart ? "cartesianInvalidState" : "sphericalInvalidState");
  sc.fcr = field_index("colorRed");
  sc.fcg = field_index("colorGreen");
  sc.fcb = field_index("colorBlue");
  sc.has_rgb = sc.fcr >= 0 && sc.fcg >= 0 && sc.fcb >= 0;
  sc.fint = field_index("intensity");
  sc.fnx = field_index("normalX");
  sc.fny = field_index("normalY");
  sc.fnz = field_index("normalZ");
  sc.has_nrm = sc.fnx >= 0 && sc.fny >= 0 && sc.fnz >= 0;
  sc.fts = field_index("timeStamp");
  sc.ftsinv = field_index("isTimeStampInvalid");

  // BL-118: fields of an extension namespace are the scan's named scalar fields. Standard fields
  // this loader does not use (row / column index, ...) stay out: they would double a scan's memory.
  for (size_t i = 0; i < fields.size(); ++i) {
    const E57ProtoField& f = fields[i];
    if (!f.extension || f.kind == E57FieldKind::Unsupported || is_standard_e57_field(f.name)) continue;
    const LasColumn* las = e57_las_column(f);
    if (las && std::find(sc.las_kinds.begin(), sc.las_kinds.end(), las->kind) == sc.las_kinds.end()) {
      sc.extra.push_back({static_cast<int>(i), las->kind, {}});
      sc.las_kinds.push_back(las->kind);
    } else {
      std::string name = f.name;  // two namespaces can use the same name
      for (int n = 2; std::any_of(sc.extra.begin(), sc.extra.end(), [&](const E57ExtraField& x) { return x.name == name; }); ++n) {
        name = f.name + "_" + std::to_string(n);
      }
      sc.extra.push_back({static_cast<int>(i), BuiltinScalarKind::None, std::move(name)});
    }
  }

  // H-13 / H-11b: a record count is only trusted as far as the section can hold it. Each record
  // takes `bits()` in every stored stream, and the streams occupy disjoint bytes, so the sum over
  // the used streams bounds it; a prototype whose used fields are all constant stores nothing and
  // is rejected (it would size by fiat).
  std::vector<bool> used(fields.size(), false);
  for (const int u : {sc.c0, sc.c1, sc.c2, sc.finv}) {
    if (u >= 0) used[static_cast<size_t>(u)] = true;
  }
  if (sc.has_rgb) used[static_cast<size_t>(sc.fcr)] = used[static_cast<size_t>(sc.fcg)] = used[static_cast<size_t>(sc.fcb)] = true;
  if (sc.fint >= 0) used[static_cast<size_t>(sc.fint)] = true;
  if (sc.has_nrm) used[static_cast<size_t>(sc.fnx)] = used[static_cast<size_t>(sc.fny)] = used[static_cast<size_t>(sc.fnz)] = true;
  if (sc.fts >= 0) {
    used[static_cast<size_t>(sc.fts)] = true;
    if (sc.ftsinv >= 0) used[static_cast<size_t>(sc.ftsinv)] = true;
  }
  for (const E57ExtraField& x : sc.extra) used[static_cast<size_t>(x.field)] = true;
  uint64_t sum_bits = 0;
  for (size_t i = 0; i < fields.size(); ++i) {
    E57FieldDecoder d;
    d.f = &fields[i];
    if (used[i] && d.stored()) sum_bits += d.bits();
  }
  // Review: clamp before adding, so a hostile sectionLogicalLength cannot wrap the end offset.
  const uint64_t file_log_end = reader.phys_to_logical(file_size);
  sc.sec_end = cv_log < file_log_end ? cv_log + std::min(sec_log_len, file_log_end - cv_log) : cv_log;
  uint64_t need_bits = 0;
  if (record_count_u > 0 &&
      (sum_bits == 0 || sc.sec_end <= cv_log || !checked_mul(record_count_u, sum_bits, need_bits) ||
       need_bits > (sc.sec_end - cv_log) * 8u)) {
    err = "E57 recordCount exceeds its compressed vector data: " + path;
    return E57Setup::Error;
  }
  sc.record_count = record_count_u;

  // Colour channels: scaled from the scan's colorLimits, else the prototype's range, to 0..255.
  auto channel_range = [&](int fi, const char* lim_min, const char* lim_max, double& lo, double& hi) {
    const E57ProtoField& f = fields[static_cast<size_t>(fi)];
    lo = 0.0;
    hi = 255.0;
    if (f.kind == E57FieldKind::Integer) {
      lo = static_cast<double>(f.minimum);
      hi = static_cast<double>(f.maximum);
    } else if (f.kind == E57FieldKind::ScaledInteger) {
      lo = static_cast<double>(f.minimum) * f.scale + f.offset;
      hi = static_cast<double>(f.maximum) * f.scale + f.offset;
    } else if (f.has_float_range) {
      lo = f.float_min;
      hi = f.float_max;
    } else {
      hi = 1.0;  // Float colours without any limits: the common 0..1 convention
    }
    if (const auto* cl = scan_node.find("colorLimits")) {
      const auto* mn = cl->find(lim_min);
      const auto* mx = cl->find(lim_max);
      // Review: each limit overrides the prototype's bound on its own; an absent or empty one
      // keeps the prototype's.
      if (mn && !trim_ws(mn->text).empty()) lo = mn->text_double(lo);
      if (mx && !trim_ws(mx->text).empty()) hi = mx->text_double(hi);
    }
    if (!(hi > lo)) {
      lo = 0.0;
      hi = 255.0;
    }
  };
  if (sc.has_rgb) {
    channel_range(sc.fcr, "colorRedMinimum", "colorRedMaximum", sc.rlo, sc.rhi);
    channel_range(sc.fcg, "colorGreenMinimum", "colorGreenMaximum", sc.glo, sc.ghi);
    channel_range(sc.fcb, "colorBlueMinimum", "colorBlueMaximum", sc.blo, sc.bhi);
  }

  // H-11: E57 points (cartesian or spherical) are in the scan's own frame; its `pose` places them
  // in the file's coordinate system. Apply it exactly once while decoding (sensor_pose.hpp).
  sc.apply_pose = cloud.sensor.has_pose && !pose_is_identity(cloud.sensor.transform);
  sc.auto_shift = opts.auto_global_shift;
  sc.data_log = reader.phys_to_logical(data_phys_off);

  sc.schema.rgb = sc.has_rgb;
  sc.schema.intensity = sc.fint >= 0;
  sc.schema.normals = sc.has_nrm;
  if (sc.fts >= 0) sc.schema.scalar_fields.push_back("TimeStamp");
  for (const E57ExtraField& x : sc.extra) {
    switch (x.las) {
      case BuiltinScalarKind::None: sc.schema.scalar_fields.push_back(x.name); break;
      case BuiltinScalarKind::GpsTime: sc.schema.gps_time = true; break;
      case BuiltinScalarKind::Classification: sc.schema.classification = true; break;
      default: sc.schema.las_info = true; break;
    }
  }
  return E57Setup::Ok;
}

/// Parses the header and XML, checks every page CRC and sets up every scan.
bool open_e57_source(const std::string& path, const LoadOptions& opts, E57Source& src, std::string& err) {
  MappedFile& mf = src.mf;
  if (!mf.open(path, &err)) return false;
  if (mf.size() < 48) {
    err = "E57 file too small (< 48 bytes): " + path;
    return false;
  }
  if (std::memcmp(mf.data(), "ASTM-E57", 8) != 0) {
    err = "Invalid E57 signature (expected ASTM-E57): " + path;
    return false;
  }

  uint32_t major_ver = 0, minor_ver = 0;
  uint64_t file_phys_len = 0, xml_phys_off = 0, xml_logical_len = 0, page_size = 1024;
  std::memcpy(&major_ver, mf.data() + 8, 4);
  std::memcpy(&minor_ver, mf.data() + 12, 4);
  std::memcpy(&file_phys_len, mf.data() + 16, 8);
  std::memcpy(&xml_phys_off, mf.data() + 24, 8);
  std::memcpy(&xml_logical_len, mf.data() + 32, 8);
  std::memcpy(&page_size, mf.data() + 40, 8);
  if (page_size < 16 || page_size > 65536) page_size = 1024;

  src.reader = std::make_unique<E57PagedReader>(mf.data(), mf.size(), page_size);
  const E57PagedReader& reader = *src.reader;
  if (!reader.verify_all_crcs()) {
    err = "E57 CRC-32C page checksum verification failed: " + path;
    return false;
  }
  if (xml_logical_len == 0 || xml_logical_len > 64 * 1024 * 1024) {
    err = "Invalid E57 XML length in header";
    return false;
  }

  std::string xml_str(static_cast<size_t>(xml_logical_len), '\0');
  const uint64_t xml_log_off = reader.phys_to_logical(xml_phys_off);
  if (!reader.read_logical(xml_log_off, reinterpret_cast<uint8_t*>(xml_str.data()), xml_str.size())) {
    err = "Failed to read E57 XML section";
    return false;
  }

  XmlNode root;
  XmlParser parser(xml_str);
  if (!parser.parse(root)) {
    err = "Failed to parse E57 XML hierarchy";
    return false;
  }

  // Parse <images2D> metadata first so we can attach each image to its associatedData3DGuid scan!
  std::unordered_map<std::string, std::vector<ScanImageMetadata>> images_by_scan;
  std::vector<ScanImageMetadata> unattached_images;
  if (const XmlNode* img2d = root.find("images2D")) {
    for (const auto& img_node : img2d->children) {
      if (strip_ns(img_node.tag) != "vectorChild") continue;
      ScanImageMetadata meta;
      if (const auto* n = img_node.find("name")) meta.name = trim_ws(n->text);
      if (const auto* g = img_node.find("guid")) meta.guid = trim_ws(g->text);
      if (const auto* pose = img_node.find("pose")) {
        if (const auto* rot = pose->find("rotation")) {
          if (const auto* w = rot->find("w")) meta.pose_rotation_quat[0] = w->text_double(1.0);
          if (const auto* x = rot->find("x")) meta.pose_rotation_quat[1] = x->text_double(0.0);
          if (const auto* y = rot->find("y")) meta.pose_rotation_quat[2] = y->text_double(0.0);
          if (const auto* z = rot->find("z")) meta.pose_rotation_quat[3] = z->text_double(0.0);
        }
        if (const auto* tr = pose->find("translation")) {
          if (const auto* x = tr->find("x")) meta.pose_origin[0] = x->text_double(0.0);
          if (const auto* y = tr->find("y")) meta.pose_origin[1] = y->text_double(0.0);
          if (const auto* z = tr->find("z")) meta.pose_origin[2] = z->text_double(0.0);
        }
      }
      if (const auto* sph = img_node.find("sphericalRepresentation")) {
        meta.representation = "spherical";
        if (const auto* w = sph->find("imageWidth")) meta.width = static_cast<uint32_t>(w->text_i64(0));
        if (const auto* h = sph->find("imageHeight")) meta.height = static_cast<uint32_t>(h->text_i64(0));
        if (const auto* pw = sph->find("pixelWidth")) meta.pixel_width = pw->text_double(0.0);
        if (const auto* ph = sph->find("pixelHeight")) meta.pixel_height = ph->text_double(0.0);
      } else if (const auto* pin = img_node.find("pinholeRepresentation")) {
        meta.representation = "pinhole";
        if (const auto* w = pin->find("imageWidth")) meta.width = static_cast<uint32_t>(w->text_i64(0));
        if (const auto* h = pin->find("imageHeight")) meta.height = static_cast<uint32_t>(h->text_i64(0));
        if (const auto* fl = pin->find("focalLength")) meta.focal_length = fl->text_double(0.0);
        if (const auto* pw = pin->find("pixelWidth")) meta.pixel_width = pw->text_double(0.0);
        if (const auto* ph = pin->find("pixelHeight")) meta.pixel_height = ph->text_double(0.0);
      }
      std::string assoc_guid;
      if (const auto* ag = img_node.find("associatedData3DGuid")) {
        assoc_guid = trim_ws(ag->text);
      }
      if (!assoc_guid.empty()) {
        images_by_scan[assoc_guid].push_back(std::move(meta));
      } else {
        unattached_images.push_back(std::move(meta));
      }
    }
  }

  const XmlNode* data3d = root.find("data3D");
  if (!data3d) {
    err = "E57 XML contains no <data3D> section";
    return false;
  }
  src.child_count = data3d->children.size();

  const std::string base_stem = utf8_stem(path);
  for (const auto& scan_node : data3d->children) {
    if (strip_ns(scan_node.tag) != "vectorChild") continue;
    E57Scan sc;
    const E57Setup r = setup_e57_scan(scan_node, src.scans.size(), path, base_stem, reader, mf.size(), opts,
                                      images_by_scan, unattached_images, sc, err);
    if (r == E57Setup::Error) return false;
    if (r == E57Setup::Ok) src.scans.push_back(std::move(sc));
  }
  if (src.scans.empty()) {
    err = "No readable 3D scans found in E57 file: " + path;
    return false;
  }
  return true;
}

/// The decode state of one scan: field decoders, the packet cursor and the global shift (set
/// from the first valid point when automatic). Resumable: each pump() continues where the last
/// one stopped. The per-field decode buffers (`E57Scratch`) live outside it: they hold nothing
/// between pumps, so a snapshot of the cursor need not copy them (review F-04).
using E57Scratch = std::vector<std::vector<double>>;

struct E57ScanCursor {
  const E57Scan* sc = nullptr;
  std::vector<E57FieldDecoder> dec;
  uint64_t cur_log = 0;
  uint64_t produced = 0;  // records decoded (valid or not)
  uint64_t packets = 0;
  bool shift_set = false;
  std::array<double, 3> shift{0.0, 0.0, 0.0};
  bool ts_shift_set = false;
  double ts_shift = 0.0;

  explicit E57ScanCursor(const E57Scan& scan) : sc(&scan) {
    dec.resize(scan.fields.size());
    for (size_t i = 0; i < dec.size(); ++i) dec[i].f = &scan.fields[i];
    for (const int u : {scan.c0, scan.c1, scan.c2, scan.finv}) {
      if (u >= 0) dec[static_cast<size_t>(u)].used = true;
    }
    if (scan.has_rgb) {
      dec[static_cast<size_t>(scan.fcr)].used = dec[static_cast<size_t>(scan.fcg)].used =
          dec[static_cast<size_t>(scan.fcb)].used = true;
    }
    if (scan.fint >= 0) dec[static_cast<size_t>(scan.fint)].used = true;
    if (scan.has_nrm) {
      dec[static_cast<size_t>(scan.fnx)].used = dec[static_cast<size_t>(scan.fny)].used =
          dec[static_cast<size_t>(scan.fnz)].used = true;
    }
    if (scan.fts >= 0) {
      dec[static_cast<size_t>(scan.fts)].used = true;
      if (scan.ftsinv >= 0) dec[static_cast<size_t>(scan.ftsinv)].used = true;
    }
    for (const E57ExtraField& x : scan.extra) dec[static_cast<size_t>(x.field)].used = true;
    cur_log = scan.data_log;
    shift_set = !scan.auto_shift;
  }

  enum class Status { Ok, Cancelled, Truncated };

  /// Decodes up to `budget` more records into `out` from index `n` on (its columns hold at least
  /// n + budget rows); only valid points are written and counted in `n`. Truncated: the section
  /// ended (or is corrupt) before its record count.
  Status pump(const E57PagedReader& reader, uint64_t budget, PointCloud& out, size_t& n, E57Scratch& scratch,
              const CancellationToken* cancel, ProgressReporter* progress, float p0, float p_span) {
    const E57Scan& s = *sc;
    if (scratch.size() < dec.size()) scratch.resize(dec.size());
    float* ox = out.x.data();
    float* oy = out.y.data();
    float* oz = out.z.data();
    uint8_t* orr = s.has_rgb ? out.r.data() : nullptr;
    uint8_t* og = s.has_rgb ? out.g.data() : nullptr;
    uint8_t* ob = s.has_rgb ? out.b.data() : nullptr;
    float* oi = s.fint >= 0 ? out.intensity.data() : nullptr;
    float* onx = s.has_nrm ? out.nx.data() : nullptr;
    float* ony = s.has_nrm ? out.ny.data() : nullptr;
    float* onz = s.has_nrm ? out.nz.data() : nullptr;
    float* ots = (s.fts >= 0 && !out.scalar_fields.empty()) ? out.scalar_fields[0].values.data() : nullptr;
    const Mat4 pm = s.proto.sensor.transform;
    struct ExtraDst {
      const double* src = nullptr;  // this chunk's decoded values
      float* sf = nullptr;
      BuiltinScalarKind las = BuiltinScalarKind::None;
    };
    std::vector<ExtraDst> extra(s.extra.size());
    LasColumnOut las_out;
    las_out.info = out.las_info.empty() ? nullptr : out.las_info.data();
    las_out.gps = out.gps_time.empty() ? nullptr : out.gps_time.data();
    las_out.cls = out.classification.empty() ? nullptr : out.classification.data();
    for (size_t e = 0, f = s.fts >= 0 ? 1 : 0; e < extra.size(); ++e) {
      extra[e].las = s.extra[e].las;
      if (extra[e].las == BuiltinScalarKind::None) extra[e].sf = out.scalar_fields[f++].values.data();
    }

    auto col = [&](int fi) -> const double* { return fi >= 0 ? scratch[static_cast<size_t>(fi)].data() : nullptr; };
    auto to8 = [](double v, double lo, double hi) noexcept -> uint8_t {
      const double t = (v - lo) / (hi - lo) * 255.0;
      if (!std::isfinite(t)) return 0;  // review: NaN -> uint8_t is undefined behaviour
      return static_cast<uint8_t>(t <= 0.0 ? 0.0 : (t >= 255.0 ? 255.0 : std::round(t)));
    };

    // Locals for the record loop: MSVC assumes the output stores may alias `s` and `shift`.
    const bool has_cart = s.has_cart, has_rgb = s.has_rgb, has_nrm = s.has_nrm, apply_pose = s.apply_pose;
    const double rlo = s.rlo, rhi = s.rhi, glo = s.glo, ghi = s.ghi, blo = s.blo, bhi = s.bhi;
    auto process = [&](size_t k) {
      double sh[3] = {shift[0], shift[1], shift[2]};
      bool sset = shift_set;
      for (size_t i = 0; i < dec.size(); ++i) {
        if (!dec[i].used) continue;
        scratch[i].resize(k);
        dec[i].decode(k, scratch[i].data());
        dec[i].compact();
      }
      const double *a0 = col(s.c0), *a1 = col(s.c1), *a2 = col(s.c2), *inv = col(s.finv);
      const double *cr = col(s.fcr), *cg = col(s.fcg), *cb = col(s.fcb), *in = col(s.fint);
      const double *vx = col(s.fnx), *vy = col(s.fny), *vz = col(s.fnz);
      const double *ts = col(s.fts), *tsinv = col(s.ftsinv);
      for (size_t e = 0; e < extra.size(); ++e) extra[e].src = col(s.extra[e].field);
      bool tset = ts_shift_set;
      double tsh = ts_shift;
      for (size_t i = 0; i < k; ++i) {
        if (inv && inv[i] != 0.0) continue;
        double gx = 0.0, gy = 0.0, gz = 0.0;
        if (has_cart) {
          gx = a0[i];
          gy = a1[i];
          gz = a2[i];
        } else {
          const double ce = std::cos(a2[i]);
          gx = a0[i] * ce * std::cos(a1[i]);
          gy = a0[i] * ce * std::sin(a1[i]);
          gz = a0[i] * std::sin(a2[i]);
        }
        if (apply_pose) pose_apply_point(pm, gx, gy, gz);
        if (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz)) continue;
        if (!sset) {
          shift = compute_auto_global_shift(gx, gy, gz);
          shift_set = sset = true;
          sh[0] = shift[0];
          sh[1] = shift[1];
          sh[2] = shift[2];
        }
        ox[n] = static_cast<float>(gx - sh[0]);
        oy[n] = static_cast<float>(gy - sh[1]);
        oz[n] = static_cast<float>(gz - sh[2]);
        if (has_rgb) {
          orr[n] = to8(cr[i], rlo, rhi);
          og[n] = to8(cg[i], glo, ghi);
          ob[n] = to8(cb[i], blo, bhi);
        }
        if (oi) oi[n] = static_cast<float>(in[i]);
        if (has_nrm) {
          double nx = vx[i], ny = vy[i], nz = vz[i];
          if (apply_pose) pose_apply_vector(pm, nx, ny, nz);  // H-11
          onx[n] = static_cast<float>(nx);
          ony[n] = static_cast<float>(ny);
          onz[n] = static_cast<float>(nz);
        }
        if (ots) {
          if (tsinv && tsinv[i] != 0.0) {
            ots[n] = std::numeric_limits<float>::quiet_NaN();
          } else {
            const double tv = ts[i];
            if (!tset && std::isfinite(tv)) {
              tsh = (std::abs(tv) > 100'000.0) ? (std::floor(tv / 100.0) * 100.0) : 0.0;
              ts_shift = tsh;
              ts_shift_set = tset = true;
            }
            ots[n] = static_cast<float>(tv - tsh);
          }
        }
        for (const ExtraDst& x : extra) {
          if (x.sf) x.sf[n] = static_cast<float>(x.src[i]);
          else store_las_value(las_out, x.las, n, x.src[i]);
        }
        ++n;
      }
      produced += k;
    };

    // H-11b: stream the data packets: each packet's bytestreams are appended to their field's
    // decoder, and every record that all used fields can complete is decoded before the next
    // packet is read. Peak extra memory is a few packets, not the whole scan.
    std::vector<uint16_t> bs_lens;
    for (;;) {
      if (produced >= s.record_count || budget == 0) return Status::Ok;
      uint64_t k = std::min(s.record_count - produced, budget);
      for (const auto& d : dec) {
        if (d.used) k = std::min(k, d.available());
      }
      if (k > 0) {
        process(static_cast<size_t>(k));
        budget -= k;
        continue;
      }

      // Review: every packet starts with a 4-byte common header (type, flags, length - 1); an
      // EmptyPacket may be exactly 4 bytes, so only a DataPacket needs the 6-byte form.
      if (cur_log + 4 > s.sec_end) return Status::Truncated;
      if ((++packets & 63u) == 0) {
        if (cancel && cancel->is_cancelled()) return Status::Cancelled;
        if (progress) {
          const float scan_frac = static_cast<float>(produced) / static_cast<float>(std::max<uint64_t>(1, s.record_count));
          progress->report(p0 + p_span * scan_frac, "Loading E57 scans...");
        }
      }
      uint8_t phdr[4]{};
      if (!reader.read_logical(cur_log, phdr, 4)) return Status::Truncated;
      const uint8_t ptype = phdr[0];
      uint16_t plen_m1 = 0;
      std::memcpy(&plen_m1, phdr + 2, 2);
      const uint64_t plen = static_cast<uint64_t>(plen_m1) + 1u;
      if (plen < 4 || cur_log + plen > s.sec_end) return Status::Truncated;
      if (ptype > 2u) return Status::Truncated;  // not Index (0), Data (1) or Empty (2): corrupt section

      if (ptype == 1u) {  // DataPacket
        if (plen < 6) return Status::Truncated;
        uint16_t bs_count = 0;
        if (!reader.read_logical(cur_log + 4, reinterpret_cast<uint8_t*>(&bs_count), 2)) return Status::Truncated;
        const size_t header_bytes = 6u + static_cast<size_t>(bs_count) * 2u;
        if (header_bytes > plen) return Status::Truncated;
        bs_lens.assign(bs_count, 0);
        if (bs_count > 0 &&
            !reader.read_logical(cur_log + 6, reinterpret_cast<uint8_t*>(bs_lens.data()), bs_count * 2u)) {
          return Status::Truncated;  // review (H-13): a packet header past EOF ends the section
        }
        uint64_t bs_total = 0;
        for (const uint16_t l : bs_lens) bs_total += l;
        if (header_bytes + bs_total > plen) return Status::Truncated;  // H-13: streams must fit in their packet
        uint64_t bs_off = cur_log + header_bytes;
        for (uint16_t b = 0; b < bs_count; ++b) {
          if (b < dec.size() && dec[b].used && bs_lens[b] > 0) {
            auto& buf = dec[b].buf;
            const size_t old_sz = buf.size();
            buf.resize(old_sz + bs_lens[b]);
            if (!reader.read_logical(bs_off, buf.data() + old_sz, bs_lens[b])) return Status::Truncated;
          }
          bs_off += bs_lens[b];
        }
      }
      // IndexPacket (0) and EmptyPacket (2) carry no records.
      cur_log += plen;
    }
  }
};

/// Output columns of scan `s` for `rows` records.
void prepare_e57_columns(const E57Scan& s, size_t rows, PointCloud& cloud) {
  cloud.resize_xyz_uninitialized(rows);
  if (s.has_rgb) cloud.enable_rgb_uninitialized(rows);
  if (s.fint >= 0) cloud.enable_intensity_uninitialized(rows);
  if (s.has_nrm) cloud.enable_normals_uninitialized(rows);
  if (s.fts >= 0) cloud.add_scalar_field("TimeStamp", rows);
  make_las_column_out(s.las_kinds, rows, cloud);
  for (const E57ExtraField& x : s.extra) {
    if (x.las == BuiltinScalarKind::None) cloud.add_scalar_field(x.name, rows);
  }
}

/// Cuts the columns to the `n` valid points, releasing the rows of invalid records when they
/// are a large share.
void fit_e57_columns(PointCloud& cloud, size_t n) {
  auto fit = [n](auto& column) {
    if (column.empty()) return;
    if (column.size() - n <= column.size() / 4) {
      column.resize(n);
      return;
    }
    std::remove_reference_t<decltype(column)> exact;
    exact.resize_uninitialized(n);
    if (n > 0) std::memcpy(exact.data(), column.data(), n * sizeof(*column.data()));
    column = std::move(exact);
  };
  fit(cloud.x);
  fit(cloud.y);
  fit(cloud.z);
  fit(cloud.r);
  fit(cloud.g);
  fit(cloud.b);
  fit(cloud.intensity);
  fit(cloud.nx);
  fit(cloud.ny);
  fit(cloud.nz);
  fit(cloud.classification);
  fit(cloud.las_info);
  fit(cloud.gps_time);
  for (auto& sf : cloud.scalar_fields) fit(sf.values);
}

std::string e57_truncated_error(uint64_t produced, uint64_t record_count, const std::string& path) {
  return "E57 compressed vector ends before its recordCount (" + std::to_string(produced) + " of " +
         std::to_string(record_count) + " records): " + path;
}

/// H-27b1: batches of an E57 file, scan by scan (see point_batch_reader.hpp).
class E57BatchReader final : public PointBatchReader {
public:
  E57BatchReader(std::unique_ptr<E57Source> s, std::string path) : s_(std::move(s)), path_(std::move(path)) {
    protos_.reserve(s_->scans.size());
    for (const auto& sc : s_->scans) protos_.push_back(sc.proto);
  }

  size_t scan_count() const override { return s_->scans.size(); }
  const PointCloud& prototype(size_t s) const override { return protos_[s]; }
  const PointBatchSchema& schema(size_t s) const override { return s_->scans[s].schema; }
  uint64_t record_count(size_t s) const override { return s_->scans[s].record_count; }

  void rewind() override {
    scan_ = 0;
    cursor_.reset();
    error_.clear();
    cancelled_ = false;
  }

  bool next(PointBatch& out, size_t max_points, const CancellationToken* cancel) override {
    error_.clear();
    cancelled_ = false;
    if (max_points == 0) max_points = 1;
    while (scan_ < s_->scans.size()) {
      const E57Scan& sc = s_->scans[scan_];
      if (!cursor_) cursor_ = std::make_unique<E57ScanCursor>(sc);
      if (cursor_->produced >= sc.record_count) {
        ++scan_;
        cursor_.reset();
        continue;
      }
      const uint64_t first = cursor_->produced;
      const uint64_t budget = std::min<uint64_t>(max_points, sc.record_count - first);
      PointCloud& c = out.cloud;
      c = PointCloud{};
      prepare_e57_columns(sc, static_cast<size_t>(budget), c);
      size_t n = 0;
      // A cancelled pump has consumed packets; restoring the snapshot (decoder buffers of about
      // one packet) leaves the reader where it was, as for the other formats. Without a token
      // there is nothing to restore, so no snapshot is taken (review F-04).
      std::optional<E57ScanCursor> saved;
      if (cancel) saved.emplace(*cursor_);
      const auto st = cursor_->pump(*s_->reader, budget, c, n, scratch_, cancel, nullptr, 0.0f, 0.0f);
      if (st == E57ScanCursor::Status::Cancelled || (cancel && cancel->is_cancelled())) {
        *cursor_ = std::move(*saved);
        cancelled_ = true;
        error_ = "E57 load cancelled";
        return false;
      }
      if (st == E57ScanCursor::Status::Truncated) {
        error_ = e57_truncated_error(cursor_->produced, sc.record_count, path_);
        return false;
      }
      fit_e57_columns(c, n);
      c.global_shift = cursor_->shift;
      protos_[scan_].global_shift = cursor_->shift;
      out.scan = scan_;
      out.first_record = first;
      out.record_count = cursor_->produced - first;
      return true;
    }
    return false;
  }

private:
  std::unique_ptr<E57Source> s_;
  std::string path_;
  std::vector<PointCloud> protos_;  // the scans' metadata, with the shift once it is known
  size_t scan_ = 0;
  std::unique_ptr<E57ScanCursor> cursor_;
  E57Scratch scratch_;
};

} // namespace

std::unique_ptr<PointBatchReader> open_e57_batch_reader(
    const std::string& path, const LoadOptions& opts, std::string& err) {
  auto s = std::make_unique<E57Source>();
  if (!open_e57_source(path, opts, *s, err)) return nullptr;
  return std::make_unique<E57BatchReader>(std::move(s), path);
}

LoadResult load_e57(
    const std::string& path,
    const LoadOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  const double t0 = now_seconds();
  LoadResult result;

  E57Source src;
  if (!open_e57_source(path, opts, src, result.error)) return result;

  const float per_scan = 0.7f / static_cast<float>(std::max<size_t>(1, src.child_count));
  for (size_t scan_idx = 0; scan_idx < src.scans.size(); ++scan_idx) {
    if (cancel && cancel->is_cancelled()) {
      result.cancelled = true;
      result.error = "E57 load cancelled";
      return result;
    }
    const E57Scan& sc = src.scans[scan_idx];
    PointCloud cloud = sc.proto;
    // Output columns sized for every record; invalid ones are compacted away as they stream.
    prepare_e57_columns(sc, static_cast<size_t>(sc.record_count), cloud);
    E57ScanCursor cur(sc);
    E57Scratch scratch;
    size_t n = 0;
    const auto st = cur.pump(*src.reader, sc.record_count, cloud, n, scratch, cancel, progress,
                             0.2f + per_scan * static_cast<float>(scan_idx), per_scan);
    if (st == E57ScanCursor::Status::Cancelled) {
      result.cancelled = true;
      result.error = "E57 load cancelled";
      return result;
    }
    if (st == E57ScanCursor::Status::Truncated) {
      result.error = e57_truncated_error(cur.produced, sc.record_count, path);
      return result;
    }
    cloud.global_shift = cur.shift;
    fit_e57_columns(cloud, n);
    cloud.las_meta.gps_time_shift = compute_gps_time_display_shift(cloud);
    if (n > 0) cloud.recompute_bounds();
    for (auto& sf : cloud.scalar_fields) sf.recompute_stats();

    result.clouds.push_back(std::move(cloud));
    if (progress) {
      progress->report(0.2f + 0.7f * static_cast<float>(scan_idx + 1) / std::max<size_t>(1, src.child_count),
                       "Loading E57 scans...");
    }
  }

  result.ok = true;
  result.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return result;
}

bool save_e57_multi(
    const std::vector<const PointCloud*>& clouds,
    const std::string& path,
    std::string* err,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  if (clouds.empty()) {
    if (err) *err = "Cannot save empty E57 cloud list";
    return false;
  }
  uint64_t total_points = 0;
  for (const PointCloud* cp : clouds) total_points += cp ? cp->size() : 0;
  // Encoding fills the in-memory page image (BL-030); flushing writes the staged file.
  WriteProgress wp(cancel, progress, "Encoding E57", total_points, 0.0f, 0.8f);
  wp.begin();
  uint64_t points_before = 0;

  E57PagedWriter writer;
  // Reserve 48-byte E57FileHeader
  uint8_t header[48]{};
  std::memcpy(header, "ASTM-E57", 8);
  const uint32_t major_ver = 1, minor_ver = 0;
  std::memcpy(header + 8, &major_ver, 4);
  std::memcpy(header + 12, &minor_ver, 4);
  std::memcpy(header + 40, &kE57PageSize, 8);
  writer.write(header, 48);

  struct WrittenScanInfo {
    uint64_t cv_phys_offset = 0;
    size_t record_count = 0;
    std::string guid;
    bool has_rgb = false;
    bool has_intensity = false;
    bool has_normals = false;
    bool has_timestamp = false;
    bool has_invalid_timestamp = false;        // BL-119: some values are missing (NaN)
    std::vector<LasColumn> las_cols;           // BL-118
    std::vector<const ScalarField*> fields;    // the other scalar fields (not TimeStamp)
    std::vector<std::string> field_names;      // their element names
    bool local_pose = false;  // H-11: scanner-local points + pose (else world points, no pose)
    AABB3d stored_bounds;     // bounds of the coordinates as written (cartesianBounds)
  };
  std::vector<WrittenScanInfo> scan_infos;
  scan_infos.reserve(clouds.size());

  // Write each scan's CompressedVector binary section
  for (size_t si = 0; si < clouds.size(); ++si) {
    if (si > 0) points_before += clouds[si - 1]->size();
    const PointCloud& c = *clouds[si];
    WrittenScanInfo info;
    info.record_count = c.size();
    info.guid = c.sensor.scan_guid.empty()
                    ? ("{CNORI-SCAN-0000-0000-00000000000" + std::to_string(si + 1) + "}")
                    : c.sensor.scan_guid;
    info.has_rgb = c.has_rgb();
    info.has_intensity = c.has_intensity();
    info.has_normals = c.has_normals();
    const ScalarField* sf_ts = c.find_scalar_field("TimeStamp");
    info.has_timestamp = (sf_ts != nullptr && sf_ts->values.size() == c.size());
    if (info.has_timestamp) {
      const float* ts = sf_ts->values.data();
      info.has_invalid_timestamp = std::any_of(ts, ts + c.size(), [](float v) { return !std::isfinite(v); });
    }
    info.las_cols = las_columns_to_write(c, true);
    info.fields = scalar_fields_to_write(c);
    std::erase(info.fields, sf_ts);
    {
      ColumnNameRules rules;
      rules.xml_name = true;
      rules.reserved = {"cartesianx", "cartesiany", "cartesianz", "cartesianinvalidstate", "sphericalrange",
                        "sphericalazimuth", "sphericalelevation", "sphericalinvalidstate", "rowindex", "columnindex",
                        "returnindex", "returncount", "intensity", "isintensityinvalid", "colorred", "colorgreen",
                        "colorblue", "iscolorinvalid", "timestamp", "istimestampinvalid", "normalx", "normaly", "normalz"};
      std::vector<std::string> taken;
      for (const LasColumn& lc : info.las_cols) taken.emplace_back(lc.name);
      info.field_names = scalar_column_names(info.fields, rules, taken);
    }
    // H-11: a rigid pose is written as the scan pose with scanner-local points (inverse pose),
    // so a re-import applies it exactly once. A non-rigid one cannot be an E57 pose.
    info.local_pose = c.sensor.has_pose && pose_is_rigid(c.sensor.transform);
    const Mat4 to_local = info.local_pose ? pose_inverse_rigid(c.sensor.transform) : Mat4{};

    // Align to 4 bytes logically before section
    const size_t pad4 = (4u - (writer.logical_pos() & 3u)) & 3u;
    if (pad4) writer.write_zeros(pad4);

    const uint64_t cv_logical_start = writer.logical_pos();
    info.cv_phys_offset = writer.current_physical_offset();

    // Write placeholder 32-byte CompressedVectorSectionHeader
    uint8_t cv_hdr[32]{};
    cv_hdr[0] = 1u;
    writer.write(cv_hdr, 32);

    const uint64_t data_phys_offset = writer.current_physical_offset();

    // Bytestreams: X(f64), Y(f64), Z(f64) [, intensity(f32)] [, R(u8), G(u8), B(u8)] [, nx(f32), ny(f32), nz(f32)] [, timeStamp(f32) [, isTimeStampInvalid(1 bit)]]
    // [, LAS record columns] [, scalar fields (f32)]
    const size_t extra_streams = info.las_cols.size() + info.fields.size();
    size_t point_bytes = 24u + (info.has_intensity ? 4u : 0u) + (info.has_rgb ? 3u : 0u) + (info.has_normals ? 12u : 0u) +
                         (info.has_timestamp ? 4u : 0u) + (info.has_invalid_timestamp ? 1u : 0u) + 4u * info.fields.size();
    for (const LasColumn& lc : info.las_cols) point_bytes += lc.size;
    if (extra_streams > 4000) {
      if (err) *err = "E57 can store at most 4000 scalar fields per scan: " + path;
      return false;
    }
    uint16_t bs_count = static_cast<uint16_t>(3u + extra_streams);
    if (info.has_intensity) bs_count += 1;
    if (info.has_rgb) bs_count += 3;
    if (info.has_normals) bs_count += 3;
    if (info.has_timestamp) bs_count += 1;
    if (info.has_invalid_timestamp) bs_count += 1;

    // A DataPacket holds at most 65536 bytes: 1024 points, fewer when there are many fields.
    const size_t kChunkPts = std::clamp<size_t>((65000u - 6u - bs_count * 2u) / point_bytes, 1u, 1024u);
    std::vector<std::pair<uint64_t, uint64_t>> index_entries;

    std::vector<double> bx(kChunkPts), by(kChunkPts), bz(kChunkPts);
    std::vector<float> lnx, lny, lnz;
    std::vector<uint8_t> las_bytes;
    std::vector<float> ts_out;       // BL-119: the values with 0 in place of the missing ones
    std::vector<uint8_t> ts_invalid;  // ... and their flags, 1 bit per point
    if (info.local_pose && info.has_normals) {
      lnx.resize(kChunkPts);
      lny.resize(kChunkPts);
      lnz.resize(kChunkPts);
    }
    for (size_t offset = 0; offset < c.size(); offset += kChunkPts) {
      if ((offset / kChunkPts) % 64 == 0 && !wp.poll(points_before + offset)) {
        if (err) *err = kWriteCancelled;
        return false;
      }
      const size_t cnt = std::min(kChunkPts, c.size() - offset);
      index_entries.emplace_back(static_cast<uint64_t>(offset), writer.current_physical_offset());

      for (size_t i = 0; i < cnt; ++i) {
        bx[i] = static_cast<double>(c.x[offset + i]) + c.global_shift[0];
        by[i] = static_cast<double>(c.y[offset + i]) + c.global_shift[1];
        bz[i] = static_cast<double>(c.z[offset + i]) + c.global_shift[2];
        if (info.local_pose) pose_apply_point(to_local, bx[i], by[i], bz[i]);
        if (std::isfinite(bx[i]) && std::isfinite(by[i]) && std::isfinite(bz[i])) {
          AABB3d& sb = info.stored_bounds;
          if (!sb.valid) {
            sb.min_x = sb.max_x = bx[i];
            sb.min_y = sb.max_y = by[i];
            sb.min_z = sb.max_z = bz[i];
            sb.valid = true;
          } else {
            sb.min_x = std::min(sb.min_x, bx[i]); sb.max_x = std::max(sb.max_x, bx[i]);
            sb.min_y = std::min(sb.min_y, by[i]); sb.max_y = std::max(sb.max_y, by[i]);
            sb.min_z = std::min(sb.min_z, bz[i]); sb.max_z = std::max(sb.max_z, bz[i]);
          }
        }
        if (!lnx.empty()) {
          double vx = c.nx[offset + i], vy = c.ny[offset + i], vz = c.nz[offset + i];
          pose_apply_vector(to_local, vx, vy, vz);
          lnx[i] = static_cast<float>(vx);
          lny[i] = static_cast<float>(vy);
          lnz[i] = static_cast<float>(vz);
        }
      }

      std::vector<uint16_t> bs_lens;
      bs_lens.reserve(bs_count);
      bs_lens.push_back(static_cast<uint16_t>(cnt * 8));
      bs_lens.push_back(static_cast<uint16_t>(cnt * 8));
      bs_lens.push_back(static_cast<uint16_t>(cnt * 8));
      if (info.has_intensity) bs_lens.push_back(static_cast<uint16_t>(cnt * 4));
      if (info.has_rgb) {
        bs_lens.push_back(static_cast<uint16_t>(cnt));
        bs_lens.push_back(static_cast<uint16_t>(cnt));
        bs_lens.push_back(static_cast<uint16_t>(cnt));
      }
      if (info.has_normals) {
        bs_lens.push_back(static_cast<uint16_t>(cnt * 4));
        bs_lens.push_back(static_cast<uint16_t>(cnt * 4));
        bs_lens.push_back(static_cast<uint16_t>(cnt * 4));
      }
      if (info.has_timestamp) bs_lens.push_back(static_cast<uint16_t>(cnt * 4));
      if (info.has_invalid_timestamp) {
        // The flags are one bit stream through all packets: a packet carries the bytes it completes,
        // the last one also the rest.
        const size_t end = offset + cnt;
        const size_t first_byte = offset / 8;
        const size_t end_byte = end == c.size() ? (end + 7) / 8 : end / 8;
        ts_invalid.assign(end_byte - first_byte, 0);
        for (size_t p = first_byte * 8; p < std::min(end_byte * 8, c.size()); ++p) {
          if (!std::isfinite(sf_ts->values[p])) ts_invalid[p / 8 - first_byte] |= static_cast<uint8_t>(1u << (p % 8));
        }
        ts_out.resize(cnt);
        for (size_t i = 0; i < cnt; ++i) {
          const float v = sf_ts->values[offset + i];
          ts_out[i] = std::isfinite(v) ? v : 0.0f;
        }
        bs_lens.push_back(static_cast<uint16_t>(ts_invalid.size()));
      }
      for (const LasColumn& lc : info.las_cols) bs_lens.push_back(static_cast<uint16_t>(cnt * lc.size));
      for (size_t f = 0; f < info.fields.size(); ++f) bs_lens.push_back(static_cast<uint16_t>(cnt * 4));

      size_t payload_bytes = 6u + bs_count * 2u;
      for (uint16_t l : bs_lens) payload_bytes += l;
      const size_t pkt_pad = (4u - (payload_bytes & 3u)) & 3u;
      const size_t pkt_len = payload_bytes + pkt_pad;

      uint8_t phdr[6]{};
      phdr[0] = 1u; // DataPacket
      phdr[1] = 0u;
      const uint16_t plen_m1 = static_cast<uint16_t>(pkt_len - 1u);
      std::memcpy(phdr + 2, &plen_m1, 2);
      std::memcpy(phdr + 4, &bs_count, 2);
      writer.write(phdr, 6);
      writer.write(bs_lens.data(), bs_count * 2u);

      writer.write(bx.data(), cnt * 8);
      writer.write(by.data(), cnt * 8);
      writer.write(bz.data(), cnt * 8);
      if (info.has_intensity) writer.write(c.intensity.data() + offset, cnt * 4);
      if (info.has_rgb) {
        writer.write(c.r.data() + offset, cnt);
        writer.write(c.g.data() + offset, cnt);
        writer.write(c.b.data() + offset, cnt);
      }
      if (info.has_normals && !lnx.empty()) {
        writer.write(lnx.data(), cnt * 4);
        writer.write(lny.data(), cnt * 4);
        writer.write(lnz.data(), cnt * 4);
      } else if (info.has_normals) {
        writer.write(c.nx.data() + offset, cnt * 4);
        writer.write(c.ny.data() + offset, cnt * 4);
        writer.write(c.nz.data() + offset, cnt * 4);
      }
      if (info.has_invalid_timestamp) {
        writer.write(ts_out.data(), cnt * 4);
        writer.write(ts_invalid.data(), ts_invalid.size());
      } else if (info.has_timestamp) {
        writer.write(sf_ts->values.data() + offset, cnt * 4);
      }
      for (const LasColumn& lc : info.las_cols) {
        las_bytes.resize(cnt * lc.size);
        for (size_t i = 0; i < cnt; ++i) las_column_bytes(c, lc, offset + i, las_bytes.data() + i * lc.size);
        writer.write(las_bytes.data(), las_bytes.size());
      }
      for (const ScalarField* sf : info.fields) writer.write(sf->values.data() + offset, cnt * 4);
      if (pkt_pad) writer.write_zeros(pkt_pad);
    }

    // IndexPacket (type 0): one packet holds at most 2048 entries. Beyond that, write no index
    // (indexPhysicalOffset = 0, as libE57Format does) rather than a truncated one (H-11).
    uint64_t index_phys_offset = 0;
    if (index_entries.size() <= 2048) {
      index_phys_offset = writer.current_physical_offset();
      const uint16_t entry_count = static_cast<uint16_t>(index_entries.size());
      const size_t idx_pkt_len = 16u + static_cast<size_t>(entry_count) * 16u;
      uint8_t ihdr[16]{};
      ihdr[0] = 0u; // IndexPacket
      const uint16_t iplen_m1 = static_cast<uint16_t>(idx_pkt_len - 1u);
      std::memcpy(ihdr + 2, &iplen_m1, 2);
      std::memcpy(ihdr + 4, &entry_count, 2);
      writer.write(ihdr, 16);
      for (uint16_t e = 0; e < entry_count; ++e) {
        writer.write(&index_entries[e].first, 8);
        writer.write(&index_entries[e].second, 8);
      }
    }

    const uint64_t sec_log_len = writer.logical_pos() - cv_logical_start;
    std::memcpy(cv_hdr + 8, &sec_log_len, 8);
    std::memcpy(cv_hdr + 16, &data_phys_offset, 8);
    std::memcpy(cv_hdr + 24, &index_phys_offset, 8);
    writer.patch(cv_logical_start, cv_hdr, 32);

    scan_infos.push_back(std::move(info));
  }

  // Emit ASTM E2807 XML section
  std::ostringstream xml;
  xml << std::setprecision(15);
  xml << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
  // BL-118: E57 allows further point fields in a declared namespace of their own.
  const bool any_named = std::any_of(scan_infos.begin(), scan_infos.end(), [](const WrittenScanInfo& i) {
    return !i.las_cols.empty() || !i.fields.empty();
  });
  xml << "<e57Root type=\"Structure\" xmlns=\"http://www.astm.org/COMMIT/E57/2010-e57-v1.0\" "
         "xmlns:nor=\"http://www.libe57.org/E57_NOR_surface_normals.txt\""
      << (any_named ? " xmlns:cnori=\"urn:comparanori:e57:scalar-fields:1\"" : "") << ">\n";
  xml << "  <formatName type=\"String\"><![CDATA[ASTM E57 3D Imaging Data File]]></formatName>\n";
  xml << "  <guid type=\"String\"><![CDATA[{CNORI-E57-ROOT-0001}]]></guid>\n";
  xml << "  <versionMajor type=\"Integer\">1</versionMajor>\n";
  xml << "  <versionMinor type=\"Integer\">0</versionMinor>\n";
  xml << "  <e57LibraryVersion type=\"String\"><![CDATA[ComparaNori Native E57 0.8.0]]></e57LibraryVersion>\n";
  xml << "  <data3D type=\"Vector\" allowHeterogeneousChildren=\"1\">\n";

  for (size_t si = 0; si < clouds.size(); ++si) {
    const PointCloud& c = *clouds[si];
    const auto& info = scan_infos[si];
    const AABB3d gb = info.stored_bounds;  // H-11: local when a pose is written
    xml << "    <vectorChild type=\"Structure\">\n";
    xml << "      <guid type=\"String\"><![CDATA[" << info.guid << "]]></guid>\n";
    xml << "      <name type=\"String\"><![CDATA[" << (c.name.empty() ? ("Scan_" + std::to_string(si)) : c.name) << "]]></name>\n";
    if (info.local_pose) {
      double qw = 1, qx = 0, qy = 0, qz = 0, tx = 0, ty = 0, tz = 0;
      mat4_to_quat_trans(c.sensor.transform, qw, qx, qy, qz, tx, ty, tz);
      xml << "      <pose type=\"Structure\">\n";
      xml << "        <rotation type=\"Structure\">\n";
      xml << "          <w type=\"Float\">" << qw << "</w>\n";
      xml << "          <x type=\"Float\">" << qx << "</x>\n";
      xml << "          <y type=\"Float\">" << qy << "</y>\n";
      xml << "          <z type=\"Float\">" << qz << "</z>\n";
      xml << "        </rotation>\n";
      xml << "        <translation type=\"Structure\">\n";
      xml << "          <x type=\"Float\">" << tx << "</x>\n";
      xml << "          <y type=\"Float\">" << ty << "</y>\n";
      xml << "          <z type=\"Float\">" << tz << "</z>\n";
      xml << "        </translation>\n";
      xml << "      </pose>\n";
    }
    if (gb.valid) {
      xml << "      <cartesianBounds type=\"Structure\">\n";
      xml << "        <xMinimum type=\"Float\">" << gb.min_x << "</xMinimum>\n";
      xml << "        <xMaximum type=\"Float\">" << gb.max_x << "</xMaximum>\n";
      xml << "        <yMinimum type=\"Float\">" << gb.min_y << "</yMinimum>\n";
      xml << "        <yMaximum type=\"Float\">" << gb.max_y << "</yMaximum>\n";
      xml << "        <zMinimum type=\"Float\">" << gb.min_z << "</zMinimum>\n";
      xml << "        <zMaximum type=\"Float\">" << gb.max_z << "</zMaximum>\n";
      xml << "      </cartesianBounds>\n";
    }
    xml << "      <points type=\"CompressedVector\" fileOffset=\"" << info.cv_phys_offset
        << "\" recordCount=\"" << info.record_count << "\">\n";
    xml << "        <prototype type=\"Structure\">\n";
    xml << "          <cartesianX type=\"Float\" precision=\"double\"/>\n";
    xml << "          <cartesianY type=\"Float\" precision=\"double\"/>\n";
    xml << "          <cartesianZ type=\"Float\" precision=\"double\"/>\n";
    if (info.has_intensity) xml << "          <intensity type=\"Float\" precision=\"single\"/>\n";
    if (info.has_rgb) {
      xml << "          <colorRed type=\"Integer\" minimum=\"0\" maximum=\"255\"/>\n";
      xml << "          <colorGreen type=\"Integer\" minimum=\"0\" maximum=\"255\"/>\n";
      xml << "          <colorBlue type=\"Integer\" minimum=\"0\" maximum=\"255\"/>\n";
    }
    if (info.has_normals) {
      xml << "          <nor:normalX type=\"Float\" precision=\"single\"/>\n";
      xml << "          <nor:normalY type=\"Float\" precision=\"single\"/>\n";
      xml << "          <nor:normalZ type=\"Float\" precision=\"single\"/>\n";
    }
    if (info.has_timestamp) xml << "          <timeStamp type=\"Float\" precision=\"single\"/>\n";
    if (info.has_invalid_timestamp) xml << "          <isTimeStampInvalid type=\"Integer\" minimum=\"0\" maximum=\"1\"/>\n";
    for (const LasColumn& lc : info.las_cols) {
      xml << "          <cnori:" << lc.name;
      switch (lc.type) {
        case LasColumnType::U8: xml << " type=\"Integer\" minimum=\"0\" maximum=\"255\"/>\n"; break;
        case LasColumnType::U16: xml << " type=\"Integer\" minimum=\"0\" maximum=\"65535\"/>\n"; break;
        case LasColumnType::F32: xml << " type=\"Float\" precision=\"single\"/>\n"; break;
        case LasColumnType::F64: xml << " type=\"Float\" precision=\"double\"/>\n"; break;
      }
    }
    for (const std::string& name : info.field_names) {
      xml << "          <cnori:" << name << " type=\"Float\" precision=\"single\"/>\n";
    }
    xml << "        </prototype>\n";
    xml << "        <codecs type=\"Vector\" allowHeterogeneousChildren=\"1\"/>\n";
    xml << "      </points>\n";
    xml << "    </vectorChild>\n";
  }
  xml << "  </data3D>\n";

  // Emit <images2D> if any scan carries spherical or pinhole image metadata
  bool any_images = false;
  for (const PointCloud* cp : clouds) {
    if (!cp->sensor.images.empty()) {
      any_images = true;
      break;
    }
  }
  if (any_images) {
    xml << "  <images2D type=\"Vector\" allowHeterogeneousChildren=\"1\">\n";
    for (size_t si = 0; si < clouds.size(); ++si) {
      const PointCloud& c = *clouds[si];
      const std::string& sguid = scan_infos[si].guid;
      for (size_t ii = 0; ii < c.sensor.images.size(); ++ii) {
        const auto& im = c.sensor.images[ii];
        xml << "    <vectorChild type=\"Structure\">\n";
        xml << "      <guid type=\"String\"><![CDATA["
            << (im.guid.empty() ? ("{CNORI-IMG-" + std::to_string(si) + "-" + std::to_string(ii) + "}") : im.guid)
            << "]]></guid>\n";
        xml << "      <name type=\"String\"><![CDATA[" << xml_escape(im.name) << "]]></name>\n";
        xml << "      <associatedData3DGuid type=\"String\"><![CDATA[" << sguid << "]]></associatedData3DGuid>\n";
        xml << "      <pose type=\"Structure\">\n";
        xml << "        <rotation type=\"Structure\">\n";
        xml << "          <w type=\"Float\">" << im.pose_rotation_quat[0] << "</w>\n";
        xml << "          <x type=\"Float\">" << im.pose_rotation_quat[1] << "</x>\n";
        xml << "          <y type=\"Float\">" << im.pose_rotation_quat[2] << "</y>\n";
        xml << "          <z type=\"Float\">" << im.pose_rotation_quat[3] << "</z>\n";
        xml << "        </rotation>\n";
        xml << "        <translation type=\"Structure\">\n";
        xml << "          <x type=\"Float\">" << im.pose_origin[0] << "</x>\n";
        xml << "          <y type=\"Float\">" << im.pose_origin[1] << "</y>\n";
        xml << "          <z type=\"Float\">" << im.pose_origin[2] << "</z>\n";
        xml << "        </translation>\n";
        xml << "      </pose>\n";
        if (im.representation == "pinhole") {
          xml << "      <pinholeRepresentation type=\"Structure\">\n";
          xml << "        <imageWidth type=\"Integer\">" << im.width << "</imageWidth>\n";
          xml << "        <imageHeight type=\"Integer\">" << im.height << "</imageHeight>\n";
          xml << "        <focalLength type=\"Float\">" << im.focal_length << "</focalLength>\n";
          xml << "        <pixelWidth type=\"Float\">" << im.pixel_width << "</pixelWidth>\n";
          xml << "        <pixelHeight type=\"Float\">" << im.pixel_height << "</pixelHeight>\n";
          xml << "      </pinholeRepresentation>\n";
        } else {
          xml << "      <sphericalRepresentation type=\"Structure\">\n";
          xml << "        <imageWidth type=\"Integer\">" << im.width << "</imageWidth>\n";
          xml << "        <imageHeight type=\"Integer\">" << im.height << "</imageHeight>\n";
          xml << "        <pixelWidth type=\"Float\">" << im.pixel_width << "</pixelWidth>\n";
          xml << "        <pixelHeight type=\"Float\">" << im.pixel_height << "</pixelHeight>\n";
          xml << "      </sphericalRepresentation>\n";
        }
        xml << "    </vectorChild>\n";
      }
    }
    xml << "  </images2D>\n";
  }

  xml << "</e57Root>\n";
  const std::string xml_str = xml.str();

  const uint64_t xml_phys_offset = writer.current_physical_offset();
  const uint64_t xml_logical_len = xml_str.size();
  writer.write(xml_str.data(), xml_str.size());

  writer.patch(24, &xml_phys_offset, sizeof(uint64_t));
  writer.patch(32, &xml_logical_len, sizeof(uint64_t));
  return writer.flush_to_file(path, err, cancel, progress, 0.8f, 1.0f);
}

bool save_e57(const PointCloud& cloud, const std::string& path, std::string* err,
              const CancellationToken* cancel, ProgressReporter* progress) {
  std::vector<const PointCloud*> one = {&cloud};
  return save_e57_multi(one, path, err, cancel, progress);
}

// =============================================================================
// PCL PCD v0.7 Reader & Writer (ASCII, Binary, Binary Compressed LZF)
// =============================================================================

namespace {

constexpr uint64_t kMaxLzfExpansion = 128;

struct PcdFieldSpec {
  std::string name;
  uint32_t size = 4;
  char type = 'F'; // 'F', 'U', 'I'
  uint32_t count = 1;
  size_t byte_offset = 0;
};

double read_pcd_scalar(const uint8_t* p, uint32_t sz, char t) noexcept {
  if (t == 'F') {
    if (sz == 4) {
      float v = 0;
      std::memcpy(&v, p, 4);
      return static_cast<double>(v);
    }
    if (sz == 8) {
      double v = 0;
      std::memcpy(&v, p, 8);
      return v;
    }
  } else if (t == 'U') {
    if (sz == 1) return static_cast<double>(p[0]);
    if (sz == 2) { uint16_t v = 0; std::memcpy(&v, p, 2); return static_cast<double>(v); }
    if (sz == 4) { uint32_t v = 0; std::memcpy(&v, p, 4); return static_cast<double>(v); }
  } else if (t == 'I') {
    if (sz == 1) return static_cast<double>(static_cast<int8_t>(p[0]));
    if (sz == 2) { int16_t v = 0; std::memcpy(&v, p, 2); return static_cast<double>(v); }
    if (sz == 4) { int32_t v = 0; std::memcpy(&v, p, 4); return static_cast<double>(v); }
  }
  return 0.0;
}

uint32_t read_pcd_rgb_u32(const uint8_t* p) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, p, 4);
  return u;
}

/// H-13: field sizes are 1/2/4/8 bytes with a count >= 1 (the readers read `size` bytes, rgb
/// reads 4), and the point count must fit in the bytes left before anything is allocated.
bool pcd_header_fits(const std::vector<PcdFieldSpec>& fields, int idx_rgb, const std::string& data_mode,
                     uint64_t points_count, uint64_t stride, uint64_t remaining, const std::string& path,
                     std::string& error) {
  for (const auto& f : fields) {
    const bool size_ok = f.size == 1 || f.size == 2 || f.size == 4 || f.size == 8;
    if (!size_ok || f.count == 0 || f.type == 0) {
      error = "Malformed PCD field spec (" + f.name + "): " + path;
      return false;
    }
  }
  if (idx_rgb >= 0 && fields[static_cast<size_t>(idx_rgb)].size != 4) {
    error = "PCD rgb field must be 4 bytes: " + path;
    return false;
  }
  uint64_t need = 0;
  bool fits = true;
  if (data_mode == "ascii") {
    fits = points_count <= (remaining + 1) / 2;
  } else if (data_mode == "binary") {
    fits = checked_mul(points_count, stride, need) && need <= remaining;
  } else if (data_mode == "binary_compressed") {
    // LZF expands at most ~88x; 128x per compressed byte is a safe upper bound.
    fits = checked_mul(points_count, stride, need) && need / kMaxLzfExpansion <= remaining;
  }
  if (!fits) error = "PCD point count exceeds the file size: " + path;
  return fits;
}


} // namespace

LoadResult load_pcd(
    const std::string& path,
    const LoadOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* /*progress*/) {
  const double t0 = now_seconds();
  LoadResult result;

  MappedFile mf;
  std::string err;
  if (!mf.open(path, &err)) {
    result.error = err;
    return result;
  }

  const char* data = reinterpret_cast<const char*>(mf.data());
  const size_t total_len = mf.size();
  size_t pos = 0;

  std::vector<std::string> field_names;
  std::vector<uint32_t> field_sizes;
  std::vector<char> field_types;
  std::vector<uint32_t> field_counts;
  size_t width = 0, height = 1, points_count = 0;
  std::string data_mode;
  bool has_viewpoint = false;
  double vp[7] = {0, 0, 0, 1, 0, 0, 0};

  while (pos < total_len) {
    size_t eol = pos;
    while (eol < total_len && data[eol] != '\n') ++eol;
    size_t line_end = eol;
    if (line_end > pos && data[line_end - 1] == '\r') --line_end;
    std::string line(data + pos, line_end - pos);
    pos = (eol < total_len) ? (eol + 1) : total_len;

    const std::string tline = trim_ws(line);
    if (tline.empty() || tline[0] == '#') continue;

    std::istringstream iss(tline);
    std::string key;
    iss >> key;
    const std::string lkey = to_lower_str(key);

    if (lkey == "fields") {
      std::string tok;
      while (iss >> tok) field_names.push_back(tok);
    } else if (lkey == "size") {
      std::string tok;
      uint64_t v = 0;
      while (iss >> tok) field_sizes.push_back(parse_u64(tok, v) && v <= 8 ? static_cast<uint32_t>(v) : 0u);
    } else if (lkey == "type") {
      std::string tok;
      while (iss >> tok) field_types.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(tok[0]))));
    } else if (lkey == "count") {
      std::string tok;
      uint64_t v = 0;
      while (iss >> tok) field_counts.push_back(parse_u64(tok, v) && v <= 65536 ? static_cast<uint32_t>(v) : 0u);
    } else if (lkey == "width" || lkey == "height" || lkey == "points") {
      // H-13: strict unsigned parse; a malformed number fails the header instead of wrapping.
      std::string tok;
      uint64_t v = 0;
      iss >> tok;
      if (!parse_u64(tok, v) || v > SIZE_MAX / 64) {
        result.error = "Malformed PCD header (" + lkey + "): " + path;
        return result;
      }
      (lkey == "width" ? width : lkey == "height" ? height : points_count) = static_cast<size_t>(v);
    } else if (lkey == "viewpoint") {
      for (int i = 0; i < 7; ++i) iss >> vp[i];
      has_viewpoint = true;
    } else if (lkey == "data") {
      iss >> data_mode;
      data_mode = to_lower_str(data_mode);
      break;
    }
  }

  if (points_count == 0) {
    uint64_t wh = 0;
    if (!checked_mul(width, height, wh) || wh > SIZE_MAX / 64) {
      result.error = "Malformed PCD header (width x height): " + path;
      return result;
    }
    points_count = static_cast<size_t>(wh);
  }
  if (field_names.empty() || field_sizes.size() != field_names.size() || field_types.size() != field_names.size()) {
    result.error = "Malformed PCD header: " + path;
    return result;
  }
  if (field_counts.size() != field_names.size()) {
    field_counts.assign(field_names.size(), 1u);
  }

  std::vector<PcdFieldSpec> fields(field_names.size());
  size_t stride = 0;
  int idx_x = -1, idx_y = -1, idx_z = -1;
  int idx_nx = -1, idx_ny = -1, idx_nz = -1;
  int idx_rgb = -1, idx_int = -1, idx_cls = -1;
  std::vector<int> extra_fields;

  for (size_t i = 0; i < field_names.size(); ++i) {
    fields[i] = {field_names[i], field_sizes[i], field_types[i], field_counts[i], stride};
    stride += static_cast<size_t>(fields[i].size) * fields[i].count;
    const std::string fn = to_lower_str(fields[i].name);  // scalar fields keep their own spelling
    if (fn == "x") idx_x = static_cast<int>(i);
    else if (fn == "y") idx_y = static_cast<int>(i);
    else if (fn == "z") idx_z = static_cast<int>(i);
    else if (fn == "normal_x" || fn == "nx") idx_nx = static_cast<int>(i);
    else if (fn == "normal_y" || fn == "ny") idx_ny = static_cast<int>(i);
    else if (fn == "normal_z" || fn == "nz") idx_nz = static_cast<int>(i);
    else if (fn == "rgb" || fn == "rgba") idx_rgb = static_cast<int>(i);
    else if (fn == "intensity") idx_int = static_cast<int>(i);
    else if (fn == "label" || fn == "classification") idx_cls = static_cast<int>(i);
    else if (fn != "_") extra_fields.push_back(static_cast<int>(i));
  }

  if (idx_x < 0 || idx_y < 0 || idx_z < 0) {
    result.error = "PCD file missing x/y/z fields: " + path;
    return result;
  }
  if (!pcd_header_fits(fields, idx_rgb, data_mode, points_count, stride, total_len - pos, path, result.error)) {
    return result;
  }
  PointCloud cloud;
  cloud.name = utf8_stem(path);
  cloud.source_path = path;
  if (has_viewpoint) {
    cloud.sensor.has_pose = true;
    cloud.sensor.origin = {vp[0], vp[1], vp[2]};
    quat_trans_to_mat4(vp[3], vp[4], vp[5], vp[6], vp[0], vp[1], vp[2], cloud.sensor.transform);
  }
  cloud.sensor.grid_cols = static_cast<uint32_t>(width);
  cloud.sensor.grid_rows = static_cast<uint32_t>(height);

  cloud.resize_xyz_uninitialized(points_count);
  if (idx_rgb >= 0) cloud.enable_rgb_uninitialized(points_count);
  if (idx_nx >= 0 && idx_ny >= 0 && idx_nz >= 0) cloud.enable_normals_uninitialized(points_count);
  if (idx_int >= 0) cloud.enable_intensity_uninitialized(points_count);
  if (idx_cls >= 0) cloud.enable_classification_uninitialized(points_count);
  // BL-118: LAS record fields (name and type as our writer stores them) go to their own columns.
  std::vector<BuiltinScalarKind> extra_las;
  std::vector<BuiltinScalarKind> las_kinds;
  for (int ef : extra_fields) {
    const PcdFieldSpec& f = fields[static_cast<size_t>(ef)];
    const LasColumn* c = find_las_column(f.name);
    const bool typed = c && f.count == 1 && f.size == c->size &&
                       f.type == (c->type == LasColumnType::U8 || c->type == LasColumnType::U16 ? 'U' : 'F');
    if (typed && std::find(las_kinds.begin(), las_kinds.end(), c->kind) == las_kinds.end()) {
      extra_las.push_back(c->kind);
      las_kinds.push_back(c->kind);
    } else {
      extra_las.push_back(BuiltinScalarKind::None);
      cloud.add_scalar_field(f.name, points_count);
    }
  }
  const LasColumnOut las_out = make_las_column_out(las_kinds, points_count, cloud);
  std::vector<float*> extra_sf;
  for (size_t e = 0, f = 0; e < extra_fields.size(); ++e) {
    extra_sf.push_back(extra_las[e] == BuiltinScalarKind::None ? cloud.scalar_fields[f++].values.data() : nullptr);
  }
  const auto store_extra = [&](size_t e, size_t i, double v) {
    if (extra_sf[e]) extra_sf[e][i] = static_cast<float>(v);
    else store_las_value(las_out, extra_las[e], i, v);
  };

  bool shift_set = !opts.auto_global_shift;

  if (data_mode == "ascii") {
    size_t out_i = 0;
    const char* cur = data + pos;
    const char* end = data + total_len;
    std::vector<double> col_vals(fields.size(), 0.0);

    while (cur < end && out_i < points_count) {
      if (cancel && (out_i & 0xFFFFu) == 0 && cancel->is_cancelled()) {
        result.cancelled = true;
        result.error = "PCD load cancelled";
        return result;
      }
      const char* nl = cur;
      while (nl < end && *nl != '\n') ++nl;
      const char* p = cur;
      cur = (nl < end) ? (nl + 1) : end;

      while (p < nl && std::isspace(static_cast<unsigned char>(*p))) ++p;
      if (p >= nl || *p == '#') continue;

      size_t col = 0;
      while (p < nl && col < fields.size()) {
        while (p < nl && std::isspace(static_cast<unsigned char>(*p))) ++p;
        if (p >= nl) break;
        const char* tok_start = p;
        while (p < nl && !std::isspace(static_cast<unsigned char>(*p))) ++p;
        double val = 0.0;
        fast_float::from_chars(tok_start, p, val);
        col_vals[col++] = val;
      }
      if (col < 3) continue;

      const double gx = col_vals[idx_x];
      const double gy = col_vals[idx_y];
      const double gz = col_vals[idx_z];
      if (!shift_set && std::isfinite(gx) && std::isfinite(gy) && std::isfinite(gz)) {
        cloud.global_shift = compute_auto_global_shift(gx, gy, gz);
        shift_set = true;
      }
      cloud.x[out_i] = static_cast<float>(gx - cloud.global_shift[0]);
      cloud.y[out_i] = static_cast<float>(gy - cloud.global_shift[1]);
      cloud.z[out_i] = static_cast<float>(gz - cloud.global_shift[2]);
      if (idx_rgb >= 0) {
        uint32_t u = 0;
        if (fields[idx_rgb].type == 'F') {
          const float f = static_cast<float>(col_vals[idx_rgb]);
          std::memcpy(&u, &f, 4);
        } else {
          u = static_cast<uint32_t>(col_vals[idx_rgb]);
        }
        cloud.r[out_i] = static_cast<uint8_t>((u >> 16) & 0xFFu);
        cloud.g[out_i] = static_cast<uint8_t>((u >> 8) & 0xFFu);
        cloud.b[out_i] = static_cast<uint8_t>(u & 0xFFu);
      }
      if (idx_nx >= 0 && idx_ny >= 0 && idx_nz >= 0) {
        cloud.nx[out_i] = static_cast<float>(col_vals[idx_nx]);
        cloud.ny[out_i] = static_cast<float>(col_vals[idx_ny]);
        cloud.nz[out_i] = static_cast<float>(col_vals[idx_nz]);
      }
      if (idx_int >= 0) cloud.intensity[out_i] = static_cast<float>(col_vals[idx_int]);
      if (idx_cls >= 0) cloud.classification[out_i] = static_cast<uint8_t>(col_vals[idx_cls]);
      for (size_t e = 0; e < extra_fields.size(); ++e) {
        store_extra(e, out_i, col_vals[extra_fields[e]]);
      }
      ++out_i;
    }
    if (out_i < points_count) {
      cloud.resize_xyz_uninitialized(out_i);
      if (cloud.has_rgb()) cloud.enable_rgb_uninitialized(out_i);
      if (cloud.has_normals()) cloud.enable_normals_uninitialized(out_i);
      if (cloud.has_intensity()) cloud.enable_intensity_uninitialized(out_i);
      if (cloud.has_classification()) cloud.enable_classification_uninitialized(out_i);
      if (!cloud.las_info.empty()) cloud.las_info.resize_uninitialized(out_i);
      if (!cloud.gps_time.empty()) cloud.gps_time.resize_uninitialized(out_i);
      for (auto& sf : cloud.scalar_fields) sf.values.resize_uninitialized(out_i);
    }
  } else if (data_mode == "binary") {
    const uint8_t* bin = mf.data() + pos;
    const size_t avail = total_len - pos;
    if (avail < points_count * stride) {
      result.error = "PCD binary payload truncated";
      return result;
    }
    for (size_t i = 0; i < points_count; ++i) {
      const uint8_t* row = bin + i * stride;
      const double gx = read_pcd_scalar(row + fields[idx_x].byte_offset, fields[idx_x].size, fields[idx_x].type);
      const double gy = read_pcd_scalar(row + fields[idx_y].byte_offset, fields[idx_y].size, fields[idx_y].type);
      const double gz = read_pcd_scalar(row + fields[idx_z].byte_offset, fields[idx_z].size, fields[idx_z].type);
      if (!shift_set && std::isfinite(gx) && std::isfinite(gy) && std::isfinite(gz)) {
        cloud.global_shift = compute_auto_global_shift(gx, gy, gz);
        shift_set = true;
      }
      cloud.x[i] = static_cast<float>(gx - cloud.global_shift[0]);
      cloud.y[i] = static_cast<float>(gy - cloud.global_shift[1]);
      cloud.z[i] = static_cast<float>(gz - cloud.global_shift[2]);
      if (idx_rgb >= 0) {
        const uint32_t u = read_pcd_rgb_u32(row + fields[idx_rgb].byte_offset);
        cloud.r[i] = static_cast<uint8_t>((u >> 16) & 0xFFu);
        cloud.g[i] = static_cast<uint8_t>((u >> 8) & 0xFFu);
        cloud.b[i] = static_cast<uint8_t>(u & 0xFFu);
      }
      if (idx_nx >= 0 && idx_ny >= 0 && idx_nz >= 0) {
        cloud.nx[i] = static_cast<float>(read_pcd_scalar(row + fields[idx_nx].byte_offset, fields[idx_nx].size, fields[idx_nx].type));
        cloud.ny[i] = static_cast<float>(read_pcd_scalar(row + fields[idx_ny].byte_offset, fields[idx_ny].size, fields[idx_ny].type));
        cloud.nz[i] = static_cast<float>(read_pcd_scalar(row + fields[idx_nz].byte_offset, fields[idx_nz].size, fields[idx_nz].type));
      }
      if (idx_int >= 0) {
        cloud.intensity[i] = static_cast<float>(read_pcd_scalar(row + fields[idx_int].byte_offset, fields[idx_int].size, fields[idx_int].type));
      }
      if (idx_cls >= 0) {
        cloud.classification[i] = static_cast<uint8_t>(read_pcd_scalar(row + fields[idx_cls].byte_offset, fields[idx_cls].size, fields[idx_cls].type));
      }
      for (size_t e = 0; e < extra_fields.size(); ++e) {
        const auto& ef = fields[extra_fields[e]];
        store_extra(e, i, read_pcd_scalar(row + ef.byte_offset, ef.size, ef.type));
      }
    }
  } else if (data_mode == "binary_compressed") {
    if (total_len - pos < 8) {
      result.error = "PCD binary_compressed header truncated";
      return result;
    }
    uint32_t comp_size = 0, uncomp_size = 0;
    std::memcpy(&comp_size, mf.data() + pos, 4);
    std::memcpy(&uncomp_size, mf.data() + pos + 4, 4);
    if (total_len - pos - 8 < comp_size || uncomp_size < points_count * stride ||
        uncomp_size / kMaxLzfExpansion > comp_size) {
      result.error = "PCD binary_compressed payload invalid size";
      return result;
    }
    std::vector<uint8_t> uncomp(uncomp_size);
    if (!lzf_decompress(mf.data() + pos + 8, comp_size, uncomp.data(), uncomp_size)) {
      result.error = "PCD LZF decompression failed";
      return result;
    }
    // PCD binary_compressed stores data column-major (field 0 for all points, then field 1...)
    std::vector<size_t> col_offsets(fields.size(), 0);
    size_t acc = 0;
    for (size_t f = 0; f < fields.size(); ++f) {
      col_offsets[f] = acc;
      acc += static_cast<size_t>(fields[f].size) * fields[f].count * points_count;
    }
    for (size_t i = 0; i < points_count; ++i) {
      const double gx = read_pcd_scalar(uncomp.data() + col_offsets[idx_x] + i * fields[idx_x].size, fields[idx_x].size, fields[idx_x].type);
      const double gy = read_pcd_scalar(uncomp.data() + col_offsets[idx_y] + i * fields[idx_y].size, fields[idx_y].size, fields[idx_y].type);
      const double gz = read_pcd_scalar(uncomp.data() + col_offsets[idx_z] + i * fields[idx_z].size, fields[idx_z].size, fields[idx_z].type);
      if (!shift_set && std::isfinite(gx) && std::isfinite(gy) && std::isfinite(gz)) {
        cloud.global_shift = compute_auto_global_shift(gx, gy, gz);
        shift_set = true;
      }
      cloud.x[i] = static_cast<float>(gx - cloud.global_shift[0]);
      cloud.y[i] = static_cast<float>(gy - cloud.global_shift[1]);
      cloud.z[i] = static_cast<float>(gz - cloud.global_shift[2]);
      if (idx_rgb >= 0) {
        const uint32_t u = read_pcd_rgb_u32(uncomp.data() + col_offsets[idx_rgb] + i * fields[idx_rgb].size);
        cloud.r[i] = static_cast<uint8_t>((u >> 16) & 0xFFu);
        cloud.g[i] = static_cast<uint8_t>((u >> 8) & 0xFFu);
        cloud.b[i] = static_cast<uint8_t>(u & 0xFFu);
      }
      if (idx_nx >= 0 && idx_ny >= 0 && idx_nz >= 0) {
        cloud.nx[i] = static_cast<float>(read_pcd_scalar(uncomp.data() + col_offsets[idx_nx] + i * fields[idx_nx].size, fields[idx_nx].size, fields[idx_nx].type));
        cloud.ny[i] = static_cast<float>(read_pcd_scalar(uncomp.data() + col_offsets[idx_ny] + i * fields[idx_ny].size, fields[idx_ny].size, fields[idx_ny].type));
        cloud.nz[i] = static_cast<float>(read_pcd_scalar(uncomp.data() + col_offsets[idx_nz] + i * fields[idx_nz].size, fields[idx_nz].size, fields[idx_nz].type));
      }
      if (idx_int >= 0) {
        cloud.intensity[i] = static_cast<float>(read_pcd_scalar(uncomp.data() + col_offsets[idx_int] + i * fields[idx_int].size, fields[idx_int].size, fields[idx_int].type));
      }
      if (idx_cls >= 0) {
        cloud.classification[i] = static_cast<uint8_t>(read_pcd_scalar(uncomp.data() + col_offsets[idx_cls] + i * fields[idx_cls].size, fields[idx_cls].size, fields[idx_cls].type));
      }
      for (size_t e = 0; e < extra_fields.size(); ++e) {
        const int fi = extra_fields[e];
        store_extra(e, i,
            read_pcd_scalar(uncomp.data() + col_offsets[fi] + i * fields[fi].size, fields[fi].size, fields[fi].type));
      }
    }
  } else {
    result.error = "Unsupported PCD DATA mode: " + data_mode;
    return result;
  }

  for (auto& sf : cloud.scalar_fields) sf.recompute_stats();
  cloud.las_meta.gps_time_shift = compute_gps_time_display_shift(cloud);
  cloud.recompute_bounds();
  result.clouds.push_back(std::move(cloud));
  result.ok = true;
  result.elapsed_ms = (now_seconds() - t0) * 1000.0;
  return result;
}

bool save_pcd(
    const PointCloud& cloud,
    const std::string& path,
    bool binary,
    bool compressed,
    std::string* err,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  StagedFile staged(path);
  std::ofstream ofs(staged.temp_path(), std::ios::binary | std::ios::trunc);
  if (!ofs) {
    if (err) *err = "Failed to open PCD output file: " + path;
    return false;
  }
  WriteProgress wp(cancel, progress, "Writing PCD", cloud.size());
  wp.begin();

  const bool has_rgb = cloud.has_rgb();
  const bool has_int = cloud.has_intensity();
  const bool has_nrm = cloud.has_normals();
  const bool has_cls = cloud.has_classification();
  const bool use_double_xyz =
      needs_global_shift(cloud.global_shift[0], cloud.global_shift[1], cloud.global_shift[2]);

  const std::vector<LasColumn> las_cols = las_columns_to_write(cloud, false);  // `label` is the classification
  const std::vector<const ScalarField*> fields = scalar_fields_to_write(cloud);
  std::vector<std::string> taken;
  for (const LasColumn& c : las_cols) taken.emplace_back(c.name);
  ColumnNameRules rules;
  rules.reserved = {"x", "y", "z", "normal_x", "nx", "normal_y", "ny", "normal_z", "nz", "rgb", "rgba", "intensity",
                    "label", "classification", "_"};
  const std::vector<std::string> field_names = scalar_column_names(fields, rules, taken);

  std::ostringstream hdr;
  hdr << "# .PCD v0.7 - Point Cloud Data file format (ComparaNori)\n";
  hdr << "VERSION 0.7\n";
  hdr << "FIELDS x y z";
  if (has_rgb) hdr << " rgb";
  if (has_int) hdr << " intensity";
  if (has_nrm) hdr << " normal_x normal_y normal_z";
  if (has_cls) hdr << " label";
  for (const LasColumn& c : las_cols) hdr << ' ' << c.name;
  for (const std::string& name : field_names) hdr << ' ' << name;
  hdr << "\nSIZE " << (use_double_xyz ? "8 8 8" : "4 4 4");
  if (has_rgb) hdr << " 4";
  if (has_int) hdr << " 4";
  if (has_nrm) hdr << " 4 4 4";
  if (has_cls) hdr << " 4";
  for (const LasColumn& c : las_cols) hdr << ' ' << c.size;
  for (size_t f = 0; f < fields.size(); ++f) hdr << " 4";
  hdr << "\nTYPE F F F";
  if (has_rgb) hdr << " U";
  if (has_int) hdr << " F";
  if (has_nrm) hdr << " F F F";
  if (has_cls) hdr << " U";
  for (const LasColumn& c : las_cols) hdr << (c.type == LasColumnType::U8 || c.type == LasColumnType::U16 ? " U" : " F");
  for (size_t f = 0; f < fields.size(); ++f) hdr << " F";
  hdr << "\nCOUNT 1 1 1";
  if (has_rgb) hdr << " 1";
  if (has_int) hdr << " 1";
  if (has_nrm) hdr << " 1 1 1";
  if (has_cls) hdr << " 1";
  for (size_t f = 0; f < las_cols.size() + fields.size(); ++f) hdr << " 1";
  hdr << "\nWIDTH " << cloud.size() << "\n";
  hdr << "HEIGHT 1\n";

  double qw = 1, qx = 0, qy = 0, qz = 0, tx = 0, ty = 0, tz = 0;
  if (cloud.sensor.has_pose) {
    mat4_to_quat_trans(cloud.sensor.transform, qw, qx, qy, qz, tx, ty, tz);
  }
  hdr << std::setprecision(9) << "VIEWPOINT " << tx << " " << ty << " " << tz << " "
      << qw << " " << qx << " " << qy << " " << qz << "\n";
  hdr << "POINTS " << cloud.size() << "\n";
  hdr << "DATA " << (compressed ? "binary_compressed" : (binary ? "binary" : "ascii")) << "\n";

  const std::string hstr = hdr.str();
  ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));

  const size_t n = cloud.size();
  if (!binary && !compressed) {
    std::ostringstream line;
    line << std::setprecision(use_double_xyz ? 12 : 7);
    for (size_t i = 0; i < n; ++i) {
      if (!wp.keep_going(i)) {
        if (err) *err = kWriteCancelled;
        return false;
      }
      line.str("");
      line.clear();
      line << (static_cast<double>(cloud.x[i]) + cloud.global_shift[0]) << ' '
           << (static_cast<double>(cloud.y[i]) + cloud.global_shift[1]) << ' '
           << (static_cast<double>(cloud.z[i]) + cloud.global_shift[2]);
      if (has_rgb) {
        const uint32_t rgb = (static_cast<uint32_t>(cloud.r[i]) << 16) |
                             (static_cast<uint32_t>(cloud.g[i]) << 8) |
                             static_cast<uint32_t>(cloud.b[i]);
        line << ' ' << rgb;
      }
      if (has_int) line << ' ' << cloud.intensity[i];
      if (has_nrm) line << ' ' << cloud.nx[i] << ' ' << cloud.ny[i] << ' ' << cloud.nz[i];
      if (has_cls) line << ' ' << static_cast<uint32_t>(cloud.classification[i]);
      char txt[32];
      for (const LasColumn& c : las_cols) {
        las_column_text(cloud, c, i, txt);
        line << ' ' << txt;
      }
      for (const ScalarField* sf : fields) {
        float_text(sf->values[i], txt, sizeof(txt));
        line << ' ' << txt;
      }
      line << '\n';
      const std::string s = line.str();
      ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    }
  } else if (compressed) {
    // Column-major SoA layout -> LZF compress
    std::vector<uint8_t> uncomp;
    const size_t xyz_sz = use_double_xyz ? 8 : 4;
    size_t stride = xyz_sz * 3 + (has_rgb ? 4 : 0) + (has_int ? 4 : 0) + (has_nrm ? 12 : 0) + (has_cls ? 4 : 0) +
                    4 * fields.size();
    for (const LasColumn& c : las_cols) stride += c.size;
    if (n > UINT32_MAX / stride) {  // the format's sizes are 32-bit: a larger cloud would wrap
      if (err) *err = "PCD binary_compressed holds at most 4 GB of points; save as binary PCD: " + path;
      return false;
    }
    uncomp.reserve(n * stride);
    auto append_bytes = [&](const void* src, size_t len) {
      const auto* b = static_cast<const uint8_t*>(src);
      uncomp.insert(uncomp.end(), b, b + len);
    };
    // Progress (in point units of `wp`): packing [0, 0.3 n], LZF [0.3 n, 0.95 n], writing to n.
    // Packing polls every 65,536 points of each per-point loop.
    const size_t pack_loops = (use_double_xyz ? 3u : 0u) + (has_rgb ? 1u : 0u) + (has_cls ? 1u : 0u) + las_cols.size();
    size_t loop_idx = 0;
    const auto pack_ok = [&](size_t i) {
      if ((i & 0xFFFFu) != 0) return true;
      const double frac = (static_cast<double>(loop_idx) + static_cast<double>(i) / static_cast<double>(n)) /
                          static_cast<double>(std::max<size_t>(pack_loops, 1));
      return wp.poll(static_cast<uint64_t>(0.3 * frac * static_cast<double>(n)));
    };
    if (use_double_xyz) {
      std::vector<double> col(n);
      for (int axis = 0; axis < 3; ++axis, ++loop_idx) {
        const auto& src = axis == 0 ? cloud.x : (axis == 1 ? cloud.y : cloud.z);
        const double shift = cloud.global_shift[static_cast<size_t>(axis)];
        for (size_t i = 0; i < n; ++i) {
          if (!pack_ok(i)) {
            if (err) *err = kWriteCancelled;
            return false;
          }
          col[i] = static_cast<double>(src[i]) + shift;
        }
        append_bytes(col.data(), n * 8);
      }
    } else {
      append_bytes(cloud.x.data(), n * 4);
      append_bytes(cloud.y.data(), n * 4);
      append_bytes(cloud.z.data(), n * 4);
    }
    if (has_rgb) {
      std::vector<uint32_t> col(n);
      for (size_t i = 0; i < n; ++i) {
        if (!pack_ok(i)) {
          if (err) *err = kWriteCancelled;
          return false;
        }
        col[i] = (static_cast<uint32_t>(cloud.r[i]) << 16) |
                 (static_cast<uint32_t>(cloud.g[i]) << 8) |
                 static_cast<uint32_t>(cloud.b[i]);
      }
      append_bytes(col.data(), n * 4);
      ++loop_idx;
    }
    if (has_int) append_bytes(cloud.intensity.data(), n * 4);
    if (has_nrm) {
      append_bytes(cloud.nx.data(), n * 4);
      append_bytes(cloud.ny.data(), n * 4);
      append_bytes(cloud.nz.data(), n * 4);
    }
    if (has_cls) {
      std::vector<uint32_t> col(n);
      for (size_t i = 0; i < n; ++i) {
        if (!pack_ok(i)) {
          if (err) *err = kWriteCancelled;
          return false;
        }
        col[i] = cloud.classification[i];
      }
      append_bytes(col.data(), n * 4);
      ++loop_idx;
    }
    for (const LasColumn& c : las_cols) {
      std::vector<uint8_t> col(n * c.size);
      for (size_t i = 0; i < n; ++i) {
        if (!pack_ok(i)) {
          if (err) *err = kWriteCancelled;
          return false;
        }
        las_column_bytes(cloud, c, i, col.data() + i * c.size);
      }
      append_bytes(col.data(), col.size());
      ++loop_idx;
    }
    for (const ScalarField* sf : fields) append_bytes(sf->values.data(), n * 4);

    const double usz_d = static_cast<double>(std::max<size_t>(uncomp.size(), 1));
    const std::function<bool(size_t)> lzf_poll = [&](size_t done_bytes) {
      const double frac = 0.3 + 0.65 * static_cast<double>(done_bytes) / usz_d;
      return wp.poll(static_cast<uint64_t>(frac * static_cast<double>(n)));
    };
    bool lzf_stopped = false;
    const std::vector<uint8_t> comp = lzf_compress(uncomp.data(), uncomp.size(), &lzf_poll, &lzf_stopped);
    if (lzf_stopped || wp.cancelled()) {
      if (err) *err = kWriteCancelled;
      return false;
    }
    const uint32_t csz = static_cast<uint32_t>(comp.size());
    const uint32_t usz = static_cast<uint32_t>(uncomp.size());
    ofs.write(reinterpret_cast<const char*>(&csz), 4);
    ofs.write(reinterpret_cast<const char*>(&usz), 4);
    if (!comp.empty()) {
      ofs.write(reinterpret_cast<const char*>(comp.data()), static_cast<std::streamsize>(comp.size()));
    }
  } else {
    // Interleaved binary
    for (size_t i = 0; i < n; ++i) {
      if (!wp.keep_going(i)) {
        if (err) *err = kWriteCancelled;
        return false;
      }
      if (use_double_xyz) {
        const double gx = static_cast<double>(cloud.x[i]) + cloud.global_shift[0];
        const double gy = static_cast<double>(cloud.y[i]) + cloud.global_shift[1];
        const double gz = static_cast<double>(cloud.z[i]) + cloud.global_shift[2];
        ofs.write(reinterpret_cast<const char*>(&gx), 8);
        ofs.write(reinterpret_cast<const char*>(&gy), 8);
        ofs.write(reinterpret_cast<const char*>(&gz), 8);
      } else {
        ofs.write(reinterpret_cast<const char*>(&cloud.x[i]), 4);
        ofs.write(reinterpret_cast<const char*>(&cloud.y[i]), 4);
        ofs.write(reinterpret_cast<const char*>(&cloud.z[i]), 4);
      }
      if (has_rgb) {
        const uint32_t rgb = (static_cast<uint32_t>(cloud.r[i]) << 16) |
                             (static_cast<uint32_t>(cloud.g[i]) << 8) |
                             static_cast<uint32_t>(cloud.b[i]);
        ofs.write(reinterpret_cast<const char*>(&rgb), 4);
      }
      if (has_int) ofs.write(reinterpret_cast<const char*>(&cloud.intensity[i]), 4);
      if (has_nrm) {
        ofs.write(reinterpret_cast<const char*>(&cloud.nx[i]), 4);
        ofs.write(reinterpret_cast<const char*>(&cloud.ny[i]), 4);
        ofs.write(reinterpret_cast<const char*>(&cloud.nz[i]), 4);
      }
      if (has_cls) {
        const uint32_t cls = cloud.classification[i];
        ofs.write(reinterpret_cast<const char*>(&cls), 4);
      }
      for (const LasColumn& c : las_cols) {
        uint8_t v[8];
        las_column_bytes(cloud, c, i, v);
        ofs.write(reinterpret_cast<const char*>(v), static_cast<std::streamsize>(c.size));
      }
      for (const ScalarField* sf : fields) ofs.write(reinterpret_cast<const char*>(&sf->values[i]), 4);
    }
  }

  ofs.close();
  if (!ofs) {
    if (err) *err = "Failed while writing PCD: " + path;
    return false;
  }
  return wp.commit(staged, err);
}

} // namespace cnori
