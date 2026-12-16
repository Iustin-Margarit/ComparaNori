#pragma once
// A minimal E57 writer, straight from ASTM E2807, independent of our own writer (H-11b; shared
// with the H-27b1 batch-reader tests).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace e57test {

inline uint32_t crc32c(const uint8_t* d, size_t n) {
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; ++i) {
    crc ^= d[i];
    for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0x82F63B78u & (0u - (crc & 1u)));
  }
  return ~crc;
}

inline uint64_t phys_of(uint64_t logical) { return logical / 1020 * 1024 + logical % 1020; }

struct BitWriter {
  std::vector<uint8_t> bytes;
  size_t nbits = 0;
  void put(uint64_t v, unsigned w) {
    for (unsigned b = 0; b < w; ++b, ++nbits) {
      if ((nbits & 7u) == 0) bytes.push_back(0);
      if ((v >> b) & 1u) bytes.back() = static_cast<uint8_t>(bytes.back() | (1u << (nbits & 7u)));
    }
  }
  void put_f64(double v) {
    uint8_t b[8];
    std::memcpy(b, &v, 8);
    bytes.insert(bytes.end(), b, b + 8);
    nbits += 64;
  }
  void put_f32(float v) {
    uint8_t b[4];
    std::memcpy(b, &v, 4);
    bytes.insert(bytes.end(), b, b + 4);
    nbits += 32;
  }
};

template <typename T>
void put_le(std::vector<uint8_t>& o, size_t at, T v) {
  std::memcpy(o.data() + at, &v, sizeof(T));
}

/// One scan: `prototype_xml` lists the fields whose bytestreams are `streams` (in order). Streams
/// are cut into data packets of `chunk(stream, packet)` bytes each, so records straddle packets.
inline std::vector<uint8_t> build_e57(const std::string& prototype_xml, uint64_t record_count,
                               const std::vector<std::vector<uint8_t>>& streams, const std::string& scan_extra = "",
                               bool empty_packets = false) {
  std::vector<uint8_t> log(48, 0);  // file header, patched below
  const uint64_t cv_log = log.size();
  log.resize(log.size() + 32, 0);
  std::vector<size_t> pos(streams.size(), 0);
  for (int packet = 0;; ++packet) {
    bool any = false;
    std::vector<uint16_t> lens(streams.size(), 0);
    for (size_t s = 0; s < streams.size(); ++s) {
      const size_t chunk = 61 + 29 * s + 17 * static_cast<size_t>(packet % 5);
      lens[s] = static_cast<uint16_t>(std::min(chunk, streams[s].size() - pos[s]));
      any = any || lens[s] > 0;
    }
    if (!any) break;
    const size_t start = log.size();
    size_t plen = 6 + 2 * streams.size();
    for (const auto l : lens) plen += l;
    plen = (plen + 3) / 4 * 4;
    log.resize(start + plen, 0);
    log[start] = 1;  // DataPacket
    put_le<uint16_t>(log, start + 2, static_cast<uint16_t>(plen - 1));
    put_le<uint16_t>(log, start + 4, static_cast<uint16_t>(streams.size()));
    size_t off = start + 6;
    for (const auto l : lens) {
      put_le<uint16_t>(log, off, l);
      off += 2;
    }
    for (size_t s = 0; s < streams.size(); ++s) {
      std::memcpy(log.data() + off, streams[s].data() + pos[s], lens[s]);
      off += lens[s];
      pos[s] += lens[s];
    }
    if (empty_packets) {  // a minimal 4-byte EmptyPacket after every DataPacket (ASTM E2807)
      const size_t e = log.size();
      log.resize(e + 4, 0);
      log[e] = 2;
      put_le<uint16_t>(log, e + 2, 3);
    }
  }
  log[cv_log] = 1;  // CompressedVector section
  put_le<uint64_t>(log, cv_log + 8, log.size() - cv_log);
  put_le<uint64_t>(log, cv_log + 16, phys_of(cv_log + 32));
  put_le<uint64_t>(log, cv_log + 24, 0);

  std::ostringstream x;
  x << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
    << "<e57Root type=\"Structure\" xmlns=\"http://www.astm.org/COMMIT/E57/2010-e57-v1.0\">\n"
    << "<formatName type=\"String\"><![CDATA[ASTM E57 3D Imaging Data File]]></formatName>\n"
    << "<guid type=\"String\"><![CDATA[h11b-file]]></guid>\n"
    << "<versionMajor type=\"Integer\">1</versionMajor><versionMinor type=\"Integer\">0</versionMinor>\n"
    << "<data3D type=\"Vector\" allowHeterogeneousChildren=\"1\"><vectorChild type=\"Structure\">"
    << "<guid type=\"String\"><![CDATA[h11b-scan]]></guid><name type=\"String\"><![CDATA[synthetic]]></name>" << scan_extra
    << "<points type=\"CompressedVector\" fileOffset=\"" << phys_of(cv_log) << "\" recordCount=\"" << record_count << "\">"
    << "<prototype type=\"Structure\">" << prototype_xml << "</prototype>"
    << "<codecs type=\"Vector\" allowHeterogeneousChildren=\"1\"/></points></vectorChild></data3D>\n"
    << "<images2D type=\"Vector\" allowHeterogeneousChildren=\"1\"/></e57Root>\n";
  const std::string xml = x.str();
  const uint64_t xml_log = log.size();
  log.insert(log.end(), xml.begin(), xml.end());

  const uint64_t pages = (log.size() + 1019) / 1020;
  std::memcpy(log.data(), "ASTM-E57", 8);
  put_le<uint32_t>(log, 8, 1);
  put_le<uint32_t>(log, 12, 0);
  put_le<uint64_t>(log, 16, pages * 1024);
  put_le<uint64_t>(log, 24, phys_of(xml_log));
  put_le<uint64_t>(log, 32, xml.size());
  put_le<uint64_t>(log, 40, 1024);
  std::vector<uint8_t> file(pages * 1024, 0);
  for (uint64_t p = 0; p < pages; ++p) {
    const size_t take = static_cast<size_t>(std::min<uint64_t>(1020, log.size() - p * 1020));
    std::memcpy(file.data() + p * 1024, log.data() + p * 1020, take);
    const uint32_t c = crc32c(file.data() + p * 1024, 1020);
    for (int k = 0; k < 4; ++k) file[p * 1024 + 1020 + static_cast<size_t>(k)] = static_cast<uint8_t>(c >> (24 - 8 * k));
  }
  return file;
}

}  // namespace e57test
