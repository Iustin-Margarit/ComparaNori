#pragma once

// BL-095: a read-only std::streambuf over a memory range of any size (a mapped file).
//
// MSVC's std::basic_streambuf keeps the get area's length in an `int`, so a get area over 2 GiB
// wraps: lazperf's `charbuf` (behind `reader::mem_file`) set the whole mapped file as its get
// area, and every LAS / LAZ file whose size modulo 4 GiB is 2-4 GiB (e.g. 2.6 GB) failed to open
// with "Incorrect magic number". This buffer shows the range through a window of at most
// `window` bytes and moves the window on underflow and on every seek, with 64-bit positions.

#include <algorithm>
#include <cstdint>
#include <ios>
#include <streambuf>

namespace cnori {

class MappedStreambuf final : public std::streambuf {
public:
  static constexpr uint64_t kDefaultWindow = uint64_t{1} << 30;  // 1 GiB, far below INT_MAX

  MappedStreambuf(const char* data, uint64_t size, uint64_t window = kDefaultWindow) noexcept
      : base_(data), size_(size), window_(std::max<uint64_t>(1, std::min<uint64_t>(window, kDefaultWindow))) {
    show(0);
  }

  /// Absolute read position.
  uint64_t position() const noexcept { return start_ + static_cast<uint64_t>(gptr() - eback()); }

protected:
  int_type underflow() override {
    const uint64_t cur = position();
    if (cur >= size_) return traits_type::eof();
    show(cur);
    return traits_type::to_int_type(*gptr());
  }

  std::streamsize showmanyc() override {
    const uint64_t cur = position();
    return cur < size_ ? static_cast<std::streamsize>(size_ - cur) : -1;
  }

  pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which) override {
    if (!(which & std::ios_base::in)) return pos_type(off_type(-1));
    int64_t from = 0;
    if (dir == std::ios_base::cur) from = static_cast<int64_t>(position());
    else if (dir == std::ios_base::end) from = static_cast<int64_t>(size_);
    const int64_t target = from + static_cast<int64_t>(off);
    if (target < 0 || static_cast<uint64_t>(target) > size_) return pos_type(off_type(-1));
    show(static_cast<uint64_t>(target));
    return pos_type(off_type(target));
  }

  pos_type seekpos(pos_type pos, std::ios_base::openmode which) override {
    return seekoff(off_type(pos), std::ios_base::beg, which);
  }

private:
  void show(uint64_t at) noexcept {
    start_ = at;
    const uint64_t len = at < size_ ? std::min(window_, size_ - at) : 0;
    char* p = const_cast<char*>(base_) + at;
    setg(p, p, p + len);
  }

  const char* base_;
  uint64_t size_;
  uint64_t window_;
  uint64_t start_ = 0;
};

}  // namespace cnori
