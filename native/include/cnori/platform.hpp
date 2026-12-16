#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <type_traits>
#include <utility>

namespace cnori {

/// Allocates `bytes` aligned to `alignment` (must be power of two >= sizeof(void*)).
void* aligned_alloc_bytes(size_t bytes, size_t alignment = 64) noexcept;

/// Frees memory allocated by `aligned_alloc_bytes`.
void aligned_free_bytes(void* ptr) noexcept;

/// Returns current process resident set size (working set) in bytes.
uint64_t get_process_rss_bytes() noexcept;

/// High-resolution monotonic clock in seconds.
double now_seconds() noexcept;

/// Cross-platform RAII read-only memory-mapped file (MapViewOfFile on Windows, mmap on POSIX).
/// BL-091: `MappedFile::release_pages` for a range of any read-only file view (e.g. one a
/// mapped `.cnori` cloud keeps alive). Only for mapped file memory: on heap memory the POSIX
/// path would discard data.
void release_mapped_pages(const void* begin, size_t len) noexcept;

/// BL-091: for a worker walking the nodes of a mapped columnar file (`.cnori` v2: every column
/// stores the points in node order at `base + col.offset`, `col.elem_bytes` each). It gathers the
/// point range read so far and releases it from every column once the rows span 32 MiB, and on
/// destruction, so a parallel pass keeps only a little per thread resident.
template <typename Columns>
class MappedColumnReleaser {
public:
  MappedColumnReleaser(const uint8_t* base, const Columns& cols) noexcept : base_(base), cols_(cols) {
    for (const auto& c : cols_) row_bytes_ += c.elem_bytes;
  }
  ~MappedColumnReleaser() { flush(); }
  MappedColumnReleaser(const MappedColumnReleaser&) = delete;
  MappedColumnReleaser& operator=(const MappedColumnReleaser&) = delete;

  void add(uint64_t first, uint64_t count) noexcept {
    if (count == 0) return;
    if (first < lo_) lo_ = first;
    if (first + count > hi_) hi_ = first + count;
    if ((hi_ - lo_) * row_bytes_ >= kSpanBytes) flush();
  }
  void flush() noexcept {
    if (hi_ > lo_) {
      for (const auto& c : cols_) {
        release_mapped_pages(base_ + c.offset + lo_ * c.elem_bytes, static_cast<size_t>((hi_ - lo_) * c.elem_bytes));
      }
    }
    lo_ = ~uint64_t{0};
    hi_ = 0;
  }

private:
  static constexpr uint64_t kSpanBytes = uint64_t{32} << 20;
  const uint8_t* base_;
  const Columns& cols_;
  uint64_t row_bytes_ = 0;
  uint64_t lo_ = ~uint64_t{0};
  uint64_t hi_ = 0;
};

class MappedFile {
public:
  MappedFile() noexcept = default;
  ~MappedFile() noexcept { close(); }

  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;

  /// Maps the entire file read-only. Returns false and sets `err` on failure.
  /// Empty (0-byte) files succeed with data() == nullptr and size() == 0.
  bool open(const std::string& utf8_path, std::string* err = nullptr) noexcept;
  void close() noexcept;

  bool is_open() const noexcept { return is_open_; }
  const uint8_t* data() const noexcept { return data_; }
  size_t size() const noexcept { return size_; }

  /// BL-091: says the caller is done with [offset, offset + len) for now. Its whole pages leave
  /// the process's working set (Windows: to the standby list, still cached and counted as
  /// available RAM; POSIX: dropped and re-read from the file on the next touch). The bytes stay
  /// readable. Partial pages at either end are kept. Without this, a streaming pass over a
  /// mapped multi-GB file keeps every page it touched resident.
  void release_pages(size_t offset, size_t len) const noexcept;

private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
  bool is_open_ = false;
#if defined(_WIN32)
  void* file_handle_ = nullptr;
  void* mapping_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

/// H-27b2: a file read and written at explicit offsets (`WriteFile` / `ReadFile` with an
/// OVERLAPPED offset on Windows, `pwrite` / `pread` on POSIX). Calls from several threads at
/// different offsets are safe. Opened with delete sharing, so the file can be renamed or mapped
/// while it is open. A write past the end extends the file; the gap reads as zeros.
class PositionalFile {
public:
  PositionalFile() noexcept = default;
  ~PositionalFile() noexcept { close(); }
  PositionalFile(const PositionalFile&) = delete;
  PositionalFile& operator=(const PositionalFile&) = delete;

  /// Creates (or truncates) the file at `utf8_path` for reading and writing.
  /// 9.3c: `scratch` makes the OS remove the file when its handle closes (Windows:
  /// FILE_FLAG_DELETE_ON_CLOSE; POSIX: unlinked at once), so even a crash or a killed engine
  /// leaves no multi-GB ingest spill behind.
  bool create(const std::string& utf8_path, std::string* err = nullptr, bool scratch = false) noexcept;
  /// Writes all `len` bytes at `offset`; false on any error.
  bool write_at(uint64_t offset, const void* src, size_t len) noexcept;
  /// Reads exactly `len` bytes at `offset`; false on an error or a short read.
  bool read_at(uint64_t offset, void* dst, size_t len) const noexcept;
  void close() noexcept;
  bool is_open() const noexcept { return is_open_; }

private:
  bool is_open_ = false;
#if defined(_WIN32)
  void* handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

/// 64-byte cache-line aligned contiguous buffer for trivially copyable SoA arrays.
/// Supports reserve/resize without zero-init overhead when using `resize_uninitialized`.
template <typename T, size_t Alignment = 64>
class AlignedBuffer {
  static_assert(std::is_trivially_copyable_v<T>, "AlignedBuffer requires trivially copyable T");
  static_assert((Alignment & (Alignment - 1)) == 0 && Alignment >= alignof(T), "Invalid alignment");

public:
  AlignedBuffer() noexcept = default;

  explicit AlignedBuffer(size_t count) {
    resize(count);
  }

  ~AlignedBuffer() noexcept {
    clear_and_free();
  }

  AlignedBuffer(const AlignedBuffer& other) {
    if (other.size_ > 0) {
      resize_uninitialized(other.size_);
      std::memcpy(data_, other.data_, other.size_ * sizeof(T));
    }
  }

  AlignedBuffer& operator=(const AlignedBuffer& other) {
    if (this == &other) return *this;
    if (other.size_ == 0) {
      size_ = 0;
      return *this;
    }
    resize_uninitialized(other.size_);
    std::memcpy(data_, other.data_, other.size_ * sizeof(T));
    return *this;
  }

  AlignedBuffer(AlignedBuffer&& other) noexcept
      : data_(other.data_), size_(other.size_), capacity_(other.capacity_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.capacity_ = 0;
  }

  AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
    if (this == &other) return *this;
    clear_and_free();
    data_ = other.data_;
    size_ = other.size_;
    capacity_ = other.capacity_;
    other.data_ = nullptr;
    other.size_ = 0;
    other.capacity_ = 0;
    return *this;
  }

  void reserve(size_t new_cap) {
    if (new_cap <= capacity_) return;
    // Pad allocation by 64 bytes so SIMD tail loads/stores stay safe within page/buffer bounds
    const size_t alloc_bytes = new_cap * sizeof(T) + Alignment;
    T* next = static_cast<T*>(aligned_alloc_bytes(alloc_bytes, Alignment));
    if (!next) throw std::bad_alloc();
    if (size_ > 0 && data_ != nullptr) {
      std::memcpy(next, data_, size_ * sizeof(T));
    }
    aligned_free_bytes(data_);
    data_ = next;
    capacity_ = new_cap;
  }

  void resize_uninitialized(size_t new_size) {
    if (new_size > capacity_) {
      reserve(new_size);
    }
    size_ = new_size;
  }

  void resize(size_t new_size) {
    const size_t old_size = size_;
    resize_uninitialized(new_size);
    if (new_size > old_size) {
      std::memset(data_ + old_size, 0, (new_size - old_size) * sizeof(T));
    }
  }

  void push_back(const T& val) {
    if (size_ == capacity_) {
      const size_t next_cap = capacity_ == 0 ? 1024 : capacity_ + (capacity_ >> 1);
      reserve(next_cap);
    }
    data_[size_++] = val;
  }

  void clear() noexcept { size_ = 0; }

  void clear_and_free() noexcept {
    aligned_free_bytes(data_);
    data_ = nullptr;
    size_ = 0;
    capacity_ = 0;
  }

  T* data() noexcept { return data_; }
  const T* data() const noexcept { return data_; }
  size_t size() const noexcept { return size_; }
  size_t capacity() const noexcept { return capacity_; }
  size_t byte_size() const noexcept { return size_ * sizeof(T); }
  bool empty() const noexcept { return size_ == 0; }

  T& operator[](size_t i) noexcept { return data_[i]; }
  const T& operator[](size_t i) const noexcept { return data_[i]; }

  T* begin() noexcept { return data_; }
  T* end() noexcept { return data_ + size_; }
  const T* begin() const noexcept { return data_; }
  const T* end() const noexcept { return data_ + size_; }

private:
  T* data_ = nullptr;
  size_t size_ = 0;
  size_t capacity_ = 0;
};

} // namespace cnori
