#pragma once
// ADR-0002 / H-05: copy-on-write attribute column.
//
// A CowColumn shares its 64-byte-aligned buffer with every copy. Reading never copies. The first
// non-const access (write, resize, data()) of a column that is shared clones *that column only*.
// A cloud version committed to the registry is `const` and frozen, so nothing can write through it;
// a worker copies the snapshot (cheap: shares every column), edits the columns it changes, and
// commits a new version. Columns it did not touch stay shared between the two versions.
//
// Thread-safety contract:
//  - Concurrent const access to a frozen column (any number of threads): safe.
//  - A non-const CowColumn belongs to one builder (one job). Several threads of that job may call
//    the element-level non-const API at the same time (`data()`, `operator[]`, `begin()/end()`,
//    e.g. inside `parallel_for`): the first call detaches under a lock and the others see the
//    result (double-checked, acquire/release).
//  - Structural changes (reserve, resize, push_back, clear, reset_uninitialized, assignment) are
//    single-threaded, like on std::vector.
//  - Copying a non-frozen column from a non-const builder clears the builder's exclusivity, so the
//    builder's next write detaches instead of writing into the copy's data.
//
// Performance: hot loops should still take `T* p = col.data()` once. Element access through the
// non-const `operator[]` costs one extra atomic load per element (the cached write pointer).
//
// H-27c: a column can also view read-only memory it does not own (`CowColumn::external`, e.g. a
// column of a memory-mapped `.cnori` file), kept alive by a shared keep-alive handle. Such a
// column is frozen from the start: reads go to the external memory, and the first write copies
// the column into an owned buffer, exactly like the detach of a shared column.

#include "cnori/platform.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>

namespace cnori {

namespace detail {
/// Striped locks for the rare first-write detach (a mutex per column would make clouds heavy).
inline std::mutex& cow_detach_mutex(const void* column) noexcept {
  static std::mutex stripes[64];
  return stripes[(reinterpret_cast<std::uintptr_t>(column) >> 6) & 63u];
}
} // namespace detail

template <typename T, size_t Alignment = 64>
class CowColumn {
public:
  using Buffer = AlignedBuffer<T, Alignment>;
  using value_type = T;

  CowColumn() noexcept = default;
  explicit CowColumn(size_t count) { resize(count); }
  /// Adopts an existing buffer without copying.
  explicit CowColumn(Buffer&& adopted) : buf_(std::make_shared<Buffer>(std::move(adopted))) { own(); }

  CowColumn(const CowColumn& other) noexcept
      : buf_(other.buf_), ext_keep_(other.ext_keep_), ext_ptr_(other.ext_ptr_), ext_size_(other.ext_size_) {
    other.revoke();
  }
  CowColumn& operator=(const CowColumn& other) noexcept {
    if (this != &other) {
      revoke();
      buf_ = other.buf_;
      ext_keep_ = other.ext_keep_;
      ext_ptr_ = other.ext_ptr_;
      ext_size_ = other.ext_size_;
      other.revoke();
    }
    return *this;
  }
  CowColumn(CowColumn&& other) noexcept
      : buf_(std::move(other.buf_)), ext_keep_(std::move(other.ext_keep_)), ext_ptr_(other.ext_ptr_),
        ext_size_(other.ext_size_) {
    const bool was_exclusive = other.exclusive_.load(std::memory_order_relaxed);
    other.revoke();
    other.drop_external();
    if (was_exclusive) own();
  }
  CowColumn& operator=(CowColumn&& other) noexcept {
    if (this != &other) {
      revoke();
      const bool was_exclusive = other.exclusive_.load(std::memory_order_relaxed);
      other.revoke();
      buf_ = std::move(other.buf_);
      ext_keep_ = std::move(other.ext_keep_);
      ext_ptr_ = other.ext_ptr_;
      ext_size_ = other.ext_size_;
      other.drop_external();
      if (was_exclusive) own();
    }
    return *this;
  }
  CowColumn& operator=(Buffer&& adopted) {
    revoke();
    drop_external();
    buf_ = std::make_shared<Buffer>(std::move(adopted));
    own();
    return *this;
  }

  /// H-27c: a read-only view of `count` elements at `data`, owned by `keep_alive` (for example a
  /// memory-mapped file). `data` must stay valid and unchanged while `keep_alive` lives. The view
  /// is frozen: the first write copies it into an owned buffer.
  static CowColumn external(std::shared_ptr<const void> keep_alive, const T* data, size_t count) {
    CowColumn c;
    if (count != 0) {
      c.ext_keep_ = std::move(keep_alive);
      c.ext_ptr_ = data;
      c.ext_size_ = count;
    }
    return c;
  }
  /// True while the column reads external (mapped) memory it does not own.
  bool is_external() const noexcept { return ext_ptr_ != nullptr; }

  /// Called when a version is committed: from now on every write must detach first.
  void freeze() noexcept { revoke(); }

  /// True once every write must detach first (committed versions and external views): the storage
  /// is immutable for as long as anyone holds it. (H-14: only such columns may key a shared KD-tree.)
  bool frozen() const noexcept {
    return ext_ptr_ != nullptr || (buf_ && !exclusive_.load(std::memory_order_acquire));
  }
  /// The storage, as a keep-alive handle whose `get()` identifies it (H-14 cache key, registry
  /// accounting). Holding an owned buffer keeps `use_count() > 1`, so a writer always clones
  /// instead of reusing it in place; holding an external view keeps its mapping alive.
  std::shared_ptr<const void> storage() const noexcept {
    if (ext_ptr_) return std::shared_ptr<const void>(ext_keep_, static_cast<const void*>(ext_ptr_));
    return buf_;
  }

  /// True when this column and `other` share storage (tests / memory accounting).
  bool shares_storage_with(const CowColumn& other) const noexcept {
    if (ext_ptr_) return ext_ptr_ == other.ext_ptr_ && ext_size_ == other.ext_size_;
    return buf_ && buf_ == other.buf_ && !other.ext_ptr_;
  }

  // ---- read-only API (never copies) -------------------------------------------------------
  size_t size() const noexcept { return ext_ptr_ ? ext_size_ : (buf_ ? buf_->size() : 0); }
  bool empty() const noexcept { return size() == 0; }
  size_t capacity() const noexcept { return ext_ptr_ ? ext_size_ : (buf_ ? buf_->capacity() : 0); }
  size_t byte_size() const noexcept { return size() * sizeof(T); }
  const T* data() const noexcept { return ext_ptr_ ? ext_ptr_ : (buf_ ? buf_->data() : nullptr); }
  const T& operator[](size_t i) const noexcept { return data()[i]; }
  const T* begin() const noexcept { return data(); }
  const T* end() const noexcept { return data() + size(); }
  const T* cbegin() const noexcept { return begin(); }
  const T* cend() const noexcept { return end(); }

  // ---- element-level mutating API (detaches a shared column first; multi-thread safe) ------
  T* data() { return wdata(); }
  T& operator[](size_t i) { return wdata()[i]; }
  T* begin() { return wdata(); }
  T* end() {
    T* p = wdata();
    return p + size();
  }

  // ---- structural mutating API (single-threaded) -------------------------------------------
  void reserve(size_t cap) {
    writable().reserve(cap);
    own();
  }
  void resize(size_t n) {
    writable().resize(n);
    own();
  }
  void resize_uninitialized(size_t n) {
    writable().resize_uninitialized(n);
    own();
  }
  void push_back(const T& v) {
    T* p = wptr_.load(std::memory_order_relaxed);
    Buffer& b = p ? *buf_ : writable();
    const bool grows = b.size() == b.capacity();
    b.push_back(v);
    if (grows || !p) own();
  }
  void clear() noexcept {
    // Clearing a shared column must not clear the other holders' data: drop our reference.
    drop_external();
    if (exclusive_.load(std::memory_order_relaxed) && buf_) {
      buf_->clear();
      own();
    } else {
      revoke();
      buf_.reset();
    }
  }
  void clear_and_free() noexcept {
    revoke();
    drop_external();
    buf_.reset();
  }

  /// Replaces the contents with `n` uninitialized elements without copying the old (possibly
  /// shared) data — for writers that overwrite the whole column.
  void reset_uninitialized(size_t n) {
    auto fresh = std::make_shared<Buffer>();
    fresh->resize_uninitialized(n);
    revoke();
    drop_external();
    buf_ = std::move(fresh);
    own();
  }

private:
  /// Fast path: one atomic load. `wptr_` is non-null only while this column exclusively owns a
  /// non-empty buffer, and then equals `buf_->data()`.
  T* wdata() {
    if (T* p = wptr_.load(std::memory_order_acquire)) return p;
    return writable().data();
  }

  Buffer& writable() {
    if (!exclusive_.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lock(detail::cow_detach_mutex(this));
      if (!exclusive_.load(std::memory_order_relaxed)) {
        detach();
        wptr_.store(buf_->data(), std::memory_order_release);
        exclusive_.store(true, std::memory_order_release);  // publishes buf_ to the other writers
      }
    }
    return *buf_;
  }

  void detach() {
    if (ext_ptr_) {
      // H-27c: copy the external view into an owned buffer (only this column).
      auto fresh = std::make_shared<Buffer>();
      fresh->resize_uninitialized(ext_size_);
      std::memcpy(fresh->data(), ext_ptr_, ext_size_ * sizeof(T));
      buf_ = std::move(fresh);
      drop_external();
    } else if (!buf_) {
      buf_ = std::make_shared<Buffer>();
    } else if (buf_.use_count() != 1) {
      buf_ = std::make_shared<Buffer>(*buf_);  // clone only this column
    } else {
      // Sole owner: the last other holder released it; order its reads before our writes.
      std::atomic_thread_fence(std::memory_order_acquire);
    }
  }

  /// Marks the current buffer as exclusively ours (single-threaded callers only).
  void own() noexcept {
    wptr_.store(buf_ ? buf_->data() : nullptr, std::memory_order_release);
    exclusive_.store(buf_ != nullptr, std::memory_order_release);
  }

  void revoke() const noexcept {
    // A frozen column is already revoked, so concurrent copies of a snapshot never write here.
    if (exclusive_.load(std::memory_order_relaxed)) {
      wptr_.store(nullptr, std::memory_order_relaxed);
      exclusive_.store(false, std::memory_order_relaxed);
    }
  }

  void drop_external() noexcept {
    ext_keep_.reset();
    ext_ptr_ = nullptr;
    ext_size_ = 0;
  }

  std::shared_ptr<Buffer> buf_;
  // H-27c external view (null when the column owns or shares a buffer).
  std::shared_ptr<const void> ext_keep_;
  const T* ext_ptr_ = nullptr;
  size_t ext_size_ = 0;
  mutable std::atomic<T*> wptr_{nullptr};
  mutable std::atomic<bool> exclusive_{false};
};

} // namespace cnori
