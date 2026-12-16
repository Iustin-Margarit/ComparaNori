#include "cnori/platform.hpp"

#include <chrono>

#if defined(_WIN32)
  #include <windows.h>
  #include <psapi.h>
  #include <malloc.h>
#else
  #include <cerrno>
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <unistd.h>
  #if defined(__APPLE__)
    #include <mach/mach.h>
  #endif
#endif

namespace cnori {

void* aligned_alloc_bytes(size_t bytes, size_t alignment) noexcept {
  if (bytes == 0) return nullptr;
#if defined(_MSC_VER)
  return _aligned_malloc(bytes, alignment);
#else
  void* ptr = nullptr;
  if (posix_memalign(&ptr, alignment, bytes) != 0) return nullptr;
  return ptr;
#endif
}

void aligned_free_bytes(void* ptr) noexcept {
  if (!ptr) return;
#if defined(_MSC_VER)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

uint64_t get_process_rss_bytes() noexcept {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
    return static_cast<uint64_t>(pmc.WorkingSetSize);
  }
  return 0;
#elif defined(__APPLE__)
  mach_task_basic_info info{};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    return static_cast<uint64_t>(info.resident_size);
  }
  return 0;
#else
  long rss_pages = 0;
  FILE* fp = std::fopen("/proc/self/statm", "r");
  if (!fp) return 0;
  long dummy = 0;
  if (std::fscanf(fp, "%ld %ld", &dummy, &rss_pages) != 2) {
    std::fclose(fp);
    return 0;
  }
  std::fclose(fp);
  const long page_size = sysconf(_SC_PAGESIZE);
  return page_size > 0 && rss_pages > 0 ? static_cast<uint64_t>(rss_pages) * static_cast<uint64_t>(page_size) : 0;
#endif
}

double now_seconds() noexcept {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(other.data_),
      size_(other.size_),
      is_open_(other.is_open_)
#if defined(_WIN32)
      , file_handle_(other.file_handle_),
      mapping_handle_(other.mapping_handle_)
#else
      , fd_(other.fd_)
#endif
{
  other.data_ = nullptr;
  other.size_ = 0;
  other.is_open_ = false;
#if defined(_WIN32)
  other.file_handle_ = nullptr;
  other.mapping_handle_ = nullptr;
#else
  other.fd_ = -1;
#endif
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this == &other) return *this;
  close();
  data_ = other.data_;
  size_ = other.size_;
  is_open_ = other.is_open_;
#if defined(_WIN32)
  file_handle_ = other.file_handle_;
  mapping_handle_ = other.mapping_handle_;
  other.file_handle_ = nullptr;
  other.mapping_handle_ = nullptr;
#else
  fd_ = other.fd_;
  other.fd_ = -1;
#endif
  other.data_ = nullptr;
  other.size_ = 0;
  other.is_open_ = false;
  return *this;
}

bool MappedFile::open(const std::string& utf8_path, std::string* err) noexcept {
  close();

#if defined(_WIN32)
  int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8_path.c_str(), -1, nullptr, 0);
  if (wlen <= 0) {
    if (err) *err = "Invalid UTF-8 file path";
    return false;
  }
  std::wstring wpath(static_cast<size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, utf8_path.c_str(), -1, wpath.data(), wlen);

  HANDLE hf = CreateFileW(
      wpath.c_str(),
      GENERIC_READ,
      // H-27c: FILE_SHARE_DELETE lets a save replace (rename over) or delete a file whose columns
      // are mapped; the mapping keeps reading the old contents until it is closed.
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
      nullptr,
      OPEN_EXISTING,
      FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
      nullptr);
  if (hf == INVALID_HANDLE_VALUE) {
    if (err) *err = "Failed to open file: " + utf8_path;
    return false;
  }

  LARGE_INTEGER fsize{};
  if (!GetFileSizeEx(hf, &fsize) || fsize.QuadPart < 0) {
    CloseHandle(hf);
    if (err) *err = "Failed to query file size: " + utf8_path;
    return false;
  }

  if (fsize.QuadPart == 0) {
    file_handle_ = hf;
    data_ = nullptr;
    size_ = 0;
    is_open_ = true;
    return true;
  }

  HANDLE hmap = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!hmap) {
    CloseHandle(hf);
    if (err) *err = "CreateFileMappingW failed for: " + utf8_path;
    return false;
  }

  void* view = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
  if (!view) {
    CloseHandle(hmap);
    CloseHandle(hf);
    if (err) *err = "MapViewOfFile failed for: " + utf8_path;
    return false;
  }

  file_handle_ = hf;
  mapping_handle_ = hmap;
  data_ = static_cast<const uint8_t*>(view);
  size_ = static_cast<size_t>(fsize.QuadPart);
  is_open_ = true;
  return true;
#else
  int fd = ::open(utf8_path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err) *err = "Failed to open file: " + utf8_path;
    return false;
  }

  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size < 0) {
    ::close(fd);
    if (err) *err = "fstat failed for: " + utf8_path;
    return false;
  }

  if (st.st_size == 0) {
    fd_ = fd;
    data_ = nullptr;
    size_ = 0;
    is_open_ = true;
    return true;
  }

  void* view = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  if (view == MAP_FAILED) {
    ::close(fd);
    if (err) *err = "mmap failed for: " + utf8_path;
    return false;
  }

  fd_ = fd;
  data_ = static_cast<const uint8_t*>(view);
  size_ = static_cast<size_t>(st.st_size);
  is_open_ = true;
  return true;
#endif
}

void MappedFile::release_pages(size_t offset, size_t len) const noexcept {
  if (!data_ || offset >= size_ || len == 0) return;
  if (len > size_ - offset) len = size_ - offset;
  release_mapped_pages(data_ + offset, len);
}

void release_mapped_pages(const void* begin, size_t len) noexcept {
  if (!begin || len == 0) return;
#if defined(_WIN32)
  SYSTEM_INFO si{};
  GetSystemInfo(&si);
  const uintptr_t page = si.dwPageSize ? si.dwPageSize : 4096;
#else
  const long ps = sysconf(_SC_PAGESIZE);
  const uintptr_t page = ps > 0 ? static_cast<uintptr_t>(ps) : 4096;
#endif
  const uintptr_t lo = reinterpret_cast<uintptr_t>(begin);
  const uintptr_t first = (lo + page - 1) & ~(page - 1);
  const uintptr_t last = (lo + len) & ~(page - 1);
  if (last <= first) return;
#if defined(_WIN32)
  // On memory that is not locked, VirtualUnlock removes the pages from the working set and
  // fails with ERROR_NOT_LOCKED, which is the expected result here.
  VirtualUnlock(reinterpret_cast<void*>(first), last - first);
#else
  // A read-only private file mapping that was never written: dropped pages re-read the file.
  ::madvise(reinterpret_cast<void*>(first), last - first, MADV_DONTNEED);
#endif
}

void MappedFile::close() noexcept {
  if (!is_open_) return;
#if defined(_WIN32)
  if (data_) {
    UnmapViewOfFile(data_);
  }
  if (mapping_handle_) {
    CloseHandle(static_cast<HANDLE>(mapping_handle_));
  }
  if (file_handle_) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
  }
  file_handle_ = nullptr;
  mapping_handle_ = nullptr;
#else
  if (data_ && size_ > 0) {
    ::munmap(const_cast<uint8_t*>(data_), size_);
  }
  if (fd_ >= 0) {
    ::close(fd_);
  }
  fd_ = -1;
#endif
  data_ = nullptr;
  size_ = 0;
  is_open_ = false;
}

bool PositionalFile::create(const std::string& utf8_path, std::string* err, bool scratch) noexcept {
  close();
#if defined(_WIN32)
  const int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8_path.c_str(), -1, nullptr, 0);
  if (wlen <= 0) {
    if (err) *err = "Invalid UTF-8 file path";
    return false;
  }
  std::wstring wpath(static_cast<size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, utf8_path.c_str(), -1, wpath.data(), wlen);
  HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, CREATE_ALWAYS,
                         scratch ? (FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE) : FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    if (err) *err = "Failed to create file: " + utf8_path + " (Windows error " + std::to_string(GetLastError()) + ")";
    return false;
  }
  handle_ = h;
#else
  const int fd = ::open(utf8_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    if (err) *err = "Failed to create file: " + utf8_path;
    return false;
  }
  if (scratch) ::unlink(utf8_path.c_str());  // POSIX: the open descriptor keeps it alive
  fd_ = fd;
#endif
  is_open_ = true;
  return true;
}

bool PositionalFile::write_at(uint64_t offset, const void* src, size_t len) noexcept {
  if (!is_open_) return false;
  const auto* p = static_cast<const uint8_t*>(src);
  while (len > 0) {
#if defined(_WIN32)
    const DWORD part = static_cast<DWORD>(len > (size_t{1} << 30) ? (size_t{1} << 30) : len);
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFu);
    ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
    DWORD wrote = 0;
    if (!WriteFile(static_cast<HANDLE>(handle_), p, part, &wrote, &ov) || wrote == 0) return false;
#else
    const ssize_t wrote = ::pwrite(fd_, p, len > (size_t{1} << 30) ? (size_t{1} << 30) : len, static_cast<off_t>(offset));
    if (wrote < 0 && errno == EINTR) continue;  // a signal, not an error (review F-04)
    if (wrote <= 0) return false;
#endif
    p += wrote;
    offset += static_cast<uint64_t>(wrote);
    len -= static_cast<size_t>(wrote);
  }
  return true;
}

bool PositionalFile::read_at(uint64_t offset, void* dst, size_t len) const noexcept {
  if (!is_open_) return false;
  auto* p = static_cast<uint8_t*>(dst);
  while (len > 0) {
#if defined(_WIN32)
    const DWORD part = static_cast<DWORD>(len > (size_t{1} << 30) ? (size_t{1} << 30) : len);
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFu);
    ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
    DWORD got = 0;
    if (!ReadFile(static_cast<HANDLE>(handle_), p, part, &got, &ov) || got == 0) return false;
#else
    const ssize_t got = ::pread(fd_, p, len > (size_t{1} << 30) ? (size_t{1} << 30) : len, static_cast<off_t>(offset));
    if (got < 0 && errno == EINTR) continue;  // a signal, not an error (review F-04)
    if (got <= 0) return false;
#endif
    p += got;
    offset += static_cast<uint64_t>(got);
    len -= static_cast<size_t>(got);
  }
  return true;
}

void PositionalFile::close() noexcept {
  if (!is_open_) return;
#if defined(_WIN32)
  CloseHandle(static_cast<HANDLE>(handle_));
  handle_ = nullptr;
#else
  ::close(fd_);
  fd_ = -1;
#endif
  is_open_ = false;
}

} // namespace cnori
