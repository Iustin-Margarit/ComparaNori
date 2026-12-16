#include "cnori/file_io.hpp"

#include <atomic>
#include <cstring>
#include <system_error>
#include <vector>

#if defined(_WIN32)
  #include <windows.h>
#else
  #include <cstdio>
  #include <unistd.h>
#endif

namespace cnori {

std::filesystem::path utf8_path(const std::string& utf8) {
  // C++20: a char8_t range is always decoded as UTF-8, independent of the process code page.
  return std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
}

std::string path_to_utf8(const std::filesystem::path& p) {
  const std::u8string s = p.u8string();
  return std::string(s.begin(), s.end());
}

std::string utf8_stem(const std::string& utf8) { return path_to_utf8(utf8_path(utf8).stem()); }
std::string utf8_extension(const std::string& utf8) { return path_to_utf8(utf8_path(utf8).extension()); }
std::string utf8_filename(const std::string& utf8) { return path_to_utf8(utf8_path(utf8).filename()); }

namespace {

uint64_t process_id() noexcept {
#if defined(_WIN32)
  return static_cast<uint64_t>(GetCurrentProcessId());
#else
  return static_cast<uint64_t>(::getpid());
#endif
}

std::atomic<uint64_t> g_staged_counter{0};

#if defined(_WIN32)
/// H-27c: replaces `dst` with `src` using POSIX rename semantics (Windows 10 1709+, NTFS): the old
/// file's name is removed at once even while it is open or mapped elsewhere (a mapped `.cnori`
/// keeps reading the old contents). Returns false with the Windows error code when the file
/// system or Windows version does not support it.
bool posix_replace(const std::filesystem::path& src, const std::filesystem::path& dst, DWORD& code) noexcept {
  // DELETE access only: like MoveFileExW on one volume, the rename does not flush file data
  // (MOVEFILE_WRITE_THROUGH only waits for cross-volume copies).
  HANDLE h = CreateFileW(src.c_str(), DELETE | SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    code = GetLastError();
    return false;
  }
  // The target is passed as a full path. Windows 10 resolves a relative one against the current
  // directory (checked on 19045, also over a mapped file), but a full path does not depend on how
  // a Windows build converts names with no root directory (review F-03).
  std::error_code abs_ec;
  const std::filesystem::path abs_dst = std::filesystem::absolute(dst, abs_ec);
  const std::wstring name = (abs_ec ? dst : abs_dst).wstring();
  // FILE_RENAME_INFO with the Flags member (FileRenameInfoEx); declared here because older SDK
  // headers only have the BOOLEAN ReplaceIfExists variant.
  struct RenameInfoEx {
    DWORD flags;
    HANDLE root;
    DWORD name_bytes;
    WCHAR name[1];
  };
  constexpr DWORD kReplaceIfExists = 0x1;  // FILE_RENAME_FLAG_REPLACE_IF_EXISTS
  constexpr DWORD kPosixSemantics = 0x2;   // FILE_RENAME_FLAG_POSIX_SEMANTICS
  constexpr int kFileRenameInfoEx = 22;    // FILE_INFO_BY_HANDLE_CLASS::FileRenameInfoEx
  const size_t bytes = sizeof(RenameInfoEx) + name.size() * sizeof(WCHAR);
  std::vector<uint64_t> buf((bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t), 0);  // 8-byte aligned for `root`
  auto* info = reinterpret_cast<RenameInfoEx*>(buf.data());
  info->flags = kReplaceIfExists | kPosixSemantics;
  info->root = nullptr;
  info->name_bytes = static_cast<DWORD>(name.size() * sizeof(WCHAR));
  std::memcpy(info->name, name.c_str(), name.size() * sizeof(WCHAR));
  const BOOL ok = SetFileInformationByHandle(h, static_cast<FILE_INFO_BY_HANDLE_CLASS>(kFileRenameInfoEx), info,
                                             static_cast<DWORD>(bytes));
  code = ok ? 0 : GetLastError();
  CloseHandle(h);
  return ok != 0;
}
#endif

}  // namespace

StagedFile::StagedFile(const std::string& final_utf8_path)
    : final_utf8_(final_utf8_path), final_(utf8_path(final_utf8_path)) {
  // ".<name>.<pid>-<n>.cnori-tmp<ext>": hidden on POSIX, same directory, keeps the extension.
  const uint64_t n = g_staged_counter.fetch_add(1, std::memory_order_relaxed);
  std::filesystem::path name = final_.filename();
  std::u8string tmp_name = u8".";
  tmp_name += name.stem().u8string();
  const std::string tag = "." + std::to_string(process_id()) + "-" + std::to_string(n) + ".cnori-tmp";
  tmp_name += std::u8string(tag.begin(), tag.end());
  tmp_name += name.extension().u8string();
  temp_ = final_.parent_path() / std::filesystem::path(tmp_name);
}

StagedFile::~StagedFile() {
  if (!committed_) discard();
}

void StagedFile::discard() noexcept {
  std::error_code ec;
  std::filesystem::remove(temp_, ec);
}

bool StagedFile::destination_replaceable(std::string* err) const {
#if defined(_WIN32)
  // Same access a replacing MoveFileExW needs on the destination.
  HANDLE h = CreateFileW(final_.c_str(), DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    const DWORD code = GetLastError();
    if (code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND) return true;
    if (err) {
      *err = "Could not replace " + final_utf8_ + " (Windows error " + std::to_string(code) +
             (code == ERROR_SHARING_VIOLATION || code == ERROR_ACCESS_DENIED ? ": file is open or read-only)" : ")");
    }
    return false;
  }
  // DELETE access ignores FILE_ATTRIBUTE_READONLY, but the replacing rename fails on it.
  BY_HANDLE_FILE_INFORMATION info{};
  const BOOL have_info = GetFileInformationByHandle(h, &info);
  CloseHandle(h);
  if (have_info && (info.dwFileAttributes & FILE_ATTRIBUTE_READONLY) != 0) {
    if (err) *err = "Could not replace " + final_utf8_ + " (file is read-only)";
    return false;
  }
  return true;
#else
  (void)err;
  return true;
#endif
}

bool StagedFile::commit(std::string* err) {
  if (committed_) return true;
  std::error_code ec;
  if (!std::filesystem::exists(temp_, ec)) {
    if (err) *err = "Nothing was written for: " + final_utf8_;
    return false;
  }
#if defined(_WIN32)
  // POSIX semantics first (replaces a destination that is mapped, H-27c); MoveFileExW where the
  // file system does not support it (FAT32, network shares, older Windows).
  DWORD code = 0;
  BOOL ok = posix_replace(temp_, final_, code) ? TRUE : FALSE;
  if (!ok) ok = MoveFileExW(temp_.c_str(), final_.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
  if (!ok) {
    code = GetLastError();
    discard();
    if (err) {
      *err = "Could not replace " + final_utf8_ + " (Windows error " + std::to_string(code) +
             (code == ERROR_SHARING_VIOLATION || code == ERROR_ACCESS_DENIED ? ": file is open or read-only)" : ")");
    }
    return false;
  }
#else
  if (std::rename(temp_.c_str(), final_.c_str()) != 0) {
    discard();
    if (err) *err = "Could not replace " + final_utf8_;
    return false;
  }
#endif
  committed_ = true;
  return true;
}

} // namespace cnori
