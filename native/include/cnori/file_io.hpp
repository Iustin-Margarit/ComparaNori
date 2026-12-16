#pragma once

// UTF-8 file paths and crash/cancel-safe file output (H-35, H-03b).
//
// Paths arriving from N-API are UTF-8. On MSVC, `std::fstream(std::string)` and
// `std::filesystem::path(std::string)` interpret narrow strings in the ANSI code page, so folders
// such as "Măsurători" break. Always open files through `utf8_path(...)`.
//
// Writers never write the destination directly: they write a temporary sibling (same directory,
// so the final rename never crosses volumes) and `commit()` replaces the destination in one
// rename. A failed, cancelled or crashed save therefore leaves an existing file untouched, and the
// destructor removes an uncommitted temporary.

#include "cnori/thread_pool.hpp"

#include <cstdint>
#include <filesystem>
#include <string>

namespace cnori {

/// UTF-8 string -> filesystem path (no ANSI code-page conversion on Windows).
std::filesystem::path utf8_path(const std::string& utf8);

/// Filesystem path -> UTF-8 string.
std::string path_to_utf8(const std::filesystem::path& p);

/// UTF-8 stem / extension (with the dot) / filename of a UTF-8 path. Never use `.string()` on a
/// path on Windows: it converts to the ANSI code page and throws for unmappable characters.
std::string utf8_stem(const std::string& utf8);
std::string utf8_extension(const std::string& utf8);
std::string utf8_filename(const std::string& utf8);

/// Error text used by writers that stop because their token was cancelled.
inline constexpr const char* kWriteCancelled = "Write cancelled";

class StagedFile {
public:
  /// Prepares a unique temporary sibling of `final_utf8_path`; nothing is created on disk yet.
  explicit StagedFile(const std::string& final_utf8_path);
  ~StagedFile();

  StagedFile(const StagedFile&) = delete;
  StagedFile& operator=(const StagedFile&) = delete;

  /// Where the writer must write. Close every stream on it before `commit()`.
  const std::filesystem::path& temp_path() const noexcept { return temp_; }
  const std::filesystem::path& final_path() const noexcept { return final_; }
  const std::string& final_utf8() const noexcept { return final_utf8_; }

  /// Atomically replaces the destination with the temporary. On failure the destination is
  /// unchanged, the temporary is removed, `err` is set and false is returned.
  bool commit(std::string* err);

  /// Removes the temporary (also done by the destructor when not committed).
  void discard() noexcept;

  /// True if `commit()` can currently replace the destination: it does not exist, or (Windows) no
  /// other program holds it open without delete sharing and it is not read-only. Used to check every file of a multi-file
  /// set before the first rename. A best-effort probe: the state can change before `commit()`.
  bool destination_replaceable(std::string* err) const;

private:
  std::string final_utf8_;
  std::filesystem::path final_;
  std::filesystem::path temp_;
  bool committed_ = false;
};

/// Cancel polling + staged progress for writer loops. `keep_going(i)` is cheap: it polls the token
/// and reports progress once every 65,536 items.
class WriteProgress {
public:
  WriteProgress(const CancellationToken* cancel, ProgressReporter* progress, std::string stage,
                uint64_t total, float from = 0.0f, float to = 1.0f)
      : cancel_(cancel), stage_(progress, std::move(stage), total, from, to) {}

  bool keep_going(uint64_t done) {
    if ((done & 0xFFFFu) != 0) return true;
    return poll(done);
  }
  /// Unconditional poll + progress, for loops that advance in chunks.
  bool poll(uint64_t done) {
    if (cancel_ && cancel_->is_cancelled()) return false;
    stage_.set(done);
    return true;
  }
  bool cancelled() const noexcept { return cancel_ && cancel_->is_cancelled(); }

  /// Last cancel check, then the atomic replace. Writers poll only every so often, so a cancel
  /// that lands after the last poll is still honoured here; after the rename the save is done.
  bool commit(StagedFile& file, std::string* err) {
    if (cancelled()) {
      if (err) *err = kWriteCancelled;
      return false;
    }
    if (!file.commit(err)) return false;
    stage_.finish();
    return true;
  }
  void begin() { stage_.begin(); }
  void finish() { stage_.finish(); }

private:
  const CancellationToken* cancel_;
  StageProgress stage_;
};

} // namespace cnori
