#include "cnori/file_io.hpp"
#include "cnori/io.hpp"
#include "cnori/point_batch_reader.hpp"
#include "batch_reader_impl.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>

namespace cnori {

namespace {

std::string to_lower_ascii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

} // namespace

PointCloudFormat detect_format_from_path(const std::string& path) noexcept {
  try {
    const auto ext = to_lower_ascii(utf8_extension(path));
    if (ext == ".ply") return PointCloudFormat::Ply;
    if (ext == ".ptx") return PointCloudFormat::Ptx;
    if (ext == ".las") return PointCloudFormat::Las;
    if (ext == ".laz") return PointCloudFormat::Laz;
    if (ext == ".e57") return PointCloudFormat::E57;
    if (ext == ".pcd") return PointCloudFormat::Pcd;
    if (ext == ".xyz" || ext == ".txt" || ext == ".csv" || ext == ".pts" || ext == ".asc") {
      return PointCloudFormat::Ascii;
    }
  } catch (...) {
    // fallback below
  }
  return PointCloudFormat::Auto;
}

LoadResult load_point_cloud(
    const std::string& path,
    const LoadOptions& opts,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  PointCloudFormat fmt = opts.format;
  if (fmt == PointCloudFormat::Auto) {
    fmt = detect_format_from_path(path);
  }

  switch (fmt) {
    case PointCloudFormat::Ply:
      return load_ply(path, opts, cancel, progress);
    case PointCloudFormat::Ascii:
      return load_ascii(path, opts, cancel, progress);
    case PointCloudFormat::Ptx:
      return load_ptx(path, opts, cancel, progress);
    case PointCloudFormat::Las:
    case PointCloudFormat::Laz:
      return load_las_laz(path, opts, cancel, progress);
    case PointCloudFormat::E57:
      return load_e57(path, opts, cancel, progress);
    case PointCloudFormat::Pcd:
      return load_pcd(path, opts, cancel, progress);
    default: {
      LoadResult res;
      res.ok = false;
      res.error = "Unsupported or unrecognized point cloud file extension: " + path;
      return res;
    }
  }
}

std::unique_ptr<PointBatchReader> open_point_batch_reader(
    const std::string& path, const LoadOptions& opts, std::string* err) {
  PointCloudFormat fmt = opts.format;
  if (fmt == PointCloudFormat::Auto) fmt = detect_format_from_path(path);
  std::string e;
  std::unique_ptr<PointBatchReader> r;
  switch (fmt) {
    case PointCloudFormat::Las:
    case PointCloudFormat::Laz:
      r = open_las_batch_reader(path, opts, e);
      break;
    case PointCloudFormat::Ply:
      r = open_ply_batch_reader(path, opts, e);
      break;
    case PointCloudFormat::E57:
      r = open_e57_batch_reader(path, opts, e);
      break;
    default:
      e = "No batch reader for this format (LAS, LAZ, PLY and E57 stream): " + path;
      break;
  }
  if (!r && err) *err = e;
  return r;
}

void append_point_batch(PointCloud& dst, const PointCloud& batch) {
  const size_t n0 = dst.x.size();
  const size_t k = batch.x.size();
  const auto app = [&](auto& d, const auto& s) {
    if (s.size() != k || k == 0) return;
    d.resize(n0 + k);
    std::memcpy(d.data() + n0, s.data(), k * sizeof(*s.data()));
  };
  app(dst.x, batch.x);
  app(dst.y, batch.y);
  app(dst.z, batch.z);
  app(dst.r, batch.r);
  app(dst.g, batch.g);
  app(dst.b, batch.b);
  app(dst.nx, batch.nx);
  app(dst.ny, batch.ny);
  app(dst.nz, batch.nz);
  app(dst.intensity, batch.intensity);
  app(dst.classification, batch.classification);
  app(dst.las_info, batch.las_info);
  app(dst.gps_time, batch.gps_time);
  for (size_t i = 0; i < batch.scalar_fields.size(); ++i) {
    if (i >= dst.scalar_fields.size()) dst.add_scalar_field(batch.scalar_fields[i].name, n0);
    app(dst.scalar_fields[i].values, batch.scalar_fields[i].values);
  }
}

bool save_point_cloud(
    const PointCloud& cloud,
    const std::string& path,
    const SaveOptions& opts,
    std::string* err,
    const CancellationToken* cancel,
    ProgressReporter* progress) {
  PointCloudFormat fmt = opts.format;
  if (fmt == PointCloudFormat::Auto) {
    fmt = detect_format_from_path(path);
  }

  switch (fmt) {
    case PointCloudFormat::Ply:
      return save_ply(cloud, path, opts.binary, err, cancel, progress);
    case PointCloudFormat::Ascii:
      return save_ascii(cloud, path, ' ', err, cancel, progress);
    case PointCloudFormat::Ptx:
      return save_ptx(cloud, path, err, cancel, progress);
    case PointCloudFormat::Las:
      return save_las_laz(cloud, path, false, err, cancel, progress);
    case PointCloudFormat::Laz:
      return save_las_laz(cloud, path, true, err, cancel, progress);
    case PointCloudFormat::E57:
      return save_e57(cloud, path, err, cancel, progress);
    case PointCloudFormat::Pcd:
      return save_pcd(cloud, path, opts.binary, false, err, cancel, progress);
    default:
      if (err) *err = "Unsupported export format for path: " + path;
      return false;
  }
}

} // namespace cnori
