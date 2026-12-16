#pragma once
// H-27b1: per-format batch reader factories (internal to native/src/io).

#include "cnori/point_batch_reader.hpp"

#include <memory>
#include <string>

namespace cnori {

std::unique_ptr<PointBatchReader> open_las_batch_reader(
    const std::string& path, const LoadOptions& opts, std::string& err);
std::unique_ptr<PointBatchReader> open_ply_batch_reader(
    const std::string& path, const LoadOptions& opts, std::string& err);
std::unique_ptr<PointBatchReader> open_e57_batch_reader(
    const std::string& path, const LoadOptions& opts, std::string& err);

} // namespace cnori
