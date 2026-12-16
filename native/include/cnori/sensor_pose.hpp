#pragma once

// H-11: one meaning for a scan's sensor pose across E57, PTX and PCD.
//
//   * Points of a loaded cloud are always in the cloud's world frame (local float32 + global shift).
//   * SensorMetadata::transform is the scanner -> world pose (row-major 4x4), and origin is the
//     scanner position in the world frame. Importers apply a file's pose to the points exactly once
//     (E57 `pose`, PTX registration matrix); PCD `VIEWPOINT` is already expressed in the cloud's own
//     frame (PCL), so its points are not moved.
//   * Exporters that store scanner-local points plus a pose (E57, PTX) write
//     local = inverse(pose) * world, so a re-import applies the pose once and lands on the same
//     world points. A pose that is not rigid (registration with scale) cannot be stored as an E57
//     quaternion pose; then world points are written with no pose.

#include <array>
#include <cmath>

namespace cnori {

using Mat4 = std::array<double, 16>;

inline bool pose_is_identity(const Mat4& m, double tol = 1e-12) noexcept {
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      if (std::abs(m[static_cast<size_t>(r * 4 + c)] - (r == c ? 1.0 : 0.0)) > tol) return false;
    }
  }
  return true;
}

/// Rotation part orthonormal with determinant +1, bottom row (0, 0, 0, 1).
inline bool pose_is_rigid(const Mat4& m, double tol = 1e-6) noexcept {
  if (std::abs(m[12]) > tol || std::abs(m[13]) > tol || std::abs(m[14]) > tol || std::abs(m[15] - 1.0) > tol) {
    return false;
  }
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      double dot = 0.0;
      for (int k = 0; k < 3; ++k) dot += m[static_cast<size_t>(k * 4 + a)] * m[static_cast<size_t>(k * 4 + b)];
      if (std::abs(dot - (a == b ? 1.0 : 0.0)) > tol) return false;
    }
  }
  const double det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) +
                     m[2] * (m[4] * m[9] - m[5] * m[8]);
  return det > 0.0;
}

/// Inverse of a rigid pose: [R^T | -R^T t].
inline Mat4 pose_inverse_rigid(const Mat4& m) noexcept {
  Mat4 o{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) o[static_cast<size_t>(r * 4 + c)] = m[static_cast<size_t>(c * 4 + r)];
  }
  for (int r = 0; r < 3; ++r) {
    o[static_cast<size_t>(r * 4 + 3)] =
        -(o[static_cast<size_t>(r * 4)] * m[3] + o[static_cast<size_t>(r * 4 + 1)] * m[7] + o[static_cast<size_t>(r * 4 + 2)] * m[11]);
  }
  o[15] = 1.0;
  return o;
}

inline void pose_apply_point(const Mat4& m, double& x, double& y, double& z) noexcept {
  const double px = x, py = y, pz = z;
  x = m[0] * px + m[1] * py + m[2] * pz + m[3];
  y = m[4] * px + m[5] * py + m[6] * pz + m[7];
  z = m[8] * px + m[9] * py + m[10] * pz + m[11];
}

/// Rotates a direction (normals) by the pose's 3x3 part.
inline void pose_apply_vector(const Mat4& m, double& x, double& y, double& z) noexcept {
  const double px = x, py = y, pz = z;
  x = m[0] * px + m[1] * py + m[2] * pz;
  y = m[4] * px + m[5] * py + m[6] * pz;
  z = m[8] * px + m[9] * py + m[10] * pz;
}

}  // namespace cnori
