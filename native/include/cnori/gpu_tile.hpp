#pragma once
// H-22 / ADR-0003: the GPU tile payload, derived per node from GpuPoint20.
//
// Layout of one tile of n points (16 B/pt, all words little-endian u32):
//   words [0, 3n):   per point { w0, w1, rgba }, position quantized to 21 bits per axis relative
//                     to the node's own point bounds: x = w0[0:21], y = w0[21:32] | w1[0:10] << 11,
//                     z = w1[10:31];
//   words [3n, 4n):  the active scalar column (f32).
// Per tile, 6 floats { minX, minY, minZ, stepX, stepY, stepZ } decode a point as min + q * step.
// 21 bits keep a 10 km root node to ~5 mm (u16 would snap ~15 cm, visible up close).
#include "cnori/octree.hpp"

#include <cstdint>

namespace cnori {

constexpr uint32_t kGpuTileBytesPerPoint = 16;
constexpr uint32_t kGpuTileQuantFloats = 6;
constexpr uint32_t kQuantBits = 21;
constexpr uint32_t kQuantMax = (1u << kQuantBits) - 1u;

/// Packs `n` points into `dst` (kGpuTileBytesPerPoint * n bytes, 4-byte aligned) and writes the
/// decode parameters to `quant`. Non-finite coordinates decode to the tile minimum.
void pack_gpu_tile(const GpuPoint20* src, uint32_t n, uint8_t* dst, float quant[kGpuTileQuantFloats]) noexcept;

/// Reference decoder (tests): point `i` of a packed tile back to x, y, z, rgba, scalar.
GpuPoint20 unpack_gpu_tile_point(const uint8_t* tile, uint32_t n, uint32_t i, const float quant[kGpuTileQuantFloats]) noexcept;

}  // namespace cnori
