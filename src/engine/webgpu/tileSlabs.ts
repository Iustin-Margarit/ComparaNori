/**
 * H-16: GPU tile memory as a few large storage "slabs" with a free-list sub-allocator (in points),
 * so a frame binds each slab once and draws all of its visible tiles with one dispatch per pass
 * (instead of one buffer + bind group + dispatch per tile).
 *
 * The allocator and the per-frame workgroup table are plain TypeScript (unit-tested); the GPU
 * buffers live in computeRasterizer.ts.
 */

/** First-fit free list over [0, capacity) with coalescing on free. Units are points. */
export class RangeAllocator {
  /** Sorted, non-overlapping, non-adjacent free ranges [start, start + len). */
  private readonly free: Array<{ start: number; len: number }>;
  used = 0;

  constructor(readonly capacity: number) {
    this.free = capacity > 0 ? [{ start: 0, len: capacity }] : [];
  }

  alloc(len: number): number {
    if (len <= 0) return -1;
    for (let i = 0; i < this.free.length; ++i) {
      const r = this.free[i];
      if (r.len < len) continue;
      const start = r.start;
      if (r.len === len) this.free.splice(i, 1);
      else {
        r.start += len;
        r.len -= len;
      }
      this.used += len;
      return start;
    }
    return -1;
  }

  release(start: number, len: number): void {
    if (len <= 0) return;
    let i = 0;
    while (i < this.free.length && this.free[i].start < start) ++i;
    const prev = i > 0 ? this.free[i - 1] : null;
    const next = i < this.free.length ? this.free[i] : null;
    if ((prev && prev.start + prev.len > start) || (next && start + len > next.start) || start + len > this.capacity) {
      throw new Error(`RangeAllocator: bad release [${start}, ${start + len})`);
    }
    this.used -= len;
    if (prev && prev.start + prev.len === start) {
      prev.len += len;
      if (next && prev.start + prev.len === next.start) {
        prev.len += next.len;
        this.free.splice(i, 1);
      }
      return;
    }
    if (next && start + len === next.start) {
      next.start = start;
      next.len += len;
      return;
    }
    this.free.splice(i, 0, { start, len });
  }

  /** Free ranges (tests). */
  freeRanges(): ReadonlyArray<{ start: number; len: number }> {
    return this.free;
  }
}

export const WORKGROUP_POINTS = 256;
/**
 * u32 words per tile record (three vec4<u32> in WGSL): firstPoint, pointCount, cloudSlot,
 * firstWorkgroup | minX, minY, minZ, 0 | stepX, stepY, stepZ, 0. Min and step are f32 bit patterns
 * (H-22 dequantization).
 */
export const TILE_RECORD_WORDS = 12;
const NO_QUANT = new Float32Array([0, 0, 0, 1, 1, 1]);

/**
 * One slab's draw list for a frame: `tiles` holds TILE_RECORD_WORDS u32 per tile, and `wg` maps
 * each workgroup to its tile, with wg[0] = the workgroup count (entries start at wg[1]).
 */
export class SlabDrawList {
  tiles = new Uint32Array(64 * TILE_RECORD_WORDS);
  wg = new Uint32Array(256);
  tileCount = 0;
  wgCount = 0;

  reset(): void {
    this.tileCount = 0;
    this.wgCount = 0;
  }

  private readonly f32 = new Float32Array(1);
  private readonly f32bits = new Uint32Array(this.f32.buffer);

  /** `quant` = {minX, minY, minZ, stepX, stepY, stepZ} of the tile (H-22). */
  add(firstPoint: number, pointCount: number, cloudSlot: number, quant: ArrayLike<number> = NO_QUANT): void {
    if (pointCount <= 0) return;
    const nwg = Math.ceil(pointCount / WORKGROUP_POINTS);
    if ((this.tileCount + 1) * TILE_RECORD_WORDS > this.tiles.length) {
      const t = new Uint32Array(this.tiles.length * 2);
      t.set(this.tiles);
      this.tiles = t;
    }
    if (1 + this.wgCount + nwg > this.wg.length) {
      const w = new Uint32Array(Math.max(this.wg.length * 2, 1 + this.wgCount + nwg));
      w.set(this.wg);
      this.wg = w;
    }
    const k = this.tileCount++;
    const b = k * TILE_RECORD_WORDS;
    this.tiles[b] = firstPoint;
    this.tiles[b + 1] = pointCount;
    this.tiles[b + 2] = cloudSlot;
    this.tiles[b + 3] = this.wgCount;
    for (let a = 0; a < 3; ++a) {
      this.f32[0] = quant[a];
      this.tiles[b + 4 + a] = this.f32bits[0];
      this.f32[0] = quant[3 + a];
      this.tiles[b + 8 + a] = this.f32bits[0];
    }
    this.tiles[b + 7] = 0;
    this.tiles[b + 11] = 0;
    this.wg.fill(k, 1 + this.wgCount, 1 + this.wgCount + nwg);
    this.wgCount += nwg;
    this.wg[0] = this.wgCount;
  }
}

/** 2D dispatch size for `wgCount` workgroups (each dimension <= maxPerDim). */
export function dispatchDims(wgCount: number, maxPerDim = 65535): [number, number] {
  if (wgCount <= maxPerDim) return [Math.max(wgCount, 0), 1];
  return [maxPerDim, Math.ceil(wgCount / maxPerDim)];
}

/**
 * CPU mirror of the WGSL lookup (tests): which point (tile index, local index) a thread handles,
 * or null for an idle thread.
 */
export function threadToPoint(
  list: SlabDrawList,
  wgX: number,
  wgY: number,
  numWgX: number,
  localIdx: number
): { tile: number; point: number; slot: number } | null {
  const wg = wgY * numWgX + wgX;
  if (wg >= list.wg[0] || list.wgCount === 0) return null;
  const t = list.wg[1 + wg];
  const b = t * TILE_RECORD_WORDS;
  const local = (wg - list.tiles[b + 3]) * WORKGROUP_POINTS + localIdx;
  if (local >= list.tiles[b + 1]) return null;
  return { tile: t, point: list.tiles[b] + local, slot: list.tiles[b + 2] };
}

/**
 * CPU mirror of the WGSL / GLSL tile decode (H-22, tests): point `i` of a quantized tile of
 * `count` points as [x, y, z, rgba, scalar].
 */
export function decodeTilePoint(
  tile: Uint8Array,
  count: number,
  i: number,
  quant: ArrayLike<number>
): [number, number, number, number, number] {
  const dv = new DataView(tile.buffer, tile.byteOffset, tile.byteLength);
  const w0 = dv.getUint32(12 * i, true);
  const w1 = dv.getUint32(12 * i + 4, true);
  const qx = w0 & 0x1fffff;
  const qy = ((w0 >>> 21) | ((w1 & 0x3ff) << 11)) >>> 0;
  const qz = (w1 >>> 10) & 0x1fffff;
  const f = Math.fround;
  return [
    f(quant[0] + f(qx * quant[3])),
    f(quant[1] + f(qy * quant[4])),
    f(quant[2] + f(qz * quant[5])),
    dv.getUint32(12 * i + 8, true),
    dv.getFloat32(12 * count + 4 * i, true),
  ];
}
