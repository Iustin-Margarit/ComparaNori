import type { OctreeMeta, OctreeNodeMeta, TileBatchResult } from '@shared/ipc';
import { CadCamera, extractFrustumPlanes, isSphereInFrustum } from '@engine/camera/cadCamera';
import { MaxHeap } from '@engine/scene/binaryHeap';
import { SharedVramBudget, type EvictableTile, type VramBudgetClient } from '@engine/scene/vramBudget';

/** H-22: bytes per streamed point (quantized tile, see TileBatchResult). */
export const GPU_POINT_STRIDE_BYTES = 16;
/** Floats of dequantization data per tile: min xyz, step xyz. */
export const TILE_QUANT_FLOATS = 6;

/**
 * H-18: a node is refined (its children considered) while its own points are spaced more than this
 * many pixels apart on screen. Leaves stop the descent anyway.
 */
export const LOD_REFINE_PIXEL_SPACING = 1.0;
/** At most this many fetch batches per streamer are in flight at once. */
export const MAX_INFLIGHT_BATCHES = 2;
/** A fetched tile is dropped (not uploaded) if no selection has wanted it for this many frames. */
export const STALE_REQUEST_FRAMES = 2;

export interface TileGpuAllocator<THandle> {
  /** `quant` = {minX, minY, minZ, stepX, stepY, stepZ} for this tile. */
  uploadTile(bytes: Uint8Array, pointCount: number, quant: Float32Array): THandle;
  destroyTile(handle: THandle): void;
}

export interface ResidentTile<THandle> extends EvictableTile {
  pointCount: number;
  handle: THandle;
}

export interface FrameTraversalResult<THandle> {
  visibleTiles: ResidentTile<THandle>[];
  /** Missing nodes in priority order (most needed first). */
  missingNodeIds: number[];
  visibleNodeCount: number;
  renderedPoints: number;
}

/** Screen-space error inputs for one frame (shared by every node of the traversal). */
export interface SseContext {
  eye: readonly [number, number, number] | Float32Array | number[];
  /** Pixels per world unit at distance 1 (perspective) */
  pxPerUnitAtUnitDist: number;
  /** Pixels per world unit (orthographic; 0 for perspective). */
  orthoPxPerUnit: number;
}

export function makeSseContext(camera: CadCamera, viewportHeight: number): SseContext {
  const tanHalf = Math.max(Math.tan(((camera.fovDeg * Math.PI) / 180) * 0.5), 1e-3);
  const h = Math.max(viewportHeight, 1);
  if (camera.projection === 'orthographic') {
    const halfH = Math.max(camera.distance * tanHalf, 0.05);
    return { eye: camera.getEyePosition(), pxPerUnitAtUnitDist: 0, orthoPxPerUnit: h / (2 * halfH) };
  }
  return { eye: camera.getEyePosition(), pxPerUnitAtUnitDist: h / (2 * tanHalf), orthoPxPerUnit: 0 };
}

/** H-18: on-screen spacing (px) of a node's own points: its LOD priority. */
export function projectedSpacingPx(node: OctreeNodeMeta, sse: SseContext): number {
  return spacingPxAt(node.cx, node.cy, node.cz, node.radius, node.spacing, sse);
}

function spacingPxAt(cx: number, cy: number, cz: number, radius: number, spacing: number, sse: SseContext): number {
  if (sse.orthoPxPerUnit > 0) return spacing * sse.orthoPxPerUnit;
  const dx = cx - sse.eye[0];
  const dy = cy - sse.eye[1];
  const dz = cz - sse.eye[2];
  const dist = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz) - radius, 1e-3);
  return (spacing * sse.pxPerUnitAtUnitDist) / dist;
}

/** Column-major `vp` · row-major `m`, column-major, in double (no float32 rounding of large offsets). */
function vpTimesRowMajor(vp: ArrayLike<number>, m: readonly number[]): Float64Array {
  const out = new Float64Array(16);
  for (let c = 0; c < 4; ++c) {
    for (let r = 0; r < 4; ++r) {
      out[c * 4 + r] = vp[r] * m[c] + vp[4 + r] * m[4 + c] + vp[8 + r] * m[8 + c] + vp[12 + r] * m[12 + c];
    }
  }
  return out;
}

const isIdentityRowMajor = (m: readonly number[]): boolean =>
  m.length === 16 && m.every((v, i) => v === (i % 5 === 0 ? 1 : 0));

/**
 * BL-074 review F-01: places a cloud's octree nodes in the scene frame through its display model
 * matrix (row-major `T(shift − origin) · transform`). Frustum planes are taken from `VP · M`, so a
 * node's local bounding sphere is tested in its own frame (exact for any affine `M`); the LOD score
 * uses the node centre mapped by `M`, with radius and spacing scaled by `M`'s largest axis scale.
 */
export class NodePlacement {
  private readonly m: readonly number[] | null;
  private readonly scale: number;
  constructor(modelRowMajor?: readonly number[]) {
    this.m = modelRowMajor && !isIdentityRowMajor(modelRowMajor) ? modelRowMajor : null;
    const m = this.m;
    this.scale = m
      ? Math.max(Math.hypot(m[0], m[4], m[8]), Math.hypot(m[1], m[5], m[9]), Math.hypot(m[2], m[6], m[10]))
      : 1;
  }
  /** Column-major clip matrix whose frustum planes are in the node's local frame. */
  clip(vp: Float32Array): ArrayLike<number> {
    return this.m ? vpTimesRowMajor(vp, this.m) : vp;
  }
  spacingPx(node: OctreeNodeMeta, sse: SseContext): number {
    const m = this.m;
    if (!m) return projectedSpacingPx(node, sse);
    const { cx, cy, cz } = node;
    return spacingPxAt(
      m[0] * cx + m[1] * cy + m[2] * cz + m[3],
      m[4] * cx + m[5] * cy + m[6] * cz + m[7],
      m[8] * cx + m[9] * cy + m[10] * cz + m[11],
      node.radius * this.scale,
      node.spacing * this.scale,
      sse
    );
  }
}

/**
 * Backend-agnostic out-of-core LOD traversal, bounded async tile fetching, and VRAM accounting
 * against a budget shared by every streamer (H-18 / H-19). Works for WebGPU and WebGL 2 alike.
 */
export class OctreeTileStreamer<THandle> implements VramBudgetClient {
  readonly meta: OctreeMeta;
  private readonly allocator: TileGpuAllocator<THandle>;
  private readonly fetchBatch: (octreeId: number, nodeIds: number[]) => Promise<TileBatchResult>;
  private readonly budget: SharedVramBudget;
  private readonly ownsBudget: boolean;
  private readonly resident = new Map<number, ResidentTile<THandle>>();
  private readonly inflight = new Set<number>();
  private inflightBatches = 0;
  private batchWaiters: Array<() => void> = [];
  /** Latest frame and priority at which a selection wanted each missing node. */
  private readonly wanted = new Map<number, { frame: number; score: number }>();
  private readonly heap = new MaxHeap<OctreeNodeMeta>();
  private residentBytes = 0;
  private disposed = false;
  /** Called after tiles were uploaded (the view needs a new frame). */
  onTilesArrived: (() => void) | null = null;

  /** Counters for tests and the HUD. */
  droppedStale = 0;
  refusedByBudget = 0;
  /** Tiles the allocator refused (bad payload, lost device); their reservation is given back. */
  uploadFailures = 0;
  /** BL-077: tiles uploaded so far (the frame bench tells streaming frames from the others). */
  uploadedTiles = 0;

  constructor(
    meta: OctreeMeta,
    allocator: TileGpuAllocator<THandle>,
    fetchBatch: (octreeId: number, nodeIds: number[]) => Promise<TileBatchResult>,
    budget: SharedVramBudget | number
  ) {
    this.meta = meta;
    this.allocator = allocator;
    this.fetchBatch = fetchBatch;
    this.ownsBudget = typeof budget === 'number';
    this.budget = typeof budget === 'number' ? new SharedVramBudget(budget) : budget;
    this.budget.register(this);
  }

  get vramUsedBytes(): number {
    return this.residentBytes;
  }

  get vramBudgetBytes(): number {
    return this.budget.limitBytes;
  }

  get residentNodeCount(): number {
    return this.resident.size;
  }

  get inflightBatchCount(): number {
    return this.inflightBatches;
  }

  /** Only for a streamer that owns its budget (tests, standalone use). */
  setVramBudget(bytes: number): void {
    this.budget.setLimit(bytes);
  }

  /**
   * Selects the visible LOD tiles within `pointBudget`: frustum culling, then a best-first
   * traversal by projected point spacing. A node is refined while its spacing exceeds
   * LOD_REFINE_PIXEL_SPACING; children are visited only below a resident parent (coherent
   * progressive refinement). Advances the frame when this streamer owns its budget.
   */
  selectVisibleTiles(
    camera: CadCamera,
    viewportWidth: number,
    viewportHeight: number,
    depthZeroToOne: boolean,
    pointBudget: number,
    maxMissingToQueue = 16,
    /** BL-074 review F-01: the layer's display model matrix (row-major); identity when omitted. */
    modelRowMajor?: readonly number[]
  ): FrameTraversalResult<THandle> {
    if (this.ownsBudget) this.budget.beginFrame();
    const frame = this.budget.frame;
    const nodes = this.meta.nodes;
    if (nodes.length === 0) {
      return { visibleTiles: [], missingNodeIds: [], visibleNodeCount: 0, renderedPoints: 0 };
    }

    const aspect = Math.max(viewportWidth, 1) / Math.max(viewportHeight, 1);
    const vp = camera.getViewProjectionMatrix(aspect, depthZeroToOne);
    const place = new NodePlacement(modelRowMajor);
    const planes = extractFrustumPlanes(place.clip(vp), depthZeroToOne);
    const sse = makeSseContext(camera, viewportHeight);

    const visibleTiles: ResidentTile<THandle>[] = [];
    const missingNodeIds: number[] = [];
    let visibleNodeCount = 0;
    let renderedPoints = 0;

    const heap = this.heap;
    heap.clear();
    heap.push(nodes[0], Number.POSITIVE_INFINITY);
    const popped = { score: 0 };
    while (heap.size > 0) {
      const node = heap.pop(popped) as OctreeNodeMeta;
      const score = node.id === 0 ? place.spacingPx(node, sse) : popped.score;

      if (renderedPoints + node.pointCount > pointBudget && visibleTiles.length > 0) continue;

      visibleNodeCount += 1;
      const tile = this.resident.get(node.id);
      if (tile) {
        tile.lastUsedFrame = frame;
        tile.lastScore = score;
        visibleTiles.push(tile);
        renderedPoints += tile.pointCount;
      } else {
        this.wanted.set(node.id, { frame, score });
        if (missingNodeIds.length < maxMissingToQueue && !this.inflight.has(node.id)) {
          missingNodeIds.push(node.id);
        }
        continue; // children only below a resident parent
      }

      if (score <= LOD_REFINE_PIXEL_SPACING) continue; // fine enough on screen
      for (let c = 0; c < node.childCount; ++c) {
        const child = nodes[node.firstChild + c];
        if (!child) continue;
        if (!isSphereInFrustum(planes, child.cx, child.cy, child.cz, child.radius)) continue;
        heap.push(child, place.spacingPx(child, sse));
      }
    }

    // Forget wishes that no selection has repeated for a while.
    for (const [nid, w] of this.wanted) {
      if (w.frame < frame - STALE_REQUEST_FRAMES && !this.inflight.has(nid)) this.wanted.delete(nid);
    }
    return { visibleTiles, missingNodeIds, visibleNodeCount, renderedPoints };
  }

  /**
   * Fetches missing tiles (at most MAX_INFLIGHT_BATCHES batches in flight). On arrival a tile is
   * uploaded only if a recent selection still wants it and the shared budget makes room for it.
   */
  requestTiles(nodeIds: number[]): void {
    if (this.disposed || nodeIds.length === 0 || this.inflightBatches >= MAX_INFLIGHT_BATCHES) return;

    const toFetch: number[] = [];
    for (const nid of nodeIds) {
      if (!this.resident.has(nid) && !this.inflight.has(nid)) {
        this.inflight.add(nid);
        toFetch.push(nid);
      }
    }
    if (toFetch.length === 0) return;

    this.inflightBatches += 1;
    void this.fetchBatch(this.meta.octreeId, toFetch)
      .then((batch) => {
        if (this.disposed) return;
        let uploaded = 0;
        for (let i = 0; i < toFetch.length; ++i) {
          const nid = toFetch[i];
          this.inflight.delete(nid);
          if (this.resident.has(nid)) continue;
          const count = batch.pointCounts[i] ?? 0;
          if (count === 0) continue;

          const want = this.wanted.get(nid);
          if (!want || want.frame < this.budget.frame - STALE_REQUEST_FRAMES) {
            this.droppedStale += 1; // the view moved on: do not spend VRAM on it
            continue;
          }
          const byteLen = count * GPU_POINT_STRIDE_BYTES;
          if (!this.budget.reserve(byteLen, nid === 0 ? Number.POSITIVE_INFINITY : want.score)) {
            this.refusedByBudget += 1;
            continue;
          }
          const byteOff = batch.byteOffsets[i] ?? 0;
          const quant = batch.quant.subarray(i * TILE_QUANT_FLOATS, (i + 1) * TILE_QUANT_FLOATS);
          let handle: THandle;
          try {
            handle = this.allocator.uploadTile(batch.payload.subarray(byteOff, byteOff + byteLen), count, quant);
          } catch (err) {
            // Review fix (H-22): give the reservation back, and keep uploading the rest of the batch.
            this.budget.release(byteLen);
            this.uploadFailures += 1;
            console.warn('[TileStreamer] Tile upload failed:', err);
            continue;
          }
          this.resident.set(nid, {
            nodeId: nid,
            pointCount: count,
            byteSize: byteLen,
            handle,
            lastUsedFrame: want.frame,
            lastScore: want.score,
          });
          this.residentBytes += byteLen;
          this.wanted.delete(nid);
          uploaded += 1;
          this.uploadedTiles += 1;
        }
        if (uploaded > 0) this.onTilesArrived?.();
      })
      .catch((err) => {
        for (const nid of toFetch) this.inflight.delete(nid);
        console.warn('[TileStreamer] Batch tile fetch failed:', err);
      })
      .finally(() => {
        this.inflightBatches -= 1;
        this.releaseBatchWaiters();
      });
  }

  /** Resolves when the next fetch in flight has ended (arrived, failed or been dropped). */
  nextBatchDone(): Promise<void> {
    if (this.disposed || this.inflightBatches === 0) return Promise.resolve();
    return new Promise((r) => this.batchWaiters.push(r));
  }

  private releaseBatchWaiters(): void {
    const waiting = this.batchWaiters;
    this.batchWaiters = [];
    for (const resolve of waiting) resolve();
  }

  *evictableTiles(): Iterable<EvictableTile> {
    for (const t of this.resident.values()) {
      if (t.nodeId !== 0) yield t;
    }
  }

  evictTile(nodeId: number): number {
    const t = this.resident.get(nodeId);
    if (!t) return 0;
    this.allocator.destroyTile(t.handle);
    this.resident.delete(nodeId);
    this.residentBytes -= t.byteSize;
    return t.byteSize;
  }

  dispose(): void {
    this.disposed = true;
    this.releaseBatchWaiters();
    for (const tile of this.resident.values()) {
      this.allocator.destroyTile(tile.handle);
    }
    this.budget.release(this.residentBytes);
    this.budget.unregister(this);
    this.resident.clear();
    this.inflight.clear();
    this.wanted.clear();
    this.residentBytes = 0;
  }
}
