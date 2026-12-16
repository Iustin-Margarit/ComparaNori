/**
 * Phase 7.5 renderer hardening (H-16 … H-20): pure logic of the WebGPU path, testable without a GPU.
 */
import { describe, expect, it } from 'vitest';
import { depth01FromLinear, hqsInSlab, linearizeDepth01, HQS_RELATIVE_DEPTH_EPSILON } from '../src/engine/webgpu/hqsDepth';
import { CadCamera } from '../src/engine/camera/cadCamera';

describe('H-17: HQS depth slab in linear view depth', () => {
  it('linearize / delinearize round-trip for perspective and ortho', () => {
    for (const ortho of [false, true]) {
      for (const lin of [0.5, 3, 40, 900]) {
        const ndc = depth01FromLinear(lin, 0.1, 1000, ortho);
        expect(linearizeDepth01(ndc, 0.1, 1000, ortho)).toBeCloseTo(lin, 3);
      }
    }
  });

  it('accepts the same fraction of the distance near and far (the fixed NDC epsilon did not)', () => {
    const cam = new CadCamera();
    cam.fitToBounds({ minX: -500, minY: -500, minZ: -50, maxX: 500, maxY: 500, maxZ: 50, valid: true });
    const { near, far } = cam.getClipPlanes();
    for (const ortho of [false, true]) {
      for (const d of [near * 20, 10, 200, far * 0.5]) {
        const minNdc = depth01FromLinear(d, near, far, ortho);
        const inside = depth01FromLinear(d * (1 + HQS_RELATIVE_DEPTH_EPSILON * 0.9), near, far, ortho);
        const outside = depth01FromLinear(d * (1 + HQS_RELATIVE_DEPTH_EPSILON * 1.1), near, far, ortho);
        expect(hqsInSlab(minNdc, minNdc, near, far, ortho)).toBe(true);
        expect(hqsInSlab(inside, minNdc, near, far, ortho)).toBe(true);
        expect(hqsInSlab(outside, minNdc, near, far, ortho)).toBe(false);
      }
    }
    // Why: the old fixed NDC slab (0.00018) covered wildly different linear thicknesses.
    const slabAt = (d: number) => linearizeDepth01(depth01FromLinear(d, near, far, false) + 0.00018, near, far, false) - d;
    expect(slabAt(far * 0.5) / (far * 0.5)).toBeGreaterThan(100 * (slabAt(near * 20) / (near * 20)));
  });
});

import { MaxHeap } from '../src/engine/scene/binaryHeap';
import { SharedVramBudget } from '../src/engine/scene/vramBudget';
import {
  GPU_POINT_STRIDE_BYTES,
  LOD_REFINE_PIXEL_SPACING,
  MAX_INFLIGHT_BATCHES,
  OctreeTileStreamer,
  makeSseContext,
  NodePlacement,
  projectedSpacingPx,
  type TileGpuAllocator,
} from '../src/engine/scene/tileStreamer';
import { FrameScheduler } from '../src/engine/frameScheduler';
import type { OctreeMeta, OctreeNodeMeta, TileBatchResult } from '../src/shared/ipc';

/** A complete octree of `depth` levels over a 100 m cube; every node holds `pts` points. */
function makeOctree(depth: number, pts: number, octreeId = 1): OctreeMeta {
  const nodes: OctreeNodeMeta[] = [];
  const build = (parentId: number, level: number, cx: number, cy: number, cz: number, half: number): number => {
    const id = nodes.length;
    const cell = half * 2;
    nodes.push({
      id, parentId, firstChild: 0, childCount: 0, level, pointCount: pts, subtreePoints: 0,
      cx, cy, cz, radius: half * Math.sqrt(3), spacing: cell / Math.sqrt(pts),
    });
    return id;
  };
  // Breadth-first so children are contiguous.
  build(-1, 0, 0, 0, 0, 50);
  for (let i = 0; i < nodes.length; ++i) {
    const n = nodes[i];
    if (n.level + 1 >= depth) continue;
    const h = n.radius / Math.sqrt(3) / 2;
    n.firstChild = nodes.length;
    n.childCount = 8;
    for (let k = 0; k < 8; ++k) {
      build(n.id, n.level + 1, n.cx + (k & 1 ? h : -h), n.cy + (k & 2 ? h : -h), n.cz + (k & 4 ? h : -h), h);
    }
  }
  return {
    octreeId, name: 'mock', sourcePath: '', totalPoints: nodes.length * pts, nodeCount: nodes.length,
    maxDepth: depth - 1, payloadBytes: nodes.length * pts * GPU_POINT_STRIDE_BYTES,
    localBounds: { minX: -50, minY: -50, minZ: -50, maxX: 50, maxY: 50, maxZ: 50, valid: true },
    rootSize: 100, scalarMin: 0, scalarMax: 1, hasRgb: true, hasIntensity: false, isMmapBacked: false,
    globalShift: [0, 0, 0], nodes,
  };
}

function harness(meta: OctreeMeta) {
  const live = new Set<number>();
  let next = 0;
  const alloc: TileGpuAllocator<number> = {
    uploadTile: () => { const h = ++next; live.add(h); return h; },
    destroyTile: (h) => { live.delete(h); },
  };
  const pending: Array<() => void> = [];
  let fetches = 0;
  const fetchBatch = (_id: number, nodeIds: number[]): Promise<TileBatchResult> => {
    fetches += 1;
    return new Promise((resolve) => {
      pending.push(() => {
        const counts = new Uint32Array(nodeIds.map((n) => meta.nodes[n].pointCount));
        const offsets = new Uint32Array(nodeIds.length);
        let total = 0;
        for (let i = 0; i < nodeIds.length; ++i) { offsets[i] = total; total += counts[i] * GPU_POINT_STRIDE_BYTES; }
        resolve({ payload: new Uint8Array(total), byteOffsets: offsets, pointCounts: counts, quant: new Float32Array(nodeIds.length * 6) });
      });
    });
  };
  const flush = async () => {
    while (pending.length) pending.shift()!();
    await new Promise((r) => setTimeout(r, 0));
  };
  return { alloc, fetchBatch, flush, live, fetchCount: () => fetches, pendingCount: () => pending.length };
}

/** Runs select → request → resolve until nothing new arrives. */
async function settle(s: OctreeTileStreamer<number>, cam: CadCamera, budget: SharedVramBudget | null, h: ReturnType<typeof harness>, pointBudget = 1e9) {
  for (let i = 0; i < 40; ++i) {
    budget?.beginFrame();
    const f = s.selectVisibleTiles(cam, 1280, 720, true, pointBudget, 64);
    if (f.missingNodeIds.length === 0 && h.pendingCount() === 0) return f;
    s.requestTiles(f.missingNodeIds);
    await h.flush();
  }
  budget?.beginFrame();
  return s.selectVisibleTiles(cam, 1280, 720, true, pointBudget, 64);
}

describe('H-18: LOD streamer', () => {
  it('MaxHeap pops in descending score order', () => {
    const heap = new MaxHeap<number>();
    const vals = Array.from({ length: 500 }, (_, i) => (i * 7919) % 1000);
    for (const v of vals) heap.push(v, v);
    const out: number[] = [];
    const sc = { score: 0 };
    while (heap.size) { const v = heap.pop(sc)!; expect(sc.score).toBe(v); out.push(v); }
    expect(out).toEqual([...vals].sort((a, b) => b - a));
    expect(heap.pop()).toBeUndefined();
  });

  it('projected spacing is the LOD priority: halves with distance, ortho ignores distance', () => {
    const meta = makeOctree(1, 10_000);
    const cam = new CadCamera();
    cam.fitToBounds(meta.localBounds);
    const node = meta.nodes[0];
    const near = projectedSpacingPx(node, makeSseContext(cam, 720));
    cam.distance *= 2;
    const far = projectedSpacingPx(node, makeSseContext(cam, 720));
    expect(far).toBeLessThan(near * 0.75);
    cam.projection = 'orthographic';
    const o1 = projectedSpacingPx(node, makeSseContext(cam, 720));
    const moved = { ...node, cx: node.cx + 1000 };
    expect(projectedSpacingPx(moved, makeSseContext(cam, 720))).toBeCloseTo(o1, 9);
  });

  it('refines only while points are spaced more than LOD_REFINE_PIXEL_SPACING apart, deeper when closer', async () => {
    const meta = makeOctree(4, 4_000);
    const deepestDrawn = async (distanceScale: number) => {
      const h = harness(meta);
      const s = new OctreeTileStreamer(meta, h.alloc, h.fetchBatch, 1 << 30);
      const cam = new CadCamera();
      cam.fitToBounds(meta.localBounds);
      cam.distance *= distanceScale;
      const f = await settle(s, cam, null, h);
      const sse = makeSseContext(cam, 720);
      // Every drawn non-root node's parent was too coarse on screen.
      for (const t of f.visibleTiles) {
        const n = meta.nodes[t.nodeId];
        if (n.parentId >= 0) expect(projectedSpacingPx(meta.nodes[n.parentId], sse)).toBeGreaterThan(LOD_REFINE_PIXEL_SPACING);
      }
      return Math.max(...f.visibleTiles.map((t) => meta.nodes[t.nodeId].level));
    };
    const far = await deepestDrawn(40);
    const close = await deepestDrawn(0.6);
    expect(close).toBeGreaterThan(far);
  });

  it('keeps at most MAX_INFLIGHT_BATCHES fetches in flight', () => {
    const meta = makeOctree(3, 1_000);
    const h = harness(meta);
    const s = new OctreeTileStreamer(meta, h.alloc, h.fetchBatch, 1 << 30);
    for (let i = 0; i < 10; ++i) s.requestTiles([i]);
    expect(h.fetchCount()).toBe(MAX_INFLIGHT_BATCHES);
    expect(s.inflightBatchCount).toBe(MAX_INFLIGHT_BATCHES);
  });

  it('drops a fetched tile the view no longer wants instead of uploading it', async () => {
    const meta = makeOctree(3, 1_000);
    const h = harness(meta);
    const budget = new SharedVramBudget(1 << 30);
    const s = new OctreeTileStreamer(meta, h.alloc, h.fetchBatch, budget);
    const cam = new CadCamera();
    cam.fitToBounds(meta.localBounds);
    budget.beginFrame();
    const f = s.selectVisibleTiles(cam, 1280, 720, true, 1e9);
    s.requestTiles(f.missingNodeIds); // root
    await h.flush();
    budget.beginFrame();
    const f2 = s.selectVisibleTiles(cam, 1280, 720, true, 1e9);
    expect(f2.missingNodeIds.length).toBeGreaterThan(0);
    s.requestTiles(f2.missingNodeIds);
    // The camera turns away for several frames before the fetch completes.
    cam.fitToBounds({ minX: 5000, minY: 5000, minZ: 5000, maxX: 5001, maxY: 5001, maxZ: 5001, valid: true });
    for (let i = 0; i < 4; ++i) { budget.beginFrame(); s.selectVisibleTiles(cam, 1280, 720, true, 1e9); }
    await h.flush();
    expect(s.droppedStale).toBe(f2.missingNodeIds.length);
    expect(s.residentNodeCount).toBe(1);
  });
});

describe('H-22 review: a failing tile upload', () => {
  it('gives its VRAM reservation back and does not stop the rest of the batch', async () => {
    const meta = makeOctree(2, 10_000);
    const h = harness(meta);
    let calls = 0;
    const alloc: TileGpuAllocator<number> = {
      // every other upload throws (short buffer / lost device)
      uploadTile: (b, c, q) => { if (calls++ % 2 === 1) throw new Error('boom'); return h.alloc.uploadTile(b, c, q); },
      destroyTile: h.alloc.destroyTile,
    };
    const budget = new SharedVramBudget(64 * 1024 * 1024);
    const s = new OctreeTileStreamer(meta, alloc, h.fetchBatch, budget);
    let arrived = 0;
    s.onTilesArrived = () => { arrived += 1; };
    const cam = new CadCamera();
    cam.fitToBounds(meta.localBounds);
    cam.distance *= 0.2;
    await settle(s, cam, budget, h);
    expect(s.uploadFailures).toBeGreaterThan(0);
    expect(s.residentNodeCount).toBe(h.live.size);
    expect(budget.usedBytes).toBe(s.vramUsedBytes);
    expect(s.inflightBatchCount).toBe(0);
    expect(arrived).toBeGreaterThan(0);
    s.dispose();
    expect(budget.usedBytes).toBe(0);
  });
});

describe('H-19: one VRAM budget across clouds', () => {
  it('never exceeds the budget, and evicts lower-priority visible tiles for more needed ones', async () => {
    const metaA = makeOctree(3, 20_000, 1);
    const metaB = makeOctree(3, 20_000, 2);
    const tile = 20_000 * GPU_POINT_STRIDE_BYTES; // 320 kB (H-22: 16 B/pt)
    const budget = new SharedVramBudget(0);
    budget.setLimit(105 * tile); // ~105 of the 146 tiles (above the 32 MiB floor)
    const ha = harness(metaA);
    const hb = harness(metaB);
    const a = new OctreeTileStreamer(metaA, ha.alloc, ha.fetchBatch, budget);
    const b = new OctreeTileStreamer(metaB, hb.alloc, hb.fetchBatch, budget);
    const cam = new CadCamera();
    cam.fitToBounds(metaA.localBounds);
    cam.distance *= 0.5;
    await settle(a, cam, budget, ha);
    await settle(b, cam, budget, hb);
    expect(budget.usedBytes).toBeLessThanOrEqual(budget.limitBytes);
    expect(budget.usedBytes).toBe(a.vramUsedBytes + b.vramUsedBytes);
    expect(ha.live.size + hb.live.size).toBe((a.vramUsedBytes + b.vramUsedBytes) / tile);
    // Both clouds share the budget (no equal split): each got tiles, together close to the limit.
    expect(a.residentNodeCount).toBeGreaterThan(1);
    expect(b.residentNodeCount).toBeGreaterThan(1);
    expect(budget.limitBytes - budget.usedBytes).toBeLessThan(tile * 2);

    // Hide cloud B: its tiles become stale and give way to A first.
    const bBefore = b.residentNodeCount;
    for (let i = 0; i < 3; ++i) { budget.beginFrame(); a.selectVisibleTiles(cam, 1280, 720, true, 1e9, 64); }
    cam.distance *= 0.3;
    await settle(a, cam, budget, ha);
    expect(b.residentNodeCount).toBeLessThan(bBefore);
    expect(budget.usedBytes).toBeLessThanOrEqual(budget.limitBytes);

    // Shrinking the budget evicts at once; roots stay.
    budget.setLimit(0);
    expect(budget.usedBytes).toBeLessThanOrEqual(32 * 1024 * 1024);
    a.dispose();
    b.dispose();
    expect(budget.usedBytes).toBe(0);
    expect(ha.live.size + hb.live.size).toBe(0);
  });

  it('refuses an upload that cannot fit rather than overshooting', () => {
    const budget = new SharedVramBudget(32 * 1024 * 1024);
    expect(budget.reserve(33 * 1024 * 1024, Infinity)).toBe(false);
    expect(budget.reserve(30 * 1024 * 1024, Infinity)).toBe(true);
    expect(budget.reserve(4 * 1024 * 1024, Infinity)).toBe(false); // nothing evictable
    expect(budget.usedBytes).toBe(30 * 1024 * 1024);
  });

  it('render on demand: frames only for camera changes, invalidations and continuous input', () => {
    const fs = new FrameScheduler();
    const sig = new Float64Array([1, 2, 3]);
    expect(fs.shouldRender(sig, false)).toBe(true); // first frame
    expect(fs.shouldRender(sig, false)).toBe(false); // idle
    expect(fs.shouldRender(sig, false)).toBe(false);
    sig[1] = 2.5; // camera moved
    expect(fs.shouldRender(sig, false)).toBe(true);
    expect(fs.shouldRender(sig, false)).toBe(false);
    fs.invalidate(); // e.g. tiles arrived
    expect(fs.shouldRender(sig, false)).toBe(true);
    expect(fs.shouldRender(sig, true)).toBe(true); // keyboard fly
    expect(fs.shouldRender(sig, false)).toBe(false);
    expect(fs.skippedFrames).toBe(4);
  });
});

import { computeAdaptiveHardwareBudget, INTEGRATED_GPU_POINT_BUDGET, resolveGpuMemory, type GpuAdapterMemory } from '../src/shared/ipc';
import { DeviceLossPolicy } from '../src/engine/deviceLossPolicy';
import { pickRequiredLimits } from '../src/engine/webgpu/computeRasterizer';
import { loadNativeAddon } from '../src/native-host/loadAddon';

describe('H-20: device limits, device loss, real VRAM', () => {
  const MiB = 1024 * 1024;
  const GiB = 1024 * MiB;
  // This dev machine's shape: RTX 3050 Laptop 4 GB + Radeon 660M (512 MB carve-out) + Basic Render.
  const adapters: GpuAdapterMemory[] = [
    { vendorId: 0x10de, deviceId: 0x25a2, description: 'NVIDIA GeForce RTX 3050 Laptop GPU', dedicatedVideoMemory: 4 * GiB, sharedSystemMemory: 7.6 * GiB },
    { vendorId: 0x1002, deviceId: 0x1681, description: 'AMD Radeon(TM) Graphics', dedicatedVideoMemory: 512 * MiB, sharedSystemMemory: 7.6 * GiB },
  ];

  it('requests the adapter buffer limits instead of the WebGPU defaults', () => {
    expect(pickRequiredLimits({ maxBufferSize: 2 * GiB, maxStorageBufferBindingSize: 2 * GiB - 4 })).toEqual({
      maxBufferSize: 2 * GiB,
      maxStorageBufferBindingSize: 2 * GiB - 4,
    });
  });

  it('matches the WebGPU vendor to the OS adapter and sizes the budget from its memory', () => {
    const nv = resolveGpuMemory('nvidia', adapters)!;
    expect(nv.integrated).toBe(false);
    expect(nv.dedicatedBytes).toBe(4 * GiB);
    const amd = resolveGpuMemory('amd', adapters)!;
    expect(amd.integrated).toBe(true);
    expect(resolveGpuMemory('intel', adapters)).toBeNull();
    expect(resolveGpuMemory('nvidia', [])).toBeNull();

    const tierOnly = computeAdaptiveHardwareBudget(16 * GiB, 'webgpu', 2 * GiB);
    expect(tierOnly.vramSource).toBe('tier-default');
    // Discrete 4 GB: 60% of VRAM, under the tier cap.
    const d = computeAdaptiveHardwareBudget(16 * GiB, 'webgpu', 2 * GiB, nv);
    expect(d.vramSource).toBe('dedicated-vram');
    expect(d.maxVramBudgetBytes).toBe(Math.min(tierOnly.maxVramBudgetBytes, Math.floor(4 * GiB * 0.6)));
    // A 2 GB card no longer gets the 2.4 GB tier default.
    const small = computeAdaptiveHardwareBudget(16 * GiB, 'webgpu', 2 * GiB, { ...nv, dedicatedBytes: 2 * GiB });
    expect(small.maxVramBudgetBytes).toBeLessThan(2 * GiB);
    // Integrated: from shared memory, at most 1 GiB.
    const i = computeAdaptiveHardwareBudget(16 * GiB, 'webgpu', 2 * GiB, amd);
    expect(i.vramSource).toBe('shared-memory');
    expect(i.maxVramBudgetBytes).toBeLessThanOrEqual(1 * GiB);
    expect(i.maxVramBudgetBytes).toBeGreaterThanOrEqual(256 * MiB);
  });

  it('BL-046: an integrated GPU draws at most the measured 1.5M points per frame; a discrete one keeps its tier', () => {
    const nv = resolveGpuMemory('nvidia', adapters)!;
    const amd = resolveGpuMemory('amd', adapters)!;
    const tier = computeAdaptiveHardwareBudget(16 * GiB, 'webgpu', 2 * GiB);
    expect(tier.targetPointBudget).toBe(12_000_000);
    expect(computeAdaptiveHardwareBudget(16 * GiB, 'webgpu', 2 * GiB, nv).targetPointBudget).toBe(12_000_000);
    expect(computeAdaptiveHardwareBudget(16 * GiB, 'webgpu', 2 * GiB, amd).targetPointBudget).toBe(INTEGRATED_GPU_POINT_BUDGET);
    expect(INTEGRATED_GPU_POINT_BUDGET).toBe(1_500_000);
    // The WebGL 2 tier on an integrated GPU is capped the same way.
    expect(computeAdaptiveHardwareBudget(16 * GiB, 'webgl2', 2 * GiB, amd).targetPointBudget).toBe(INTEGRATED_GPU_POINT_BUDGET);
  });

  it('re-creates the renderer after a loss, and falls back to WebGL 2 after repeated losses', () => {
    const p = new DeviceLossPolicy(3, 60_000);
    expect(p.record(0)).toBe('reinit');
    expect(p.record(1_000)).toBe('reinit');
    expect(p.record(2_000)).toBe('fallback');
    const q = new DeviceLossPolicy(3, 60_000);
    expect(q.record(0)).toBe('reinit');
    expect(q.record(70_000)).toBe('reinit');
    expect(q.record(140_000)).toBe('reinit'); // spread out: each is recovered
  });

  it('the native engine reports the OS adapters with their memory (Windows)', () => {
    const sys = loadNativeAddon().getSystemInfo();
    if (process.platform !== 'win32') {
      expect(sys.gpuAdapters ?? []).toEqual([]);
      return;
    }
    expect(sys.gpuAdapters!.length).toBeGreaterThan(0);
    for (const a of sys.gpuAdapters!) {
      expect(a.vendorId).toBeGreaterThan(0);
      expect(a.description.length).toBeGreaterThan(0);
      expect(a.dedicatedVideoMemory + a.sharedSystemMemory).toBeGreaterThan(0);
    }
  });
});

import { RangeAllocator, SlabDrawList, WORKGROUP_POINTS, dispatchDims, threadToPoint } from '../src/engine/webgpu/tileSlabs';

describe('H-16: tile slabs and single dispatch', () => {
  it('RangeAllocator: first fit, exact accounting, coalescing frees, rejects bad frees', () => {
    const a = new RangeAllocator(100);
    const x = a.alloc(30);
    const y = a.alloc(30);
    const z = a.alloc(30);
    expect([x, y, z]).toEqual([0, 30, 60]);
    expect(a.alloc(20)).toBe(-1); // only 10 left
    a.release(y, 30);
    expect(a.alloc(20)).toBe(30); // first fit into the hole
    a.release(30, 20);
    a.release(x, 30);
    a.release(z, 30);
    expect(a.used).toBe(0);
    expect(a.freeRanges()).toEqual([{ start: 0, len: 100 }]); // fully coalesced
    expect(() => a.release(10, 5)).toThrow(); // double free
    // Randomised: never hands out overlapping ranges, always coalesces back.
    const b = new RangeAllocator(10_000);
    const live: Array<[number, number]> = [];
    let seed = 7;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32);
    for (let i = 0; i < 4000; ++i) {
      if (live.length && rnd() < 0.45) {
        const [s, l] = live.splice(Math.floor(rnd() * live.length), 1)[0];
        b.release(s, l);
      } else {
        const l = 1 + Math.floor(rnd() * 300);
        const s = b.alloc(l);
        if (s >= 0) {
          for (const [s2, l2] of live) expect(s + l <= s2 || s2 + l2 <= s).toBe(true);
          live.push([s, l]);
        }
      }
    }
    expect(b.used).toBe(live.reduce((acc, [, l]) => acc + l, 0));
    for (const [s, l] of live) b.release(s, l);
    expect(b.freeRanges()).toEqual([{ start: 0, len: 10_000 }]);
  });

  it('the workgroup table maps every thread to exactly one point of the right tile and cloud', () => {
    const list = new SlabDrawList();
    const tiles = [
      { first: 0, count: 1, slot: 0 },
      { first: 1000, count: 256, slot: 1 },
      { first: 5000, count: 257, slot: 2 },
      { first: 20_000, count: 1300, slot: 0 },
      { first: 90_000, count: 0, slot: 3 }, // empty: no workgroups
    ];
    for (const t of tiles) list.add(t.first, t.count, t.slot);
    const expectedWg = tiles.reduce((acc, t) => acc + Math.ceil(t.count / WORKGROUP_POINTS), 0);
    expect(list.wgCount).toBe(expectedWg);
    expect(list.wg[0]).toBe(expectedWg);
    const seen = new Map<number, number>();
    const [nx, ny] = dispatchDims(list.wgCount, 3); // force a 2D grid
    expect(nx * ny).toBeGreaterThanOrEqual(list.wgCount);
    for (let wy = 0; wy < ny; ++wy) {
      for (let wx = 0; wx < nx; ++wx) {
        for (let l = 0; l < WORKGROUP_POINTS; ++l) {
          const r = threadToPoint(list, wx, wy, nx, l);
          if (!r) continue;
          expect(r.slot).toBe(tiles.find((t) => r.point >= t.first && r.point < t.first + t.count)!.slot);
          seen.set(r.point, (seen.get(r.point) ?? 0) + 1);
        }
      }
    }
    const total = tiles.reduce((acc, t) => acc + t.count, 0);
    expect(seen.size).toBe(total);
    for (const v of seen.values()) expect(v).toBe(1);
    // Many tiles: the table grows.
    list.reset();
    for (let i = 0; i < 5000; ++i) list.add(i * 300, 300, i % 70);
    expect(list.tileCount).toBe(5000);
    expect(list.wgCount).toBe(5000 * 2);
  });

  it('H-22: tile records carry the dequantization min / step as f32 bits', () => {
    const list = new SlabDrawList();
    list.add(10, 100, 3, [-1.5, 2.25, 1e6, 0.001, 0, 4.76837158203125e-7]);
    list.add(500, 7, 1, [0, 0, 0, 1, 1, 1]);
    const f = new Float32Array(list.tiles.buffer);
    expect(Array.from(list.tiles.subarray(0, 4))).toEqual([10, 100, 3, 0]);
    expect(Array.from(f.subarray(4, 7))).toEqual([-1.5, 2.25, 1e6]);
    expect(Array.from(f.subarray(8, 11))).toEqual([Math.fround(0.001), 0, 4.76837158203125e-7]);
    expect(list.tiles[7]).toBe(0);
    expect(list.tiles[11]).toBe(0);
    expect(Array.from(list.tiles.subarray(12, 16))).toEqual([500, 7, 1, 1]);
  });

  it('dispatchDims respects the per-dimension limit', () => {
    expect(dispatchDims(0)).toEqual([0, 1]);
    expect(dispatchDims(65535)).toEqual([65535, 1]);
    expect(dispatchDims(65536)).toEqual([65535, 2]);
  });
});

describe('BL-074 review F-01: LOD selection places octree nodes with the display matrix', () => {
  /** select → request → resolve with a model matrix, until nothing new arrives. */
  async function settleWith(s: OctreeTileStreamer<number>, cam: CadCamera, h: ReturnType<typeof harness>, model?: number[]) {
    for (let i = 0; i < 40; ++i) {
      const f = s.selectVisibleTiles(cam, 1280, 720, true, 1e9, 64, model);
      if (f.missingNodeIds.length === 0 && h.pendingCount() === 0) return f;
      s.requestTiles(f.missingNodeIds);
      await h.flush();
    }
    return s.selectVisibleTiles(cam, 1280, 720, true, 1e9, 64, model);
  }
  const translate = (x: number, y: number, z: number) => [1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z, 0, 0, 0, 1];

  it('a cloud drawn 5 km from its local frame refines exactly as it does at its local position', async () => {
    // Reference: the octree in its own frame, camera close above one corner.
    const ref = makeOctree(4, 400);
    const hr = harness(ref);
    const sr = new OctreeTileStreamer(ref, hr.alloc, hr.fetchBatch, 1e12);
    const camRef = new CadCamera();
    camRef.fitToBounds({ minX: -50, minY: -50, minZ: 40, maxX: -40, maxY: -40, maxZ: 50, valid: true });
    const want = await settleWith(sr, camRef, hr);
    // Refined past the root and its children, and culled: the view sees only part of the octree.
    expect(want.visibleNodeCount).toBeGreaterThan(9);
    expect(want.visibleNodeCount).toBeLessThan(ref.nodes.length);

    // The same octree drawn with T(5000, −2000, 30) (another shift in the scene frame), camera moved alike.
    const moved = makeOctree(4, 400, 2);
    const hm = harness(moved);
    const sm = new OctreeTileStreamer(moved, hm.alloc, hm.fetchBatch, 1e12);
    const cam = new CadCamera();
    cam.fitToBounds({ minX: 4950, minY: -2050, minZ: 70, maxX: 4960, maxY: -2040, maxZ: 80, valid: true });
    const got = await settleWith(sm, cam, hm, translate(5000, -2000, 30));
    expect(got.visibleNodeCount).toBe(want.visibleNodeCount);
    expect(got.visibleTiles.map((t) => t.nodeId).sort((a, b) => a - b)).toEqual(
      want.visibleTiles.map((t) => t.nodeId).sort((a, b) => a - b)
    );
  });

  it('scores a node with its centre, radius and spacing mapped by the model matrix', () => {
    const meta = makeOctree(2, 400);
    const node = meta.nodes[3];
    const cam = new CadCamera();
    cam.fitToBounds({ minX: 0, minY: 0, minZ: 0, maxX: 300, maxY: 300, maxZ: 300, valid: true });
    const sse = makeSseContext(cam, 720);
    // Rotation 90° about z, uniform scale 2, translation (100, 40, 7).
    const m = [0, -2, 0, 100, 2, 0, 0, 40, 0, 0, 2, 7, 0, 0, 0, 1];
    const mapped = {
      ...node,
      cx: -2 * node.cy + 100,
      cy: 2 * node.cx + 40,
      cz: 2 * node.cz + 7,
      radius: node.radius * 2,
      spacing: node.spacing * 2,
    };
    expect(new NodePlacement(m).spacingPx(node, sse)).toBeCloseTo(projectedSpacingPx(mapped, sse), 9);
    expect(new NodePlacement().spacingPx(node, sse)).toBe(projectedSpacingPx(node, sse));
  });
});
