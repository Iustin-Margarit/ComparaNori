/**
 * BL-077: what the GPU frame bench reports. Frame times are summarised with the rule the H-29 rows
 * used, and the streamer counts the tiles it uploads (the bench's `uploadFrames`), not the ones it
 * drops as stale or fails to upload.
 */
import { describe, expect, it } from 'vitest';
import { CadCamera } from '../src/engine/camera/cadCamera';
import { SharedVramBudget } from '../src/engine/scene/vramBudget';
import { GPU_POINT_STRIDE_BYTES, OctreeTileStreamer, type TileGpuAllocator } from '../src/engine/scene/tileStreamer';
import type { OctreeMeta, OctreeNodeMeta, TileBatchResult } from '../src/shared/ipc';
import { FRAME_BUDGET_MS, summarizeFrameTimes } from '../src/ui/frameStats';

/** A full octree of `depth` levels, `pts` points per node, breadth-first. */
function makeOctree(depth: number, pts: number): OctreeMeta {
  const nodes: OctreeNodeMeta[] = [];
  const add = (parentId: number, level: number, cx: number, cy: number, cz: number, half: number) => {
    nodes.push({
      id: nodes.length, parentId, firstChild: 0, childCount: 0, level, pointCount: pts, subtreePoints: 0,
      cx, cy, cz, radius: half * Math.sqrt(3), spacing: (half * 2) / Math.sqrt(pts),
    });
  };
  add(-1, 0, 0, 0, 0, 50);
  for (let i = 0; i < nodes.length; ++i) {
    const n = nodes[i];
    if (n.level + 1 >= depth) continue;
    const h = n.radius / Math.sqrt(3) / 2;
    n.firstChild = nodes.length;
    n.childCount = 8;
    for (let k = 0; k < 8; ++k) add(n.id, n.level + 1, n.cx + (k & 1 ? h : -h), n.cy + (k & 2 ? h : -h), n.cz + (k & 4 ? h : -h), h);
  }
  return {
    octreeId: 1, name: 'mock', sourcePath: '', totalPoints: nodes.length * pts, nodeCount: nodes.length,
    maxDepth: depth - 1, payloadBytes: nodes.length * pts * GPU_POINT_STRIDE_BYTES,
    localBounds: { minX: -50, minY: -50, minZ: -50, maxX: 50, maxY: 50, maxZ: 50, valid: true },
    rootSize: 100, scalarMin: 0, scalarMax: 1, hasRgb: true, hasIntensity: false, isMmapBacked: false,
    globalShift: [0, 0, 0], nodes,
  };
}

/** Fetches resolve only on `flush()`; `failEvery` makes every n-th upload throw. */
function harness(meta: OctreeMeta, failEvery = 0) {
  let calls = 0;
  const alloc: TileGpuAllocator<number> = {
    uploadTile: () => {
      calls += 1;
      if (failEvery > 0 && calls % failEvery === 0) throw new Error('upload failed');
      return calls;
    },
    destroyTile: () => {},
  };
  const pending: Array<() => void> = [];
  const fetchBatch = (_id: number, nodeIds: number[]): Promise<TileBatchResult> =>
    new Promise((resolve) => {
      pending.push(() => {
        const counts = new Uint32Array(nodeIds.map((n) => meta.nodes[n].pointCount));
        const offsets = new Uint32Array(nodeIds.length);
        let total = 0;
        for (let i = 0; i < nodeIds.length; ++i) { offsets[i] = total; total += counts[i] * GPU_POINT_STRIDE_BYTES; }
        resolve({ payload: new Uint8Array(total), byteOffsets: offsets, pointCounts: counts, quant: new Float32Array(nodeIds.length * 6) });
      });
    });
  const flush = async () => {
    while (pending.length) pending.shift()!();
    await new Promise((r) => setTimeout(r, 0));
  };
  return { alloc, fetchBatch, flush };
}

describe('BL-077: frame time summary', () => {
  it('uses the H-29 rule sorted[floor(q * n)] and counts frames over the 60 FPS budget', () => {
    const times = Array.from({ length: 40 }, (_, i) => ((i * 37) % 40) + 0.5); // 0.5 … 39.5, shuffled
    const sorted = [...times].sort((a, b) => a - b);
    const s = summarizeFrameTimes(times);
    expect(s.median).toBe(sorted[20]);
    expect(s.p90).toBe(sorted[36]);
    expect(s.max).toBe(39.5);
    expect(s.overBudget).toBe(times.filter((t) => t > FRAME_BUDGET_MS).length);
    expect(summarizeFrameTimes([])).toEqual({ median: 0, p90: 0, max: 0, overBudget: 0 });
    expect(summarizeFrameTimes([12.345])).toEqual({ median: 12.35, p90: 12.35, max: 12.35, overBudget: 0 });
  });
});

describe('BL-077: tiles uploaded by a streamer', () => {
  it('counts every uploaded tile and no failed upload', async () => {
    const meta = makeOctree(3, 1_000);
    const h = harness(meta, 3);
    const budget = new SharedVramBudget(1 << 30);
    const s = new OctreeTileStreamer(meta, h.alloc, h.fetchBatch, budget);
    const cam = new CadCamera();
    cam.fitToBounds(meta.localBounds);
    cam.distance *= 0.3;
    expect(s.uploadedTiles).toBe(0);

    for (let i = 0; i < 20; ++i) {
      budget.beginFrame();
      const f = s.selectVisibleTiles(cam, 1280, 720, true, 1e9, 64);
      s.requestTiles(f.missingNodeIds);
      await h.flush();
    }
    expect(s.uploadFailures).toBeGreaterThan(0);
    expect(s.uploadedTiles).toBe(s.residentNodeCount);
  });

  it('does not count a tile dropped because the view moved on before it arrived', async () => {
    const meta = makeOctree(3, 1_000);
    const h = harness(meta);
    const budget = new SharedVramBudget(1 << 30);
    const s = new OctreeTileStreamer(meta, h.alloc, h.fetchBatch, budget);
    const cam = new CadCamera();
    cam.fitToBounds(meta.localBounds);
    budget.beginFrame();
    s.requestTiles(s.selectVisibleTiles(cam, 1280, 720, true, 1e9).missingNodeIds); // root
    await h.flush();
    expect(s.uploadedTiles).toBe(1);
    budget.beginFrame();
    const missing = s.selectVisibleTiles(cam, 1280, 720, true, 1e9).missingNodeIds;
    expect(missing.length).toBeGreaterThan(0);
    s.requestTiles(missing);
    cam.fitToBounds({ minX: 5000, minY: 5000, minZ: 5000, maxX: 5001, maxY: 5001, maxZ: 5001, valid: true });
    for (let i = 0; i < 4; ++i) { budget.beginFrame(); s.selectVisibleTiles(cam, 1280, 720, true, 1e9); }
    await h.flush();
    expect(s.droppedStale).toBe(missing.length);
    expect(s.uploadedTiles).toBe(1);
  });
});
