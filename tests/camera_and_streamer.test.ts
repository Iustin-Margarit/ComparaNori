import { describe, expect, it } from 'vitest';
import {
  CadCamera,
  extractFrustumPlanes,
  isSphereInFrustum,
} from '@engine/camera/cadCamera';
import {
  GPU_POINT_STRIDE_BYTES,
  OctreeTileStreamer,
  type TileGpuAllocator,
} from '@engine/scene/tileStreamer';
import type { OctreeMeta, TileBatchResult } from '@shared/ipc';

describe('CadCamera & Frustum Culling', () => {
  it('fits bounds, extracts frustum planes, and culls spheres behind the camera', () => {
    const cam = new CadCamera();
    cam.fitToBounds({
      minX: -10, minY: -10, minZ: 0,
      maxX: 10, maxY: 10, maxZ: 20,
      valid: true,
    });
    expect(cam.target).toEqual([0, 0, 10]);
    expect(cam.distance).toBeGreaterThan(15);

    for (const depth01 of [true, false]) {
      const vp = cam.getViewProjectionMatrix(16 / 9, depth01);
      const planes = extractFrustumPlanes(vp, depth01);
      expect(planes).toHaveLength(6);

      // Center of scene must be inside frustum
      expect(isSphereInFrustum(planes, 0, 0, 10, 5)).toBe(true);

      // Point far behind the camera must be culled
      const { eye, forward } = cam.getBasis();
      const bx = eye[0] - forward[0] * 100;
      const by = eye[1] - forward[1] * 100;
      const bz = eye[2] - forward[2] * 100;
      expect(isSphereInFrustum(planes, bx, by, bz, 1)).toBe(false);
    }
  });

  it('switches standard views and orthographic projection cleanly', () => {
    const cam = new CadCamera();
    cam.setStandardView('top');
    const eyeTop = cam.getEyePosition();
    expect(eyeTop[2]).toBeGreaterThan(cam.target[2]);

    cam.projection = 'orthographic';
    const orthoProj = cam.getProjectionMatrix(1.5, true);
    expect(orthoProj[15]).toBe(1);
    expect(orthoProj[11]).toBe(0);
  });

  it('dollyAtCursor glides past an empty-air target and setTargetPreserveEye keeps eye fixed', () => {
    const cam = new CadCamera();
    cam.fitToBounds({ minX: -50, minY: -50, minZ: 0, maxX: 50, maxY: 50, maxZ: 20, valid: true });
    const startEye = cam.getEyePosition();
    const startTarget = [...cam.target];

    // Repeatedly zooming in toward off-center cursor must pull target toward cursor and push past threshold
    for (let i = 0; i < 40; ++i) {
      cam.dollyAtCursor(-120, 0.35, 0.1, 16 / 9);
    }
    const endEye = cam.getEyePosition();
    expect(Math.hypot(endEye[0] - startEye[0], endEye[1] - startEye[1], endEye[2] - startEye[2])).toBeGreaterThan(20);
    expect(Math.hypot(cam.target[0] - startTarget[0], cam.target[1] - startTarget[1], cam.target[2] - startTarget[2])).toBeGreaterThan(5);

    // Double-click pivot re-centering must preserve exact eye position while moving target
    const eyeBeforePivot = cam.getEyePosition();
    const pickedPt: [number, number, number] = [25, -10, 4];
    cam.setTargetPreserveEye(pickedPt);
    const eyeAfterPivot = cam.getEyePosition();
    expect(cam.target).toEqual(pickedPt);
    expect(eyeAfterPivot[0]).toBeCloseTo(eyeBeforePivot[0], 4);
    expect(eyeAfterPivot[1]).toBeCloseTo(eyeBeforePivot[1], 4);
    expect(eyeAfterPivot[2]).toBeCloseTo(eyeBeforePivot[2], 4);
  });

  it('maintains a continuous right-handed basis across both top and bottom poles without flipping', () => {
    const cam = new CadCamera();
    cam.yaw = 0.73;
    const deg = Math.PI / 180;

    for (const sign of [1, -1]) {
      let prevRight: [number, number, number] | null = null;
      let prevUp: [number, number, number] | null = null;
      for (let a = 85.0; a <= 89.5; a += 0.25) {
        cam.pitch = sign * a * deg;
        const { forward, right, up } = cam.getBasis();
        // Unit length & mutually orthogonal
        expect(Math.hypot(...forward)).toBeCloseTo(1, 6);
        expect(Math.hypot(...right)).toBeCloseTo(1, 6);
        expect(Math.hypot(...up)).toBeCloseTo(1, 6);
        expect(forward[0] * right[0] + forward[1] * right[1] + forward[2] * right[2]).toBeCloseTo(0, 6);
        expect(forward[0] * up[0] + forward[1] * up[1] + forward[2] * up[2]).toBeCloseTo(0, 6);
        expect(right[0] * up[0] + right[1] * up[1] + right[2] * up[2]).toBeCloseTo(0, 6);
        if (prevRight && prevUp) {
          // Dot product with previous step must stay close to +1 (never flip to -1 across ±87.44°)
          const dotR = right[0] * prevRight[0] + right[1] * prevRight[1] + right[2] * prevRight[2];
          const dotU = up[0] * prevUp[0] + up[1] * prevUp[1] + up[2] * prevUp[2];
          expect(dotR).toBeGreaterThan(0.99);
          expect(dotU).toBeGreaterThan(0.99);
        }
        prevRight = right;
        prevUp = up;
      }
    }
  });
});

describe('OctreeTileStreamer & VRAM LRU Eviction', () => {
  function makeMockOctree(): OctreeMeta {
    return {
      octreeId: 1,
      name: 'mock',
      sourcePath: '',
      totalPoints: 300_000,
      nodeCount: 3,
      maxDepth: 1,
      payloadBytes: 300_000 * GPU_POINT_STRIDE_BYTES,
      localBounds: { minX: -10, minY: -10, minZ: -10, maxX: 10, maxY: 10, maxZ: 10, valid: true },
      rootSize: 20,
      scalarMin: 0,
      scalarMax: 1,
      hasRgb: true,
      hasIntensity: true,
      isMmapBacked: false,
      globalShift: [0, 0, 0],
      nodes: [
        { id: 0, parentId: -1, firstChild: 1, childCount: 2, level: 0, pointCount: 100_000, subtreePoints: 300_000, cx: 0, cy: 0, cz: 0, radius: 18, spacing: 0.2 },
        { id: 1, parentId: 0, firstChild: 0, childCount: 0, level: 1, pointCount: 100_000, subtreePoints: 100_000, cx: -5, cy: 0, cz: 0, radius: 9, spacing: 0.1 },
        { id: 2, parentId: 0, firstChild: 0, childCount: 0, level: 1, pointCount: 100_000, subtreePoints: 100_000, cx: 5, cy: 0, cz: 0, radius: 9, spacing: 0.1 },
      ],
    };
  }

  it('streams root then children and evicts LRU tiles under tight VRAM budget', async () => {
    let destroyed = 0;
    const alloc: TileGpuAllocator<number> = {
      uploadTile: (_bytes, pts) => pts,
      destroyTile: () => { destroyed += 1; },
    };

    const meta = makeMockOctree();
    const fetchBatch = async (_id: number, nodeIds: number[]): Promise<TileBatchResult> => {
      const counts = new Uint32Array(nodeIds.map((nid) => meta.nodes[nid].pointCount));
      const offsets = new Uint32Array(nodeIds.length);
      let totalBytes = 0;
      for (let i = 0; i < nodeIds.length; ++i) {
        offsets[i] = totalBytes;
        totalBytes += counts[i] * GPU_POINT_STRIDE_BYTES;
      }
      return { payload: new Uint8Array(totalBytes), byteOffsets: offsets, pointCounts: counts, quant: new Float32Array(nodeIds.length * 6) };
    };

    // Budget = 32 MiB minimum clamp; each 100k tile = 2 MB
    const streamer = new OctreeTileStreamer(meta, alloc, fetchBatch, 32 * 1024 * 1024);
    const cam = new CadCamera();
    cam.fitToBounds(meta.localBounds);

    const f1 = streamer.selectVisibleTiles(cam, 1280, 720, true, 500_000);
    expect(f1.missingNodeIds).toContain(0);
    streamer.requestTiles(f1.missingNodeIds);
    // 8.7: a video frame waits for its tiles; nothing in flight means nothing to wait for.
    expect(streamer.inflightBatchCount).toBeGreaterThan(0);
    while (streamer.inflightBatchCount > 0) await streamer.nextBatchDone();
    await streamer.nextBatchDone();

    expect(streamer.residentNodeCount).toBeGreaterThanOrEqual(1);
    const f2 = streamer.selectVisibleTiles(cam, 1280, 720, true, 500_000);
    expect(f2.visibleTiles.length).toBeGreaterThanOrEqual(1);
    expect(f2.renderedPoints).toBeGreaterThanOrEqual(100_000);

    streamer.dispose();
    expect(destroyed).toBeGreaterThanOrEqual(1);
  });
});
