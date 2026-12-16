/**
 * BL-031: every mesh export keeps a georeferenced mesh's absolute position, through the N-API the
 * app uses (`saveMesh` / `loadMesh`). GLB writes the double global shift as its node translation;
 * OBJ and ASCII formats write shortest round-trip doubles; binary PLY writes double positions when
 * the mesh is shifted. Binary STL stores absolute float32 by definition of the format.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { loadNativeAddon, type NativeAddonModule } from '../src/native-host/loadAddon';
import type { MeshSummary } from '../src/shared/ipc';

let native: NativeAddonModule;
let dir: string;
let source: MeshSummary;

describe('BL-031: mesh exports keep the global shift', { timeout: 60_000 }, () => {
  beforeAll(async () => {
    native = loadNativeAddon();
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-bl031-'));
    // A 20 x 20 grid of triangles at UTM-like coordinates whose fractions float32 cannot hold
    // (float32 steps are 1/32 m at x = 5e5 and 0.5 m at y = 5.4e6).
    const lines: string[] = [];
    const n = 21;
    for (let j = 0; j < n; ++j) {
      for (let i = 0; i < n; ++i) {
        lines.push(`v ${(512345.123 + i * 0.5).toFixed(3)} ${(5401234.567 + j * 0.75).toFixed(3)} ${(87.21 + 0.01 * i * j).toFixed(3)}`);
      }
    }
    for (let j = 0; j + 1 < n; ++j) {
      for (let i = 0; i + 1 < n; ++i) {
        const a = j * n + i + 1;
        lines.push(`f ${a} ${a + 1} ${a + n}`, `f ${a + 1} ${a + n + 1} ${a + n}`);
      }
    }
    const src = path.join(dir, 'utm.obj');
    fs.writeFileSync(src, lines.join('\n') + '\n');
    source = (await native.loadMeshAsync(src)).mesh;
    expect(source.globalShift[1]).toBeGreaterThan(5e6); // georeferenced
    expect(source.globalBounds.minX).toBeCloseTo(512345.123, 4);
    expect(source.globalBounds.maxY).toBeCloseTo(5401249.567, 4);
  });

  afterAll(() => {
    native.removeMesh(source.id);
    fs.rmSync(dir, { recursive: true, force: true });
  });

  for (const ext of ['.glb', '.obj', '.ply', '.stl']) {
    it(`${ext}: the reloaded mesh lies where the source does`, async () => {
      const p = path.join(dir, `out${ext}`);
      await native.saveMeshAsync(source.id, p);
      const back = (await native.loadMeshAsync(p)).mesh;
      try {
        // Binary STL stores absolute float32 by definition of the format: 0.5 m steps at y = 5.4e6,
        // so close vertices can merge and triangles degenerate (BL-081). Every other format is exact.
        if (ext !== '.stl') expect(back.triangleCount).toBe(source.triangleCount);
        const tol = ext === '.stl' ? 0.5 : 1e-4;
        for (const k of ['minX', 'minY', 'minZ', 'maxX', 'maxY', 'maxZ'] as const) {
          expect(Math.abs(back.globalBounds[k] - source.globalBounds[k]), `${ext} ${k}`).toBeLessThanOrEqual(tol);
        }
      } finally {
        native.removeMesh(back.id);
      }
    });
  }
});
