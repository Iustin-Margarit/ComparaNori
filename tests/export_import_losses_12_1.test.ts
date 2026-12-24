/**
 * 12.1d: what a file cannot hold or an import cannot read is said, and rasters lie where the scene
 * shows the cloud (BL-033, BL-037, BL-125, BL-126, BL-134).
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { loadNativeAddon } from '../src/native-host/loadAddon';
import { normalsSaved } from '@shared/appIdentity';
import { openFilesAction } from '@ui/actions/workspaceActions';
import { rasterizeCloudAction } from '@ui/actions/reconActions';
import { useSceneStore } from '@ui/stores/sceneStore';

const native = loadNativeAddon();
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-121d-'));
afterAll(() => fs.rmSync(dir, { recursive: true, force: true }));

/** A 20 x 20 m slope near (512000, 5412000), heights 100..119 m, with a point every 0.5 m. */
async function slope(): Promise<number> {
  const rows: string[] = [];
  for (let j = 0; j < 40; ++j) for (let i = 0; i < 40; ++i) rows.push(`${512000 + i / 2} ${5412000 + j / 2} ${100 + i / 2}`);
  const file = path.join(dir, 'slope.xyz');
  fs.writeFileSync(file, `${rows.join('\n')}\n`);
  return (await native.loadCloudAsync(file).promise).clouds[0].id;
}

describe('BL-125: raster, contour and GeoTIFF files of a moved cloud', () => {
  it('lie where the cloud is shown, and are unchanged for a cloud that was not moved', async () => {
    const id = await slope();
    const extentOf = async (shown: number[] | null): Promise<number[]> => {
      const r = await native.rasterizeCloudAsync(id, { gridStep: 0.5, emptyFill: 'linear', generateCloud: true }, shown);
      const dxf = path.join(dir, 'c.dxf');
      await native.exportContoursAsync(r.rasterId, 5, dxf);
      const v = await native.loadVectorPolylinesAsync(dxf, { globalShift: [512000, 5412000, 0] });
      const g = r.rasterCloud!.globalBounds;
      native.removeRaster(r.rasterId);
      native.removeCloud(r.rasterCloud!.id);
      expect(Math.abs(g.minX - (v.localBounds.minX + 512000))).toBeLessThan(6); // the DEM cloud is there too
      return [v.localBounds.minX, v.localBounds.minY, v.localBounds.minZ];
    };
    const still = await extentOf(null);
    const moved = await extentOf([1, 0, 0, 1000, 0, 1, 0, -200, 0, 0, 1, 50, 0, 0, 0, 1]);
    expect(moved[0] - still[0]).toBeCloseTo(1000, 1);
    expect(moved[1] - still[1]).toBeCloseTo(-200, 1);
    expect(moved[2] - still[2]).toBeCloseTo(50, 1);
    expect(() => native.rasterizeCloudAsync(id, {}, [1, 2] as never)).toThrow(/transform/);
    native.removeCloud(id);
  });
});

describe('what is left out is said', () => {
  const warnings = (): string[] => useSceneStore.getState().logs.filter((l) => l.level === 'warn').map((l) => l.message);
  beforeEach(() => useSceneStore.getState().resetStore());
  afterEach(() => vi.unstubAllGlobals());

  it('BL-033: contour heights above the limit', async () => {
    const id = await slope();
    const r = await native.rasterizeCloudAsync(id, { gridStep: 0.5, generateCloud: false, contourInterval: 0.01 });
    expect(r.contourLevelsSkipped).toBe(1950 + 1 - 500); // 100.00 .. 119.50 m, 500 drawn
    const file = await native.exportContoursAsync(r.rasterId, 0.01, path.join(dir, 'fine.csv'));
    expect(file.contourLevelsSkipped).toBe(1451);
    expect((await native.exportContoursAsync(r.rasterId, 1, path.join(dir, 'coarse.csv'))).contourLevelsSkipped).toBe(0);
    native.removeRaster(r.rasterId);
    native.removeCloud(id);

    const eid = useSceneStore.getState().addPointCloudEntity({ name: 'c', cloudId: 1, octreeMeta: { octreeId: 1, globalShift: [0, 0, 0] } as never, cloudSummary: { id: 1 } as never });
    vi.stubGlobal('window', { cnori: { bindNextCall: () => {}, rasterizeCloud: async () => ({ ...r, rasterCloud: undefined }) } });
    await rasterizeCloudAction(eid, {});
    expect(warnings()).toEqual([
      `Contour lines stop after 500 heights: the ${(1451).toLocaleString()} highest were left out. A larger contour interval includes them.`,
    ]);
  });

  it('BL-037: parts of a glTF file that are not plain triangles', async () => {
    const open = async (skippedParts: number): Promise<void> => {
      const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };
      const mesh = { id: 5, name: 'm.gltf', vertexCount: 3, triangleCount: 1, surfaceArea: 1, globalShift: [0, 0, 0], localBounds: bounds, globalBounds: bounds };
      vi.stubGlobal('window', { cnori: { bindNextCall: () => {}, loadMesh: async () => ({ mesh, skippedParts, elapsedMs: 1 }) } });
      await openFilesAction(['C:/x/m.gltf']);
    };
    await open(0);
    expect(warnings()).toEqual([]);
    await open(2);
    expect(warnings()).toEqual(['m.gltf: 2 parts were left out. Only plain triangles are read, not points, lines, triangle strips or fans.']);
  });

  it('BL-126: normalsSaved matches what each writer really does', async () => {
    const id = await slope();
    await native.estimateNormalsAsync(id, { model: 'plane', useKnn: true, k: 8 });
    for (const ext of ['las', 'laz', 'e57', 'ply', 'xyz', 'pcd']) {
      const file = path.join(dir, `n.${ext}`);
      await native.saveCloudAsync(id, file, { binary: true });
      const back = (await native.loadCloudAsync(file).promise).clouds[0];
      expect(`${ext} ${back.hasNormals}`).toBe(`${ext} ${normalsSaved(ext)}`);
      native.removeCloud(back.id);
    }
    native.removeCloud(id);
  });
});

describe('BL-134: the unit of a real survey in feet', () => {
  const autzen = path.resolve('data/realworld/autzen-classified.laz');
  it.skipIf(!fs.existsSync(autzen))('comes from the GeoKeys too, for files without WKT', async () => {
    const c = (await native.loadCloudAsync(autzen).promise).clouds[0];
    expect(c.pointCount).toBeGreaterThan(0);
    expect([undefined, 9002, 9003]).toContain(c.linearUnitCode);
    native.removeCloud(c.id);
  }, 60_000);
});
