/**
 * H-32: the DEM's min / max height reach the UI as absolute heights (local + the cloud's Z shift),
 * computed in double. Before, the rasterize result reported local heights, so a cloud loaded with
 * a global shift showed "0.1 .. 0.2 m" instead of its real elevation.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { loadNativeAddon } from '../src/native-host/loadAddon';

describe('H-32: rasterize reports absolute heights over N-API', () => {
  const native = loadNativeAddon();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-h32-ts-'));
  afterAll(() => fs.rmSync(dir, { recursive: true, force: true }));

  it('a cloud with an ECEF-scale Z shift gets min / max height in world metres', async () => {
    // 20 x 20 lattice, 0.5 m apart, heights 4500000.125 + 0.001 * (i + j) (millimetre detail).
    const rows: string[] = [];
    for (let j = 0; j < 20; ++j) {
      for (let i = 0; i < 20; ++i) {
        rows.push(`${(3_900_000 + 0.5 * i).toFixed(3)} ${(300_000 + 0.5 * j).toFixed(3)} ${(4_500_000.125 + 0.001 * (i + j)).toFixed(3)}`);
      }
    }
    const xyz = path.join(dir, 'ecef.xyz');
    fs.writeFileSync(xyz, rows.join('\n') + '\n');
    const loaded = await native.loadCloudAsync(xyz).promise;
    const cloud = loaded.clouds[0];
    expect(cloud.globalShift[2]).toBe(4_500_000);

    const rast = await native.rasterizeCloudAsync(cloud.id, { gridStep: 0.5, heightStat: 'mean', emptyFill: 'leaveEmpty' });
    expect(rast.ok).toBe(true);
    expect(Math.abs(rast.minHeight - 4_500_000.125)).toBeLessThan(1e-3);
    expect(Math.abs(rast.maxHeight - 4_500_000.163)).toBeLessThan(1e-3);

    native.removeRaster(rast.rasterId);
    native.removeCloud(cloud.id);
  });
});
