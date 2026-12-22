import { describe, expect, it } from 'vitest';
import { createRequire } from 'node:module';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { scalarHudTitle } from '@ui/components/histogramBinding';

const require = createRequire(import.meta.url);
const addonPath = path.resolve(process.cwd(), 'native/build/Release/cnori_native.node');
const hasAddon = existsSync(addonPath);
const unwrap = async <T>(x: T | { promise: Promise<T> }): Promise<T> =>
  x && typeof x === 'object' && 'promise' in x ? await x.promise : (x as T);

describe('LAS virtual scalar fields & E57 TimeStamp', () => {
  it('formats HUD titles cleanly for GpsTime, TimeStamp, and ScanAngle', () => {
    const base = { id: 'c1', display: { colorMode: 'scalar' as const, scalarDisplayMin: 0, scalarDisplayMax: 1 } };
    expect(scalarHudTitle({ ...base, octreeMeta: { hasIntensity: true, hasRgb: false, scalarName: 'GpsTime' } })).toBe(
      'GPS TIME (S)'
    );
    expect(scalarHudTitle({ ...base, octreeMeta: { hasIntensity: true, hasRgb: false, scalarName: 'TimeStamp' } })).toBe(
      'TIMESTAMP (S)'
    );
    expect(scalarHudTitle({ ...base, octreeMeta: { hasIntensity: true, hasRgb: false, scalarName: 'ScanAngle' } })).toBe(
      'SCAN ANGLE (°)'
    );
    expect(
      scalarHudTitle({ ...base, octreeMeta: { hasIntensity: true, hasRgb: false, scalarName: 'Classification' } })
    ).toBe('CLASSIFICATION');
  });

  it.skipIf(!hasAddon)(
    'exposes GpsTime on real LAS trajectory, builds GpsTime octree, and round-trips E57 TimeStamp via addon',
    async () => {
      const addon = require(addonPath);
      const trajPath = path.resolve(
        process.cwd(),
        'CloudCompare_LabsForTest/lidar_Data/2026-12-17-12-47-32.trajectory.las'
      );

      if (existsSync(trajPath)) {
        const loaded = await unwrap<{ clouds: Array<{ id: number; scalarFieldNames: string[] }> }>(
          addon.loadCloudAsync(trajPath)
        );
        expect(loaded.clouds).toHaveLength(1);
        const cloud = loaded.clouds[0];
        expect(cloud.scalarFieldNames).toEqual(['GpsTime']);

        const hist = await unwrap<{ valid: boolean; fieldName: string; min: number; max: number }>(
          addon.computeScalarHistogram(cloud.id, 'GpsTime', 64)
        );
        expect(hist.valid).toBe(true);
        expect(hist.fieldName).toBe('GpsTime');
        expect(hist.min).toBeCloseTo(0.771, 2);
        expect(hist.max).toBeCloseTo(216.172, 2);

        const oct = await unwrap<{ meta: { octreeId: number; scalarName: string; scalarMin: number; scalarMax: number } }>(
          addon.buildOctreeAsync(cloud.id, { scalarField: 'GpsTime' })
        );
        expect(oct.meta.scalarName).toBe('GpsTime');
        expect(oct.meta.scalarMin).toBeCloseTo(0.771, 2);
        expect(oct.meta.scalarMax).toBeCloseTo(216.172, 2);

        const filtered = await unwrap<{ clouds: Array<{ id: number; pointCount: number }> }>(
          addon.filterCloudByScalarAsync(cloud.id, 'GpsTime', 50, 100, true)
        );
        expect(filtered.clouds).toHaveLength(2);
        expect(filtered.clouds[0].pointCount + filtered.clouds[1].pointCount).toBe(2148);
        expect(filtered.clouds[0].pointCount).toBeGreaterThan(100);

        addon.removeOctree(oct.meta.octreeId);
        addon.removeCloud(cloud.id);
        for (const c of filtered.clouds) addon.removeCloud(c.id);
      }

      // E57 TimeStamp round-trip via SF Calculator -> saveE57MultiAsync -> loadCloudAsync
      const dir = mkdtempSync(path.join(tmpdir(), 'cnori-e57-ts-'));
      try {
        const syn = await unwrap<{ cloud: { id: number } }>(addon.generateSyntheticCloudAsync(200, 'ts_test'));
        const cid = syn.cloud.id;
        await unwrap(addon.evaluateSfExpressionAsync(cid, 'Z * 10 + 5', 'TimeStamp'));
        const e57Out = path.join(dir, 'ts_roundtrip.e57');
        await unwrap(addon.saveE57MultiAsync([cid], e57Out));
        const reloaded = await unwrap<{ clouds: Array<{ id: number; scalarFieldNames: string[] }> }>(
          addon.loadCloudAsync(e57Out)
        );
        expect(reloaded.clouds).toHaveLength(1);
        expect(reloaded.clouds[0].scalarFieldNames).toContain('TimeStamp');
        const tsHist = await unwrap<{ valid: boolean; fieldName: string; min: number; max: number }>(
          addon.computeScalarHistogram(reloaded.clouds[0].id, 'TimeStamp', 16)
        );
        expect(tsHist.valid).toBe(true);
        expect(tsHist.fieldName).toBe('TimeStamp');
        expect(tsHist.max).toBeGreaterThan(tsHist.min);

        addon.removeCloud(cid);
        addon.removeCloud(reloaded.clouds[0].id);
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    }
  );
});
