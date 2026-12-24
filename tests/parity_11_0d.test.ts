import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { loadNativeAddon } from '../src/native-host/loadAddon';

const read = (p: string) => readFileSync(resolve(__dirname, '..', p), 'utf-8');

describe('11.0d CloudCompare parity fixes (Volume LeaveEmpty + M3C2 + GeoReconPanel)', () => {
  it('GeoReconPanel filters hidden clouds with operatorClouds and defaults Volume emptyFill to leaveEmpty', () => {
    const src = read('src/ui/components/GeoReconPanel.tsx');
    expect(src).toMatch(/import \{ operatorClouds, .*\} from '\.\/pairPicker'/);
    expect(src).toMatch(/useState<EmptyCellFillType>\('leaveEmpty'\)/);
    expect(src).toMatch(/emptyFill:\s*volEmptyFill/);
  });

  it('N-API computeVolume2d5Async and computeM3C2DistanceAsync complete cleanly with parity defaults', async () => {
    const addon = loadNativeAddon();
    const synth = await addon.generateSyntheticCloudAsync({ pointCount: 2000, seed: 42 }).promise;
    const synth2 = await addon.generateSyntheticCloudAsync({ pointCount: 2000, seed: 43 }).promise;
    try {
      const vol = await addon.computeVolume2d5Async(null, synth.cloud.id, {
        gridStep: 1.0,
        useConstantPlane: true,
        constantPlaneZ: 0.0,
        generateDiffCloud: false,
      });
      expect(vol.ok).toBe(true);
      expect(vol.validCells).toBeGreaterThan(0);
      addon.removeRaster(vol.rasterId);

      const m3c2 = await addon.computeM3C2DistanceAsync(synth.cloud.id, synth2.cloud.id, {
        normalScale: 2.0,
        projScale: 2.0,
        maxDepth: 5.0,
        registrationError: 0.01,
      });
      expect(m3c2.ok).toBe(true);
      expect(m3c2.validCount).toBeGreaterThan(0);
    } finally {
      addon.removeCloud(synth.cloud.id);
      addon.removeCloud(synth2.cloud.id);
    }
  });
});
