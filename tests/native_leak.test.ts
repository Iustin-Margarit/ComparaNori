/**
 * H-07: create → release ×20 through the addon leaves nothing behind. Each round loads a cloud,
 * builds its octree, rasterizes it (DEM grid + raster cloud + raster mesh), computes a 2.5D volume
 * (grid + difference cloud) and a Delaunay mesh, then releases every object through the same calls
 * the UI uses (`removeCloud` / `removeOctree` / `removeMesh` / `removeRaster`).
 *
 * Exact check: the registry counts return to the baseline every round. Coarse backstop: RSS after
 * round 20 stays within half a round's footprint of RSS after the warm-up rounds.
 */
import { describe, expect, it } from 'vitest';
import { loadNativeAddon } from '../src/native-host/loadAddon';

const native = loadNativeAddon();
const MB = 1024 * 1024;

async function round(seed: number): Promise<number> {
  const rssStart = process.memoryUsage().rss;
  const { cloud } = await native.generateSyntheticCloudAsync({ pointCount: 600_000, seed, includeRgb: true }).promise;
  const { meta } = await native.buildOctreeAsync(cloud.id).promise;
  const dem = await native.rasterizeCloudAsync(cloud.id, {
    gridStep: 0.5,
    generateCloud: true,
    generateMesh: true,
    generateHillshade: true,
  });
  const vol = await native.computeVolume2d5Async(null, cloud.id, {
    gridStep: 0.5,
    useConstantPlane: true,
    constantPlaneZ: 0,
    generateDiffCloud: true,
  });
  const { cloud: small } = await native.generateSyntheticCloudAsync({ pointCount: 50_000, seed: seed + 1000 }).promise;
  const del = await native.reconstructDelaunayAsync(small.id, {});
  const footprint = process.memoryUsage().rss - rssStart;

  const clouds = [cloud.id, small.id, dem.rasterCloud?.id, vol.diffCloud?.id].filter((x): x is number => x != null);
  const meshes = [dem.rasterMesh?.id, del.mesh.id].filter((x): x is number => x != null);
  expect(clouds.length).toBe(4);
  expect(meshes.length).toBe(2);
  for (const id of clouds) expect(native.removeCloud(id)).toBe(true);
  for (const id of meshes) expect(native.removeMesh(id)).toBe(true);
  expect(native.removeOctree(meta.octreeId)).toBe(true);
  expect(native.removeRaster(dem.rasterId)).toBe(true);
  expect(native.removeRaster(vol.rasterId)).toBe(true);
  expect(native.removeRaster(vol.rasterId)).toBe(false); // already gone
  return footprint;
}

describe('H-07: native objects are released (registry counts + RSS)', () => {
  it('20 create → release rounds return the registry to its baseline with bounded RSS', async () => {
    const baseline = native.getRegistryStats();
    let footprint = 0;
    let rssWarm = 0;
    for (let i = 0; i < 20; ++i) {
      footprint = Math.max(footprint, await round(100 + i));
      expect(native.getRegistryStats()).toEqual(baseline);
      if (i === 2) rssWarm = process.memoryUsage().rss;
    }
    const growth = process.memoryUsage().rss - rssWarm;
    console.log(
      `H07 leak: round footprint=${(footprint / MB).toFixed(1)} MB, RSS growth rounds 3..20=${(growth / MB).toFixed(1)} MB`
    );
    expect(footprint).toBeGreaterThan(20 * MB); // the rounds allocate enough for a leak to show
    expect(growth).toBeLessThan(footprint / 2);
  }, 120_000);
});
