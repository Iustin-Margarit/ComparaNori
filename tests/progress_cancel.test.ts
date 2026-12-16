/**
 * H-03b: every Phase 1–6 algorithm export is job-capable through the real N-API layer.
 *
 * Each case binds the next call with `beginJob(onProgress, { cancelAtProgress })`. That test hook
 * cancels the job's own native token on the worker thread at the first progress report at or
 * above the threshold, so the cancel lands mid-flight without depending on timing. Each case
 * proves that the export
 *   - consumes the binding (the engine host then reports `cancellable: true`),
 *   - reports progress from inside the work,
 *   - rejects with the `[cancelled] ` prefix,
 *   - adds and commits nothing (registry ids and versions unchanged),
 *   - releases its token and progress sink.
 * The host-level cancel path (UI cancel message → `cancelJob`) is covered in engine_host.test.ts.
 */
import { describe, it, expect, beforeAll } from 'vitest';
import { loadNativeAddon, type NativeAddonModule } from '../src/native-host/loadAddon';
import { CANCELLED_ERROR_PREFIX } from '../src/shared/engineProtocol';
import type { CloudSummary } from '../src/shared/ipc';

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

let native: NativeAddonModule;
let cloud: CloudSummary;
let other: CloudSummary;
let octreeId: number;
let meshId: number;
let normalRadius: number;
let spacing: number;

const tick = () => new Promise((r) => setTimeout(r, 25));

function registrySnapshot(): string {
  return JSON.stringify(
    native
      .listClouds()
      .map((c) => [c.id, c.version])
      .sort((a, b) => a[0] - b[0])
  );
}

/** Runs `start` as a bound job that cancels itself at `cancelAt`; asserts the H-03b contract. */
async function expectCancelledMidFlight(cancelAt: number, start: () => Promise<unknown>): Promise<void> {
  const before = registrySnapshot();
  const jobsBefore = native.getJobStats();
  const progress: number[] = [];
  native.beginJob((p) => progress.push(p), { cancelAtProgress: cancelAt });
  let pending: Promise<unknown>;
  try {
    pending = start();
  } finally {
    // false = the export consumed the binding, so the host reports the call as cancellable.
    expect(native.endPendingJob()).toBe(false);
  }
  const outcome = await pending.then(
    (v) => ({ ok: true as const, v }),
    (e: unknown) => ({ ok: false as const, e })
  );
  expect(outcome.ok).toBe(false);
  const msg = outcome.ok ? '' : String((outcome.e as Error)?.message ?? outcome.e);
  expect(msg.startsWith(CANCELLED_ERROR_PREFIX)).toBe(true);

  await tick(); // progress is delivered through a ThreadSafeFunction queue
  expect(progress.length).toBeGreaterThan(0);
  expect(Math.max(...progress)).toBeGreaterThanOrEqual(cancelAt);
  for (const p of progress) {
    expect(p).toBeGreaterThanOrEqual(0);
    expect(p).toBeLessThanOrEqual(1);
  }
  expect(registrySnapshot()).toBe(before);
  expect(native.getJobStats()).toEqual(jobsBefore);
}

describe('H-03b: progress + cancel mid-flight for every Phase 1–6 algorithm export', () => {
  beforeAll(async () => {
    native = loadNativeAddon();
    // 300k points: above the 65,536-point parallel_for grain, so the parallel paths run.
    cloud = (await native.generateSyntheticCloudAsync({ pointCount: 300_000, seed: 11, includeRgb: true, includeIntensity: true }).promise).cloud;
    other = await native.cloneCloud(cloud.id, 'shifted');
    other = await native.applyTransformToCloud(other.id, [1, 0, 0, 0.01, 0, 1, 0, 0.005, 0, 0, 1, 0, 0, 0, 0, 1]);
    octreeId = (await native.buildOctreeAsync(cloud.id, {}).promise).meta.octreeId;
    meshId = (await native.createDemoMesh('icosphere', 5, 3)).id;
    const dna = await native.computeCloudDnaAsync(cloud.id);
    normalRadius = dna.recNormalRadius;
    spacing = dna.spacingP50;
    expect(normalRadius).toBeGreaterThan(0);
  });

  const box = () => {
    const b = cloud.localBounds;
    const c = [(b.minX + b.maxX) / 2, (b.minY + b.maxY) / 2, (b.minZ + b.maxZ) / 2];
    const h = [(b.maxX - b.minX) / 2, (b.maxY - b.minY) / 2, Math.max((b.maxZ - b.minZ) / 2, 1e-3)];
    return { c, h };
  };

  it('filter by scalar', async () => {
    const b = cloud.localBounds;
    await expectCancelledMidFlight(0.2, () => native.filterCloudByScalarAsync(cloud.id, 'Elevation (Z)', b.minZ, b.maxZ, true));
  });

  it('clip box', async () => {
    const { c, h } = box();
    const invMatrix = [1, 0, 0, -c[0], 0, 1, 0, -c[1], 0, 0, 1, -c[2], 0, 0, 0, 1];
    await expectCancelledMidFlight(0.2, () =>
      native.clipCloudByBoxAsync(cloud.id, { invMatrix, halfExtents: [h[0] / 2, h[1] / 2, h[2]], invert: false }, IDENTITY, true)
    );
  });

  it('repeat slice', async () => {
    const { c, h } = box();
    await expectCancelledMidFlight(0.3, () =>
      native.repeatSliceCloudAsync(cloud.id, {
        origin: [c[0], c[1], c[2]],
        axis: [1, 0, 0],
        startOffset: -h[0],
        endOffset: h[0],
        step: h[0] / 10,
        thickness: h[0] / 50,
        extractContours: true,
      })
    );
  });

  it('polygon segmentation', async () => {
    const { c, h } = box();
    // Orthographic column-major view-projection mapping the cloud into NDC x,y in [-1,1], depth in [0.25,0.75].
    const vpColMajor = [1 / h[0], 0, 0, 0, 0, 1 / h[1], 0, 0, 0, 0, 0.25 / h[2], 0, -c[0] / h[0], -c[1] / h[1], 0.5 - (0.25 * c[2]) / h[2], 1];
    await expectCancelledMidFlight(0.2, () =>
      native.segmentCloudPolygonAsync(cloud.id, {
        vpColMajor,
        polyNdcX: [-0.5, 0.5, 0.5, -0.5],
        polyNdcY: [-0.5, -0.5, 0.5, 0.5],
        depthZeroToOne: true,
        mode: 'split',
      })
    );
  });

  it('brush segmentation', async () => {
    const { c, h } = box();
    await expectCancelledMidFlight(0.2, () =>
      native.segmentCloudBrushAsync(cloud.id, {
        strokes: [{ center: [c[0], c[1], c[2]], radius: Math.max(h[0], h[1]) / 2, erase: false }],
        mode: 'split',
      })
    );
  });

  it('subsample: random, spatial, octree level', async () => {
    await expectCancelledMidFlight(0.2, () => native.subsampleCloudAsync(cloud.id, { mode: 'random', targetCount: 200_000 }));
    await expectCancelledMidFlight(0.3, () => native.subsampleCloudAsync(cloud.id, { mode: 'spatial', minDistance: spacing * 2 }));
    await expectCancelledMidFlight(0.3, () => native.subsampleCloudAsync(null, { mode: 'octree', octreeId, maxLevel: 20 }));
  });

  it('outlier filters: SOR, ROR, noise, duplicates', async () => {
    await expectCancelledMidFlight(0.5, () => native.filterOutliersAsync(cloud.id, { method: 'sor', k: 6, nSigma: 1, splitOutliers: true }));
    await expectCancelledMidFlight(0.5, () =>
      native.filterOutliersAsync(cloud.id, { method: 'ror', radius: spacing * 3, minNeighbors: 4, splitOutliers: true })
    );
    await expectCancelledMidFlight(0.4, () => native.filterOutliersAsync(cloud.id, { method: 'noise', useKnn: true, k: 12 }));
    await expectCancelledMidFlight(0.3, () => native.filterOutliersAsync(cloud.id, { method: 'duplicates', epsilon: 1e-5 }));
  });

  it('normals (fitting and MST orientation)', async () => {
    await expectCancelledMidFlight(0.3, () => native.estimateNormalsAsync(cloud.id, { model: 'plane', useKnn: true, k: 12, orient: 'mst' }));
    await expectCancelledMidFlight(0.8, () => native.estimateNormalsAsync(cloud.id, { model: 'plane', useKnn: true, k: 12, orient: 'mst' }));
  });

  it('geometric features', async () => {
    await expectCancelledMidFlight(0.4, () => native.computeGeometricFeaturesAsync(cloud.id, normalRadius, (1 << 17) - 1));
  });

  it('connected components and region growing', async () => {
    await expectCancelledMidFlight(0.3, () =>
      native.extractConnectedComponentsAsync(cloud.id, { voxelSize: spacing * 3, minPoints: 10 })
    );
    await expectCancelledMidFlight(0.6, () =>
      native.regionGrowSmoothSurfacesAsync(cloud.id, {
        searchRadius: normalRadius,
        maxPlaneDist: normalRadius,
        normalAngleDeg: 30,
        minPoints: 10,
      })
    );
  });

  it('SF calculator and Cloud DNA', async () => {
    await expectCancelledMidFlight(0.4, () =>
      native.evaluateSfExpressionAsync(cloud.id, `gaussian_smooth(Z, ${spacing * 2}) + X * 2`, 'calc')
    );
    await expectCancelledMidFlight(0.5, () => native.computeCloudDnaAsync(cloud.id));
  });

  it('ICP (with apply), C2C, C2M, M3C2', async () => {
    await expectCancelledMidFlight(0.5, () =>
      native.runIcpAsync(cloud.id, other.id, { maxIterations: 60, rmsDiffThreshold: 0, sampleLimit: 50_000 }, true)
    );
    await expectCancelledMidFlight(0.5, () => native.computeC2CDistanceAsync(cloud.id, other.id));
    await expectCancelledMidFlight(0.5, () => native.computeC2MDistanceAsync(meshId, other.id));
    await expectCancelledMidFlight(0.5, () =>
      native.computeM3C2DistanceAsync(cloud.id, other.id, { normalScale: normalRadius * 2, projScale: normalRadius * 2, maxDepth: normalRadius * 4 })
    );
  });

  it('Phase 7 workers (progress since H-03) also add nothing after a cancel', async () => {
    // The registry check covers clouds; meshes and rasters have no listing API yet (H-07).
    const terrain = (await native.generateSyntheticCloudAsync({ pointCount: 120_000, seed: 3 }).promise).cloud;
    await expectCancelledMidFlight(0.3, () => native.runCsfAsync(terrain.id, { clothResolution: 1.0, generateClothMesh: true }));
    await expectCancelledMidFlight(0.3, () =>
      native.rasterizeCloudAsync(terrain.id, { gridStep: 0.5, generateHillshade: true, generateCloud: true, generateMesh: true, contourInterval: 1 })
    );
    await expectCancelledMidFlight(0.3, () =>
      native.computeVolume2d5Async(null, terrain.id, { gridStep: 0.5, useConstantPlane: true, constantPlaneZ: 0, generateDiffCloud: true })
    );
    await expectCancelledMidFlight(0.3, () => native.reconstructDelaunayAsync(terrain.id, { useBestFitPlane: false }));
    await expectCancelledMidFlight(0.3, () => native.reconstructPoissonAsync(terrain.id, { octreeDepth: 6 }));
    await expectCancelledMidFlight(0.3, () => native.detectRansacPrimitivesAsync(terrain.id, { epsilon: 0.1, minSupportPoints: 500 }));
    await expectCancelledMidFlight(0.3, () => native.extractFacetsAsync(terrain.id, { maxDistance: 0.2, maxAngleDeg: 20, minPoints: 40 }));
    await expectCancelledMidFlight(0.3, () =>
      native.runVirtualBroomAsync(terrain.id, { broomWidth: 10, stepLength: 5, aboveThickness: 0.5, belowThickness: 0.5 })
    );
    await expectCancelledMidFlight(0.3, () =>
      native.labelConnectedSurfacesAsync(terrain.id, { maxGap: 0.5, maxNormalAngleDeg: 35, minPoints: 50 })
    );
    native.removeCloud(terrain.id);
  });

  it('synthetic generation and octree build: real progress, [cancelled] rejection, nothing registered', async () => {
    // Load is covered by tests/file_jobs.test.ts. Octrees have no listing API yet (H-07), so the
    // octree case relies on the job-stats and binding checks plus the rejection.
    await expectCancelledMidFlight(0.5, () => native.generateSyntheticCloudAsync({ pointCount: 4_000_000, seed: 9 }).promise);
    await expectCancelledMidFlight(0.3, () => native.buildOctreeAsync(cloud.id, {}).promise);
  });

  it('the same exports still complete and commit when not cancelled', async () => {
    const progress: number[] = [];
    native.beginJob((p) => progress.push(p));
    const res = await native.estimateNormalsAsync(cloud.id, { model: 'plane', useKnn: true, k: 12, orient: 'mst' });
    expect(native.endPendingJob()).toBe(false);
    expect(res.cloud.version).toBe(native.listClouds().find((c) => c.id === cloud.id)!.version);
    expect(res.cloud.hasNormals).toBe(true);
    await tick();
    expect(progress.length).toBeGreaterThan(0);
    expect(native.getJobStats()).toEqual({ tokens: 0, progressSinks: 0 });
  });
});
