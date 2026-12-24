/**
 * BL-082: the Command Palette's CSF / Delaunay / Poisson / RANSAC quick actions run as jobs
 * through the shared `reconActions` (also used by the GeoRecon panel). Before, they called
 * `window.cnori` directly: no job (no cancel or progress), unhandled rejections, and outputs
 * leaked when a later step failed (the RANSAC labelled cloud was never mounted at all).
 */
import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useJobStore } from '@ui/stores/jobStore';
import { installNativeResourceGc } from '@ui/stores/nativeResources';
import {
  detectRansacAction,
  rasterizeCloudAction,
  reconstructDelaunayAction,
  reconstructPoissonAction,
  runCsfAction,
} from '@ui/actions/reconActions';
import type { CloudSummary, MeshSummary, OctreeMeta } from '@shared/ipc';

const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };

function meta(octreeId: number): OctreeMeta {
  return {
    octreeId,
    name: `oct${octreeId}`,
    sourcePath: '',
    totalPoints: 10,
    nodeCount: 1,
    maxDepth: 0,
    payloadBytes: 200,
    localBounds: bounds,
    rootSize: 1,
    scalarMin: 0,
    scalarMax: 1,
    hasRgb: false,
    hasIntensity: false,
    isMmapBacked: false,
    globalShift: [0, 0, 0],
    nodes: [],
  };
}

function cloud(id: number): CloudSummary {
  return {
    id,
    name: `cloud${id}`,
    pointCount: 10,
    version: 1,
    hasLabels: false,
    scalarFieldNames: [],
    globalShift: [0, 0, 0],
    localBounds: bounds,
  } as unknown as CloudSummary;
}

function mesh(id: number): MeshSummary {
  return {
    id,
    name: `mesh${id}`,
    vertexCount: 3,
    triangleCount: 1,
    surfaceArea: 1,
    globalShift: [0, 0, 0],
    localBounds: bounds,
    globalBounds: bounds,
  } as unknown as MeshSummary;
}

const released: string[] = [];
const bound: string[] = [];
let uninstall: () => void = () => {};
const settle = async () => {
  for (let i = 0; i < 5; ++i) await new Promise((r) => setTimeout(r, 0));
};
const scene = () => useSceneStore.getState();
const jobs = () => useJobStore.getState();
let engine: Record<string, (...args: unknown[]) => unknown>;
let srcId = '';

const entityCloudIds = () =>
  Object.values(scene().entities)
    .map((e) => e.cloudId)
    .filter((id): id is number => id !== null)
    .sort((a, b) => a - b);

describe('BL-082: reconstruction quick actions run as jobs', () => {
  beforeEach(() => {
    scene().resetStore();
    useHistoryStore.setState({ maxEntries: 100 });
    useJobStore.setState({ jobs: [] });
    released.length = 0;
    bound.length = 0;
    engine = {
      bindNextCall: (_jid, from, to) => void bound.push(`${from}-${to}`),
      buildOctree: async (id) => ({ meta: meta(100 + (id as number)), elapsedMs: 1 }),
    };
    vi.stubGlobal('window', { cnori: new Proxy({}, { get: (_t, k: string) => engine[k] }) });
    uninstall = installNativeResourceGc({
      removeCloud: (id) => (released.push(`cloud${id}`), true),
      removeOctree: (id) => (released.push(`octree${id}`), true),
      removeMesh: (id) => (released.push(`mesh${id}`), true),
      onEngineEvent: () => () => {},
    });
    srcId = scene().addPointCloudEntity({ name: 'src', cloudId: 1, octreeMeta: meta(2), cloudSummary: cloud(1), recordUndo: false });
  });

  afterEach(() => {
    uninstall();
    vi.unstubAllGlobals();
    scene().resetStore();
  });

  it('RANSAC mounts the labelled cloud and the subsets, inside one finished job', async () => {
    engine.detectRansacPrimitives = async () => ({
      ok: true,
      primitives: [{}],
      labeledCloud: cloud(10),
      primitiveMeshes: [mesh(11)],
      subsetClouds: [cloud(12)],
      assignedPoints: 5,
      unassignedPoints: 5,
      elapsedMs: 2,
    });
    expect(await detectRansacAction(srcId, { detectPlanes: true })).not.toBeNull();
    await settle();
    expect(jobs().jobs.map((j) => j.status)).toEqual(['done']);
    expect(entityCloudIds()).toEqual([1, 10, 12]);
    expect(released).toEqual([]);
    // main call into 0–0.8 of the bar, each output octree into 0.8–1
    expect(bound).toEqual(['0-0.8', '0.8-1', '0.8-1']);
  });

  it('CSF failing on the second octree fails the job, adds nothing and releases both clouds', async () => {
    engine.runCsf = async () => ({
      ok: true,
      groundCloud: cloud(20),
      offGroundCloud: cloud(21),
      groundCount: 5,
      offGroundCount: 5,
      clothCols: 1,
      clothRows: 1,
      iterationsRun: 1,
      elapsedMs: 2,
    });
    engine.buildOctree = async (id) => {
      if (id === 21) throw new Error('octree out of memory');
      return { meta: meta(100 + (id as number)), elapsedMs: 1 };
    };
    expect(await runCsfAction(srcId, { preset: 'relief' })).toBeNull();
    await settle();
    const [job] = jobs().jobs;
    expect(job.status).toBe('error');
    expect(job.error).toBe('octree out of memory');
    // BL-115: it used to leave the ground cloud behind, without its other half.
    expect(entityCloudIds()).toEqual([1]);
    expect(released.sort()).toEqual(['cloud20', 'cloud21', 'octree120']);
  });

  it('BL-115: the outputs of one CSF run are one undo step', async () => {
    engine.runCsf = async () => ({
      ok: true,
      groundCloud: cloud(20),
      offGroundCloud: cloud(21),
      clothMesh: mesh(22),
      groundCount: 5,
      offGroundCount: 5,
      clothCols: 1,
      clothRows: 1,
      iterationsRun: 1,
      elapsedMs: 2,
    });
    expect(await runCsfAction(srcId, { preset: 'relief' })).not.toBeNull();
    expect(entityCloudIds()).toEqual([1, 20, 21]);
    useHistoryStore.getState().undo();
    expect(Object.keys(scene().entities)).toEqual([srcId]);
    useHistoryStore.getState().redo();
    expect(entityCloudIds()).toEqual([1, 20, 21]);
    expect(Object.values(scene().entities).some((e) => e.meshId === 22)).toBe(true);
  });

  it('BL-115: a Rasterize run that fails after the raster was made releases it', async () => {
    const rasters: number[] = [];
    engine.removeRaster = async (id) => rasters.push(id as number);
    engine.rasterizeCloud = async () => ({
      rasterId: 77,
      rasterCloud: cloud(40),
      width: 2,
      height: 2,
      gridStep: 1,
      minHeight: 0,
      maxHeight: 1,
      contourCount: 0,
      contourLevelsSkipped: 0,
      elapsedMs: 1,
    });
    // Kept: the caller owns the raster of a successful run (GeoTIFF / contour export).
    expect((await rasterizeCloudAction(srcId, { gridStep: 1 }))?.rasterId).toBe(77);
    expect(rasters).toEqual([]);

    engine.buildOctree = async () => {
      throw new Error('[cancelled] octree');
    };
    expect(await rasterizeCloudAction(srcId, { gridStep: 1 })).toBeNull();
    expect(rasters).toEqual([77]);
  });

  it('a rejected Delaunay fails its job (no unhandled rejection)', async () => {
    engine.reconstructDelaunay2d5 = async () => {
      throw new Error('collinear input');
    };
    expect(await reconstructDelaunayAction(srcId, {})).toBeNull();
    expect(jobs().jobs.map((j) => j.status)).toEqual(['error']);
  });

  it('a cancelled Poisson ends as cancelled', async () => {
    let reject: (e: Error) => void = () => {};
    engine.reconstructScreenedPoisson = () => new Promise((_res, rej) => (reject = rej));
    const run = reconstructPoissonAction(srcId, { octreeDepth: 6 });
    jobs().cancelJob(jobs().jobs[0].id);
    reject(new Error('[cancelled] Poisson'));
    expect(await run).toBeNull();
    expect(jobs().jobs[0].status).toBe('cancelled');
  });

  it('a Poisson mesh the user keeps is mounted and not released', async () => {
    engine.reconstructScreenedPoisson = async () => ({ mesh: mesh(30), elapsedMs: 3 });
    expect(await reconstructPoissonAction(srcId, { octreeDepth: 6 })).not.toBeNull();
    await settle();
    expect(Object.values(scene().entities).some((e) => e.meshId === 30)).toBe(true);
    expect(released).toEqual([]);
  });

  it('the Command Palette makes no engine call of its own', () => {
    const src = readFileSync(new URL('../src/ui/components/CommandPalette.tsx', import.meta.url), 'utf8');
    expect(src).not.toMatch(/window\.cnori\./);
  });
});
