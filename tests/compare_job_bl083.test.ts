/**
 * BL-083: a Compare-tab run (C2C / C2M / M3C2) ends its job on every path. A failure, a cancel
 * or a failure while refreshing the compared cloud used to leave the job 'running' /
 * 'cancelling' in the Jobs panel for good, because the panel's `catch` only logged.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useJobStore } from '@ui/stores/jobStore';
import { runCompareAction } from '@ui/actions/compareActions';
import type { CloudSummary, DistanceStatsResult, MeshSummary, OctreeMeta } from '@shared/ipc';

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
    version: 2,
    hasLabels: false,
    scalarFieldNames: ['C2C'],
    globalShift: [0, 0, 0],
    localBounds: bounds,
  } as unknown as CloudSummary;
}

function stats(cloudId: number): DistanceStatsResult {
  return {
    cloud: cloud(cloudId),
    primaryScalarField: 'C2C',
    scalarFieldsAdded: ['C2C'],
    elapsedMs: 3,
    mean: 0,
    stdDev: 0,
    minVal: 0,
    maxVal: 0,
    rms: 0,
    validCount: 10,
  } as unknown as DistanceStatsResult;
}

const scene = () => useSceneStore.getState();
const jobs = () => useJobStore.getState();
let engine: Record<string, (...args: unknown[]) => unknown>;
let refId = '';
let cmpId = '';
let meshEid = '';

const c2c = () =>
  runCompareAction({ mode: 'c2c', refEntityId: refId, compareEntityId: cmpId, params: { localModel: 'none' } });
const c2m = () =>
  runCompareAction({ mode: 'c2m', meshEntityId: meshEid, compareEntityId: cmpId, params: { signedDistance: true } });
const m3c2 = () =>
  runCompareAction({ mode: 'm3c2', cloud1EntityId: refId, cloud2EntityId: cmpId, params: {} });

describe('BL-083: Compare jobs always end', () => {
  beforeEach(() => {
    scene().resetStore();
    useJobStore.setState({ jobs: [] });
    engine = { bindNextCall: () => {}, buildOctree: async (id) => ({ meta: meta(100 + (id as number)), elapsedMs: 1 }) };
    vi.stubGlobal('window', { cnori: new Proxy({}, { get: (_t, k: string) => engine[k] }) });
    refId = scene().addPointCloudEntity({ name: 'ref', cloudId: 1, octreeMeta: meta(2), cloudSummary: cloud(1), recordUndo: false });
    cmpId = scene().addPointCloudEntity({ name: 'cmp', cloudId: 3, octreeMeta: meta(4), cloudSummary: cloud(3), recordUndo: false });
    meshEid = scene().addMeshEntity({
      name: 'mesh',
      meshSummary: { id: 5, name: 'mesh', globalShift: [0, 0, 0], localBounds: bounds, globalBounds: bounds } as unknown as MeshSummary,
      recordUndo: false,
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    scene().resetStore();
  });

  it('a successful C2C finishes its job and refreshes the compared cloud', async () => {
    engine.computeC2CDistance = async () => stats(3);
    const res = await c2c();
    expect(res?.primaryScalarField).toBe('C2C');
    expect(jobs().jobs.map((j) => j.status)).toEqual(['done']);
    expect(scene().entities[cmpId].octreeMeta?.octreeId).toBe(103);
  });

  it('a C2C the engine rejects fails its job', async () => {
    engine.computeC2CDistance = async () => {
      throw new Error('kd-tree build failed');
    };
    expect(await c2c()).toBeNull();
    const [job] = jobs().jobs;
    expect(job.status).toBe('error');
    expect(job.error).toBe('kd-tree build failed');
  });

  it('a cancelled M3C2 ends as cancelled, not cancelling', async () => {
    let reject: (e: Error) => void = () => {};
    engine.computeM3C2Distance = () => new Promise((_res, rej) => (reject = rej));
    const run = m3c2();
    const [job] = jobs().jobs;
    jobs().cancelJob(job.id);
    expect(jobs().jobs[0].status).toBe('cancelling');
    reject(new Error('[cancelled] M3C2'));
    expect(await run).toBeNull();
    expect(jobs().jobs[0].status).toBe('cancelled');
  });

  it('a C2M whose cloud refresh fails (octree rebuild) fails its job', async () => {
    engine.computeC2MDistance = async () => stats(3);
    engine.buildOctree = async () => {
      throw new Error('octree out of memory');
    };
    expect(await c2m()).toBeNull();
    expect(jobs().jobs.map((j) => j.status)).toEqual(['error']);
  });

  it('missing inputs start no job', async () => {
    expect(await runCompareAction({ mode: 'c2c', refEntityId: 'nope', compareEntityId: cmpId, params: {} })).toBeNull();
    expect(jobs().jobs).toEqual([]);
  });
});
