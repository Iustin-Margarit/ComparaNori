/**
 * BL-035: native objects a job created and never mounted are released when the job ends (done,
 * failed or cancelled); objects an entity or a history step reaches, objects the H-07 sweep owns,
 * in-place results and objects of a dead engine are not. The first cases drive the real UI actions
 * (`openFilesAction`, `extractComponentsSelectedAction`) through `jobApi` with a fake engine.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useJobStore } from '@ui/stores/jobStore';
import { installNativeResourceGc, mountRebuiltOctree, pendingJobObjects, recordJobResult } from '@ui/stores/nativeResources';
import { createdObjectsOf } from '@ui/stores/jobObjects';
import { extractComponentsSelectedAction, openFilesAction } from '@ui/actions/workspaceActions';
import type { CloudSummary, OctreeMeta } from '@shared/ipc';
import type { EngineEvent } from '@shared/engineProtocol';
import { loadNativeAddon } from '../src/native-host/loadAddon';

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

const released: string[] = [];
let engineListener: ((ev: EngineEvent) => void) | null = null;
let uninstall: () => void = () => {};
/** Lets every pending promise reaction, microtask and the sweep run. */
const settle = async () => {
  for (let i = 0; i < 5; ++i) await new Promise((r) => setTimeout(r, 0));
};

const scene = () => useSceneStore.getState();
const jobs = () => useJobStore.getState();

/** A fake engine behind `window.cnori`; each test fills in the methods it needs. */
let engine: Record<string, (...args: unknown[]) => unknown>;

describe('BL-035: objects a job created and did not mount are released when it ends', () => {
  beforeEach(() => {
    scene().resetStore();
    useHistoryStore.setState({ maxEntries: 100 });
    useJobStore.setState({ jobs: [] });
    released.length = 0;
    engine = { bindNextCall: () => {} };
    vi.stubGlobal('window', { cnori: new Proxy({}, { get: (_t, k: string) => engine[k] }) });
    uninstall = installNativeResourceGc({
      removeCloud: (id) => (released.push(`cloud${id}`), true),
      removeOctree: (id) => (released.push(`octree${id}`), true),
      removeMesh: (id) => (released.push(`mesh${id}`), true),
      onEngineEvent: (cb) => {
        engineListener = cb;
        return () => (engineListener = null);
      },
    });
  });

  afterEach(() => {
    uninstall();
    vi.unstubAllGlobals();
    scene().resetStore();
  });

  it('opening a cloud whose octree build is cancelled releases the loaded cloud', async () => {
    engine.probePointFile = async () => ({ streamable: false, ramBudgetBytes: 0, estimatedBytes: 0 });
    engine.loadCloud = async () => ({ clouds: [cloud(7)], elapsedMs: 1 });
    engine.buildOctree = async () => {
      throw new Error('[cancelled] Octree build cancelled');
    };
    await openFilesAction(['C:/data/scan.las']);
    await settle();
    expect(jobs().jobs[0].status).toBe('cancelled');
    expect(Object.keys(scene().entities)).toHaveLength(0);
    expect(released).toEqual(['cloud7']);
    expect(pendingJobObjects().size).toBe(0);
  });

  it('opening a cloud that mounts releases nothing', async () => {
    engine.probePointFile = async () => ({ streamable: false, ramBudgetBytes: 0, estimatedBytes: 0 });
    engine.loadCloud = async () => ({ clouds: [cloud(8)], elapsedMs: 1 });
    engine.buildOctree = async () => ({ meta: meta(9), elapsedMs: 1 });
    await openFilesAction(['C:/data/scan.las']);
    await settle();
    expect(jobs().jobs[0].status).toBe('done');
    expect(Object.values(scene().entities).map((e) => e.cloudId)).toEqual([8]);
    expect(released).toEqual([]);
  });

  it('Connected Components with split clouds releases the labelled clone the UI never mounts', async () => {
    // The native operator always registers the labelled clone (segmentation_and_sf.cpp), and the
    // action mounts only the split clouds: before BL-035 the clone stayed until the engine restarted.
    const src = scene().addPointCloudEntity({ name: 'src', cloudId: 1, octreeMeta: meta(2), cloudSummary: cloud(1) });
    scene().selectEntity(src);
    engine.extractConnectedComponents = async () => ({
      labeledCloud: cloud(20),
      splitClouds: [cloud(21), cloud(22)],
      regionCount: 2,
      assignedPoints: 10,
      elapsedMs: 1,
    });
    engine.buildOctree = async (id) => ({ meta: meta(100 + (id as number)), elapsedMs: 1 });
    await extractComponentsSelectedAction({ splitClouds: true } as never);
    await settle();
    expect(jobs().jobs[0].status).toBe('done');
    const mounted = Object.values(scene().entities).map((e) => e.cloudId).filter((id) => id != null);
    expect(mounted.sort()).toEqual([1, 21, 22]);
    expect(released).toEqual(['cloud20']);
  });

  it('an object mounted and then dropped by the sweep is not released a second time', async () => {
    const jid = jobs().startJob('t');
    recordJobResult(jid, 'loadCloud', { clouds: [cloud(30)] });
    const eid = scene().addPointCloudEntity({ name: 'c', cloudId: 30, octreeMeta: meta(31), recordUndo: false });
    await settle();
    scene().discardEntity(eid);
    jobs().failJob(jid, 'later step failed');
    await settle();
    expect(released.filter((r) => r === 'cloud30')).toHaveLength(1);
    expect(released.sort()).toEqual(['cloud30', 'octree31']);
  });

  it('a result that arrives after its job ended is released at once', async () => {
    const jid = jobs().startJob('t');
    jobs().failJob(jid, 'boom');
    recordJobResult(jid, 'buildOctree', { meta: meta(40) });
    await settle();
    expect(released).toEqual(['octree40']);
  });

  it('a running job keeps what it created', async () => {
    const jid = jobs().startJob('t');
    recordJobResult(jid, 'runCsf', { groundCloud: cloud(41), offGroundCloud: cloud(42), clothMesh: { id: 43 } });
    jobs().updateJob(jid, { progress: 0.5 });
    await settle();
    expect(released).toEqual([]);
    expect(pendingJobObjects().get(jid)).toEqual({ clouds: [41, 42], octrees: [], meshes: [43] });
    jobs().cancelJob(jid); // 'cancelling' is still running
    await settle();
    expect(released).toEqual([]);
    jobs().failJob(jid, '[cancelled] stop');
    await settle();
    expect(released.sort()).toEqual(['cloud41', 'cloud42', 'mesh43']);
  });

  it('in-place results (a new version of an existing cloud) are never released', async () => {
    const jid = jobs().startJob('t');
    recordJobResult(jid, 'estimateNormals', { cloud: cloud(60), orientedCount: 0, elapsedMs: 1 });
    recordJobResult(jid, 'computeC2CDistance', { cloud: cloud(61) });
    jobs().failJob(jid, 'boom');
    await settle();
    expect(released).toEqual([]);
  });

  it('after an engine restart the recorded ids name the dead engine and are forgotten', async () => {
    const jid = jobs().startJob('t');
    recordJobResult(jid, 'loadMesh', { mesh: { id: 50 } });
    engineListener?.({ type: 'restarted', reason: 'crash', generation: 2 });
    jobs().failJob(jid, '[engine-restarted] gone');
    await settle();
    expect(released).toEqual([]);
  });

  it('after an engine restart an orphan with a reused id is still released', async () => {
    scene().addPointCloudEntity({ name: 'old', cloudId: 70, octreeMeta: meta(71) });
    await settle();
    engineListener?.({ type: 'restarted', reason: 'crash', generation: 2 });
    // The new engine numbers its objects from 1 again: cloud 70 is a new, unmounted cloud.
    const jid = jobs().startJob('t');
    recordJobResult(jid, 'loadCloud', { clouds: [cloud(70)] });
    jobs().failJob(jid, 'boom');
    await settle();
    expect(released).toEqual(['cloud70']);
  });

  it('review F-02: a job failed by an engine restart releases nothing, even before the restart notice', async () => {
    // The new engine's port can be attached (failing in-flight calls with [engine-restarted]) before
    // the 'restarted' notice runs markNativeEntitiesStale; the new engine reuses ids from 1.
    for (const error of ['[engine-restarted] Native engine connection was reset', '[engine-unavailable] gone']) {
      const jid = jobs().startJob('t');
      recordJobResult(jid, 'loadCloud', { clouds: [cloud(1)] });
      jobs().failJob(jid, error);
      await settle();
    }
    expect(released).toEqual([]);
    expect(pendingJobObjects().size).toBe(0);
  });

  it('review F-02: a release queued before an engine restart is dropped', async () => {
    const jid = jobs().startJob('t');
    recordJobResult(jid, 'loadCloud', { clouds: [cloud(2)] });
    jobs().failJob(jid, 'boom'); // queues the release on a microtask
    engineListener?.({ type: 'restarted', reason: 'crash', generation: 2 }); // before it runs
    await settle();
    expect(released).toEqual([]);
  });

  it('review F-03: an octree released because its entity is gone is not released again at job end', async () => {
    const jid = jobs().startJob('t');
    recordJobResult(jid, 'buildOctree', { meta: meta(80) });
    expect(mountRebuiltOctree('deleted-entity', cloud(79), meta(80))).toBe(false);
    jobs().finishJob(jid);
    await settle();
    expect(released).toEqual(['octree80']);
  });

  it('review F-03: a .cnori whose entity is deleted while verifying releases its cloud once', async () => {
    engine.openCnoriCache = async () => ({ pendingVerify: true, meta: meta(90), elapsedMs: 1 });
    engine.finishCnoriOpen = async () => {
      // The user deletes the entity while its data is being verified.
      const ent = Object.values(scene().entities).find((e) => e.octreeMeta?.octreeId === 90);
      if (ent) scene().discardEntity(ent.id);
      return { cloud: cloud(91), elapsedMs: 1 };
    };
    await openFilesAction(['C:/data/big.cnori']);
    await settle();
    expect(jobs().jobs[0].status).toBe('done');
    expect(released.sort()).toEqual(['cloud91', 'octree90']);
  });

  it('reads every created object out of nested results', () => {
    expect(createdObjectsOf('ingestCloudToCache', { scans: [{ cloud: cloud(1), meta: meta(2) }, { cloud: cloud(3), meta: meta(4) }] })).toEqual({
      clouds: [1, 3],
      octrees: [2, 4],
      meshes: [],
    });
    expect(createdObjectsOf('detectRansacPrimitives', {
      labeledCloud: cloud(5),
      subsetClouds: [cloud(6)],
      primitiveMeshes: [{ id: 7 }, { id: 8 }],
    })).toEqual({ clouds: [5, 6], octrees: [], meshes: [7, 8] });
    expect(createdObjectsOf('rasterizeCloud', { rasterId: 3 })).toBeNull(); // rasters are the panel's
    expect(createdObjectsOf('getRegistryStats', { clouds: 3 })).toBeNull();
    expect(createdObjectsOf('loadCloud', { unexpected: true })).toBeNull();
  });
});

describe('BL-035 through the real engine', { timeout: 60_000 }, () => {
  it('Connected Components with split clouds leaves exactly the mounted objects in the registry', async () => {
    const native = loadNativeAddon();
    scene().resetStore();
    useJobStore.setState({ jobs: [] });
    vi.stubGlobal('window', {
      cnori: {
        bindNextCall: () => {},
        extractConnectedComponents: (id: number, p: never) => native.extractConnectedComponentsAsync(id, p),
        buildOctree: (id: number) => native.buildOctreeAsync(id).promise,
      },
    });
    const off = installNativeResourceGc({
      removeCloud: (id) => native.removeCloud(id),
      removeOctree: (id) => native.removeOctree(id),
      removeMesh: (id) => native.removeMesh(id),
    });
    try {
      const base = native.getRegistryStats();
      const { cloud: src } = await native.generateSyntheticCloudAsync({ pointCount: 20_000, seed: 35 }).promise;
      const { meta: srcMeta } = await native.buildOctreeAsync(src.id).promise;
      scene().selectEntity(scene().addPointCloudEntity({ name: 'src', cloudId: src.id, octreeMeta: srcMeta, cloudSummary: src }));

      await extractComponentsSelectedAction({ voxelSize: 1.0, minPoints: 20, splitClouds: true, maxSplitClouds: 3 });
      await settle();
      expect(jobs().jobs[0].status).toBe('done');
      const ents = Object.values(scene().entities).filter((e) => e.kind === 'pointcloud');
      expect(ents.length).toBeGreaterThan(1); // the source + at least one split cloud
      const stats = native.getRegistryStats();
      // Before BL-035 the labelled clone stayed registered: one cloud more than the entities hold.
      expect(stats.clouds - base.clouds).toBe(ents.length);
      expect(stats.octrees - base.octrees).toBe(ents.length);

      useHistoryStore.getState().clear();
      scene().resetStore();
      await settle();
      expect(native.getRegistryStats().clouds).toBe(base.clouds);
      expect(native.getRegistryStats().octrees).toBe(base.octrees);
    } finally {
      off();
      vi.unstubAllGlobals();
      scene().resetStore();
    }
  });
});
