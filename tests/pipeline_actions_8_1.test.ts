/** Phase 8.1 step 2: a run as one job and one undo step, on the real engine and the real stores. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { loadNativeAddon } from '../src/native-host/loadAddon';
import { makeStep, type PipeStep } from '@shared/pipeline/recipe';
import { installNativeResourceGc } from '@ui/stores/nativeResources';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useJobStore } from '@ui/stores/jobStore';
import { usePipelineStore } from '@ui/stores/pipelineStore';
import { useSceneStore } from '@ui/stores/sceneStore';
import {
  clearPipelineResultsAction,
  currentExportTarget,
  hasPipelineResults,
  installPipeline,
  pipelineBlockReason,
  pipelineResultName,
  planPipeline,
  resolvePipelineInputs,
  runPipelineAction,
} from '@ui/actions/pipelineActions';

const native = loadNativeAddon();
const scene = () => useSceneStore.getState();
const pipe = () => usePipelineStore.getState();
const history = () => useHistoryStore.getState();
const job = () => useJobStore.getState().jobs[0];
const flush = async () => {
  for (let i = 0; i < 6; ++i) await new Promise((r) => setTimeout(r, 0));
};

let dir = '';
let dialogs: Array<string | null> = [];
let asked: string[] = [];
let calls: string[] = [];
/** Runs right after the engine call of this name is made. */
let during: Record<string, () => void> = {};
let uninstall: Array<() => void> = [];
let startClouds = 0;

const engine: Record<string, (...a: never[]) => unknown> = {
  bindNextCall: () => {},
  getSystemInfo: async () => native.getSystemInfo(),
  saveGisDialog: async (name: string) => (asked.push(name), dialogs.shift() ?? null),
  cloneCloud: async (id: number, name: string) => native.cloneCloud(id, name),
  buildOctree: (id: number, o: object) => native.buildOctreeAsync(id, o).promise,
  filterOutliers: (id: number, p: never) => native.filterOutliersAsync(id, p),
  subsampleCloud: (id: number, p: never) => native.subsampleCloudAsync(id, p),
  filterCloudByScalar: (id: number, f: string, a: number, b: number, s: boolean) => native.filterCloudByScalarAsync(id, f, a, b, s),
  estimateNormals: (id: number, p: never) => native.estimateNormalsAsync(id, p),
  computeGeometricFeatures: (id: number, r: number, m: number) => native.computeGeometricFeaturesAsync(id, r, m),
  computeC2CDistance: (r: number, c: number, p: never, rs: never, cs: never) => native.computeC2CDistanceAsync(r, c, p, rs, cs),
  computeVolume2d5: (g: number, c: number, p: never, gs: never, cs: never) => native.computeVolume2d5Async(g, c, p, gs, cs),
  computeScalarHistogram: async (id: number, f: string, b: number) => native.computeScalarHistogram(id, f, b),
  removeRaster: async (id: number) => native.removeRaster(id),
  saveCloudFile: (id: number, f: string) => native.saveCloudAsync(id, f, { binary: true }),
};

async function addCloud(name: string, dz: number): Promise<string> {
  const rows: string[] = [];
  for (let i = 0; i < 50; ++i) for (let j = 0; j < 50; ++j) rows.push(`${i * 0.1} ${j * 0.1} ${(0.4 * Math.sin(i * 0.2) + dz).toFixed(4)}`);
  const file = path.join(dir, name);
  fs.writeFileSync(file, `${rows.join('\n')}\n`);
  const cloud = (await native.loadCloudAsync(file).promise).clouds[0];
  const { meta } = await native.buildOctreeAsync(cloud.id, {}).promise;
  return scene().addPointCloudEntity({ name, cloudId: cloud.id, octreeMeta: meta, cloudSummary: cloud, recordUndo: false });
}

const useSteps = (...steps: PipeStep[]) => pipe().setRecipe({ name: 'Test', description: '', steps });
const clouds = () => Object.values(scene().entities).filter((e) => e.kind === 'pointcloud');
const byName = (name: string) => clouds().find((e) => e.name === name);
const plan = () => planPipeline(pipe(), resolvePipelineInputs(scene().entities, scene().selectedIds, pipe()));
const states = () => pipe().recipe.steps.map((s) => plan()[s.id].state);
const lastLog = () => scene().logs.at(-1)!;

let scan = '';
let ref = '';

describe('8.1 running a recipe from the panel', () => {
  beforeEach(async () => {
    startClouds = native.listClouds().length;
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-pipeact-'));
    [dialogs, asked, calls, during] = [[], [], [], {}];
    vi.stubGlobal('window', {
      cnori: new Proxy(engine, {
        get: (t, k: string) =>
          (...args: never[]) => {
            if (k !== 'bindNextCall') calls.push(k);
            const res = t[k](...args);
            during[k]?.();
            return res;
          },
      }),
    });
    scene().resetStore();
    useJobStore.setState({ jobs: [] });
    usePipelineStore.setState({ inputId: null, refCloudId: null, refMeshId: null, replaceLast: true, failure: null, exportTargets: {}, written: {}, lastResult: null });
    uninstall = [
      installNativeResourceGc({
        removeCloud: (id) => native.removeCloud(id),
        removeOctree: (id) => native.removeOctree(id),
        removeMesh: (id) => native.removeMesh(id),
        releaseCloudVersions: (id, v) => native.releaseCloudVersions(id, v),
        onEngineEvent: () => () => {},
      }),
      installPipeline(),
    ];
    scan = await addCloud('scan.xyz', 0);
    ref = await addCloud('ref.xyz', 0.05);
    scene().selectEntity(scan);
  });
  afterEach(async () => {
    scene().resetStore();
    await flush();
    // Nothing a run made outlives the scene it was made for.
    expect(native.listClouds().length).toBe(startClouds);
    for (const off of uninstall.reverse()) off();
    vi.unstubAllGlobals();
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('adds the coloured result, hides the input, and undoes all of it in one step', async () => {
    useSteps(makeStep('noise'), makeStep('c2c'));
    expect(states()).toEqual(['waiting', 'waiting']);
    const before = JSON.stringify(scene().entities[scan].cloudSummary);
    expect(await runPipelineAction()).toBe(true);

    const result = byName('scan - Test')!;
    expect(result.cloudSummary!.scalarFieldNames).toContain('C2C_Distance');
    expect(result.octreeMeta!.scalarName).toBe('C2C_Distance');
    expect(result.display).toMatchObject({ colorMode: 'scalar', colorRamp: 'turbo' });
    expect(scene().selectedIds).toEqual([result.id]);
    expect(scene().entities[scan].visible).toBe(false);
    expect(JSON.stringify(scene().entities[scan].cloudSummary)).toBe(before);
    expect(states()).toEqual(['ready', 'ready']);
    expect(job()).toMatchObject({ status: 'done', step: { index: 2, total: 2 } });
    expect(lastLog()).toMatchObject({ level: 'ok', note: { title: 'Test is done', message: expect.stringMatching(/^Half within 0\.0.*average 0\.0/) } });
    expect(lastLog().note!.action!.label).toBe('Undo');

    expect(history().undoStack).toHaveLength(1);
    history().undo();
    expect(clouds().map((c) => c.id).sort()).toEqual([scan, ref].sort());
    expect(scene().entities[scan].visible).toBe(true);
    history().redo();
    expect(byName('scan - Test')!.cloudId).toBe(result.cloudId);
    await flush();
    expect(native.listClouds().some((c) => c.id === result.cloudId)).toBe(true);
  });

  it('a wrong alignment ends with a warning, although every step worked', async () => {
    engine.runIcp = async (_r: number, a: number) => ({ cloud: null, finalRms: 0.004, iterations: 8, elapsedMs: 1, transform: [], cloudId: a });
    engine.computeCloudDna = (id: number) => native.computeCloudDnaAsync(id);
    ref = await addCloud('far.xyz', 30); // the fake alignment leaves the clouds 30 m apart
    useSteps(makeStep('icp'), makeStep('c2c'));
    pipe().setInputs({ inputId: scan, refCloudId: ref });
    expect(await runPipelineAction()).toBe(true);
    expect(plan()[pipe().recipe.steps[0].id]).toMatchObject({ fit: { near: 0 } });
    expect(lastLog()).toMatchObject({ level: 'warn', note: { title: 'Test is done, but the alignment is probably wrong' } });
  });

  it('reruns only the changed step and replaces the last result, unless it was changed', async () => {
    useSteps(makeStep('noise'), makeStep('c2c'));
    await runPipelineAction();
    const first = byName('scan - Test')!.id;
    calls = [];
    pipe().setStepParam(pipe().recipe.steps[1].id, 'splitXyz', true);
    expect(states()).toEqual(['ready', 'waiting']);
    await runPipelineAction(); // the result is selected now, and the input is hidden: still the same input
    expect(calls.filter((c) => c === 'filterOutliers')).toEqual([]);
    expect(calls.filter((c) => c === 'computeC2CDistance')).toHaveLength(1);
    expect(clouds()).toHaveLength(3);
    expect(scene().entities[first]).toBeUndefined();
    expect(byName('scan - Test')!.cloudSummary!.scalarFieldNames).toContain('C2C_dX');
    history().undo();
    expect(scene().entities[first]).toBeDefined();
    history().redo();

    scene().renameEntity(byName('scan - Test')!.id, 'keep me');
    await runPipelineAction();
    expect(byName('keep me')).toBeDefined();
    expect(byName('scan - Test')).toBeDefined();
    pipe().setReplaceLast(false);
    await runPipelineAction();
    expect(clouds().filter((c) => c.name === 'scan - Test')).toHaveLength(2);
  });

  it('leaves the scene alone when a step fails, and says which', async () => {
    useSteps(makeStep('noise'), makeStep('scalarFilter', { field: 'Planarity' }));
    const before = { ...scene().entities };
    expect(await runPipelineAction()).toBe(false);
    expect(scene().entities).toEqual(before);
    expect(history().undoStack).toEqual([]);
    expect(states()).toEqual(['ready', 'failed']);
    expect(job().status).toBe('error');
    expect(lastLog()).toMatchObject({ level: 'error', message: expect.stringMatching(/^Step 2 \(Filter by scalar field\) failed: This cloud has no field "Planarity"/) });
    pipe().setStepParam(pipe().recipe.steps[1].id, 'field', 'Z');
    expect(states()).toEqual(['ready', 'waiting']);
    expect(await runPipelineAction()).toBe(true);
  });

  it('stops when cancelled, also between two steps and while the result is prepared', async () => {
    useSteps(makeStep('noise'), makeStep('normals'));
    during = { filterOutliers: () => useJobStore.getState().cancelJob(job().id) };
    expect(await runPipelineAction()).toBe(false);
    expect(job().status).toBe('cancelled');
    expect(calls).not.toContain('estimateNormals');
    expect(pipe().failure).toBeNull();
    during = { buildOctree: () => useJobStore.getState().cancelJob(job().id) };
    expect(await runPipelineAction()).toBe(false);
    expect(job().status).toBe('cancelled');
    expect(clouds()).toHaveLength(2);
    expect(history().undoStack).toEqual([]);
    expect(pipe().running).toBe(false);
  });

  it('goes on when its input is deleted while it runs, then frees the kept results', async () => {
    useSteps(makeStep('noise'), makeStep('normals'));
    during = { filterOutliers: () => scene().removeEntities([scan]) };
    expect(await runPipelineAction()).toBe(true);
    expect(byName('scan - Test')!.cloudSummary!.hasNormals).toBe(true);
    await flush();
    // ref, the result, and the deleted input that undo can bring back.
    expect(native.listClouds().length).toBe(startClouds + 3);
  });

  it('asks once where to save, writes on every run, and asks again for another cloud or format', async () => {
    const out = path.join(dir, 'out.ply');
    useSteps(makeStep('noise'), makeStep('export', { format: 'ply' }));
    const step = () => pipe().recipe.steps[1];
    dialogs = [null];
    expect(await runPipelineAction()).toBe(false);
    expect(useJobStore.getState().jobs).toEqual([]);
    dialogs = [out];
    expect(await runPipelineAction()).toBe(true);
    expect(asked).toEqual(['scan - Test.ply', 'scan - Test.ply']);
    expect(fs.existsSync(out)).toBe(true);
    expect(plan()[step().id]).toEqual({ state: 'ready', text: 'Saved out.ply' });
    fs.rmSync(out);
    expect(await runPipelineAction()).toBe(true);
    expect(fs.existsSync(out)).toBe(true);
    expect(asked).toHaveLength(2);
    expect(currentExportTarget(pipe(), step(), ref)).toBeNull();
    pipe().setStepParam(step().id, 'format', 'las');
    expect(currentExportTarget(pipe(), step(), scan)).toBeNull();
  });

  it('refuses to write two steps into one file', async () => {
    const out = path.join(dir, 'same.ply');
    useSteps(makeStep('export', { format: 'ply' }), makeStep('noise'), makeStep('export', { format: 'ply' }));
    dialogs = [out, out.toUpperCase()];
    expect(await runPipelineAction()).toBe(false);
    expect(lastLog().message).toMatch(/Two steps would save/);
    expect(fs.existsSync(out)).toBe(false);
  });

  it('adds no copy of the input when the recipe only measures or saves', async () => {
    useSteps(makeStep('volume'));
    expect(await runPipelineAction()).toBe(true);
    expect(clouds()).toHaveLength(2);
    expect(scene().entities[scan].visible).toBe(true);
    expect(lastLog().note!.message).toMatch(/^Fill /);
    pipe().setStepParam(pipe().recipe.steps[0].id, 'addDifference', true);
    expect(await runPipelineAction()).toBe(true);
    expect(byName('scan - Test (height difference)')).toBeDefined();
  });

  it('keeps nothing of a cloud that was deleted or edited', async () => {
    useSteps(makeStep('noise'));
    await runPipelineAction();
    expect(states()).toEqual(['ready']);
    // A gizmo move that is not baked counts as another input.
    scene().applyMatrixTransform(scan, [1, 0, 0, 5, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    expect(states()).toEqual(['waiting']);
    history().undo();
    expect(states()).toEqual(['ready']);
    await flush();
    const before = native.listClouds().length;
    clearPipelineResultsAction();
    expect(hasPipelineResults()).toBe(false);
    expect(states()).toEqual(['waiting']);
    await flush();
    expect(native.listClouds().length).toBe(before - 2); // the copied input and the step's result
    expect(byName('scan - Test')).toBeDefined();
  });

  it('chooses inputs only when there is one possible answer, and says what is missing', async () => {
    useSteps(makeStep('icp'));
    const at = (selected: string[]) => resolvePipelineInputs(scene().entities, selected, pipe());
    expect(at([scan])).toMatchObject({ input: { id: scan }, refCloud: { id: ref }, refMesh: null });
    expect(at([])).toMatchObject({ input: null, refCloud: null });
    expect(pipelineBlockReason(pipe().recipe, at([]))).toBe('Choose the cloud to run on.');
    const third = await addCloud('third.xyz', 1);
    expect(at([scan]).refCloud).toBeNull();
    expect(pipelineBlockReason(pipe().recipe, at([scan]))).toBe('Step 1 (Align to reference (ICP)): Choose a reference cloud.');
    pipe().setInputs({ inputId: ref, refCloudId: ref });
    expect(at([scan])).toMatchObject({ input: { id: ref }, refCloud: null });
    pipe().setInputs({ refCloudId: third });
    expect(at([scan])).toMatchObject({ input: { id: ref }, refCloud: { id: third } });
    expect(pipelineBlockReason({ name: '', description: '', steps: [] }, at([scan]))).toBe('Add a step first.');
  });

  it('names results after the cloud and the recipe', () => {
    expect(pipelineResultName('scan.laz', 'Clean a scan')).toBe('scan - Clean a scan');
    expect(pipelineResultName('wall_0.25', 'New recipe')).toBe('wall_0.25 - processed');
  });
});
