/** Phase 8.1 step 2: running a recipe on the real engine, and reusing results that did not change. */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { loadNativeAddon } from '../src/native-host/loadAddon';
import { alignmentAdvice } from '@shared/assistant/advice';
import { PIPE_OPS, makeStep, type PipeStep } from '@shared/pipeline/recipe';
import { inputKey, runPipeline, type AlignmentFit, type PipeCloudInput, type PipeEngine, type PipeMeshInput, type PipeRunOptions, type StepStatus } from '@shared/pipeline/runner';
import { PipelineCache } from '@ui/stores/pipelineCache';
import { installNativeResourceGc, markNativeEntitiesStale } from '@ui/stores/nativeResources';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import type { CloudSummary, EntityTransformArg } from '@shared/ipc';

const native = loadNativeAddon();

const addon: PipeEngine = {
  cloneCloud: async (id, name) => native.cloneCloud(id, name),
  applyTransformToCloud: (id, m, g, s) => native.applyTransformToCloud(id, m, g, s),
  subsampleCloud: (id, p) => native.subsampleCloudAsync(id, p),
  filterOutliers: (id, p) => native.filterOutliersAsync(id, p),
  filterCloudByScalar: (id, f, a, b, s) => native.filterCloudByScalarAsync(id, f, a, b, s),
  estimateNormals: (id, p) => native.estimateNormalsAsync(id, p),
  computeGeometricFeatures: (id, r, m) => native.computeGeometricFeaturesAsync(id, r, m),
  evaluateSfExpression: (id, e, o) => native.evaluateSfExpressionAsync(id, e, o),
  runCsf: (id, p) => native.runCsfAsync(id, p),
  computeVolume2d5: (g, c, p, gs, cs) => native.computeVolume2d5Async(g, c, p, gs, cs),
  removeRaster: async (id) => native.removeRaster(id),
  mergeClouds: (ids, n, s) => native.mergeClouds(ids, n, s),
  runIcp: (r, a, p, t, rs, as) => native.runIcpAsync(r, a, p, t, rs, as),
  computeC2CDistance: (r, c, p, rs, cs) => native.computeC2CDistanceAsync(r, c, p, rs, cs),
  computeC2MDistance: (m, c, p, ms, cs) => native.computeC2MDistanceAsync(m, c, p, ms, cs),
  computeM3C2Distance: (a, b, p, as, bs) => native.computeM3C2DistanceAsync(a, b, p, as, bs),
  computeCloudDna: (id) => native.computeCloudDnaAsync(id),
  computeScalarHistogram: async (id, f, b) => native.computeScalarHistogram(id, f, b),
  saveCloudFile: (id, f) => native.saveCloudAsync(id, f, { binary: true }),
};

/** 30° about Z, then a translation: a gizmo move that is not baked yet. */
const C = Math.cos(Math.PI / 6);
const S = Math.sin(Math.PI / 6);
const MOVED = [C, -S, 0, 1.5, S, C, 0, -0.75, 0, 0, 1, 0.5, 0, 0, 0, 1];
const X0 = 456_700;
const Y0 = 5_428_900;
const Z0 = 50_000; // high enough that heights are stored with a shift too

let dir = '';
let calls: string[] = [];
let cache: PipelineCache;
let before: Set<number>;

const engine = new Proxy(addon, {
  get: (t, k: keyof PipeEngine) => (...args: unknown[]) => {
    calls.push(k);
    return (t[k] as (...a: unknown[]) => unknown)(...args);
  },
});

async function cloudFrom(name: string, height: (x: number, y: number) => number): Promise<CloudSummary> {
  const rows: string[] = [];
  for (let i = 0; i < 60; ++i) {
    for (let j = 0; j < 60; ++j) {
      if (i > 25 && j > 30) continue;
      const x = i * 0.1;
      const y = j * 0.1;
      rows.push(`${(X0 + x).toFixed(4)} ${(Y0 + y).toFixed(4)} ${(Z0 + height(x, y)).toFixed(4)}`);
    }
  }
  const file = path.join(dir, name);
  fs.writeFileSync(file, `${rows.join('\n')}\n`);
  return (await native.loadCloudAsync(file).promise).clouds[0];
}
const bumps = (x: number, y: number) => 0.5 * Math.sin(x) + 0.3 * Math.cos(1.7 * y);

const asInput = (c: CloudSummary, shown: EntityTransformArg = null): PipeCloudInput => ({
  cloudId: c.id,
  version: c.version,
  name: 'scan',
  shown,
});
const head = (id: number): CloudSummary => native.listClouds().find((c) => c.id === id)!;

let input: CloudSummary;
let ref: CloudSummary;
let refMesh: PipeMeshInput;

const run = (steps: PipeStep[], over: Partial<PipeRunOptions> = {}) => {
  calls = [];
  return runPipeline({
    steps,
    input: asInput(input),
    refCloud: asInput(ref),
    refMesh,
    engine: () => engine,
    cache,
    exportPath: () => path.join(dir, 'out.ply'),
    checkCancelled: () => {},
    onStep: () => {},
    ...over,
  });
};

describe('8.1 pipeline runner on the real engine', () => {
  beforeEach(async () => {
    before = new Set(native.listClouds().map((c) => c.id));
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-pipe-'));
    cache = new PipelineCache();
    input = await cloudFrom('scan.xyz', bumps);
    ref = await cloudFrom('ref.xyz', (x, y) => bumps(x, y) - 0.05);
    const mesh = await native.reconstructDelaunayAsync(ref.id, {});
    refMesh = { meshId: mesh.mesh.id, name: 'mesh', shown: null };
  });
  afterEach(() => {
    for (const c of native.listClouds()) if (!before.has(c.id)) native.removeCloud(c.id);
    native.removeMesh(refMesh.meshId);
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('runs every operation in one recipe, leaves the input and the reference as they were, and frees its grid', async () => {
    const wanted: Partial<Record<PipeStep['op'], PipeStep['params']>> = {
      scalarFilter: { field: 'z', min: Z0 - 0.7, max: Z0 + 10 },
      volume: { addDifference: true },
      ground: { addOther: true, clothResolution: 0.5, classThreshold: 2 },
      icp: { sampleLimit: 5000 },
    };
    const last = ['export'];
    const steps = [...PIPE_OPS.filter((o) => !last.includes(o.id)), ...PIPE_OPS.filter((o) => last.includes(o.id))].map((o) =>
      makeStep(o.id, wanted[o.id])
    );
    const inputBefore = head(input.id);
    const refBefore = head(ref.id);
    const rasters = native.getRegistryStats().rasters;
    const texts: string[] = [];
    const res = await run(steps, {
      onStep: (_s, st) => {
        if (st.state === 'done') texts.push(st.result.text);
      },
    });
    expect(texts).toHaveLength(steps.length);
    for (const t of texts) expect(t).not.toMatch(/undefined|NaN|\[object/);
    expect(res).toMatchObject({ ran: steps.length, reused: 0 });
    expect(res.final.field).toBe('M3C2_Distance');
    expect(res.final.summary.scalarFieldNames).toEqual(expect.arrayContaining(['Roughness', 'C2C_Distance', 'M3C2_Distance']));
    expect(res.extras.map((e) => e.suffix)).toContain('height difference');
    expect(res.exported).toEqual([{ path: path.join(dir, 'out.ply'), summary: res.final.summary }]);
    expect(head(input.id)).toEqual(inputBefore);
    expect(head(ref.id)).toEqual(refBefore);
    expect(native.getRegistryStats().rasters).toBe(rasters);
    const saved = (await native.loadCloudAsync(path.join(dir, 'out.ply')).promise).clouds[0];
    expect(saved.pointCount).toBe(res.final.summary.pointCount);
    expect(saved.scalarFieldNames).toContain('M3C2_Distance');
  });

  it('uses the shown position: a cloud moved but not baked gives what the really moved cloud gives', async () => {
    const steps = [makeStep('scalarFilter', { field: 'Z', min: Z0 + 0.4, max: Z0 + 10 }), makeStep('c2c')];
    const moved = await run(steps, { input: asInput(input, MOVED) });
    const baked = native.cloneCloud(input.id);
    await native.applyTransformToCloud((await baked).id, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], true, MOVED);
    const same = await run(steps, { input: asInput(head((await baked).id)) });
    const plain = await run(steps);
    expect(moved.final.summary.pointCount).toBe(same.final.summary.pointCount);
    expect(moved.final.summary.pointCount).not.toBe(plain.final.summary.pointCount);
    expect(moved.final.summary.globalBounds.minX).toBeCloseTo(same.final.summary.globalBounds.minX, 3);
    // Heights in the recipe are real heights although the cloud stores them with a shift.
    expect(input.globalShift[2]).not.toBe(0);
    expect(moved.final.summary.globalBounds.minZ).toBeGreaterThan(Z0 + 0.39);
  });

  it('starts the calculator with real heights, not with heights counted from the cloud\'s own origin', async () => {
    const texts: string[] = [];
    await run([makeStep('calculator')], { onStep: (_s, st) => void (st.state === 'done' && texts.push(st.result.text)) });
    const [lo, hi] = /from (\S+) to (\S+)/.exec(texts[0])!.slice(1).map(Number);
    expect(lo).toBeCloseTo(input.globalBounds.minZ, 1);
    expect(hi).toBeCloseTo(input.globalBounds.maxZ, 1);
  });

  it('reruns only what a change affects', async () => {
    const steps = [makeStep('noise'), makeStep('features'), makeStep('volume'), makeStep('c2c')];
    const first = await run(steps);
    expect(first).toMatchObject({ ran: 4, reused: 0 });
    const again = await run(steps);
    expect(again).toMatchObject({ ran: 0, reused: 4 });
    expect(calls).toEqual([]);
    expect(again.final.summary.id).toBe(first.final.summary.id);

    steps[3].params.splitXyz = true;
    await run(steps);
    expect(calls).toEqual(['cloneCloud', 'computeC2CDistance', 'computeScalarHistogram']);
    // Volume hands its cloud on unchanged: the distance after it stays valid.
    steps[2].params.gridStep = 1;
    await run(steps);
    expect(calls).toEqual(['computeVolume2d5', 'removeRaster']);
    // A setting without effect changes nothing.
    steps[0].params.radius = 9;
    expect(await run(steps)).toMatchObject({ ran: 0 });
    steps[0].params.k = 8;
    expect(await run(steps)).toMatchObject({ ran: 4 });
    // Switched off, then on again: both results are still there.
    steps[1].enabled = false;
    expect(await run(steps)).toMatchObject({ ran: 2, reused: 1 });
    steps[1].enabled = true;
    expect(await run(steps)).toMatchObject({ ran: 0, reused: 4 });
  });

  it('tells a right alignment from a wrong one, which the RMS error does not', async () => {
    // A room corner with boxes, scanned twice; the second start is turned by 90 degrees.
    const room = async (name: string, seed: number): Promise<CloudSummary> => {
      const rows: string[] = [];
      let r = seed;
      const rnd = () => (r = (r * 16807) % 2147483647) / 2147483647;
      for (let i = 0; i < 60_000; ++i) {
        const [u, v, k] = [rnd(), rnd(), rnd()];
        const x = 6 * u;
        const y = 4 * v;
        const box = (x > 1 && x < 2 && y > 1 && y < 3 ? 0.7 : 0) + (x > 4 && x < 4.6 && y < 1.5 ? 1.3 : 0);
        rows.push(k < 0.5 ? `${x} ${y} ${box}` : k < 0.75 ? `${x} 0 ${2.5 * v}` : `0 ${y} ${2.5 * u}`);
      }
      const file = path.join(dir, name);
      fs.writeFileSync(file, `${rows.join('\n')}\n`);
      return (await native.loadCloudAsync(file).promise).clouds[0];
    };
    const [a, b] = [await room('a.xyz', 7), await room('b.xyz', 991)];
    const align = async (shown: EntityTransformArg, over = {}) => {
      const kept = native.listClouds().length;
      let done: StepStatus | null = null;
      await run([makeStep('icp', { overlap: 30, ...over })], { input: asInput(b, shown), refCloud: asInput(a), onStep: (_s, st) => void (done = st) });
      expect(native.listClouds().length).toBeGreaterThan(kept);
      return (done as unknown as Extract<StepStatus, { state: 'done' }>).result;
    };
    const near = [1, 0, 0, 0.05, 0, 1, 0, -0.04, 0, 0, 1, 0.03, 0, 0, 0, 1];
    const turned = [0, -1, 0, 5, 1, 0, 0, 0.5, 0, 0, 1, 0.02, 0, 0, 0, 1];
    const right = await align(near);
    const wrong = await align(turned);
    expect(alignmentAdvice(right.fit!)).toBeNull();
    expect(wrong.text).toMatch(/^RMS error \d+\.\d+ mm over the best 30%/);
    expect(alignmentAdvice(wrong.fit!)!.text).toContain('probably wrong');
  });

  it('sees surfaces that miss the reference by more than the finest scale of its check', async () => {
    // A third of the cloud lies exactly on the reference, the rest floats 20 cm above it.
    const grid = async (name: string, z: (x: number) => number): Promise<CloudSummary> => {
      const rows: string[] = [];
      for (let i = 0; i < 600; ++i) for (let j = 0; j < 300; ++j) rows.push(`${i * 0.01} ${j * 0.01} ${z(i * 0.01) + 0.0005 * Math.sin(i * j)}`);
      const file = path.join(dir, name);
      fs.writeFileSync(file, `${rows.join('\n')}\n`);
      return (await native.loadCloudAsync(file).promise).clouds[0];
    };
    const a = await grid('flat.xyz', () => 0);
    const b = await grid('step.xyz', (x) => (x < 2 ? 0 : 0.2));
    let fit: AlignmentFit | undefined;
    await run([makeStep('icp', { overlap: 30 })], {
      input: asInput(b),
      refCloud: asInput(a),
      onStep: (_s, st) => void (st.state === 'done' && (fit = st.result.fit)),
    });
    expect(fit!.near).toBeGreaterThan(0.3);
    expect(fit!.onSurface).toBeLessThan(0.35);
  });

  it('an alignment stands when its check fails, but not when the job is stopped', async () => {
    const steps = [makeStep('icp', { sampleLimit: 5000 })];
    const broken = new Proxy(addon, { get: (t, k: keyof PipeEngine) => (k === 'computeCloudDna' ? () => Promise.reject(new Error('no')) : t[k]) });
    expect(await run(steps, { engine: () => broken })).toMatchObject({ ran: 1 });
    cache.clear();
    let stopped = false;
    const stop = new Proxy(addon, {
      get: (t, k: keyof PipeEngine) => (k === 'computeCloudDna' ? () => ((stopped = true), Promise.reject(new Error('[cancelled]'))) : t[k]),
    });
    const checkCancelled = () => {
      if (stopped) throw new Error('[cancelled] stopped');
    };
    await expect(run(steps, { engine: () => stop, checkCancelled })).rejects.toThrow('[cancelled]');
  });

  it('does not reuse results of an input or a reference that changed or moved', async () => {
    const steps = [makeStep('noise'), makeStep('c2c')];
    await run(steps);
    expect(await run(steps, { refCloud: asInput(ref, MOVED) })).toMatchObject({ ran: 1, reused: 1 });
    expect(await run(steps, { input: asInput(input, MOVED) })).toMatchObject({ ran: 2, reused: 0 });
    await native.evaluateSfExpressionAsync(ref.id, 'X', 'New');
    expect(await run(steps, { refCloud: asInput(head(ref.id)) })).toMatchObject({ ran: 1, reused: 1 });
    await native.evaluateSfExpressionAsync(input.id, 'X', 'New');
    expect(await run(steps, { input: asInput(head(input.id)) })).toMatchObject({ ran: 2, reused: 0 });
  });

  it('writes the file on every run, even when nothing else ran', async () => {
    const steps = [makeStep('noise'), makeStep('export')];
    await run(steps);
    fs.rmSync(path.join(dir, 'out.ply'));
    expect(await run(steps)).toMatchObject({ ran: 1, reused: 1 });
    expect(fs.existsSync(path.join(dir, 'out.ply'))).toBe(true);
  });

  it('stops at the step that fails, says why, and keeps the steps before it', async () => {
    const seen: string[] = [];
    const onStep = (s: PipeStep, st: StepStatus) => void seen.push(`${s.op}:${st.state}${st.state === 'failed' ? `:${st.error}` : ''}`);
    // The engine would silently filter by height instead.
    const steps = [makeStep('noise'), makeStep('scalarFilter', { field: 'Planarity' }), makeStep('normals')];
    await expect(run(steps, { onStep })).rejects.toThrow('This cloud has no field "Planarity". It has Z');
    expect(seen).toEqual(['noise:running', 'noise:done', expect.stringMatching(/scalarFilter:running/), expect.stringMatching(/scalarFilter:failed/)]);
    steps[1].params = { field: 'Z', min: 0, max: 1 };
    await expect(run(steps)).rejects.toThrow('No points are left');
    expect(calls).toEqual(['filterCloudByScalar']);
    steps[1].params = { field: 'Z', min: 0, max: 1e6 };
    expect(await run(steps)).toMatchObject({ ran: 2, reused: 1 });
    await expect(run([makeStep('icp')], { refCloud: null })).rejects.toThrow('reference cloud');
  });

  it('stops between two steps when it is cancelled', async () => {
    let cancelled = false;
    const steps = [makeStep('noise'), makeStep('normals'), makeStep('c2c')];
    const cancelledRun = run(steps, {
      checkCancelled: () => {
        if (cancelled) throw new Error('[cancelled] stopped');
      },
      onStep: (s, st) => {
        if (s.op === 'noise' && st.state === 'done') cancelled = true;
      },
    });
    await expect(cancelledRun).rejects.toThrow('[cancelled]');
    expect(calls).not.toContain('estimateNormals');
    expect(await run(steps)).toMatchObject({ ran: 2, reused: 1 });
  });
});

describe('8.1 kept results', () => {
  const released: number[] = [];
  let uninstall: () => void = () => {};
  let unregister: () => void = () => {};
  const flush = () => new Promise((r) => setTimeout(r, 0));
  const result = (id: number, bytes = 100) => ({
    cloud: { summary: { id, memoryBytes: bytes } as CloudSummary, field: null },
    extras: [],
    text: '',
    elapsedMs: 0,
  });

  beforeEach(() => {
    useSceneStore.getState().resetStore();
    useHistoryStore.getState().clear();
    released.length = 0;
    uninstall = installNativeResourceGc({
      removeCloud: (id) => (released.push(id), true),
      removeOctree: () => true,
      removeMesh: () => true,
      onEngineEvent: () => () => {},
    });
    cache = new PipelineCache(250);
    unregister = cache.register();
  });
  afterEach(() => {
    unregister();
    uninstall();
  });

  it('keeps results alive, and releases the oldest over the limit but none in use', async () => {
    for (const id of [1, 2, 3, 4]) cache.set(`k${id}`, result(id));
    await flush();
    expect(released).toEqual([]);
    cache.get('k1'); // used again: now the newest
    cache.trim(new Set([2]));
    await flush();
    expect(released.sort()).toEqual([3, 4]);
    expect(cache.get('k3')).toBeUndefined();
    expect(cache.get('k2')).toBeDefined();
    cache.clear();
    await flush();
    expect(released.sort()).toEqual([1, 2, 3, 4]);
  });

  it('drops results of another input', async () => {
    const a = inputKey({ cloudId: 1, version: 1, name: '', shown: null });
    const b = inputKey({ cloudId: 1, version: 12, name: '', shown: null });
    for (const [i, key] of [a, `${a}|x`, b, `${b}|x`].entries()) cache.set(key, result(i + 1));
    cache.keepOnly(a);
    await flush();
    expect(released.sort()).toEqual([3, 4]);
  });

  it('never releases or reuses clouds of an engine that is gone', async () => {
    cache.set('k', result(1));
    const started = cache.generation;
    cache.suspendSince(started); // the run failed first …
    expect(cache.get('k')).toBeUndefined();
    cache.clear();
    markNativeEntitiesStale(); // … then the notice came
    await flush();
    expect(released).toEqual([]);
    cache.suspendSince(started); // the other order: nothing to wait for
    cache.set('k', result(1)); // the new engine's cloud 1
    expect(cache.get('k')).toBeDefined();
    cache.clear();
    await flush();
    expect(released).toEqual([1]);
  });
});
