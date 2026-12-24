/**
 * BL-086: every operation on two or more entities uses the position the scene shows. A gizmo move
 * (entity transform, not baked) used to be ignored: the engine got only ids, so a merge put the
 * moved cloud back, and distances, ICP, target alignment and volumes used the unmoved points.
 *
 * Every engine check follows one rule: the operation on a cloud with an entity transform gives the
 * same answer as the operation on a cloud whose points were really moved there.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { loadNativeAddon } from '../src/native-host/loadAddon';
import { useSceneStore, multiplyMat4RowMajor, IDENTITY_MAT4 } from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useJobStore } from '@ui/stores/jobStore';
import { collectReachableNativeIds } from '@ui/stores/nativeResources';
import { commitCloudEdit, setRestoreCloudVersion, transformAfterBake } from '@ui/actions/cloudEdits';
import { runCompareAction } from '@ui/actions/compareActions';
import { mergeSelectedCloudsAction, moveCloudAction, moveMeshAction } from '@ui/actions/workspaceActions';
import type { CloudSummary, MeshSummary, OctreeMeta } from '@shared/ipc';

const native = loadNativeAddon();

/** 30° about Z, then a translation: what a gizmo drag leaves on the entity (row-major). */
const C = Math.cos(Math.PI / 6);
const S = Math.sin(Math.PI / 6);
const SHOWN = [C, -S, 0, 1.5, S, C, 0, -0.75, 0, 0, 1, 0.5, 0, 0, 0, 1];
const UTM_X = 456_700;

let dir = '';
const clouds: number[] = [];
const meshes: number[] = [];

async function cloudFromXyz(name: string, rows: string[]): Promise<CloudSummary> {
  const file = path.join(dir, name);
  fs.writeFileSync(file, rows.join('\n') + '\n');
  const res = await native.loadCloudAsync(file).promise;
  clouds.push(res.clouds[0].id);
  return res.clouds[0];
}

/** A bumpy L-shaped patch (no symmetry) at survey coordinates. */
function patchRows(dz = 0): string[] {
  const rows: string[] = [];
  for (let i = 0; i < 60; ++i) {
    for (let j = 0; j < 60; ++j) {
      if (i > 25 && j > 30) continue;
      const x = i * 0.1;
      const y = j * 0.1;
      const z = 0.5 * Math.sin(x) + 0.3 * Math.cos(1.7 * y) + dz;
      rows.push(`${(UTM_X + x).toFixed(4)} ${(5_428_900 + y).toFixed(4)} ${(300 + z).toFixed(4)}`);
    }
  }
  return rows;
}

/** The same cloud with SHOWN really in its points. */
async function bakedCopy(id: number): Promise<CloudSummary> {
  const copy = await native.cloneCloud(id);
  clouds.push(copy.id);
  return native.applyTransformToCloud(copy.id, [...IDENTITY_MAT4], true, SHOWN);
}

const bounds = (s: CloudSummary) => {
  const b = s.globalBounds;
  return [b.minX, b.minY, b.minZ, b.maxX, b.maxY, b.maxZ];
};
const expectClose = (a: number[], b: number[], tol: number) => a.forEach((v, i) => expect(Math.abs(v - b[i])).toBeLessThan(tol));

describe('BL-086: the engine works on the shown position', () => {
  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-bl086-'));
  });
  afterEach(() => {
    for (const id of clouds.splice(0)) native.removeCloud(id);
    for (const id of meshes.splice(0)) native.removeMesh(id);
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('merge keeps the moved cloud where it is shown', async () => {
    const a = await cloudFromXyz('a.xyz', patchRows());
    const b = await native.cloneCloud(a.id);
    clouds.push(b.id);
    const baked = await bakedCopy(a.id);
    const want = await native.mergeClouds([a.id, baked.id], 'want');
    const got = await native.mergeClouds([a.id, b.id], 'got', [null, SHOWN]);
    const ignored = await native.mergeClouds([a.id, b.id], 'ignored');
    clouds.push(want.id, got.id, ignored.id);
    expectClose(bounds(got), bounds(want), 1e-3);
    expect(Math.abs(bounds(ignored)[3] - bounds(want)[3])).toBeGreaterThan(0.5);
  });

  it('C2C and M3C2 measure between the shown positions, on either side', async () => {
    const a = await cloudFromXyz('a.xyz', patchRows());
    const b = await cloudFromXyz('b.xyz', patchRows(0.2));
    const baked = await bakedCopy(b.id);
    const c2c = { localModel: 'none' as const, splitXyz: true };
    const want = await native.computeC2CDistanceAsync(a.id, baked.id, c2c);
    const got = await native.computeC2CDistanceAsync(a.id, b.id, c2c, null, SHOWN);
    expect(got.mean).toBeCloseTo(want.mean, 3);
    expect(got.maxVal).toBeCloseTo(want.maxVal, 3);
    expect(got.maxVal).toBeGreaterThan(1);
    // Only the fields were written: the compared cloud's own points did not move.
    expectClose(bounds(got.cloud), bounds(b), 1e-6);
    expect(got.cloud.scalarFieldNames).toEqual(expect.arrayContaining(['C2C_Distance', 'C2C_dX']));

    const refWant = await native.computeC2CDistanceAsync(baked.id, a.id, c2c);
    const refGot = await native.computeC2CDistanceAsync(b.id, a.id, c2c, SHOWN, null);
    expect(refGot.mean).toBeCloseTo(refWant.mean, 3);

    const m3 = { normalScale: 0.6, projScale: 0.6, maxDepth: 3 };
    for (const [w, g] of [
      [await native.computeM3C2DistanceAsync(a.id, baked.id, m3), await native.computeM3C2DistanceAsync(a.id, b.id, m3, null, SHOWN)],
      [await native.computeM3C2DistanceAsync(baked.id, a.id, m3), await native.computeM3C2DistanceAsync(b.id, a.id, m3, SHOWN, null)],
    ]) {
      expect(g.mean).toBeCloseTo(w.mean, 2);
      expect(Math.abs(g.validCount - w.validCount)).toBeLessThan(w.validCount * 0.01);
    }
  });

  it('C2M follows a moved mesh and a moved cloud', async () => {
    const mesh = await native.createDemoMesh('icosphere', 5, 3, 'ball');
    meshes.push(mesh.id);
    const pts = (await native.samplePointsOnMeshAsync(mesh.id, 4000, 11)).cloud;
    clouds.push(pts.id);
    const signed = { signedDistance: true };
    const rms = async (m: number[] | null, c: number[] | null) => (await native.computeC2MDistanceAsync(mesh.id, pts.id, signed, m, c)).rms;
    expect(await rms(null, null)).toBeLessThan(1e-3);
    expect(await rms(SHOWN, SHOWN)).toBeLessThan(1e-3); // moved together: still on the surface
    expect(await rms(SHOWN, null)).toBeGreaterThan(0.5);
    expect(await rms(null, SHOWN)).toBeGreaterThan(0.5);
    // The registry mesh itself was not moved.
    expect(await rms(null, null)).toBeLessThan(1e-3);
  });

  it('ICP starts from the shown position and leaves the points on the reference', async () => {
    const ref = await cloudFromXyz('ref.xyz', patchRows());
    // `far` lies 40 m away in its own data; only its entity transform puts it near the reference.
    const far = await native.applyTransformToCloud(
      (await native.cloneCloud(ref.id)).id,
      [1, 0, 0, 40, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      true
    );
    clouds.push(far.id);
    const shown = [1, 0, 0, -39.95, 0, 1, 0, 0.04, 0, 0, 1, 0.03, 0, 0, 0, 1];
    const icp = await native.runIcpAsync(ref.id, far.id, { mode: 'pointToPlane', maxIterations: 60, sampleLimit: 5000 }, true, null, shown);
    expect(icp.finalRms).toBeLessThan(0.01);
    expectClose(bounds(icp.cloud!), bounds(ref), 0.02);
  });

  it('TargetID alignment solves on the shown targets and moves the shown scan', async () => {
    const rows = [
      ['T1', 0, 0, 0],
      ['T2', 8, 0, 1],
      ['T3', 0, 6, 2],
      ['T4', 7, 5, 0.5],
    ] as const;
    const write = async (name: string) => {
      const file = path.join(dir, name);
      fs.writeFileSync(file, 'TargetID,X,Y,Z\n' + rows.map((r) => r.join(',')).join('\n') + '\n');
      const res = await native.loadCloudAsync(file).promise;
      clouds.push(res.clouds[0].id);
      return res.clouds[0];
    };
    const ref = await write('ref.csv');
    const ali = await write('ali.csv');
    const scan = await write('scan.csv');
    // Same data: ignoring the transform finds "already aligned" and moves nothing.
    const res = await native.alignByTargetLabelsAsync(ref.id, ali.id, scan.id, {}, null, SHOWN, SHOWN);
    expect(res.rms).toBeLessThan(1e-5);
    expectClose(multiplyMat4RowMajor(res.transform, SHOWN), [...IDENTITY_MAT4], 1e-5);
    expectClose(bounds(res.updatedScan!), bounds(ref), 1e-4);
  });

  it('2.5D volume is measured between the shown surfaces', async () => {
    const ground = await cloudFromXyz('g.xyz', patchRows());
    const ceil = await native.cloneCloud(ground.id);
    clouds.push(ceil.id);
    const up = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 2, 0, 0, 0, 1];
    const run = async (g: number[] | null, c: number[] | null) => {
      const v = await native.computeVolume2d5Async(ground.id, ceil.id, { gridStep: 0.2, emptyFill: 'leaveEmpty' }, g, c);
      native.removeRaster(v.rasterId);
      if (v.diffCloud) clouds.push(v.diffCloud.id);
      if (v.diffMesh) meshes.push(v.diffMesh.id);
      return v;
    };
    const flat = await run(null, null);
    expect(Math.abs(flat.netVolume)).toBeLessThan(1e-3);
    const raised = await run(null, up);
    expect(raised.netVolume / raised.matchedArea).toBeCloseTo(2, 3);
    const lowered = await run(up, null);
    expect(lowered.netVolume / lowered.matchedArea).toBeCloseTo(-2, 3);
  });

  it('refuses a malformed transform instead of computing on the wrong position', async () => {
    const a = await cloudFromXyz('a.xyz', patchRows());
    expect(() => native.computeC2CDistanceAsync(a.id, a.id, {}, null, [1, 2, 3])).toThrow(/entity transform/);
    expect(() => native.mergeClouds([a.id, a.id], 'm', [null, new Array(16).fill(NaN)])).toThrow(/entity transform/);
  });
});

describe('BL-086: the interface passes the shown position on', () => {
  const box = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };
  const meta = (octreeId: number) =>
    ({ octreeId, name: 'o', totalPoints: 10, localBounds: box, scalarMin: 0, scalarMax: 1, globalShift: [100, 200, 0], nodes: [] }) as unknown as OctreeMeta;
  const summary = (id: number, version = 1) =>
    ({ id, name: `c${id}`, pointCount: 10, version, hasLabels: false, scalarFieldNames: [], globalShift: [100, 200, 0], localBounds: box }) as unknown as CloudSummary;
  const scene = () => useSceneStore.getState();
  const calls: Record<string, unknown[]> = {};
  let still = '';
  let moved = '';
  let mesh = '';

  beforeEach(() => {
    scene().resetStore();
    useHistoryStore.getState().clear();
    useJobStore.setState({ jobs: [] });
    for (const k of Object.keys(calls)) delete calls[k];
    let version = 1;
    const stats = (id: number) => ({ cloud: summary(id, ++version), primaryScalarField: 'd', scalarFieldsAdded: [], elapsedMs: 1, mean: 0, stdDev: 0, minVal: 0, maxVal: 0, rms: 0, validCount: 1 });
    const results: Record<string, (args: unknown[]) => unknown> = {
      buildOctree: (a) => ({ meta: meta(100 + (a[0] as number)), elapsedMs: 1 }),
      mergeClouds: () => summary(9),
      computeC2CDistance: (a) => stats(a[1] as number),
      computeC2MDistance: (a) => stats(a[1] as number),
      computeM3C2Distance: (a) => stats(a[0] as number),
      moveMesh: (a) => ({ ...scene().entities[mesh].meshSummary!, id: (a[0] as number) + 30 }),
      applyTransformToCloud: (a) => summary(a[0] as number, ++version),
    };
    vi.stubGlobal('window', {
      cnori: new Proxy({}, {
        get: (_t, k: string) =>
          k === 'bindNextCall' ? () => {} : async (...args: unknown[]) => ((calls[k] = args), results[k](args)),
      }),
    });
    setRestoreCloudVersion(async (id, v) => summary(id, v));
    still = scene().addPointCloudEntity({ name: 'still', cloudId: 1, octreeMeta: meta(1), cloudSummary: summary(1), recordUndo: false });
    moved = scene().addPointCloudEntity({ name: 'moved', cloudId: 2, octreeMeta: meta(2), cloudSummary: summary(2), transform: SHOWN, recordUndo: false });
    mesh = scene().addMeshEntity({ name: 'mesh', meshSummary: { id: 3, name: 'mesh', globalShift: [0, 0, 0], localBounds: box, globalBounds: box } as unknown as MeshSummary, transform: SHOWN, recordUndo: false });
  });
  afterEach(() => {
    setRestoreCloudVersion(null);
    vi.unstubAllGlobals();
    scene().resetStore();
  });

  it('merge, C2C, C2M and M3C2 send each entity transform next to its id', async () => {
    useSceneStore.setState({ selectedIds: [still, moved] });
    await mergeSelectedCloudsAction();
    expect(calls.mergeClouds[2]).toEqual([null, SHOWN]);
    await runCompareAction({ mode: 'c2c', refEntityId: still, compareEntityId: moved, params: {} });
    expect(calls.computeC2CDistance.slice(3)).toEqual([null, SHOWN]);
    await runCompareAction({ mode: 'c2m', meshEntityId: mesh, compareEntityId: still, params: {} });
    expect(calls.computeC2MDistance.slice(3)).toEqual([SHOWN, null]);
    await runCompareAction({ mode: 'm3c2', cloud1EntityId: moved, cloud2EntityId: still, params: {} });
    expect(calls.computeM3C2Distance.slice(3)).toEqual([SHOWN, null]);
    // A distance does not move the compared cloud: its transform stays.
    expect(scene().entities[moved].transform).toEqual(SHOWN);
  });

  it('a move bakes the shown position: the entity goes to identity, and undo / redo bring both back', async () => {
    const T = [1, 0, 0, 7, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    await moveCloudAction(scene().entities[moved], T, 'Align moved');
    expect(calls.applyTransformToCloud).toEqual([2, T, true, SHOWN]);
    expect(scene().entities[moved].transform).toEqual([...IDENTITY_MAT4]);
    useHistoryStore.getState().undo();
    expect(scene().entities[moved].transform).toEqual(SHOWN);
    expect(scene().entities[moved].cloudSummary?.version).toBe(1);
    useHistoryStore.getState().redo();
    expect(scene().entities[moved].transform).toEqual([...IDENTITY_MAT4]);
  });

  it('BL-124: baking a move into a mesh is one exact undo step, from where the mesh is shown', async () => {
    const T = [1, 0, 0, 30, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const old = scene().entities[mesh].meshSummary!;
    await moveMeshAction(scene().entities[mesh], T, 'Bake mesh');
    expect(calls.moveMesh).toEqual([3, T, SHOWN]);
    expect(scene().entities[mesh].meshId).toBe(33);
    expect(scene().entities[mesh].transform).toEqual([...IDENTITY_MAT4]);
    expect(collectReachableNativeIds().meshes).toEqual(new Set([3, 33])); // the old mesh lives on for undo
    useHistoryStore.getState().undo();
    expect(scene().entities[mesh].meshSummary).toBe(old);
    expect(scene().entities[mesh].transform).toEqual(SHOWN);
    useHistoryStore.getState().redo();
    expect(scene().entities[mesh].meshId).toBe(33);
    expect(scene().entities[mesh].transform).toEqual([...IDENTITY_MAT4]);
  });

  it('BL-124: two bakes of one mesh at once: the second says so instead of losing the first', async () => {
    const T = [1, 0, 0, 30, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const ent = scene().entities[mesh];
    const done = await Promise.allSettled([moveMeshAction(ent, T, 'a'), moveMeshAction(ent, T, 'b')]);
    expect(done.map((d) => d.status)).toEqual(['fulfilled', 'rejected']);
    expect(useHistoryStore.getState().undoStack).toHaveLength(1);
  });

  it('an undo the engine refuses keeps the transform that belongs to the points it still holds', async () => {
    commitCloudEdit(moved, 'ICP', { cloudSummary: summary(2, 5), bakedTransform: SHOWN });
    setRestoreCloudVersion(async () => {
      throw new Error('evicted');
    });
    useHistoryStore.getState().undo();
    await new Promise((r) => setTimeout(r, 0));
    expect(scene().entities[moved].cloudSummary?.version).toBe(5);
    expect(scene().entities[moved].transform).toEqual([...IDENTITY_MAT4]);
  });

  it('a move made while the edit ran is kept, also when the global shift changed', () => {
    const later = [0, -1, 0, 3, 1, 0, 0, 4, 0, 0, 1, 0, 0, 0, 0, 1];
    const s0 = [100, 200, 0] as const;
    const s1 = [5000, 200, 0] as const;
    const left = transformAfterBake(multiplyMat4RowMajor(later, SHOWN), SHOWN, s0, s1);
    // A point whose baked absolute position is p must be shown at later(p) (later acts on local s0).
    const at = (m: readonly number[], p: number[]) => [0, 1, 2].map((r) => m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3]);
    const p = [5010, 230, 4];
    const want = at(later, p.map((v, i) => v - s0[i])).map((v, i) => v + s0[i]);
    const got = at(left, p.map((v, i) => v - s1[i])).map((v, i) => v + s1[i]);
    expectClose(got, want, 1e-6);
  });

  it('ICP, target alignment and volume are wired the same way (panels)', () => {
    const src = (f: string) => fs.readFileSync(path.join(process.cwd(), 'src/ui/components', f), 'utf8');
    const panel = src('RegistrationComparePanel.tsx');
    expect(panel).not.toMatch(/runIcp\(/); // ICP goes through runIcpAction (tests/describe_ux_8_2)
    expect(panel).toMatch(/shownTransform\(refEnt\),\s*shownTransform\(aliEnt\),\s*scanEnt \? shownTransform\(scanEnt\) : null/);
    expect(panel).not.toMatch(/applyTransformToCloud/); // moves go through moveCloudAction
    expect(src('GeoReconPanel.tsx')).toMatch(/groundEnt \? shownTransform\(groundEnt\) : null,\s*shownTransform\(ceilEnt\)/);
    expect(src('TransformModal.tsx')).not.toMatch(/applyTransformTo(Cloud|Mesh)/);
  });
});
