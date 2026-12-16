/**
 * BL-074: entities with different global shifts line up in the viewport. Each entity is drawn with
 * `T(shift − sceneOrigin) · transform`, where `sceneOrigin` is a sticky double-precision origin kept
 * by the scene store. Picking, profiles, clipping, segmentation, slicing and the gizmo use the same
 * display matrix; pick and profile get the origin so they still report absolute coordinates.
 */
import { beforeEach, describe, expect, it } from 'vitest';
import {
  displayOffset,
  displayTransform,
  entityDeltaFromDisplay,
  reconcileSceneOrigin,
  translateRowMajor,
} from '../src/engine/scene/sceneFrame';
import { buildAxisAngleMatrixAroundPivot } from '../src/engine/tools/interactiveMath';
import {
  buildTrsMatrix4,
  displayTransformOf,
  multiplyMat4RowMajor,
  polylineLayersOf,
  useSceneStore,
  type SceneEntity,
  type VectorLayerData,
} from '../src/ui/stores/sceneStore';
import { useHistoryStore } from '../src/ui/stores/historyStore';
import { loadNativeAddon } from '../src/native-host/loadAddon';
import type { CloudSummary, MeshSummary, OctreeMeta } from '../src/shared/ipc';

type V3 = [number, number, number];

function apply(m: readonly number[], p: V3): V3 {
  return [
    m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
    m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
    m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
  ];
}

function expectVecClose(a: readonly number[], b: readonly number[], digits = 9): void {
  expect(a.length).toBe(b.length);
  for (let i = 0; i < a.length; ++i) expect(a[i]).toBeCloseTo(b[i], digits);
}

function cloudMeta(octreeId: number, shift: V3): OctreeMeta {
  return {
    octreeId,
    localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 10, maxY: 10, maxZ: 2, valid: true },
    globalShift: shift,
    hasRgb: false,
    scalarMin: 0,
    scalarMax: 1,
  } as unknown as OctreeMeta;
}

function addCloud(name: string, octreeId: number, shift: V3): string {
  return useSceneStore.getState().addPointCloudEntity({
    name,
    cloudId: octreeId,
    octreeMeta: cloudMeta(octreeId, shift),
    cloudSummary: { id: octreeId, globalShift: shift } as unknown as CloudSummary,
  });
}

function vectorData(shift: V3): VectorLayerData {
  return {
    sourcePath: 'c.dxf',
    crsWkt: '',
    polylineCount: 1,
    vertexCount: 2,
    globalShift: shift,
    layers: ['0'],
    geometry: {
      vertices: new Float32Array(20),
      lineIndices: new Uint32Array([0, 1]),
      localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true },
    },
  };
}

const entity = (id: string): SceneEntity => useSceneStore.getState().entities[id];
const origin = () => useSceneStore.getState().sceneOrigin;

describe('BL-074: scene frame math', () => {
  it('places an entity at T(shift − origin) · transform, subtracting in double', () => {
    const shift: V3 = [512_345.125, 5_401_234.5, 87.25];
    const org: V3 = [512_000, 5_401_000, 80];
    expect(displayOffset(shift, org)).toEqual([345.125, 234.5, 7.25]);
    expect(displayOffset(shift, null)).toEqual([0, 0, 0]);

    const m = buildTrsMatrix4(3, -2, 1, 0, 0, 30);
    const d = displayTransform(m, shift, org);
    const local: V3 = [1.5, -4, 2];
    // scene = transform · local + shift − origin
    const abs = apply(m, local).map((v, i) => v + shift[i]);
    expectVecClose(apply(d, local), abs.map((v, i) => v - org[i]), 6);
    // The linear part is the entity's own; only the translation moves.
    for (const k of [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 15]) expect(d[k] === m[k]).toBe(true); // -0 == 0
    // Same shift as the origin: the stored matrix, untouched.
    expect(displayTransform(m, org, org)).toEqual(m);
  });

  it('turns a scene-frame gizmo delta into the stored matrix: T(t)·(E·M) = Δ·T(t)·M', () => {
    const t: V3 = [345.125, -234.5, 7.25];
    const m = buildTrsMatrix4(3, -2, 1, 10, 0, 30);
    const pivot: V3 = [350, -230, 8];
    for (const delta of [
      buildAxisAngleMatrixAroundPivot([0, 0, 1], 0.7, pivot),
      buildAxisAngleMatrixAroundPivot([0.6, 0, 0.8], -1.1, pivot),
      [2, 0, 0, -pivot[0], 0, 0.5, 0, pivot[1] * 0.5, 0, 0, 1.25, -pivot[2] * 0.25, 0, 0, 0, 1],
      [1, 0, 0, 4, 0, 1, 0, -3, 0, 0, 1, 2, 0, 0, 0, 1],
    ]) {
      const stored = multiplyMat4RowMajor(entityDeltaFromDisplay(delta, t), m);
      const want = multiplyMat4RowMajor(delta, translateRowMajor(m, t));
      expectVecClose(translateRowMajor(stored, t), want, 6);
    }
    // A rotation about the drawn pivot leaves the pivot where it is drawn.
    const delta = buildAxisAngleMatrixAroundPivot([0, 0, 1], 0.9, pivot);
    const stored = multiplyMat4RowMajor(entityDeltaFromDisplay(delta, t), m);
    const p: V3 = [0.25, 1.5, -0.5];
    const before = apply(translateRowMajor(m, t), p);
    const rotated = apply(delta, before);
    expectVecClose(apply(translateRowMajor(stored, t), p), rotated, 6);
  });

  it('keeps the origin while any shifted entity remains, clears it when none does', () => {
    expect(reconcileSceneOrigin(null, false, undefined)).toBeNull();
    expect(reconcileSceneOrigin([1, 2, 3], false, [4, 5, 6])).toBeNull();
    const prev: V3 = [1, 2, 3];
    expect(reconcileSceneOrigin(prev, true, [4, 5, 6])).toBe(prev);
    expect(reconcileSceneOrigin(null, true, [4, 5, 6])).toEqual([4, 5, 6]);
  });
});

describe('BL-074: scene origin in the store', () => {
  beforeEach(() => {
    useSceneStore.getState().resetStore();
    useHistoryStore.getState().clear();
  });

  it('draws the same absolute point of two clouds with different shifts at the same place', () => {
    const sA: V3 = [500_000, 4_500_000, 120];
    const sB: V3 = [500_250.5, 4_499_875.25, 95]; // another scan of the same site
    const a = addCloud('A', 1, sA);
    expect(origin()).toEqual(sA);
    const b = addCloud('B', 2, sB);
    expect(origin()).toEqual(sA); // the first entity's shift stays the origin

    // Absolute point P = (500 260.5, 4 499 880.25, 100): local in A and in B.
    const P: V3 = [500_260.5, 4_499_880.25, 100];
    const inA = P.map((v, i) => v - sA[i]) as V3;
    const inB = P.map((v, i) => v - sB[i]) as V3;
    const pa = apply(displayTransformOf(entity(a), origin()), inA);
    const pb = apply(displayTransformOf(entity(b), origin()), inB);
    expectVecClose(pa, pb, 9);
    expectVecClose(pa, P.map((v, i) => v - sA[i]), 9);
    // Before BL-074 each was drawn in its own frame: they would be (shift difference) apart.
    expect(Math.hypot(...inA.map((v, i) => v - inB[i]))).toBeGreaterThan(100);

    // A mesh and a polyline set with their own shifts line up too.
    const sM: V3 = [499_990, 4_500_010, 100];
    const mid = useSceneStore.getState().addMeshEntity({
      name: 'm',
      meshSummary: { id: 7, name: 'm', globalShift: sM, localBounds: cloudMeta(0, sM).localBounds } as unknown as MeshSummary,
    });
    expectVecClose(apply(displayTransformOf(entity(mid), origin()), P.map((v, i) => v - sM[i]) as V3), pa, 9);
    const sL: V3 = [500_100, 4_499_900, 0];
    useSceneStore.getState().addPolylineEntity({ name: 'l.dxf', vectorData: vectorData(sL) });
    const layer = polylineLayersOf(useSceneStore.getState().entities, origin())[0];
    expectVecClose(apply(layer.transform, P.map((v, i) => v - sL[i]) as V3), pa, 9);
  });

  it('a gizmo-style transform moves the entity in the scene frame, not its own', () => {
    const a = addCloud('A', 1, [500_000, 4_500_000, 120]);
    const b = addCloud('B', 2, [500_250, 4_499_875, 95]);
    void a;
    const t = displayOffset(entity(b).octreeMeta!.globalShift, origin());
    const pivot = apply(displayTransformOf(entity(b), origin()), [5, 5, 1]);
    const delta = buildAxisAngleMatrixAroundPivot([0, 0, 1], Math.PI / 2, pivot);
    const next = multiplyMat4RowMajor(entityDeltaFromDisplay(delta, t), entity(b).transform);
    useSceneStore.getState().setEntityTransformRaw(b, next);
    // The pivot (the cloud's centre) stays where it was drawn.
    expectVecClose(apply(displayTransformOf(entity(b), origin()), [5, 5, 1]), pivot, 6);
  });

  it('keeps the origin when the first cloud is deleted, and clears it with the last entity', () => {
    const sA: V3 = [500_000, 4_500_000, 120];
    const sB: V3 = [500_250, 4_499_875, 95];
    const a = addCloud('A', 1, sA);
    const b = addCloud('B', 2, sB);
    const drawnB = displayTransformOf(entity(b), origin());

    useSceneStore.getState().removeEntities([a]);
    expect(origin()).toEqual(sA); // B does not jump on screen
    expect(displayTransformOf(entity(b), origin())).toEqual(drawnB);
    useHistoryStore.getState().undo(); // A comes back where it was
    expect(entity(a)).toBeDefined();
    expect(origin()).toEqual(sA);

    useSceneStore.getState().removeEntities([a, b]);
    expect(origin()).toBeNull();
    // Undo of a delete of everything: the first restored entity's shift is the origin again.
    useHistoryStore.getState().undo();
    expect(origin()).toEqual(sA);

    useSceneStore.getState().resetStore();
    expect(origin()).toBeNull();
    // A group alone has no shift; the origin waits for an entity with one.
    useSceneStore.getState().createGroup('G', []);
    expect(origin()).toBeNull();
    addCloud('B', 2, sB);
    expect(origin()).toEqual(sB);
  });
});

describe('BL-074: native pick and profile in the scene frame', { timeout: 60_000 }, () => {
  it('report the same absolute point whatever the scene origin is', async () => {
    const native = loadNativeAddon();
    const syn = await native.generateSyntheticCloudAsync({ pointCount: 60_000, seed: 74, includeRgb: true }).promise;
    const cid = syn.cloud.id;
    const oct = await native.buildOctreeAsync(cid).promise;
    const oid = oct.meta.octreeId;
    try {
      const shift = oct.meta.globalShift;
      const b = oct.meta.localBounds;
      const cx = 0.5 * (b.minX + b.maxX);
      const cy = 0.5 * (b.minY + b.maxY);
      const cz = 0.5 * (b.minZ + b.maxZ);

      const results = [];
      for (const off of [
        [0, 0, 0],
        [123.5, -77.25, 5],
        [-2_000, 1_500, -40],
      ] as V3[]) {
        // Another entity's shift is the origin; this cloud is drawn at T(shift − origin).
        const org: V3 = [shift[0] - off[0], shift[1] - off[1], shift[2] - off[2]];
        const model = displayTransform([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], shift, org);
        const hit = await native.pickPointOctree(oid, cid, {
          rayOrigin: [cx + off[0], cy + off[1], b.maxZ + 25 + off[2]],
          rayDir: [0, 0, -1],
          coneTanHalfAngle: 0.15,
          modelMatrix: model,
          worldOrigin: org,
        });
        expect(hit.hit).toBe(true);
        // world is the scene frame: local + offset.
        expectVecClose(hit.worldXyz, hit.localXyz.map((v, i) => v + off[i]), 4);
        const prof = await native.sampleElevationProfile(
          oid,
          [
            [b.minX + off[0], cy + off[1], cz + off[2]],
            [b.maxX + off[0], cy + off[1], cz + off[2]],
          ],
          2.5,
          32,
          model,
          org
        );
        expect(prof.ok).toBe(true);
        expect(prof.globalZShift).toBe(org[2]);
        results.push({ hit, absMinZ: prof.minZ + prof.globalZShift, absMaxZ: prof.maxZ + prof.globalZShift });
      }
      for (const r of results.slice(1)) {
        expect(r.hit.localXyz).toEqual(results[0].hit.localXyz);
        expectVecClose(r.hit.globalXyz, results[0].hit.globalXyz, 6);
        expect(r.absMinZ).toBeCloseTo(results[0].absMinZ, 4);
        expect(r.absMaxZ).toBeCloseTo(results[0].absMaxZ, 4);
      }
      // And absolute = local + the cloud's shift, as before BL-074.
      expectVecClose(results[0].hit.globalXyz, results[0].hit.localXyz.map((v, i) => v + shift[i]), 4);
    } finally {
      native.removeOctree(oid);
      native.removeCloud(cid);
    }
  });
});
