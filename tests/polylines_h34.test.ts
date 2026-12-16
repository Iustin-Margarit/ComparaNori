/**
 * H-34: DXF / SHP polylines are shown in 3D. The engine packs them as GPU line geometry (local
 * float32 + double shift, line list); a `polylines` scene entity holds it; the viewport draws it
 * in the depth-tested mesh line pass in each vertex's colour.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { loadNativeAddon, type NativeAddonModule } from '../src/native-host/loadAddon';
import { meshPasses, triangleEdgeLines } from '../src/engine/meshLines';
import {
  polylineLayersOf,
  preferredSceneShift,
  useSceneStore,
  type VectorLayerData,
} from '../src/ui/stores/sceneStore';
import { useHistoryStore } from '../src/ui/stores/historyStore';
import type { CloudSummary, MeshSummary, OctreeMeta, VectorLoadResult } from '../src/shared/ipc';

describe('H-34: line pass helpers', () => {
  it('builds triangle edges and decides which passes draw', () => {
    expect(Array.from(triangleEdgeLines(new Uint32Array([0, 1, 2, 2, 3, 0])))).toEqual([
      0, 1, 1, 2, 2, 0, 2, 3, 3, 0, 0, 2,
    ]);
    // A mesh: triangles always, lines with wireframe.
    expect(meshPasses({ indexCount: 6, lineIndexCount: 12, wireframe: false })).toEqual({ solid: true, lines: false });
    expect(meshPasses({ indexCount: 6, lineIndexCount: 12, wireframe: true })).toEqual({ solid: true, lines: true });
    // A polyline set: no triangles, its lines in vertex colour (the old code skipped it entirely).
    expect(meshPasses({ indexCount: 0, lineIndexCount: 8, wireframe: false, lineColor: 'vertex' })).toEqual({
      solid: false,
      lines: true,
    });
    expect(meshPasses({ indexCount: 0, lineIndexCount: 0, wireframe: false, lineColor: 'vertex' })).toEqual({
      solid: false,
      lines: false,
    });
  });
});

function vectorData(shift: [number, number, number]): VectorLayerData {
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

describe('H-34: polyline scene entities', () => {
  beforeEach(() => useSceneStore.getState().resetStore());

  it('adds an undoable polylines entity whose layer follows visibility and keeps its geometry object', () => {
    const store = useSceneStore.getState();
    const data = vectorData([0, 0, 0]);
    const id = store.addPolylineEntity({ name: 'contours.dxf', vectorData: data });
    let layers = polylineLayersOf(useSceneStore.getState().entities);
    expect(layers).toHaveLength(1);
    expect(layers[0].entityId).toBe(id);
    expect(layers[0].geometry).toBe(data.geometry); // same object: no re-upload
    expect(layers[0].visible).toBe(true);

    const group = store.createGroup('G', [id]);
    useSceneStore.getState().toggleVisibility(group);
    expect(polylineLayersOf(useSceneStore.getState().entities)[0].visible).toBe(false);

    const history = useHistoryStore.getState();
    history.undo(); // visibility
    history.undo(); // group
    history.undo(); // add
    expect(polylineLayersOf(useSceneStore.getState().entities)).toHaveLength(0);
    useHistoryStore.getState().redo();
    layers = polylineLayersOf(useSceneStore.getState().entities);
    expect(layers).toHaveLength(1);
    expect(layers[0].geometry).toBe(data.geometry);
  });

  it('prefers the first point cloud shift, then a polyline set shift', () => {
    const store = useSceneStore.getState();
    expect(preferredSceneShift({}, [])).toBeUndefined();
    store.addPolylineEntity({ name: 'a.dxf', vectorData: vectorData([1, 2, 3]) });
    let s = useSceneStore.getState();
    expect(preferredSceneShift(s.entities, s.rootOrder)).toEqual([1, 2, 3]);
    // Gemini F-03: a georeferenced mesh comes before a polyline set.
    const mesh = {
      id: 4,
      name: 'm',
      globalShift: [500000, 5400000, 100],
      localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true },
    } as unknown as MeshSummary;
    store.addMeshEntity({ name: 'm', meshSummary: mesh });
    s = useSceneStore.getState();
    expect(preferredSceneShift(s.entities, s.rootOrder)).toEqual([500000, 5400000, 100]);
    const meta = { octreeId: 9, localBounds: { valid: true }, globalShift: [512000, 5412000, 0] } as unknown as OctreeMeta;
    store.addPointCloudEntity({ name: 'cloud', cloudId: 9, octreeMeta: meta, cloudSummary: { id: 9 } as CloudSummary });
    s = useSceneStore.getState();
    expect(preferredSceneShift(s.entities, s.rootOrder)).toEqual([512000, 5412000, 0]);
  });
});

describe('H-34: engine packs DXF / SHP contours for the GPU', { timeout: 60_000 }, () => {
  let native: NativeAddonModule;
  let dir: string;
  let cloud: CloudSummary;
  let rasterId: number;
  let dxf: string;
  let shp: string;

  beforeAll(async () => {
    native = loadNativeAddon();
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-h34-'));
    cloud = (await native.generateSyntheticCloudAsync({ pointCount: 20_000, seed: 3 }).promise).cloud;
    const rast = await native.rasterizeCloudAsync(cloud.id, { gridStep: 1.0, emptyFill: 'linear', generateCloud: false });
    rasterId = rast.rasterId;
    dxf = path.join(dir, 'c.dxf');
    shp = path.join(dir, 'c.shp');
    expect((await native.exportContoursAsync(rasterId, 2.0, dxf)).contourCount).toBeGreaterThan(0);
    expect((await native.exportContoursAsync(rasterId, 2.0, shp)).contourCount).toBeGreaterThan(0);
  });
  afterAll(() => {
    native.removeRaster(rasterId);
    native.removeCloud(cloud.id);
    fs.rmSync(dir, { recursive: true, force: true });
  });

  function checkGeometry(v: VectorLoadResult): void {
    expect(v.vertices).toBeInstanceOf(Float32Array);
    expect(v.lineIndices).toBeInstanceOf(Uint32Array);
    expect(v.vertices.length).toBe(v.vertexCount * 10);
    expect(v.vertexCount).toBeGreaterThan(v.polylineCount);
    expect(v.lineIndices.length % 2).toBe(0);
    expect(v.lineIndices.length).toBeGreaterThan(0);
    let maxIdx = 0;
    for (const i of v.lineIndices) maxIdx = Math.max(maxIdx, i);
    expect(maxIdx).toBeLessThan(v.vertexCount);
  }

  for (const kind of ['dxf', 'shp'] as const) {
    it(`${kind}: lines up with the cloud it came from, at round absolute contour heights`, async () => {
      const file = kind === 'dxf' ? dxf : shp;
      const v = await native.loadVectorPolylinesAsync(file, { globalShift: cloud.globalShift });
      checkGeometry(v);
      expect(v.globalShift).toEqual(cloud.globalShift);
      const b = cloud.localBounds;
      let worstLevel = 0;
      for (let k = 0; k < v.vertexCount; ++k) {
        const x = v.vertices[k * 10];
        const y = v.vertices[k * 10 + 1];
        const zAbs = v.vertices[k * 10 + 2] + v.globalShift[2];
        expect(x).toBeGreaterThanOrEqual(b.minX - 1.5);
        expect(x).toBeLessThanOrEqual(b.maxX + 1.5);
        expect(y).toBeGreaterThanOrEqual(b.minY - 1.5);
        expect(y).toBeLessThanOrEqual(b.maxY + 1.5);
        worstLevel = Math.max(worstLevel, Math.abs(zAbs / 2 - Math.round(zAbs / 2)) * 2);
      }
      expect(worstLevel).toBeLessThan(1e-3);
    });
  }

  it('auto-shifts without a preference, and ignores a preference far from the data', async () => {
    const auto = await native.loadVectorPolylinesAsync(dxf);
    const far = await native.loadVectorPolylinesAsync(dxf, { globalShift: [9e6, 9e6, 0] });
    for (const v of [auto, far]) {
      checkGeometry(v);
      for (const s of v.globalShift) expect(s % 100).toBe(0);
      expect(Math.abs(v.localBounds.minX)).toBeLessThan(1e4);
      expect(Math.abs(v.localBounds.maxY)).toBeLessThan(1e4);
    }
    expect(far.globalShift).toEqual(auto.globalShift);
  });

  it('rejects a malformed shift before starting', () => {
    expect(() => native.loadVectorPolylinesAsync(dxf, { globalShift: [1, 2] as unknown as [number, number, number] })).toThrow(
      /3 numbers/
    );
  });
});
