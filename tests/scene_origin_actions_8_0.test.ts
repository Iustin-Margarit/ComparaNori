/**
 * Phase 8.0 gaps: the Pick and Profile actions hand the engine the right matrix and origin (BL-074;
 * only the engine side was tested), and an STL export that loses detail says so (BL-081).
 *
 * The same survey patch is loaded twice, stored with two different global shifts. Both must answer
 * with the same real-world coordinates, whichever of them set the scene's origin.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { loadNativeAddon } from '../src/native-host/loadAddon';
import type { ViewportEngine } from '@engine/viewportEngine';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import {
  computeElevationProfileAction,
  exportSelectedMeshAction,
  pickPointAtCssPixelAction,
  registerViewportEngine,
} from '@ui/actions/workspaceActions';
import type { CloudSummary, MeshSummary } from '@shared/ipc';

const native = loadNativeAddon();
const E = 456_700;
const N = 5_428_900;
const H = 310;

let dir = '';
let clouds: CloudSummary[] = [];

/** Height over the patch: steep enough that a wrong place gives a wrong height. */
const height = (x: number, y: number) => H + 0.4 * x + 0.1 * y;

/** The 10 × 10 m patch; one far point first moves the automatic shift of the file. */
async function load(name: string, far: [number, number] | null): Promise<CloudSummary> {
  const rows: string[] = far ? [`${E + far[0]} ${N + far[1]} ${H - 1700}`] : [];
  for (let i = 0; i <= 100; ++i) for (let j = 0; j <= 100; ++j) {
    const [x, y] = [i / 10, j / 10];
    rows.push(`${(E + x).toFixed(3)} ${(N + y).toFixed(3)} ${height(x, y).toFixed(4)}`);
  }
  const file = path.join(dir, name);
  fs.writeFileSync(file, rows.join('\n') + '\n');
  return (await native.loadCloudAsync(file).promise).clouds[0];
}

async function mount(c: CloudSummary, transform?: number[]): Promise<string> {
  const oct = await native.buildOctreeAsync(c.id).promise;
  return useSceneStore.getState().addPointCloudEntity({
    name: c.name, cloudId: c.id, octreeMeta: oct.meta, cloudSummary: c, transform, recordUndo: false,
  });
}

/** Looks straight down on the real-world place (x, y) of the patch. */
function lookDownAt(x: number, y: number): void {
  const o = useSceneStore.getState().sceneOrigin!;
  const at = [E + x - o[0], N + y - o[1]];
  registerViewportEngine({
    camera: {
      projection: 'perspective', fovDeg: 45, distance: 60,
      getBasis: () => ({ eye: [at[0], at[1], H + 60 - o[2]], right: [1, 0, 0], up: [0, 1, 0], forward: [0, 0, -1] }),
    },
    getCanvasCssSize: () => ({ width: 800, height: 600 }),
    sampleDepthHintT: async () => null,
  } as unknown as ViewportEngine);
}

beforeEach(async () => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-80-'));
  useSceneStore.getState().clearScene();
  clouds = [await load('near.xyz', null), await load('far.xyz', [-2600, -3400])];
  vi.stubGlobal('window', {
    cnori: {
      pickPointOctree: native.pickPointOctree.bind(native),
      sampleElevationProfile: native.sampleElevationProfile.bind(native),
    },
  });
});

afterEach(() => {
  registerViewportEngine(null);
  useToolStore.getState().setLastPickHit(null);
  useToolStore.getState().clearMeasurePoints();
  useSceneStore.getState().clearScene();
  for (const c of clouds) native.removeCloud(c.id);
  vi.unstubAllGlobals();
  fs.rmSync(dir, { recursive: true, force: true });
});

describe('BL-074: pick and profile report real coordinates whatever the scene origin', () => {
  it('the two clouds really have different shifts on every axis', () => {
    for (const k of [0, 1, 2]) expect(clouds[0].globalShift[k]).not.toBe(clouds[1].globalShift[k]);
  });

  for (const first of [0, 1]) {
    it(`with cloud ${first + 1} loaded first, both give the same place and heights`, async () => {
      const ids: string[] = [];
      for (const k of [first, 1 - first]) ids.push(await mount(clouds[k]));
      expect(useSceneStore.getState().sceneOrigin).toEqual(clouds[first].globalShift);
      for (const id of ids) {
        for (const other of ids) if (useSceneStore.getState().entities[other].visible !== (other === id)) useSceneStore.getState().toggleVisibility(other);
        lookDownAt(6, 3);
        const hit = await pickPointAtCssPixelAction(400, 300);
        expect(hit?.entityId).toBe(id);
        expect(hit!.globalXyz[0]).toBeCloseTo(E + 6, 1);
        expect(hit!.globalXyz[1]).toBeCloseTo(N + 3, 1);
        expect(hit!.globalXyz[2]).toBeCloseTo(height(hit!.globalXyz[0] - E, hit!.globalXyz[1] - N), 2);

        // A line from (1, 5) to (9, 5), clicked with the same tool.
        const o = useSceneStore.getState().sceneOrigin!;
        const at = (x: number): [number, number, number] => [E + x - o[0], N + 5 - o[1], height(x, 5) - o[2]];
        useToolStore.setState({
          measurePoints: [1, 9].map((x) => ({ entityId: id, worldXyz: at(x), globalXyz: [E + x, N + 5, height(x, 5)], localXyz: at(x) })) as never,
        });
        await computeElevationProfileAction();
        const prof = useToolStore.getState().elevationProfile!;
        expect(prof.ok).toBe(true);
        const mid = prof.bins.filter((b) => b.count > 0 && Math.abs(b.distance - 4) < 0.3);
        expect(mid.length).toBeGreaterThan(0);
        // A bin averages the few points inside the corridor, so its height is right to 20 cm.
        for (const b of mid) expect(Math.abs(b.meanZ + prof.globalZShift - height(1 + b.distance, 5))).toBeLessThan(0.2);
      }
    });
  }

  it('a cloud moved but not baked is picked where it is shown', async () => {
    await mount(clouds[0]);
    const id = await mount(clouds[1], [1, 0, 0, 2, 0, 1, 0, 0, 0, 0, 1, 5, 0, 0, 0, 1]);
    lookDownAt(6, 3);
    const hit = await pickPointAtCssPixelAction(400, 300);
    expect(hit?.entityId).toBe(id); // 5 m above the other
    expect(hit!.globalXyz[2]).toBeCloseTo(height(4, 3) + 5, 1);
  });
});

describe('BL-081: STL export of a mesh at survey coordinates', () => {
  const meshAt = (x: number, y: number) =>
    ({ id: 9, globalShift: [0, 0, 0], localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 10, maxY: 10, maxZ: 5, valid: true }, globalBounds: { minX: x, minY: y, minZ: 0, maxX: x + 10, maxY: y + 10, maxZ: 5, valid: true } }) as unknown as MeshSummary;

  async function warningsFor(file: string, mesh: MeshSummary): Promise<string[]> {
    useSceneStore.getState().clearScene();
    const id = useSceneStore.getState().addMeshEntity({ name: 'dam', meshSummary: mesh, recordUndo: false });
    vi.stubGlobal('window', { cnori: { saveMeshDialog: async () => file, bindNextCall: () => {}, saveMesh: async () => ({ elapsedMs: 1 }) } });
    const before = useSceneStore.getState().logs.length;
    await exportSelectedMeshAction(id);
    return useSceneStore.getState().logs.slice(before).filter((l) => l.level === 'warn').map((l) => l.message);
  }

  it('says how coarse it is and which formats keep the detail', async () => {
    expect(await warningsFor('C:/out/dam.stl', meshAt(E, N))).toEqual([
      expect.stringMatching(/^dam: STL rounds these coordinates to steps of up to 500 mm\. PLY, GLB and OBJ/),
    ]);
  });

  it('is quiet near the origin and for the other formats', async () => {
    expect(await warningsFor('C:/out/dam.stl', meshAt(10, 20))).toEqual([]);
    expect(await warningsFor('C:/out/dam.ply', meshAt(E, N))).toEqual([]);
  });
});
