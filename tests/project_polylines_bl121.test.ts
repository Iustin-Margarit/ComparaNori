/**
 * BL-121: polylines are project assets, not numbers in the manifest, which is limited to 32 MiB.
 * Saves and reopens through the app's actions, the native engine and the real archive code; only
 * the dialogs and the message channels are replaced.
 */
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ProjectAssetSpec } from '@shared/ipc';
import { loadNativeAddon, type NativeAddonModule } from '../src/native-host/loadAddon';
import { extractProjectArchive, writeProjectArchive } from '../src/main/projectArchive';
import { openProjectFromPathAction, saveProjectAction } from '@ui/actions/projectActions';
import type { ProjectManifest } from '@ui/actions/projectManifest';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useJobStore } from '@ui/stores/jobStore';
import { useSceneStore, type VectorLayerData } from '@ui/stores/sceneStore';

const MANIFEST_LIMIT = 32 * 1024 * 1024; // COMMIT_PROJECT_SAVE and extractProjectArchive
const scene = () => useSceneStore.getState();
const items = () => Object.values(scene().entities).filter((e) => e.vectorData);
const lastError = () => scene().logs.filter((l) => l.level === 'error').at(-1)?.message ?? '';
const bytes = (a: Float32Array | Uint32Array) => Buffer.from(a.buffer, a.byteOffset, a.byteLength);

/** One open line of `n` vertices, laid out as the engine packs them. */
function lines(n: number): VectorLayerData {
  const vertices = new Float32Array(n * 10);
  const lineIndices = new Uint32Array(Math.max(0, n - 1) * 2);
  for (let i = 0; i < n; ++i) {
    const z = Math.fround(i * 0.01);
    vertices.set([Math.sin(i) * 100, Math.cos(i) * 100, z, 0, 0, 1, 1, 200 / 255, 64 / 255, z], i * 10);
    if (i > 0) lineIndices.set([i - 1, i], (i - 1) * 2);
  }
  let m = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; ++i) {
    const [x, y, z] = vertices.subarray(i * 10, i * 10 + 3);
    m = [Math.min(m[0], x), Math.min(m[1], y), Math.min(m[2], z), Math.max(m[3], x), Math.max(m[4], y), Math.max(m[5], z)];
  }
  return {
    sourcePath: 'C:\\gis\\contours.shp',
    crsWkt: 'PROJCS["UTM 34N"]',
    polylineCount: 1,
    vertexCount: n,
    globalShift: [500000, 5400000, 100],
    layers: ['CONTOURS', 'Linii ăîș'],
    geometry: {
      vertices,
      lineIndices,
      localBounds: { minX: m[0], minY: m[1], minZ: m[2], maxX: m[3], maxY: m[4], maxZ: m[5], valid: true },
    },
  };
}

describe('BL-121: polylines in a project', { timeout: 60_000 }, () => {
  let native: NativeAddonModule;
  let dir: string;
  let file: string;
  let staged: Array<{ name: string; filePath: string }>;

  const readManifest = async (): Promise<ProjectManifest> =>
    JSON.parse((await extractProjectArchive(file, path.join(dir, 'look'))).manifestJson) as ProjectManifest;

  beforeAll(() => {
    native = loadNativeAddon();
  });
  beforeEach(async () => {
    scene().resetStore();
    useHistoryStore.getState().clear();
    useJobStore.setState({ jobs: [] });
    dir = await fs.mkdtemp(path.join(os.tmpdir(), 'cnori-bl121-'));
    file = path.join(dir, 'site.cnoriproj');
    let opens = 0;
    vi.stubGlobal('window', {
      confirm: () => true,
      cnori: {
        bindNextCall: () => {},
        setDirtyState: async () => {},
        beginProjectSave: async (_name: string, specs: ProjectAssetSpec[]) => {
          staged = specs.map((s, i) => ({ name: `assets/a_${i}_${s.id}.${s.ext}`, filePath: path.join(dir, `a_${i}_${s.id}.${s.ext}`) }));
          return { token: 't', projectPath: file, assetPaths: Object.fromEntries(specs.map((s, i) => [s.id, staged[i].filePath])) };
        },
        commitProjectSave: async (_token: string, json: string) => {
          if (json.length > MANIFEST_LIMIT) throw new Error(`manifestJson is longer than ${MANIFEST_LIMIT} characters`);
          return { projectPath: file, ...(await writeProjectArchive(file, [{ name: 'manifest.json', data: Buffer.from(json) }, ...staged])) };
        },
        abortProjectSave: async () => {},
        extractProject: async (p: string) => ({
          token: 'o',
          projectPath: p,
          ...(await extractProjectArchive(p, path.join(dir, `open${++opens}`))),
        }),
        cleanupProjectSession: async () => {},
        saveLineGeometry: native.saveLineGeometryAsync,
        loadLineGeometry: native.loadLineGeometryAsync,
      },
    });
  });
  afterEach(async () => {
    vi.unstubAllGlobals();
    scene().resetStore();
    await fs.rm(dir, { recursive: true, force: true });
  });

  it('a set too large for the manifest is saved and comes back bit for bit', async () => {
    const big = lines(400_000);
    const small = lines(3);
    scene().addPolylineEntity({ name: 'big.shp', vectorData: big });
    scene().addPolylineEntity({ name: 'small.dxf', vectorData: small });
    const [id] = scene().rootOrder;
    scene().commitEntityTransform(id, [...scene().entities[id].transform], [1, 0, 0, 5, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 'Move');

    expect(await saveProjectAction(), lastError()).toBe(true);
    const manifest = await readManifest();
    expect(JSON.stringify(manifest).length).toBeLessThan(20_000);
    expect(manifest.formatVersion).toBe(2); // a program that knows only version 1 must not open them as empty items

    expect(await openProjectFromPathAction(file), lastError()).toBe(true);
    expect(items().map((e) => e.name)).toEqual(['big.shp', 'small.dxf']);
    expect(items()[0].transform[3]).toBe(5);
    for (const [k, want] of [big, small].entries()) {
      const { geometry, ...rest } = items()[k].vectorData!;
      const { geometry: wantGeometry, ...wantRest } = want;
      expect(rest).toEqual(wantRest);
      expect(geometry.vertices).toBeInstanceOf(Float32Array);
      expect(geometry.lineIndices).toBeInstanceOf(Uint32Array);
      expect(bytes(geometry.vertices).equals(bytes(wantGeometry.vertices))).toBe(true);
      expect(bytes(geometry.lineIndices).equals(bytes(wantGeometry.lineIndices))).toBe(true);
      expect(geometry.localBounds).toEqual(wantGeometry.localBounds);
    }
  });

  /** The same project as written before BL-121: the numbers inside a version 1 manifest. */
  async function writeOldProject(data: VectorLayerData, edit: (m: ProjectManifest) => void = () => {}): Promise<void> {
    scene().addPolylineEntity({ name: 'contours.dxf', vectorData: data });
    expect(await saveProjectAction(), lastError()).toBe(true);
    const m = await readManifest();
    m.formatVersion = 1;
    delete m.entities[0].assetEntry;
    m.entities[0].vectorData!.vertices = Array.from(data.geometry.vertices);
    m.entities[0].vectorData!.lineIndices = Array.from(data.geometry.lineIndices);
    edit(m);
    await writeProjectArchive(file, [{ name: 'manifest.json', data: Buffer.from(JSON.stringify(m)) }]);
    scene().resetStore();
  }

  it('a project written before still opens, and is saved the new way', async () => {
    const data = lines(50);
    await writeOldProject(data);
    expect(await openProjectFromPathAction(file), lastError()).toBe(true);
    expect(items()[0].vectorData).toEqual(data);
    expect(await saveProjectAction()).toBe(true);
    const m = await readManifest();
    expect(m.entities[0].vectorData!.vertices).toBeUndefined();
    expect(m.entities[0].assetEntry).toMatch(/^assets\/.*\.ply$/);
    expect(await openProjectFromPathAction(file), lastError()).toBe(true);
    expect(items()[0].vectorData).toEqual(data);
  });

  it('a project without polylines still says version 1, so older programs open it', async () => {
    scene().createGroup('Site', []);
    expect(await saveProjectAction()).toBe(true);
    expect((await readManifest()).formatVersion).toBe(1);
  });

  const damages: Array<[string, RegExp, () => Promise<void>]> = [
    [
      'a line that refers to a missing vertex',
      /Malformed polyline geometry/,
      async () => {
        const b = await fs.readFile(file);
        b.writeUInt32LE(50, b.length - 4); // the last index of the last asset; vertices are 0..49
        await fs.writeFile(file, b);
      },
    ],
    [
      'a missing asset',
      /missing polyline asset/,
      async () => writeProjectArchive(file, [{ name: 'manifest.json', data: Buffer.from(JSON.stringify(await readManifest())) }]).then(() => {}),
    ],
    ['an old item without its numbers', /has no geometry/, async () => writeOldProject(lines(50), (m) => delete m.entities[0].vectorData!.vertices)],
    [
      'a later format',
      /unsupported project manifest/,
      async () => writeOldProject(lines(50), (m) => ((m as { formatVersion: number }).formatVersion = 3)),
    ],
  ];
  it.each(damages)('%s is refused and the scene stays', async (_name, message, damage) => {
    scene().addPolylineEntity({ name: 'saved', vectorData: lines(50) });
    expect(await saveProjectAction()).toBe(true);
    await damage();
    scene().resetStore();
    const work = scene().addPolylineEntity({ name: 'work', vectorData: lines(4) });
    const before = scene().entities;
    expect(await openProjectFromPathAction(file)).toBe(false);
    expect(lastError()).toMatch(message);
    expect(scene().entities).toBe(before);
    expect(scene().entities[work].vectorData!.vertexCount).toBe(4);
  });
});
