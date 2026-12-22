/**
 * BL-114: a project comes back as it was saved, into a session that already handed out ids. Saves a
 * workspace, reopens it through the same actions with a stub engine, and checks what the file must
 * carry for that: fresh ids, the shown scalar field, the scene origin, mesh colours and shift.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CloudSummary, MeshSummary, OctreeMeta } from '@shared/ipc';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useJobStore } from '@ui/stores/jobStore';
import { installNativeResourceGc } from '@ui/stores/nativeResources';
import { displayTransformOf, isEntityEffectivelyVisible, useSceneStore, type SceneEntity } from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import {
  batchExportSelectionAction,
  entitySourceName,
  openProjectFromPathAction,
  saveProjectAction,
  trackAnnotationEdits,
} from '@ui/actions/projectActions';
import { buildProjectTree, transformForShift, type ProjectManifestV1 } from '@ui/actions/projectManifest';
import { openFilesAction } from '@ui/actions/workspaceActions';

const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };
const UTM: [number, number, number] = [500000, 4000000, 0];
const OLD_ORIGIN: [number, number, number] = [499000, 3999000, 0];

function meta(octreeId: number, scalarName: string, shift: [number, number, number] = UTM): OctreeMeta {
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
    scalarMin: scalarName === 'Intensity' ? 0 : -5,
    scalarMax: scalarName === 'Intensity' ? 255 : 5,
    scalarName,
    hasRgb: false,
    hasIntensity: true,
    isMmapBacked: false,
    globalShift: shift,
    nodes: [],
  };
}

const cloud = (id: number, sourcePath: string, fields: string[] = ['C2C_Distance']): CloudSummary =>
  ({
    id,
    name: `cloud${id}`,
    sourcePath,
    pointCount: 10,
    version: 1,
    hasIntensity: true,
    hasLabels: false,
    scalarFieldNames: fields,
    globalShift: UTM,
    localBounds: bounds,
  }) as unknown as CloudSummary;

const mesh = (id: number, sourcePath: string, globalShift: [number, number, number]): MeshSummary =>
  ({
    id,
    name: `mesh${id}`,
    sourcePath,
    vertexCount: 3,
    triangleCount: 1,
    hasRgb: true,
    surfaceArea: 1,
    globalShift,
    localBounds: bounds,
    globalBounds: bounds,
  }) as unknown as MeshSummary;

const scene = () => useSceneStore.getState();
const annotation = (entityId: string, label: string) => ({
  label,
  entityId,
  entityName: 'scan',
  localXyz: [1, 2, 3] as [number, number, number],
  worldXyz: [1001, 1002, 3] as [number, number, number],
  globalXyz: [500001, 4000002, 3] as [number, number, number],
  rgb: [1, 1, 1] as [number, number, number],
  hasRgb: false,
  scalar: 0,
  visible: true,
});

let engine: Record<string, (...args: never[]) => unknown>;
let manifest: ProjectManifestV1 | null;
let assets: Array<{ id: string; ext: string }>;
let builds: Array<string | undefined>;
let loadedMeshShift: [number, number, number];
let nextNative: number;
const released: string[] = [];
let uninstall: () => void = () => {};
let untrack: () => void = () => {};
const settle = async () => {
  for (let i = 0; i < 5; ++i) await new Promise((r) => setTimeout(r, 0));
};

beforeEach(() => {
  scene().resetStore();
  useToolStore.getState().resetToolStore();
  useHistoryStore.getState().clear();
  useJobStore.setState({ jobs: [] });
  manifest = null;
  assets = [];
  builds = [];
  released.length = 0;
  loadedMeshShift = UTM;
  nextNative = 500;
  engine = {
    bindNextCall: () => {},
    setDirtyState: async () => {},
    beginProjectSave: async (_name: never, a: never) => {
      assets = a;
      const paths = Object.fromEntries(assets.map((x) => [x.id, `C:\\tmp\\stage\\${x.id}.${x.ext}`]));
      return { token: 't', projectPath: 'C:\\work\\site.cnoriproj', assetPaths: paths };
    },
    saveCnoriCache: async () => ({ fileBytes: 1, elapsedMs: 1 }),
    saveMesh: async () => ({ elapsedMs: 1 }),
    commitProjectSave: async (_t: never, json: never) => {
      manifest = JSON.parse(json) as ProjectManifestV1;
      return { projectPath: 'C:\\work\\site.cnoriproj', fileBytes: 100 };
    },
    abortProjectSave: async () => {},
    extractProject: async () => ({
      token: 'o',
      projectPath: 'C:\\work\\site.cnoriproj',
      manifestJson: JSON.stringify(manifest),
      extractedPaths: Object.fromEntries(
        manifest!.entities.filter((e) => e.assetEntry).map((e) => [e.assetEntry!, `C:\\tmp\\open\\${e.assetEntry}`])
      ),
    }),
    cleanupProjectSession: async () => {},
    openCnoriCache: async (p: never) => {
      const id = nextNative++;
      return { meta: meta(id, 'Intensity'), cloud: cloud(id, p), elapsedMs: 1 };
    },
    buildOctree: async (_id: never, o?: { scalarField?: string }) => {
      builds.push(o?.scalarField);
      return { meta: meta(nextNative++, o?.scalarField || 'Intensity'), elapsedMs: 1 };
    },
    loadMesh: async (p: never) => ({ mesh: mesh(nextNative++, p, loadedMeshShift), elapsedMs: 1 }),
  };
  vi.stubGlobal('window', { cnori: new Proxy({}, { get: (_t, k: string) => engine[k] }) });
  uninstall = installNativeResourceGc({
    removeCloud: (id) => (released.push(`cloud${id}`), true),
    removeOctree: (id) => (released.push(`octree${id}`), true),
    removeMesh: (id) => (released.push(`mesh${id}`), true),
    onEngineEvent: () => () => {},
  });
  untrack = trackAnnotationEdits();
});

afterEach(() => {
  untrack();
  uninstall();
  vi.unstubAllGlobals();
  scene().resetStore();
  useToolStore.getState().resetToolStore();
});

/** A folder holding an E57 scan that shows its C2C distances and a rotated mesh, with one label. */
function buildWorkspace(): { scan: string; model: string; folder: string } {
  const scan = scene().addPointCloudEntity({
    name: 'scan',
    cloudId: 1,
    octreeMeta: meta(2, 'C2C_Distance'),
    cloudSummary: cloud(1, 'C:\\scans\\campus.e57'),
    recordUndo: false,
  });
  scene().updateCloudDisplay(scan, { colorMode: 'scalar', scalarDisplayMin: -2, scalarDisplayMax: 2 }, false);
  const model = scene().addMeshEntity({
    name: 'model',
    meshSummary: mesh(3, 'C:\\cad\\model.obj', UTM),
    recordUndo: false,
    transform: [0, -1, 0, 7, 1, 0, 0, 8, 0, 0, 1, 9, 0, 0, 0, 1],
  });
  const folder = scene().createGroup('Site', [scan, model]);
  useToolStore.getState().addAnnotation(annotation(scan, 'corner'));
  return { scan, model, folder };
}

async function saveAndReopen(): Promise<{ scan: SceneEntity; model: SceneEntity; folder: SceneEntity }> {
  expect(await saveProjectAction()).toBe(true);
  expect(await openProjectFromPathAction('C:\\work\\site.cnoriproj')).toBe(true);
  await settle();
  const all = Object.values(scene().entities);
  const by = (kind: SceneEntity['kind']) => all.find((e) => e.kind === kind)!;
  return { scan: by('pointcloud'), model: by('mesh'), folder: by('group') };
}

describe('BL-114: ids after reopening a project', () => {
  it('a file opened next never takes the id of a project item, whatever ids the file carries', async () => {
    buildWorkspace();
    await saveProjectAction();
    // As written by another session: exactly the ids this session hands out next.
    const probe = scene().createGroup('probe', []);
    const n = Number(probe.slice(4));
    const swap = new Map(manifest!.entities.map((e, i) => [e.id, `${e.kind === 'group' ? 'grp' : 'ent'}-${n + 1 + i}`]));
    let json = JSON.stringify(manifest);
    for (const [from, to] of swap) json = json.replaceAll(`"${from}"`, `"${to}"`);
    manifest = JSON.parse(json) as ProjectManifestV1;

    expect(await openProjectFromPathAction('C:\\work\\site.cnoriproj')).toBe(true);
    const before = Object.keys(scene().entities);
    expect(before).toHaveLength(3);
    for (let i = 0; i < 8; ++i) scene().createGroup(`g${i}`, []);
    expect(Object.keys(scene().entities)).toHaveLength(11);
    for (const id of before) expect(scene().entities[id].name).toMatch(/^(scan|model|Site)$/);
  });

  it('parents, order and annotations follow the new ids', async () => {
    const old = buildWorkspace();
    const { scan, model, folder } = await saveAndReopen();
    expect([scan.id, model.id, folder.id]).not.toContain(old.scan);
    expect(scan.parentId).toBe(folder.id);
    expect(model.parentId).toBe(folder.id);
    expect(scene().rootOrder).toEqual([folder.id]);
    expect(scene().childOrder[folder.id]).toEqual([scan.id, model.id]);
    expect(useToolStore.getState().annotations.map((a) => a.entityId)).toEqual([scan.id]);
  });

  it('a new label never takes the id of a restored one, so removing it leaves the other', async () => {
    const { scan } = buildWorkspace();
    await saveProjectAction();
    // As written by another session: exactly the id this session hands out next.
    const saved = manifest!.annotations![0];
    saved.id = `ann-${Number(saved.id.slice(4)) + 1}`;
    expect(await openProjectFromPathAction('C:\\work\\site.cnoriproj')).toBe(true);
    const added = useToolStore.getState().addAnnotation(annotation(scan, 'second'));
    expect(useToolStore.getState().annotations).toHaveLength(2);
    useToolStore.getState().removeAnnotation(added);
    expect(useToolStore.getState().annotations.map((a) => a.label)).toEqual(['corner']);
  });
});

describe('BL-114: what a reopened project shows', () => {
  it('the cloud shows the field and range it was saved with; the extra octree is released', async () => {
    buildWorkspace();
    const { scan } = await saveAndReopen();
    expect(builds).toEqual(['C2C_Distance']);
    expect(scan.octreeMeta?.scalarName).toBe('C2C_Distance');
    expect(scan.display).toMatchObject({ colorMode: 'scalar', scalarDisplayMin: -2, scalarDisplayMax: 2 });
    // The octree the .cnori opened with (same native id as its cloud here) was replaced.
    expect(released).toContain('octree500');
    expect(released).not.toContain('cloud500');
  });

  it('a field the display does not use costs no rebuild, and its range is not put on intensity', async () => {
    const { scan: id } = buildWorkspace();
    scene().updateCloudDisplay(id, { colorMode: 'uniform' }, false);
    const { scan } = await saveAndReopen();
    expect(builds).toEqual([]);
    expect(scan.display).toMatchObject({ colorMode: 'uniform', scalarDisplayMin: 0, scalarDisplayMax: 255 });
  });

  it('the scene origin is the saved one, so the camera and labels still point at the data', async () => {
    // The first cloud set the origin and was deleted: the remaining ones keep it (BL-074).
    const first = scene().addPointCloudEntity({
      name: 'first',
      cloudId: 50,
      octreeMeta: meta(51, 'Intensity', OLD_ORIGIN),
      cloudSummary: cloud(50, 'first.laz'),
      recordUndo: false,
    });
    const { scan: id } = buildWorkspace();
    scene().removeEntities([first]);
    expect(scene().sceneOrigin).toEqual(OLD_ORIGIN);
    const placed = displayTransformOf(scene().entities[id], scene().sceneOrigin);
    const { scan } = await saveAndReopen();
    expect(scene().sceneOrigin).toEqual(OLD_ORIGIN);
    expect(displayTransformOf(scan, scene().sceneOrigin)).toEqual(placed);
  });

  it('meshes are stored as PLY (our GLB has no vertex colours)', async () => {
    const { scan, model } = buildWorkspace();
    await saveProjectAction();
    expect(assets).toEqual([
      { id: scan, ext: 'cnori' },
      { id: model, ext: 'ply' },
    ]);
  });

  it('a rotated mesh stays in place when its file loads with another global shift', async () => {
    const { model: id } = buildWorkspace();
    const world = (e: SceneEntity, absolute: readonly number[]) => {
      const s = e.meshSummary!.globalShift;
      const p = absolute.map((v, i) => v - s[i]);
      const m = e.transform;
      return [0, 1, 2].map((r) => m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3] + s[r]);
    };
    const vertex = [500012.5, 4000034.25, 6];
    const expected = world(scene().entities[id], vertex);
    loadedMeshShift = [500100, 3999900, 100];
    const { model } = await saveAndReopen();
    expect(model.meshSummary!.globalShift).toEqual(loadedMeshShift);
    world(model, vertex).forEach((v, i) => expect(v).toBeCloseTo(expected[i], 6));
    expect(transformForShift(model.transform, UTM, UTM)).toEqual(model.transform);
  });

  it('saving again offers the original format, not that of the temporary asset', async () => {
    buildWorkspace();
    const { scan, model } = await saveAndReopen();
    expect(entitySourceName(scan)).toBe('campus.e57');
    expect(entitySourceName(model)).toBe('model.obj');
    expect(JSON.stringify(manifest)).not.toContain('scans'); // the folder stays private
    // A later edit replaces the summary, not where the scan came from.
    scene().updateCloudEntityData(scan.id, { ...scan.cloudSummary!, version: 2 });
    expect(entitySourceName(scene().entities[scan.id])).toBe('campus.e57');
  });
});

describe('BL-114: unsaved changes', () => {
  it('a reopened project is clean; adding or removing a label makes it unsaved', async () => {
    buildWorkspace();
    const { scan } = await saveAndReopen();
    expect(scene().projectDirty).toBe(false);
    useToolStore.getState().addAnnotation(annotation(scan.id, 'new'));
    expect(scene().projectDirty).toBe(true);
  });

  it('an edit made while the project is being saved stays unsaved, and closing waits for it', async () => {
    const { scan } = buildWorkspace();
    let closed = 0;
    engine.confirmCloseNow = async () => void closed++;
    engine.saveMesh = async () => {
      scene().renameEntity(scan, 'renamed meanwhile');
      return { elapsedMs: 1 };
    };
    expect(await saveProjectAction({ closeAfterSave: true })).toBe(true);
    expect(scene().projectDirty).toBe(true);
    expect(closed).toBe(0);
    expect(scene().logs.some((l) => l.level === 'warn' && /save again/.test(l.message))).toBe(true);

    engine.saveMesh = async () => ({ elapsedMs: 1 });
    expect(await saveProjectAction({ closeAfterSave: true })).toBe(true);
    expect(scene().projectDirty).toBe(false);
    expect(closed).toBe(1);
  });

  it('a project dropped together with other files opens first, so it does not discard them', async () => {
    buildWorkspace();
    await saveProjectAction();
    const order: string[] = [];
    const extract = engine.extractProject;
    engine.extractProject = (...a: never[]) => (order.push('project'), extract(...a));
    engine.loadMesh = async (p: never) => {
      order.push(p);
      return { mesh: mesh(nextNative++, p, UTM), elapsedMs: 1 };
    };
    await openFilesAction(['C:\\cad\\extra.obj', 'C:\\work\\site.cnoriproj']);
    expect(order[0]).toBe('project');
    expect(Object.values(scene().entities).some((e) => e.meshSummary?.sourcePath === 'C:\\cad\\extra.obj')).toBe(true);
    expect(Object.values(scene().entities)).toHaveLength(4);
  });
});

describe('exports and outputs', () => {
  it('BL-086: saving an item moved only in the scene says that the file has its original place', async () => {
    const { scan, model } = buildWorkspace();
    engine.chooseBatchExportPaths = async (items: never) => ({
      directory: 'C:\\out',
      targets: (items as Array<{ id: string; name: string; ext: string }>).map((x) => ({
        id: x.id,
        filePath: `C:\\out\\${x.name}.${x.ext}`,
      })),
    });
    engine.saveCloudFile = async () => ({ elapsedMs: 1 });
    expect(await batchExportSelectionAction([scan, model])).toBe(true);
    const warnings = scene()
      .logs.filter((l) => l.level === 'warn' && l.message.includes('original coordinates'))
      .map((l) => l.message);
    expect(warnings).toHaveLength(1);
    expect(warnings[0]).toContain('model'); // rotated; the scan was not moved
    expect(warnings[0]).not.toContain('scan');
  });

  it('an unreadable export folder is reported, not thrown', async () => {
    const { scan, model } = buildWorkspace();
    engine.chooseBatchExportPaths = async () => {
      throw new Error('EPERM');
    };
    expect(await batchExportSelectionAction([scan, model])).toBe(false);
    expect(scene().logs.at(-1)).toMatchObject({ level: 'error', message: 'Batch export failed: EPERM' });
  });

  it('an output whose folder was deleted while its job ran lands at the root of the tree', () => {
    const { scan, folder } = buildWorkspace();
    const parentId = scene().entities[scan].parentId;
    scene().removeEntities([folder]);
    const id = scene().addPointCloudEntity({ name: 'late', cloudId: 70, octreeMeta: meta(71, 'Intensity'), parentId });
    expect(scene().entities[id].parentId).toBeNull();
    expect(scene().rootOrder).toContain(id);
  });
});

describe('BL-114: a project file is untrusted input', () => {
  const ent = (id: string, kind: SceneEntity['kind'], parentId: string | null): SceneEntity =>
    ({ id, kind, name: id, parentId, visible: true, expanded: true }) as unknown as SceneEntity;

  it('folder loops, wrong parents and bad order lists give a finite, complete tree', () => {
    const list = [
      ent('a', 'group', 'b'),
      ent('b', 'group', 'c'),
      ent('c', 'group', 'a'),
      ent('self', 'group', 'self'),
      ent('p', 'pointcloud', 'a'),
      ent('q', 'pointcloud', 'p'), // a cloud is no folder
      ent('r', 'pointcloud', 'gone'),
    ];
    const entities = Object.fromEntries(list.map((e) => [e.id, e]));
    const { rootOrder, childOrder } = buildProjectTree(entities, ['r', 'r', 'p', 'nope'], { a: ['p', 'p', 'r'] });
    for (const e of list) expect(isEntityEffectivelyVisible(entities, e.id)).toBe(true); // terminates
    // Every entity is listed exactly once.
    const listed = [...rootOrder, ...Object.values(childOrder).flat()];
    expect(listed.slice().sort()).toEqual(list.map((e) => e.id).sort());
    expect(rootOrder[0]).toBe('r');
    expect(entities.p.parentId).toBe('a');
  });
});
