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
  newSceneAction,
  openProjectFromPathAction,
  saveProjectAction,
  trackAnnotationEdits,
} from '@ui/actions/projectActions';
import { useFlythroughStore } from '@ui/stores/flythroughStore';
import { buildProjectTree, transformForShift, type ProjectManifest } from '@ui/actions/projectManifest';
import { openFilesAction } from '@ui/actions/workspaceActions';
import { assetsInManifest } from '../src/main/projectArchive';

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
let manifest: ProjectManifest | null;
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
  useFlythroughStore.getState().reset();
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
      manifest = JSON.parse(json) as ProjectManifest;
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
    manifest = JSON.parse(json) as ProjectManifest;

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

describe('8.7: video views in a project', () => {
  const camera = { target: [1, 2, 3] as [number, number, number], yaw: 0.5, pitch: 0.2, distance: 9, fovDeg: 50, projection: 'perspective' as const, sceneRadius: 5 };
  const views = [1, 2].map((n) => ({ id: `view-x${n}`, camera: { ...camera, yaw: n }, origin: UTM, picture: `p${n}` }));
  const fly = () => useFlythroughStore.getState();

  it('come back after New and Open, without making the project unsaved; v0.1.0 still opens the file', async () => {
    buildWorkspace();
    fly().edit('Add views', { views, gaps: [4.5], gentle: false });
    expect(await saveProjectAction()).toBe(true);
    expect(manifest!.formatVersion).toBe(1);
    expect(scene().projectDirty).toBe(false);
    newSceneAction({ skipConfirm: true });
    expect(fly().views).toEqual([]);
    expect(await openProjectFromPathAction('C:\\work\\site.cnoriproj')).toBe(true);
    expect(fly().views.map((v) => v.camera.yaw)).toEqual([1, 2]);
    expect(fly()).toMatchObject({ gaps: [4.5], gentle: false });
    expect(scene().projectDirty).toBe(false);
  });

  it('a project without views leaves none of the last scene; a damaged one changes nothing', async () => {
    buildWorkspace();
    await saveProjectAction();
    expect(manifest!.flythrough).toBeUndefined();
    fly().edit('Add views', { views, gaps: [2] });
    const good = manifest!;
    manifest = { ...good, flythrough: { views: [{}], gaps: [], gentle: true } } as unknown as ProjectManifest;
    expect(await openProjectFromPathAction('C:\\work\\site.cnoriproj')).toBe(false);
    expect(fly().views).toBe(views);
    manifest = good;
    expect(await openProjectFromPathAction('C:\\work\\site.cnoriproj')).toBe(true);
    expect(fly().views).toEqual([]);
  });

  it('views edited while the project is being written leave it unsaved', async () => {
    buildWorkspace();
    engine.saveCnoriCache = async () => {
      fly().edit('Add views', { views, gaps: [2] });
      return { fileBytes: 1, elapsedMs: 1 };
    };
    await saveProjectAction();
    expect(scene().projectDirty).toBe(true);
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

describe('BL-123: a project that cannot be opened leaves the scene as it is', () => {
  /** A saved project on disk, then other work in the workspace: unsaved, with an undo step and a label. */
  async function projectThenOtherWork() {
    buildWorkspace();
    await saveProjectAction();
    scene().clearScene();
    useToolStore.getState().resetToolStore();
    const work = scene().addPointCloudEntity({
      name: 'work',
      cloudId: 900,
      octreeMeta: meta(901, 'Intensity'),
      cloudSummary: cloud(900, 'C:\\scans\\work.laz'),
      recordUndo: false,
    });
    scene().commitEntityTransform(work, [...scene().entities[work].transform], [1, 0, 0, 5, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 'Move');
    useToolStore.getState().addAnnotation(annotation(work, 'mine'));
    await settle();
    released.length = 0;
    vi.stubGlobal('confirm', () => true);
    (window as unknown as { confirm: () => boolean }).confirm = () => true;
    return { work, before: snapshot() };
  }
  const snapshot = () => ({
    entities: scene().entities,
    rootOrder: scene().rootOrder,
    selectedIds: scene().selectedIds,
    dirty: scene().projectDirty,
    path: scene().currentProjectPath,
    origin: scene().sceneOrigin,
    annotations: useToolStore.getState().annotations,
    undo: useHistoryStore.getState().undoStack,
  });
  const open = () => openProjectFromPathAction('C:\\work\\site.cnoriproj');
  const fail = (msg: string) => async () => {
    throw new Error(msg);
  };

  it.each([
    ['a damaged mesh, after its cloud was read', () => void (engine.loadMesh = fail('Corrupt PLY')), ['cloud500', 'octree500', 'octree501']],
    ['a damaged cloud', () => void (engine.openCnoriCache = fail('checksum mismatch')), []],
    ['a cancel', () => void (engine.loadMesh = fail('[cancelled] load')), ['cloud500', 'octree500', 'octree501']],
    ['a missing asset', () => void (manifest!.entities.find((e) => e.kind === 'mesh')!.assetEntry = 'assets/gone.ply'), null],
    ['an unreadable annotation', () => void (manifest!.annotations = [null as never]), null],
    ['an entity that is not one', () => void (manifest!.entities[0] = null as never), null],
  ])('%s', async (_what, damage, freed) => {
    const { work, before } = await projectThenOtherWork();
    if (freed === null) {
      const paths = Object.fromEntries(manifest!.entities.filter((e) => e.assetEntry).map((e) => [e.assetEntry!, 'C:\\tmp\\x']));
      damage();
      const json = JSON.stringify(manifest);
      engine.extractProject = async () => ({ token: 'o', projectPath: 'p', manifestJson: json, extractedPaths: paths });
    } else damage();

    expect(await open()).toBe(false);
    await settle();
    const after = snapshot();
    for (const k of Object.keys(before) as Array<keyof typeof before>) expect(after[k], k).toBe(before[k]);
    expect(released.filter((r) => /90[01]$/.test(r))).toEqual([]); // the scene's own data is still there
    if (freed) expect(released.sort()).toEqual(freed); // what the failed open had loaded is not kept
    expect(scene().entities[work].transform[3]).toBe(5);
    useHistoryStore.getState().undo(); // the label
    expect(useToolStore.getState().annotations).toEqual([]);
    useHistoryStore.getState().undo(); // the move
    expect(scene().entities[work].transform[3]).toBe(0);
    const job = useJobStore.getState().jobs.find((j) => j.label.startsWith('Open site'));
    expect(job?.status).toMatch(/error|failed|cancelled/);
  });

  it('the old scene is there until everything is loaded, then replaced in one step', async () => {
    const { work } = await projectThenOtherWork();
    const seen: boolean[] = [];
    const load = engine.loadMesh;
    engine.loadMesh = async (...a: never[]) => {
      seen.push(work in scene().entities);
      return load(...a);
    };
    const sizes: number[] = [];
    const stop = useSceneStore.subscribe((s, p) => {
      if (s.entities !== p.entities) sizes.push(Object.keys(s.entities).length);
    });
    expect(await open()).toBe(true);
    stop();
    await settle();
    expect(seen).toEqual([true]);
    expect(sizes.at(-1)).toBe(3);
    expect(scene().entities[work]).toBeUndefined();
    expect(useToolStore.getState().annotations.map((a) => a.label)).toEqual(['corner']);
    expect(released).toEqual(expect.arrayContaining(['cloud900', 'octree901']));
    expect(scene().projectDirty).toBe(false);
  });

  it('work done while the project was loading is not thrown away without asking', async () => {
    const { work } = await projectThenOtherWork();
    const asked: string[] = [];
    (window as unknown as { confirm: (m: string) => boolean }).confirm = (m) => (asked.push(m), asked.length === 1);
    const load = engine.loadMesh;
    engine.loadMesh = async (...a: never[]) => {
      scene().renameEntity(work, 'edited meanwhile');
      return load(...a);
    };
    expect(await open()).toBe(false);
    await settle();
    expect(asked).toHaveLength(2);
    expect(scene().entities[work].name).toBe('edited meanwhile');
    expect(released).toContain('cloud500');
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

describe('BL-139: items deleted, or brought back, while the project is being saved', () => {
  const remove = (id: string) => scene().removeEntities([id]);

  it('a deleted item is left out, and the save goes on', async () => {
    const { scan, model } = buildWorkspace();
    engine.saveCnoriCache = async () => (remove(model), { fileBytes: 1, elapsedMs: 1 });
    const saveMesh = vi.fn(async () => ({ elapsedMs: 1 }));
    engine.saveMesh = saveMesh;
    expect(await saveProjectAction()).toBe(true);
    expect(saveMesh).not.toHaveBeenCalled();
    const named = manifest!.entities.filter((e) => e.assetEntry).map((e) => e.id);
    expect(named).toEqual([scan]); // main packs only the files the manifest names
  });

  it('an item that Undo brings back before the end still gets its file', async () => {
    const { scan, model } = buildWorkspace();
    const other = scene().addPointCloudEntity({ name: 'other', cloudId: 3, octreeMeta: meta(4, 'Intensity'), cloudSummary: cloud(3, 'C:\\b.las'), recordUndo: true });
    const saved: string[] = [];
    let calls = 0;
    engine.saveCnoriCache = async (_id: never, p: never) => {
      saved.push(p);
      if (++calls === 1) remove(model);
      else if (calls === 2) useHistoryStore.getState().undo();
      return { fileBytes: 1, elapsedMs: 1 };
    };
    engine.saveMesh = async (_id: never, p: never) => (saved.push(p), { elapsedMs: 1 });
    expect(await saveProjectAction()).toBe(true);
    for (const id of [scan, other, model]) expect(saved.some((p) => p.includes(id)), id).toBe(true);
  });

  it('12.3b review F-01: an item that came during the save has no file, so the project does not name it', async () => {
    const { scan, folder } = buildWorkspace();
    let late = '';
    let lateGroup = '';
    engine.saveCnoriCache = async () => {
      late ||= scene().addPointCloudEntity({ name: 'late', cloudId: 9, octreeMeta: meta(9, 'Intensity'), cloudSummary: cloud(9, 'C:\\late.las'), recordUndo: true });
      lateGroup ||= scene().createGroup('Late', [late]);
      return { fileBytes: 1, elapsedMs: 1 };
    };
    expect(await saveProjectAction()).toBe(true);
    expect(manifest!.entities.map((e) => e.id)).not.toContain(late);
    expect(manifest!.childOrder[folder]).toContain(scan);
    expect(JSON.stringify([manifest!.rootOrder, manifest!.childOrder])).not.toContain(`"${late}"`);
    expect(scene().entities[late]).toBeDefined(); // it stays in the scene
    expect(scene().projectDirty).toBe(true); // and still wants to be saved
    expect(await openProjectFromPathAction('C:\\work\\site.cnoriproj')).toBe(true);
  });

  it('12.3b review F-01: only a file the manifest gives to an item is packed, not one a name mentions', () => {
    const json = JSON.stringify({ entities: [{ name: 'assets/a_1_x.cnori' }, { name: 'b', assetEntry: 'assets/a_0_b.cnori' }, null], annotations: [{ label: 'assets/a_2.cnori' }] });
    expect([...assetsInManifest(json)]).toEqual(['assets/a_0_b.cnori']);
    expect(assetsInManifest('{}').size).toBe(0);
  });
});

describe('12.3b review F-06: a project that cannot be opened leaves Recent Files', () => {
  const open = async (reason: string): Promise<string[]> => {
    const forgotten: string[] = [];
    engine.forgetRecentFile = async (p: never) => void forgotten.push(p);
    engine.extractProject = async () => Promise.reject(new Error(reason));
    expect(await openProjectFromPathAction('C:\\work\\broken.cnoriproj')).toBe(false);
    return forgotten;
  };

  it('for the fault of the file only', async () => {
    expect(await open('Not a ComparaNori project: manifest.json is missing')).toEqual(['C:\\work\\broken.cnoriproj']);
    for (const other of ['[engine-unavailable] Native engine stopped', 'bad allocation', 'ENOSPC: no space left on device, write', 'EBUSY: resource busy or locked, open']) {
      expect(await open(other), other).toEqual([]);
    }
  });
});
