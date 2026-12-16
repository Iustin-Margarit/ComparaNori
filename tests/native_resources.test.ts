/**
 * H-07: the UI releases a deleted entity's native cloud / octree / mesh once no history command can
 * bring it back, releases an octree replaced by a rebuild at once, and never touches an id it has
 * not seen on an entity (a job's freshly created, not yet mounted object).
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { installNativeResourceGc, mountRebuiltOctree } from '@ui/stores/nativeResources';
import type { MeshSummary, OctreeMeta } from '@shared/ipc';
import type { EngineEvent } from '@shared/engineProtocol';

function meta(octreeId: number): OctreeMeta {
  return {
    octreeId,
    name: `oct${octreeId}`,
    sourcePath: '',
    totalPoints: 10,
    nodeCount: 1,
    maxDepth: 0,
    payloadBytes: 200,
    localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true },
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

function mesh(id: number): MeshSummary {
  return {
    id,
    name: `mesh${id}`,
    localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true },
  } as unknown as MeshSummary;
}

const released: string[] = [];
let engineListener: ((ev: EngineEvent) => void) | null = null;
let uninstall: () => void = () => {};
const flush = () => new Promise((r) => setTimeout(r, 0));

const scene = () => useSceneStore.getState();
const history = () => useHistoryStore.getState();
const addCloud = (cloudId: number | null, octreeId: number, parentId: string | null = null) =>
  scene().addPointCloudEntity({ name: `c${cloudId}`, cloudId, octreeMeta: meta(octreeId), parentId });

describe('H-07: native release of unreachable entity data', () => {
  beforeEach(() => {
    scene().resetStore();
    useHistoryStore.setState({ maxEntries: 100 });
    released.length = 0;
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
    scene().resetStore();
  });

  it('BL-076 review F-01: a failed or cancelled verifying open leaves no history and is released at once', async () => {
    const pending = scene().addPointCloudEntity({ name: 'bad', cloudId: null, octreeMeta: meta(41), recordUndo: false });
    await flush();
    expect(history().undoStack).toHaveLength(0);
    scene().discardEntity(pending);
    await flush();
    expect(scene().entities[pending]).toBeUndefined();
    expect(released).toEqual(['octree41']); // nothing retains it
    expect(history().undoStack).toHaveLength(0);
    expect(history().undo()).toBeNull(); // nothing can bring it back
    expect(scene().entities[pending]).toBeUndefined();
  });

  it('BL-076 review F-01: a verified open records its Add step, with the cloud', async () => {
    const eid = scene().addPointCloudEntity({ name: 'ok', cloudId: null, octreeMeta: meta(42), recordUndo: false });
    const summary = { id: 7, pointCount: 10, scalarFieldNames: [] } as unknown as Parameters<
      ReturnType<typeof scene>['attachVerifiedCloud']
    >[2];
    expect(scene().attachVerifiedCloud(eid, 42, summary, [])).toBe(true);
    expect(scene().recordEntityAdd(eid)).toBe(true);
    expect(history().undoStack.map((c) => c.label)).toEqual(['Add ok']);
    await flush();
    history().undo();
    await flush();
    expect(scene().entities[eid]).toBeUndefined();
    expect(released).toEqual([]); // the Add can be redone
    history().redo();
    expect(scene().entities[eid].cloudId).toBe(7);
    expect(scene().rootOrder).toContain(eid);
    history().undo();
    history().clear();
    await flush();
    expect(released.sort()).toEqual(['cloud7', 'octree42']);
    expect(scene().recordEntityAdd('ent-gone')).toBe(false);
  });

  it('keeps a deleted entity alive while the delete can be undone, then releases it', async () => {
    const a = addCloud(1, 11);
    addCloud(2, 12);
    await flush();
    scene().removeEntities([a]);
    await flush();
    expect(released).toEqual([]);
    history().undo();
    await flush();
    expect(scene().entities[a]?.cloudId).toBe(1);
    history().redo();
    await flush();
    expect(released).toEqual([]);
    history().clear();
    await flush();
    expect(released.sort()).toEqual(['cloud1', 'octree11']);
    // The surviving entity's data is untouched.
    expect(released).not.toContain('cloud2');
  });

  it('releases once the delete falls off the bounded undo stack', async () => {
    useHistoryStore.setState({ maxEntries: 2 });
    const a = addCloud(1, 11);
    const b = addCloud(2, 12);
    await flush();
    scene().removeEntities([a]);
    scene().renameEntity(b, 'x');
    await flush();
    expect(released).toEqual([]);
    scene().renameEntity(b, 'y'); // pushes the delete out of the 2-entry history
    await flush();
    expect(released.sort()).toEqual(['cloud1', 'octree11']);
  });

  it('releases an undone add when a new command clears the redo stack', async () => {
    const a = addCloud(1, 11);
    const b = addCloud(2, 12);
    await flush();
    history().undo(); // removes b; its "Add" command on the redo stack still retains it
    await flush();
    expect(released).toEqual([]);
    scene().renameEntity(a, 'x'); // clears redo
    await flush();
    expect(released.sort()).toEqual(['cloud2', 'octree12']);
    expect(scene().entities[b]).toBeUndefined();
  });

  it('releases an octree replaced by a rebuild at once, but not the cloud', async () => {
    const a = addCloud(1, 11);
    await flush();
    const summary = { id: 1 } as unknown as Parameters<ReturnType<typeof scene>['updateCloudEntityData']>[1];
    scene().updateCloudEntityData(a, summary, meta(21));
    await flush();
    expect(released).toEqual(['octree11']);
  });

  it('undo / redo after a rebuild restore the rebuilt octree, never the released one', async () => {
    const summary = { id: 1 } as unknown as Parameters<ReturnType<typeof scene>['updateCloudEntityData']>[1];
    const a = addCloud(1, 11);
    await flush();
    scene().updateCloudEntityData(a, summary, meta(21));
    await flush();
    history().undo(); // undo the add
    history().redo();
    expect(scene().entities[a]?.octreeMeta?.octreeId).toBe(21);

    scene().removeEntities([a]);
    history().undo(); // undo the delete
    scene().updateCloudEntityData(a, summary, meta(31));
    await flush();
    expect(released).toContain('octree21'); // freed at once: no command can restore it
    history().redo(); // delete again
    history().undo();
    await flush();
    expect(scene().entities[a]?.octreeMeta?.octreeId).toBe(31);
    expect(released.sort()).toEqual(['octree11', 'octree21']);
  });

  it('releases meshes, group descendants and mmap-backed octrees; resetStore releases everything', async () => {
    const m = scene().addMeshEntity({ name: 'm', meshSummary: mesh(5) });
    const c1 = addCloud(1, 11);
    const c2 = addCloud(null, 13); // opened .cnori: octree only
    await flush();
    const g = scene().createGroup('g', [c1, c2]);
    scene().removeEntities([g, m]);
    history().clear();
    await flush();
    expect(released.sort()).toEqual(['cloud1', 'mesh5', 'octree11', 'octree13']);

    released.length = 0;
    addCloud(3, 14);
    await flush();
    scene().resetStore();
    await flush();
    expect(released.sort()).toEqual(['cloud3', 'octree14']);
  });

  it('keeps data shared with a surviving entity and never touches ids it has not seen', async () => {
    const a = addCloud(1, 11);
    addCloud(1, 12); // same cloud, its own octree
    await flush();
    scene().removeEntities([a]);
    history().clear();
    await flush();
    expect(released).toEqual(['octree11']);

    // A job's new cloud (id 7) that is not on an entity yet: no sweep may release it.
    released.length = 0;
    scene().renameEntity(Object.keys(scene().entities)[0], 'z');
    history().clear();
    await flush();
    expect(released).toEqual([]);
  });

  it('after an engine restart, deleting a pre-restart entity never frees the reused ids of the new engine', async () => {
    const old = addCloud(1, 11);
    const oldDeleted = addCloud(2, 12);
    await flush();
    scene().removeEntities([oldDeleted]); // its delete is on the undo stack across the restart
    engineListener!({ type: 'restarted', reason: 'test', generation: 2 });
    // The new engine reuses ids: a load has just created cloud 1 / octree 11, not mounted yet.
    const other = addCloud(5, 15);
    await flush(); // a sweep runs while the stale entities still exist
    scene().removeEntities([old]);
    history().clear(); // drops both pre-restart deletes
    await flush();
    expect(released).toEqual([]);
    // New-engine entities are tracked normally.
    const fresh = addCloud(1, 11);
    await flush();
    scene().removeEntities([fresh, other]);
    history().clear();
    await flush();
    expect(released.sort()).toEqual(['cloud1', 'cloud5', 'octree11', 'octree15']);
  });
  it('releases ids mounted and dropped within one tick (no sweep in between)', async () => {
    const summary = { id: 1 } as unknown as Parameters<ReturnType<typeof scene>['updateCloudEntityData']>[1];
    const a = addCloud(1, 11);
    scene().updateCloudEntityData(a, summary, meta(21)); // same tick: 11 replaced before any sweep
    const b = addCloud(2, 12);
    scene().removeEntities([b]);
    history().clear(); // same tick: b gone from scene and history
    await flush();
    expect(released.sort()).toEqual(['cloud2', 'octree11', 'octree12']);
  });

  it('an octree rebuilt for an entity deleted during the build is released at once', async () => {
    const summary = { id: 1 } as unknown as Parameters<ReturnType<typeof scene>['updateCloudEntityData']>[1];
    const a = addCloud(1, 11);
    await flush();
    expect(mountRebuiltOctree(a, summary, meta(21))).toBe(true);
    await flush();
    expect(released).toEqual(['octree11']);
    scene().removeEntities([a]);
    expect(mountRebuiltOctree(a, summary, meta(31))).toBe(false); // build finished after the delete
    await flush();
    expect(released).toEqual(['octree11', 'octree31']);
  });
});
