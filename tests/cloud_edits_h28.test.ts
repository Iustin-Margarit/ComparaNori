/**
 * H-28: a native edit of a cloud is an undoable step. Undo / redo move the engine's head between
 * the two retained versions and remount the matching summary and octree; both octrees and both
 * versions stay alive while the step is in the history and are released when it leaves.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { installNativeResourceGc, markNativeEntitiesStale } from '@ui/stores/nativeResources';
import { commitCloudEdit, setRestoreCloudVersion, trackedEngineHeadCount } from '@ui/actions/cloudEdits';
import type { CloudSummary, OctreeMeta } from '@shared/ipc';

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

function summary(id: number, version: number, fields: string[] = []): CloudSummary {
  return {
    id,
    version,
    name: `c${id}`,
    scalarFieldNames: fields,
    pointCount: 10,
  } as unknown as CloudSummary;
}

const released: string[] = [];
const restores: string[] = [];
let failRestore = false;
let uninstall: () => void = () => {};
const flush = () => new Promise((r) => setTimeout(r, 0));
const scene = () => useSceneStore.getState();
const history = () => useHistoryStore.getState();

describe('H-28: undoable native cloud edits', () => {
  beforeEach(() => {
    scene().resetStore();
    useHistoryStore.setState({ maxEntries: 100 });
    released.length = 0;
    restores.length = 0;
    failRestore = false;
    setRestoreCloudVersion(async (cloudId, version) => {
      restores.push(`cloud${cloudId}@v${version}`);
      if (failRestore) throw new Error('released to stay within the RAM budget');
      return summary(cloudId, version);
    });
    uninstall = installNativeResourceGc({
      removeCloud: (id) => (released.push(`cloud${id}`), true),
      removeOctree: (id) => (released.push(`octree${id}`), true),
      removeMesh: (id) => (released.push(`mesh${id}`), true),
      releaseCloudVersions: (id, versions) => (released.push(`cloud${id}@v${versions.join(',')}`), versions.length),
    });
  });

  afterEach(() => {
    uninstall();
    setRestoreCloudVersion(null);
    scene().resetStore();
  });

  it('undo / redo restore the engine version and remount summary and octree', async () => {
    const eid = scene().addPointCloudEntity({
      name: 'scan',
      cloudId: 7,
      octreeMeta: meta(70),
      cloudSummary: summary(7, 1),
      recordUndo: false,
    });
    await flush();

    // A C2C run committed version 2 and rebuilt the octree (71).
    expect(commitCloudEdit(eid, 'C2C distance scan', { cloudSummary: summary(7, 2, ['C2C']), octreeMeta: meta(71) })).toBe(true);
    await flush();
    expect(scene().entities[eid].cloudSummary?.version).toBe(2);
    expect(scene().entities[eid].octreeMeta?.octreeId).toBe(71);
    expect(restores).toEqual([]); // the first execute only mounts: the engine head is already v2
    expect(released).toEqual([]); // the old octree stays: undo needs it

    history().undo();
    await flush();
    expect(restores).toEqual(['cloud7@v1']);
    expect(scene().entities[eid].cloudSummary?.version).toBe(1);
    expect(scene().entities[eid].cloudSummary?.scalarFieldNames).toEqual([]);
    expect(scene().entities[eid].octreeMeta?.octreeId).toBe(70);
    expect(released).toEqual([]);

    history().redo();
    await flush();
    expect(restores).toEqual(['cloud7@v1', 'cloud7@v2']);
    expect(scene().entities[eid].cloudSummary?.version).toBe(2);
    expect(scene().entities[eid].octreeMeta?.octreeId).toBe(71);

    // The step leaves the history: the replaced version and its octree are released; the head
    // (v2) and its octree stay with the entity.
    history().clear();
    await flush();
    expect(released.sort()).toEqual(['cloud7@v1', 'octree70']);
  });

  it('a new step after an undo releases the undone version', async () => {
    const eid = scene().addPointCloudEntity({
      name: 'scan',
      cloudId: 3,
      octreeMeta: meta(30),
      cloudSummary: summary(3, 1),
      recordUndo: false,
    });
    commitCloudEdit(eid, 'Normals', { cloudSummary: summary(3, 2) });
    await flush();
    history().undo(); // head back to v1
    await flush();
    // SF calc on v1 commits v3: the redo of "Normals" (v2) is gone.
    commitCloudEdit(eid, 'SF calc', { cloudSummary: summary(3, 3, ['s']) });
    await flush();
    expect(released).toEqual(['cloud3@v2']);
    expect(history().undoStack.map((c) => c.label)).toEqual(['SF calc']);
  });

  it('an undo whose version the engine evicted logs an error', async () => {
    const eid = scene().addPointCloudEntity({
      name: 'scan',
      cloudId: 4,
      octreeMeta: meta(40),
      cloudSummary: summary(4, 5),
      recordUndo: false,
    });
    commitCloudEdit(eid, 'Bake transform scan', { cloudSummary: summary(4, 6), octreeMeta: meta(41) });
    failRestore = true;
    history().undo();
    await flush();
    await flush();
    const last = scene().logs[scene().logs.length - 1];
    expect(last.level).toBe('error');
    expect(last.message).toMatch(/Undo "Bake transform scan" failed: .*RAM budget/);
    // The engine head is still v6: the entity shows v6 and its octree, not the step it could not reach.
    expect(scene().entities[eid].cloudSummary?.version).toBe(6);
    expect(scene().entities[eid].octreeMeta?.octreeId).toBe(41);
  });

  it('review F-03: the restore is sent before undo() returns', () => {
    const eid = scene().addPointCloudEntity({
      name: 'scan',
      cloudId: 11,
      octreeMeta: meta(110),
      cloudSummary: summary(11, 1),
      recordUndo: false,
    });
    commitCloudEdit(eid, 'Normals', { cloudSummary: summary(11, 2) });
    history().undo();
    // No await: an engine call made now must queue behind the restore on the RPC port.
    expect(restores).toEqual(['cloud11@v1']);
    history().redo();
    expect(restores).toEqual(['cloud11@v1', 'cloud11@v2']);
  });

  it('review F-08: two failed undos in a row leave the display on the version the engine holds', async () => {
    const eid = scene().addPointCloudEntity({
      name: 'scan',
      cloudId: 12,
      octreeMeta: meta(120),
      cloudSummary: summary(12, 1),
      recordUndo: false,
    });
    commitCloudEdit(eid, 'Bake transform A', { cloudSummary: summary(12, 2), octreeMeta: meta(121) });
    commitCloudEdit(eid, 'Bake transform B', { cloudSummary: summary(12, 3), octreeMeta: meta(122) });
    failRestore = true; // v1 and v2 were both evicted; the engine head stays v3
    history().undo();
    history().undo();
    await flush();
    await flush();
    expect(scene().entities[eid].cloudSummary?.version).toBe(3);
    expect(scene().entities[eid].octreeMeta?.octreeId).toBe(122);
  });

  it('review F-08: a failed undo after a successful one shows the restored version', async () => {
    const eid = scene().addPointCloudEntity({
      name: 'scan',
      cloudId: 13,
      octreeMeta: meta(130),
      cloudSummary: summary(13, 1),
      recordUndo: false,
    });
    commitCloudEdit(eid, 'A', { cloudSummary: summary(13, 2), octreeMeta: meta(131) });
    commitCloudEdit(eid, 'B', { cloudSummary: summary(13, 3), octreeMeta: meta(132) });
    setRestoreCloudVersion(async (cloudId, version) => {
      restores.push(`cloud${cloudId}@v${version}`);
      if (version === 1) throw new Error('released to stay within the RAM budget');
      return summary(cloudId, version);
    });
    history().undo(); // to v2: succeeds
    history().undo(); // to v1: evicted
    await flush();
    await flush();
    expect(restores).toEqual(['cloud13@v2', 'cloud13@v1']);
    expect(scene().entities[eid].cloudSummary?.version).toBe(2);
    expect(scene().entities[eid].octreeMeta?.octreeId).toBe(131);
  });

  it('review F-06: commit, undo and commit within one tick still release the dropped version', async () => {
    const eid = scene().addPointCloudEntity({
      name: 'scan',
      cloudId: 14,
      octreeMeta: meta(140),
      cloudSummary: summary(14, 1),
      recordUndo: false,
    });
    await flush();
    commitCloudEdit(eid, 'Normals', { cloudSummary: summary(14, 2) });
    history().undo();
    commitCloudEdit(eid, 'SF calc', { cloudSummary: summary(14, 3, ['s']) });
    await flush();
    expect(released).toEqual(['cloud14@v2']);
  });

  it('review F-09: a step from before an engine restart never touches the cloud that reuses its id', async () => {
    // Engine 1: cloud #1 on entity A, edited v1 -> v2.
    const a = scene().addPointCloudEntity({
      name: 'A',
      cloudId: 1,
      octreeMeta: meta(10),
      cloudSummary: summary(1, 1),
      recordUndo: false,
    });
    commitCloudEdit(a, 'Edit A', { cloudSummary: summary(1, 2), octreeMeta: meta(11) });
    await flush();
    markNativeEntitiesStale(); // the engine restarted; the new one reuses cloud id 1

    // Engine 2: cloud #1 on entity B, edited v1 -> v2.
    const b = scene().addPointCloudEntity({
      name: 'B',
      cloudId: 1,
      octreeMeta: meta(20),
      cloudSummary: summary(1, 1),
      recordUndo: false,
    });
    commitCloudEdit(b, 'Edit B', { cloudSummary: summary(1, 2), octreeMeta: meta(21) });
    history().undo(); // B back to v1: sent
    history().undo(); // A's step: must not be sent to the new engine
    await flush();
    expect(restores).toEqual(['cloud1@v1']);
    expect(scene().logs[scene().logs.length - 1].message).toMatch(/Undo "Edit A" is not possible: the native engine restarted/);

    // Redoing B fails (v2 evicted): B shows its own v1 and octree, never A's.
    history().redo(); // A's step: skipped again
    failRestore = true;
    history().redo(); // B's step
    await flush();
    await flush();
    expect(restores).toEqual(['cloud1@v1', 'cloud1@v2']);
    expect(scene().entities[b].cloudSummary?.version).toBe(1);
    expect(scene().entities[b].octreeMeta?.octreeId).toBe(20);
  });

  it('review F-09: tracking of deleted entities is pruned on the next commit', async () => {
    const ids = [21, 22].map((cloudId) =>
      scene().addPointCloudEntity({
        name: `c${cloudId}`,
        cloudId,
        octreeMeta: meta(cloudId * 10),
        cloudSummary: summary(cloudId, 1),
        recordUndo: false,
      })
    );
    commitCloudEdit(ids[0], 'Edit 1', { cloudSummary: summary(21, 2) });
    expect(trackedEngineHeadCount()).toBe(1);
    scene().removeEntities([ids[0]]);
    commitCloudEdit(ids[1], 'Edit 2', { cloudSummary: summary(22, 2) });
    expect(trackedEngineHeadCount()).toBe(1);
  });

  it('review F-10: after a prune, a failed undo shows what the entity showed, not a state of the step', async () => {
    const a = scene().addPointCloudEntity({
      name: 'A',
      cloudId: 31,
      octreeMeta: meta(310),
      cloudSummary: summary(31, 1),
      recordUndo: false,
    });
    const b = scene().addPointCloudEntity({
      name: 'B',
      cloudId: 32,
      octreeMeta: meta(320),
      cloudSummary: summary(32, 1),
      recordUndo: false,
    });
    commitCloudEdit(a, 'A1', { cloudSummary: summary(31, 2), octreeMeta: meta(311) });
    commitCloudEdit(a, 'A2', { cloudSummary: summary(31, 3), octreeMeta: meta(312) });
    failRestore = true; // v1 and v2 evicted
    history().undo(); // A2 fails: A stays on v3
    await flush();
    await flush();
    expect(scene().entities[a].cloudSummary?.version).toBe(3);
    failRestore = false;
    scene().removeEntities([a]); // recorded: clears the redo of A2
    commitCloudEdit(b, 'B1', { cloudSummary: summary(32, 2) }); // prunes A's tracking
    history().undo(); // B1
    history().undo(); // the delete: A is back, showing v3
    await flush();
    expect(scene().entities[a].cloudSummary?.version).toBe(3);
    failRestore = true;
    history().undo(); // A1 (v2 -> v1): v1 evicted
    await flush();
    await flush();
    expect(scene().entities[a].cloudSummary?.version).toBe(3);
    expect(scene().entities[a].octreeMeta?.octreeId).toBe(312);
  });

  it('an entity deleted while the edit ran gets no step, and its rebuilt octree is released', async () => {
    const eid = scene().addPointCloudEntity({
      name: 'gone',
      cloudId: 9,
      octreeMeta: meta(90),
      cloudSummary: summary(9, 1),
      recordUndo: false,
    });
    await flush();
    scene().removeEntities([eid]);
    history().clear();
    await flush();
    released.length = 0;
    expect(commitCloudEdit(eid, 'ICP', { cloudSummary: summary(9, 2), octreeMeta: meta(91) })).toBe(false);
    await flush();
    expect(released).toEqual(['octree91']);
    expect(history().undoStack).toEqual([]);
  });
});
