import { beforeEach, describe, expect, it } from 'vitest';
import {
  buildTrsMatrix4,
  defaultDisplayForOctree,
  IDENTITY_MAT4,
  invertAffineMat4,
  isEntityEffectivelyVisible,
  multiplyMat4RowMajor,
  parseMatrix4Text,
  useSceneStore,
} from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { configureJobBridge, useJobStore } from '@ui/stores/jobStore';
import type { OctreeMeta } from '@shared/ipc';

function mockOctreeMeta(id: number, name: string): OctreeMeta {
  return {
    octreeId: id,
    name,
    sourcePath: '',
    totalPoints: 1000,
    nodeCount: 1,
    maxDepth: 0,
    payloadBytes: 20_000,
    localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 10, maxY: 10, maxZ: 10, valid: true },
    rootSize: 10,
    scalarMin: 0.1,
    scalarMax: 0.9,
    hasRgb: true,
    hasIntensity: true,
    isMmapBacked: false,
    globalShift: [0, 0, 0],
    nodes: [],
  };
}

describe('SceneStore + Undo/Redo HistoryStore + Matrix Utilities', () => {
  beforeEach(() => {
    useSceneStore.getState().resetStore();
  });

  it('parses CloudCompare Console 4x4 matrix text (including timestamp prefix) and inverts accurately', () => {
    const ccText = `[14:26:09] -0.962065247612 -0.272819448531 -0.000088545510 -4.214836863090
0.272813762257 -0.962042996194 -0.006776768923 2.874168867798
0.001763649772 -0.006543850306 0.999977033518 0.020075408084
0.000000000000 0.000000000000 0.000000000000 1.000000000000`;
    const mat = parseMatrix4Text(ccText);
    expect(mat).not.toBeNull();
    expect(mat![3]).toBeCloseTo(-4.2148368, 5);
    expect(mat![7]).toBeCloseTo(2.8741688, 5);

    const inv = invertAffineMat4(mat!);
    expect(inv).not.toBeNull();
    const prod = multiplyMat4RowMajor(mat!, inv!);
    for (let i = 0; i < 16; ++i) {
      expect(prod[i]).toBeCloseTo(IDENTITY_MAT4[i], 5);
    }
  });

  it('supports full Undo/Redo across add, visibility, rename, transform, group, and delete', () => {
    const store = useSceneStore.getState();
    const hist = useHistoryStore.getState();

    const id1 = store.addPointCloudEntity({
      name: 'sw1',
      cloudId: 1,
      octreeMeta: mockOctreeMeta(1, 'sw1'),
    });
    const id2 = store.addPointCloudEntity({
      name: 'sw2',
      cloudId: 2,
      octreeMeta: mockOctreeMeta(2, 'sw2'),
    });

    // Visibility toggle + Undo/Redo
    useSceneStore.getState().toggleVisibility(id1);
    expect(useSceneStore.getState().entities[id1].visible).toBe(false);
    useHistoryStore.getState().undo();
    expect(useSceneStore.getState().entities[id1].visible).toBe(true);
    useHistoryStore.getState().redo();
    expect(useSceneStore.getState().entities[id1].visible).toBe(false);
    useHistoryStore.getState().undo();

    // Rename + Transform + Undo
    useSceneStore.getState().renameEntity(id2, 'sw2_aligned');
    expect(useSceneStore.getState().entities[id2].name).toBe('sw2_aligned');

    const delta = buildTrsMatrix4(5, -3, 1, 0, 0, 90);
    useSceneStore.getState().applyMatrixTransform(id2, delta);
    expect(useSceneStore.getState().entities[id2].transform[3]).toBeCloseTo(5, 5);
    useHistoryStore.getState().undo();
    expect(useSceneStore.getState().entities[id2].transform[3]).toBeCloseTo(0, 5);

    // Group + inherited visibility
    const grpId = useSceneStore.getState().createGroup('Room Scans', [id1, id2]);
    useSceneStore.getState().toggleVisibility(grpId);
    expect(isEntityEffectivelyVisible(useSceneStore.getState().entities, id1)).toBe(false);
    useHistoryStore.getState().undo();
    expect(isEntityEffectivelyVisible(useSceneStore.getState().entities, id1)).toBe(true);

    // Delete + Undo instant restore
    useSceneStore.getState().removeEntities([grpId]);
    expect(Object.keys(useSceneStore.getState().entities)).toHaveLength(0);
    useHistoryStore.getState().undo();
    expect(Object.keys(useSceneStore.getState().entities)).toHaveLength(3);
    expect(hist.undoStack.length).toBeGreaterThanOrEqual(0);
  });

  it('tracks background jobs lifecycle cleanly in JobStore (H-02: cancel is confirmed by the engine)', () => {
    const js = useJobStore.getState();
    const cancelRequests: string[] = [];
    configureJobBridge({ cancel: async (id) => (cancelRequests.push(id), true) });
    let cancelledFlag = false;
    const jid = js.startJob('Load sw1.ptx', 'Reading', () => {
      cancelledFlag = true;
    });
    js.updateJob(jid, { progress: 0.5, stage: 'Indexing' });
    js.cancelJob(jid);
    expect(cancelledFlag).toBe(true);
    expect(cancelRequests).toEqual([jid]);
    // Not cancelled until the native call actually rejects.
    expect(useJobStore.getState().jobs[0].status).toBe('cancelling');
    js.failJob(jid, '[cancelled] Load cancelled');
    expect(useJobStore.getState().jobs[0].status).toBe('cancelled');
    js.clearCompleted();
    expect(useJobStore.getState().jobs).toHaveLength(0);
    configureJobBridge({ cancel: null });
  });

  it('JobStore shows indeterminate progress until the engine reports real progress (H-03)', () => {
    const js = useJobStore.getState();
    const jid = js.startJob('Normals', 'Estimating');
    const job0 = useJobStore.getState().jobs.find((j) => j.id === jid)!;
    expect(job0.indeterminate).toBe(true);
    expect(job0.progress).toBe(0);

    js.applyJobEvent(jid, { type: 'started', cancellable: false });
    expect(useJobStore.getState().jobs.find((j) => j.id === jid)!.cancellable).toBe(false);

    js.applyJobEvent(jid, { type: 'progress', progress: 0.4, stage: 'Sorting Morton codes' });
    js.applyJobEvent(jid, { type: 'progress', progress: 0.3, stage: 'late event' }); // never goes backwards
    const job1 = useJobStore.getState().jobs.find((j) => j.id === jid)!;
    expect(job1.indeterminate).toBe(false);
    expect(job1.progress).toBeCloseTo(0.4);

    js.finishJob(jid);
    js.applyJobEvent(jid, { type: 'progress', progress: 0.9, stage: 'stale' }); // ignored after completion
    const done = useJobStore.getState().jobs.find((j) => j.id === jid)!;
    expect(done.status).toBe('done');
    expect(done.stage).toBe('Completed');

    const failed = js.startJob('C2C', 'Comparing');
    js.failJob(failed, 'Cloud ID not found');
    expect(useJobStore.getState().jobs.find((j) => j.id === failed)!.status).toBe('error');
    js.clearCompleted();
  });

  it('defaults intensity-only laser scans to grayscale reflectance and RGB scans to auto', () => {
    const rgbMeta = mockOctreeMeta(1, 'rgb_scan');
    const dispRgb = defaultDisplayForOctree(rgbMeta);
    expect(dispRgb.colorMode).toBe('auto');
    expect(dispRgb.colorRamp).toBe('bgyr');

    const ptxMeta: OctreeMeta = { ...mockOctreeMeta(2, 'sw2'), hasRgb: false, hasIntensity: true };
    const dispPtx = defaultDisplayForOctree(ptxMeta);
    expect(dispPtx.colorMode).toBe('scalar');
    expect(dispPtx.colorRamp).toBe('grayscale');

    const bareMeta: OctreeMeta = { ...mockOctreeMeta(3, 'xyz_only'), hasRgb: false, hasIntensity: false };
    expect(defaultDisplayForOctree(bareMeta).colorRamp).toBe('bgyr');
  });
});
