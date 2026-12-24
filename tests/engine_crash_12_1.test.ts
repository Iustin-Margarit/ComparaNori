/**
 * 12.1a: after an engine crash, an item from before it must never read or save another file's data.
 * The engine side (ids are never reused across starts) is `idBaseOf` + the Catch2 registry test; here
 * is what the user sees: lost items are refused, and reopening their file puts them back in place.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { CloudSummary, MeshSummary, OctreeMeta } from '@shared/ipc';
import { useHistoryStore } from '@ui/stores/historyStore';
import { isLostItem, useLostItemsStore } from '@ui/stores/lostItems';
import { markNativeEntitiesStale } from '@ui/stores/nativeResources';
import { resolveActiveCloudTarget } from '@ui/stores/activeTarget';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import { operatorClouds } from '@ui/components/pairPicker';
import { pipelineClouds } from '@ui/actions/pipelineActions';
import { engineRestartedNote, planReopen, reopenLostAction } from '@ui/actions/lostItemActions';
import { batchExportSelectionAction, saveProjectAction } from '@ui/actions/projectActions';
import { exportSelectedMeshAction, saveSelectedAction, saveSelectedCnoriAction } from '@ui/actions/workspaceActions';
import { explainError } from '@ui/feedback';

const SW1 = 'C:\\scans\\sw1.ptx';
const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };

const cloud = (id: number, name: string, sourcePath: string, version = 1): CloudSummary =>
  ({ id, name, sourcePath, version, pointCount: 10, globalShift: [0, 0, 0], localBounds: bounds, scalarFieldNames: [], hasLabels: false }) as unknown as CloudSummary;
const octree = (octreeId: number, name: string, sourcePath: string): OctreeMeta =>
  ({ octreeId, name, sourcePath, totalPoints: 10, nodeCount: 1, localBounds: bounds, scalarMin: 0, scalarMax: 1, hasRgb: true, hasIntensity: false, globalShift: [0, 0, 0], nodes: [] }) as unknown as OctreeMeta;

const scene = () => useSceneStore.getState();
const add = (id: number, name: string, sourcePath: string, extra: { parentId?: string; version?: number } = {}) =>
  scene().addPointCloudEntity({
    name,
    cloudId: id,
    octreeMeta: octree(id, name, sourcePath),
    cloudSummary: cloud(id, name, sourcePath, extra.version),
    parentId: extra.parentId ?? null,
  });

/** The engine calls and dialogs an action could reach; anything not listed here would throw. */
let api: Record<string, ReturnType<typeof vi.fn>>;

beforeEach(() => {
  scene().resetStore();
  useToolStore.getState().resetToolStore();
  useLostItemsStore.setState({ ids: new Set() });
  let next = 1_000_001; // the restarted engine's range
  api = {
    bindNextCall: vi.fn(),
    probePly: vi.fn(async () => ({ isMesh: false })),
    probePointFile: vi.fn(async () => ({ estimatedBytes: 1, ramBudgetBytes: 1e9 })),
    loadCloud: vi.fn(async (p: string) => ({ clouds: [cloud(next++, 'sw1', p)], elapsedMs: 1 })),
    buildOctree: vi.fn(async (id: number) => ({ meta: octree(id, 'sw1', SW1), elapsedMs: 1 })),
    saveGisDialog: vi.fn(async () => 'C:\\out.xyz'),
    saveCnoriDialog: vi.fn(async () => 'C:\\out.cnori'),
    saveMeshDialog: vi.fn(async () => 'C:\\out.obj'),
    chooseBatchExportPaths: vi.fn(async () => null),
    beginProjectSave: vi.fn(async () => null),
    saveCloudFile: vi.fn(async () => ({ elapsedMs: 1 })),
    setDirtyState: vi.fn(async () => {}),
  };
  (globalThis as { window?: unknown }).window = { cnori: api };
});

describe('12.1a: items lost in an engine crash', () => {
  it('are refused as operator targets, in pair pickers and in recipes', () => {
    const a = add(1, 'sw1', SW1);
    scene().selectEntity(a);
    expect(resolveActiveCloudTarget(scene().entities, [a]).canRun).toBe(true);
    markNativeEntitiesStale();
    const target = resolveActiveCloudTarget(scene().entities, [a], { allowOctreeOnly: true });
    expect(target).toMatchObject({ status: 'lost', canRun: false });
    expect(target.reason).toContain('Reopen its file');
    expect(operatorClouds(scene().entities, useLostItemsStore.getState().ids)).toEqual([]);
    expect(pipelineClouds(scene().entities)).toEqual([]);
  });

  it('cannot be saved in any way, and the message offers to reopen the file', async () => {
    const a = add(1, 'sw1', SW1);
    const b = add(2, 'sw2', 'C:\\scans\\sw2.ptx');
    const m = scene().addMeshEntity({ name: 'm', meshSummary: { id: 3, name: 'm', sourcePath: 'C:\\m.ply', localBounds: bounds, globalBounds: bounds, globalShift: [0, 0, 0] } as unknown as MeshSummary });
    markNativeEntitiesStale();
    await saveSelectedAction(a);
    await saveSelectedCnoriAction(a);
    await exportSelectedMeshAction(m);
    expect(await batchExportSelectionAction([a, b])).toBe(false);
    expect(await saveProjectAction()).toBe(false);
    for (const dialog of ['saveGisDialog', 'saveCnoriDialog', 'saveMeshDialog', 'chooseBatchExportPaths', 'beginProjectSave', 'saveCloudFile']) {
      expect(api[dialog], dialog).not.toHaveBeenCalled();
    }
    const warns = scene().logs.filter((l) => l.level === 'warn');
    expect(warns).toHaveLength(5);
    expect(warns.every((l) => l.note?.title === 'Nothing was saved' && l.note.action)).toBe(true);
    expect(engineRestartedNote()).toMatchObject({ action: { label: 'Reopen Files' } });
  });

  it('come back in place when their file is reopened; what was made from them does not', async () => {
    const folder = scene().createGroup('Site', []);
    const a = add(1, 'sw1', SW1, { parentId: folder });
    const other = add(2, 'sw1 (Clone)', SW1, { parentId: folder });
    const move = [1, 0, 0, 5, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    scene().renameEntity(a, 'North scan');
    scene().setEntityTransformRaw(a, move);
    useToolStore.getState().setAnnotations([{ entityId: a, label: 'P1', worldXyz: [0, 0, 0] } as never]);
    markNativeEntitiesStale();

    await reopenLostAction([a]);
    const kids = Object.values(scene().entities).filter((e) => e.parentId === folder);
    const back = kids.find((e) => e.name === 'North scan')!;
    expect(back.cloudId).toBe(1_000_001);
    expect(back.transform).toEqual(move);
    expect(isLostItem(back)).toBe(false);
    expect(scene().entities[a]).toBeUndefined();
    expect(scene().childOrder[folder]).toEqual([back.id, other]);
    expect(scene().rootOrder).toEqual([folder]);
    expect(useToolStore.getState().annotations[0].entityId).toBe(back.id);
    expect(isLostItem(scene().entities[other])).toBe(true);
    expect(scene().logs.some((l) => l.level === 'warn' && l.message.includes('could not be brought back'))).toBe(true);
    expect(useHistoryStore.getState().undoStack).toEqual([]);
  });

  it('says so when the points had been changed since the file was opened', async () => {
    const a = add(1, 'sw1', SW1, { version: 3 });
    markNativeEntitiesStale();
    await reopenLostAction([a]);
    expect(scene().logs.at(-1)?.message).toContain('Changes made to the points');
  });

  it('stay lost, untouched, when the file cannot be opened', async () => {
    const a = add(1, 'sw1', SW1);
    markNativeEntitiesStale();
    api.loadCloud.mockRejectedValueOnce(new Error('Failed to open file'));
    await reopenLostAction([a]);
    expect(isLostItem(scene().entities[a])).toBe(true);
    expect(Object.keys(scene().entities)).toEqual([a]);
  });

  it('are reopened with their project when they came from one', () => {
    const p = 'C:\\Users\\me\\AppData\\Local\\Temp\\cnori-proj-open-Ab1\\assets\\a_0.cnori';
    const a = add(1, 'sw1', p);
    markNativeEntitiesStale();
    expect(planReopen(scene().entities, 'C:\\site.cnoriproj', [a])).toEqual({ kind: 'project', paths: ['C:\\site.cnoriproj'] });
    expect(planReopen(scene().entities, null, [a])).toBeNull(); // the unpacked copy is gone
  });

  it('are explained in plain words if a call reaches the engine anyway (BL-130)', () => {
    for (const raw of ['Cloud ID not found', 'Octree ID not found', 'Mesh ID not found']) {
      expect(explainError(raw)).toMatchObject({ hint: expect.stringContaining('open the file again') });
    }
  });
});
