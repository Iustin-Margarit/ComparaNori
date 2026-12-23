import { beforeEach, describe, expect, it, vi } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import type { CloudSummary, OctreeMeta } from '@shared/ipc';
import {
  canMoveEntities,
  getOrderedChildIds,
  isDescendantOf,
  isEntityEffectivelyVisible,
  pruneNestedIds,
  useSceneStore,
} from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { openFilesAction } from '@ui/actions/workspaceActions';

function makeMeta(id: number, name: string): OctreeMeta {
  return {
    octreeId: id,
    name,
    sourcePath: '',
    totalPoints: 1000,
    nodeCount: 1,
    maxDepth: 0,
    payloadBytes: 16000,
    localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true },
    rootSize: 1,
    scalarMin: 0,
    scalarMax: 1,
    hasRgb: true,
    hasIntensity: false,
    isMmapBacked: false,
    globalShift: [0, 0, 0],
    nodes: [
      {
        id: 0,
        parentId: -1,
        firstChild: -1,
        childCount: 0,
        level: 0,
        pointCount: 1000,
        subtreePoints: 1000,
        cx: 0.5,
        cy: 0.5,
        cz: 0.5,
        radius: 0.866,
        spacing: 0.1,
      },
    ],
  };
}

function addCloud(name: string, cid: number, parentId: string | null = null): string {
  return useSceneStore.getState().addPointCloudEntity({
    name,
    cloudId: cid,
    octreeMeta: makeMeta(cid, name),
    parentId,
    recordUndo: true,
  });
}

describe('CloudCompare-style DB Tree upgrades', () => {
  beforeEach(() => {
    useSceneStore.getState().resetStore();
    useHistoryStore.getState().clear();
  });

  it('reparents and reorders entities with moveEntities and restores cleanly on undo/redo', () => {
    const a = addCloud('ScanA', 1);
    const b = addCloud('ScanB', 2);
    const c = addCloud('ScanC', 3);
    const g = useSceneStore.getState().createGroup('Folder1', [b]);
    useSceneStore.getState().toggleExpanded(g); // collapse folder
    expect(useSceneStore.getState().entities[g].expanded).toBe(false);

    // Move ScanA into collapsed Folder1: auto-expands Folder1
    expect(useSceneStore.getState().moveEntities([a], g, null)).toBe(true);
    let s = useSceneStore.getState();
    expect(s.entities[a].parentId).toBe(g);
    expect(s.entities[g].expanded).toBe(true);
    expect(getOrderedChildIds(s.entities, s.childOrder, g)).toEqual([b, a]);
    expect(s.rootOrder).toEqual([g, c]);

    // Reorder children inside Folder1 (move ScanA before ScanB)
    expect(useSceneStore.getState().moveEntities([a], g, { refId: b, position: 'before' })).toBe(true);
    s = useSceneStore.getState();
    expect(getOrderedChildIds(s.entities, s.childOrder, g)).toEqual([a, b]);

    // No-op move returns false and does not add an undo entry
    const undoDepthBefore = useHistoryStore.getState().undoStack.length;
    expect(useSceneStore.getState().moveEntities([a], g, { refId: b, position: 'before' })).toBe(false);
    expect(useHistoryStore.getState().undoStack.length).toBe(undoDepthBefore);

    // Move ScanA back out to root before Folder1
    expect(useSceneStore.getState().moveEntities([a], null, { refId: g, position: 'before' })).toBe(true);
    s = useSceneStore.getState();
    expect(s.entities[a].parentId).toBeNull();
    expect(s.rootOrder).toEqual([a, g, c]);

    // Undo 3 moves -> returns to original collapsed state and order
    useHistoryStore.getState().undo();
    useHistoryStore.getState().undo();
    useHistoryStore.getState().undo();
    s = useSceneStore.getState();
    expect(s.entities[a].parentId).toBeNull();
    expect(s.entities[g].expanded).toBe(false);
    expect(s.rootOrder).toEqual([a, g, c]);
    expect(getOrderedChildIds(s.entities, s.childOrder, g)).toEqual([b]);

    // Redo restores the auto-expanded move
    useHistoryStore.getState().redo();
    s = useSceneStore.getState();
    expect(s.entities[a].parentId).toBe(g);
    expect(s.entities[g].expanded).toBe(true);
  });

  it('prevents folder cycles and preserves nested children when dragging a folder + child together', () => {
    const a = addCloud('ScanA', 1);
    const b = addCloud('ScanB', 2);
    const inner = useSceneStore.getState().createGroup('Inner', [a]);
    const outer = useSceneStore.getState().createGroup('Outer', [inner]);
    const other = useSceneStore.getState().createGroup('Other', [b]);

    expect(isDescendantOf(useSceneStore.getState().entities, a, outer)).toBe(true);
    expect(canMoveEntities(useSceneStore.getState().entities, [outer], outer)).toBe(false);
    expect(canMoveEntities(useSceneStore.getState().entities, [outer], inner)).toBe(false);
    expect(useSceneStore.getState().moveEntities([outer], inner)).toBe(false);

    // Dragging [outer, a] into `other` keeps `a` inside `inner`, not flattened into `other`
    expect(pruneNestedIds(useSceneStore.getState().entities, [outer, a])).toEqual([outer]);
    expect(useSceneStore.getState().moveEntities([outer, a], other)).toBe(true);
    const s = useSceneStore.getState();
    expect(s.entities[outer].parentId).toBe(other);
    expect(s.entities[inner].parentId).toBe(outer);
    expect(s.entities[a].parentId).toBe(inner);
  });

  it('ungroups a folder in place without deleting clouds and supports undo/redo', () => {
    const a = addCloud('ScanA', 1);
    const b = addCloud('ScanB', 2);
    const c = addCloud('ScanC', 3);
    const d = addCloud('ScanD', 4);
    const g = useSceneStore.getState().createGroup('Scans', [b, c]);
    expect(useSceneStore.getState().rootOrder).toEqual([a, g, d]);

    expect(useSceneStore.getState().ungroupEntity(g)).toBe(true);
    let s = useSceneStore.getState();
    expect(s.entities[g]).toBeUndefined();
    expect(s.entities[b].parentId).toBeNull();
    expect(s.entities[c].parentId).toBeNull();
    expect(s.rootOrder).toEqual([a, b, c, d]);
    expect(s.selectedIds).toEqual([b, c]);

    // Undo restores the folder and its children
    useHistoryStore.getState().undo();
    s = useSceneStore.getState();
    expect(s.entities[g]?.kind).toBe('group');
    expect(s.entities[b].parentId).toBe(g);
    expect(s.entities[c].parentId).toBe(g);
    expect(s.rootOrder).toEqual([a, g, d]);
  });

  it('isolates an entity or folder and supports batch Show All in single undo steps', () => {
    const a = addCloud('ScanA', 1);
    const b = addCloud('ScanB', 2);
    const c = addCloud('ScanC', 3);
    const g = useSceneStore.getState().createGroup('Station', [a, b]);
    useSceneStore.getState().toggleVisibility(g); // hide folder -> hides a & b effectively
    expect(isEntityEffectivelyVisible(useSceneStore.getState().entities, a)).toBe(false);

    // Isolate ScanA -> reveals ScanA + its parent folder Station, hides ScanB & ScanC
    useSceneStore.getState().isolateEntities([a]);
    let s = useSceneStore.getState();
    expect(s.entities[g].visible).toBe(true);
    expect(s.entities[a].visible).toBe(true);
    expect(s.entities[b].visible).toBe(false);
    expect(s.entities[c].visible).toBe(false);
    expect(isEntityEffectivelyVisible(s.entities, a)).toBe(true);

    // Undo isolate restores previous hidden state of Station and visible ScanB/ScanC
    useHistoryStore.getState().undo();
    s = useSceneStore.getState();
    expect(s.entities[g].visible).toBe(false);
    expect(s.entities[b].visible).toBe(true);
    expect(s.entities[c].visible).toBe(true);

    // Show All reveals every entity in one step
    useSceneStore.getState().setVisibilityBatch(Object.keys(s.entities), true, 'Show All');
    expect(Object.values(useSceneStore.getState().entities).every((e) => e.visible)).toBe(true);

    // Collapse / expand all folders
    useSceneStore.getState().setAllGroupsExpanded(false);
    expect(useSceneStore.getState().entities[g].expanded).toBe(false);
    useSceneStore.getState().setAllGroupsExpanded(true);
    expect(useSceneStore.getState().entities[g].expanded).toBe(true);
  });

  it('auto-groups multi-scan files into a single undoable folder on openFilesAction', async () => {
    const makeSummary = (id: number, name: string): CloudSummary => ({
      id,
      version: 1,
      name,
      sourcePath: 'C:/scans/pump.e57',
      crsWkt: '',
      pointCount: 1000,
      memoryBytes: 16000,
      globalShift: [0, 0, 0],
      localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true },
      globalBounds: { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true },
      hasRgb: true,
      hasNormals: false,
      hasIntensity: false,
      hasClassification: false,
      hasLabels: false,
      hasSensorPose: false,
      gridCols: 0,
      gridRows: 0,
      scalarFieldNames: [],
    });

    const prevWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window: unknown }).window = {
      cnori: {
        probePointFile: vi.fn().mockResolvedValue({
          estimatedBytes: 1024,
          ramBudgetBytes: 1024 * 1024 * 1024,
          pointCount: 2000,
          canIngest: true,
        }),
        bindNextCall: vi.fn(),
        loadCloud: vi.fn().mockResolvedValue({
          elapsedMs: 12,
          clouds: [makeSummary(10, 'Scan_0'), makeSummary(11, 'Scan_1')],
        }),
        buildOctree: vi.fn().mockImplementation(async (cid: number) => ({
          elapsedMs: 5,
          meta: makeMeta(cid, `Scan_${cid - 10}`),
        })),
        getCloudLabels: vi.fn().mockResolvedValue([]),
      },
    };

    try {
      await openFilesAction(['C:/scans/pump.e57']);
      const s = useSceneStore.getState();
      expect(s.rootOrder.length).toBe(1);
      const grp = s.entities[s.rootOrder[0]];
      expect(grp.kind).toBe('group');
      expect(grp.name).toBe('pump.e57');
      const kids = getOrderedChildIds(s.entities, s.childOrder, grp.id);
      expect(kids.length).toBe(2);
      expect(s.entities[kids[0]].name).toBe('Scan_0');
      expect(s.entities[kids[1]].name).toBe('Scan_1');

      // Single Ctrl+Z removes the entire multi-scan import cleanly
      expect(useHistoryStore.getState().undoStack.length).toBe(1);
      useHistoryStore.getState().undo();
      expect(Object.keys(useSceneStore.getState().entities).length).toBe(0);
    } finally {
      (globalThis as { window?: unknown }).window = prevWindow;
    }
  });

  it('wires drag-and-drop, Shift-select, Ungroup, Isolate, and Expand/Collapse All in SceneTreePanel', () => {
    const src = fs.readFileSync(
      path.resolve(__dirname, '../src/ui/components/SceneTreePanel.tsx'),
      'utf8'
    );
    expect(src).toContain('application/x-cnori-tree-ids');
    expect(src).toContain('draggable={editingId !== ent.id}');
    expect(src).toContain('e.shiftKey');
    expect(src).toContain("'Ungroup'");
    expect(src).toMatch(/'Isolate',\s*hint: 'hide others'/);
    expect(src).toContain('Move to root');
    expect(src).toContain('setAllGroupsExpanded');
  });
});
