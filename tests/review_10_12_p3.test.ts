import { readFileSync } from 'node:fs';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { nextMenuIndex } from '@ui/components/ui/ContextMenu';
import { expandGroupSelection, useSceneStore } from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import type { OctreeMeta } from '@shared/ipc';
import { refreshDockVisibility, useDockVisibilityStore, type DockApiLike } from '@ui/dockApi';

const scene = () => useSceneStore.getState();

describe('10.12 P3: ContextMenu keyboard navigation', () => {
  it('moves to the next enabled item, wraps, and skips disabled ones', () => {
    const en = [true, false, true, true];
    expect(nextMenuIndex(en, -1, 1)).toBe(0);
    expect(nextMenuIndex(en, 0, 1)).toBe(2);
    expect(nextMenuIndex(en, 3, 1)).toBe(0);
    expect(nextMenuIndex(en, 0, -1)).toBe(3);
    expect(nextMenuIndex(en, 2, -1)).toBe(0);
    expect(nextMenuIndex(en, 2, 'first')).toBe(0);
    expect(nextMenuIndex(en, 0, 'last')).toBe(3);
    expect(nextMenuIndex([false, false], 0, 1)).toBe(-1);
    expect(nextMenuIndex([], 0, 1)).toBe(-1);
  });
});

describe('10.12 P3: groups', () => {
  beforeEach(() => {
    scene().resetStore();
    useHistoryStore.getState().clear();
  });

  const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };
  let seq = 1;
  function addCloud(name: string): string {
    const octreeMeta = {
      octreeId: seq,
      name,
      sourcePath: '',
      totalPoints: 1,
      nodeCount: 1,
      maxDepth: 0,
      payloadBytes: 20,
      localBounds: bounds,
      rootSize: 1,
      scalarMin: 0,
      scalarMax: 1,
      hasRgb: false,
      hasIntensity: false,
      isMmapBacked: false,
      globalShift: [0, 0, 0],
      nodes: [],
    } as OctreeMeta;
    return scene().addPointCloudEntity({ name, cloudId: seq++, octreeMeta, recordUndo: false });
  }

  it('a new group takes the tree place of its first child; undo restores the exact order', () => {
    const a = addCloud('a');
    const b = addCloud('b');
    const c = addCloud('c');
    const d = addCloud('d');
    expect(scene().rootOrder).toEqual([a, b, c, d]);
    const g = scene().createGroup('G', [b, c]);
    expect(scene().rootOrder).toEqual([a, g, d]);
    useHistoryStore.getState().undo();
    expect(scene().rootOrder).toEqual([a, b, c, d]);
    useHistoryStore.getState().redo();
    expect(scene().rootOrder).toEqual([a, g, d]);
  });

  it('a selected group expands to its (nested) non-group descendants for the selection BBox', () => {
    const a = addCloud('a');
    const b = addCloud('b');
    const c = addCloud('c');
    const inner = scene().createGroup('inner', [b, c]);
    const outer = scene().createGroup('outer', [a, inner]);
    expect(expandGroupSelection(scene().entities, [outer]).sort()).toEqual([a, b, c].sort());
    expect(expandGroupSelection(scene().entities, [b, inner])).toEqual([b, c]);
  });
});

describe('10.12 P3: toolbar highlight follows the visible dock tab', () => {
  afterEach(() => useDockVisibilityStore.setState({ visible: {} }));

  it('a panel counts as visible only while its tab is the shown one', () => {
    const vis: Record<string, boolean> = { workbench: false, scalarHistogram: true };
    const dock: DockApiLike = {
      getPanel: (id) =>
        id in vis
          ? {
              api: {
                setActive: vi.fn(),
                setTitle: vi.fn(),
                get isVisible() {
                  return vis[id];
                },
              },
            }
          : undefined,
      addPanel: () => {
        throw new Error('unused');
      },
    };
    refreshDockVisibility(dock);
    expect(useDockVisibilityStore.getState().visible).toEqual({ workbench: false, tools: false, scalarHistogram: true, pipeline: false, video: false });
    vis.workbench = true;
    vis.scalarHistogram = false;
    refreshDockVisibility(dock);
    expect(useDockVisibilityStore.getState().visible.workbench).toBe(true);
    expect(useDockVisibilityStore.getState().visible.scalarHistogram).toBe(false);
  });

  it('MainToolbar gates operator highlights on the workbench panel being visible', () => {
    const src = readFileSync(path.resolve(process.cwd(), 'src/ui/components/MainToolbar.tsx'), 'utf8');
    expect(src).toMatch(/const activeWorkbench = workbenchVisible \? storedWorkbench : null;/);
  });
});

describe('10.12 P3: scalar HUD and dead code', () => {
  it('the colour ramp HUD only follows a visible cloud', () => {
    const src = readFileSync(path.resolve(process.cwd(), 'src/ui/components/ViewportPanel.tsx'), 'utf8');
    expect(src).toMatch(/e\.octreeMeta && isEntityEffectivelyVisible\(entities, e\.id\)/);
  });
});
