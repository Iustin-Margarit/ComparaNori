/** Phase 12.3c: review of 12.3b (F-02 to F-05; F-01 and F-06 are in project_reopen_bl114). */
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CloudSummary, OctreeMeta } from '@shared/ipc';
import { ViewportEngine, type SceneCloudLayer, type SceneLineLayer, type SceneMeshLayer } from '@engine/viewportEngine';
import { WebGl2PointRenderer } from '@engine/webgl2/webgl2PointRenderer';
import { registerViewportEngine } from '@ui/actions/workspaceActions';
import { handleAppKeyDown } from '@ui/shortcuts';
import { useHistoryStore } from '@ui/stores/historyStore';
import { displayTransformOf, useSceneStore } from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import { cancelDrag, currentDrag, currentGizmoDrag, finishDrag, moveGizmoDrag, startDrag, watchDrags } from '@ui/viewportDrag';
import { writeFileSafely } from '../src/main/safeWrite';

const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };
const at = (x: number): number[] => [1, 0, 0, x, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const scene = () => useSceneStore.getState();
const tool = () => useToolStore.getState();
const press = (key: string, ctrlKey = false) =>
  handleAppKeyDown({ key, ctrlKey, metaKey: false, shiftKey: false, altKey: false, target: null, defaultPrevented: false, preventDefault: () => {} });

function addCloud(id: number): string {
  const octreeMeta = {
    octreeId: id + 100, name: 'o', sourcePath: '', totalPoints: 10, nodeCount: 1, maxDepth: 0, payloadBytes: 1, localBounds: bounds,
    rootSize: 1, scalarMin: 0, scalarMax: 1, hasRgb: false, hasIntensity: true, isMmapBacked: false, globalShift: [0, 0, 0], nodes: [],
  } as unknown as OctreeMeta;
  const cloudSummary = { id, name: 'c', pointCount: 10, version: 1, scalarFieldNames: [], globalShift: [0, 0, 0], localBounds: bounds, globalBounds: bounds } as unknown as CloudSummary;
  return scene().addPointCloudEntity({ name: `cloud${id}`, cloudId: id, octreeMeta, cloudSummary, recordUndo: false });
}

describe('F-02: whatever happens during a drag, the picture and the scene agree afterwards', () => {
  let shown: Record<string, number[] | null>; // where the engine draws the dragged item
  let held: string | null; // the item the engine keeps under the mouse
  let leftDragDisabled: boolean;
  let stop: () => void;
  let id: string;

  beforeEach(() => {
    vi.stubGlobal('window', { cnori: new Proxy({}, { get: () => async () => undefined }) });
    scene().resetStore();
    tool().resetToolStore();
    useHistoryStore.getState().clear();
    shown = {};
    held = null;
    leftDragDisabled = false;
    registerViewportEngine({
      setLeftDragDisabled: (v: boolean) => (leftDragDisabled = v),
      moveLayer: (e: string, m: number[]) => ((shown[e] = m), (held = e)),
      dropLayer: (e: string, m: number[] | null) => ((shown[e] = m), (held = null)),
    } as unknown as ViewportEngine);
    id = addCloud(1);
    scene().applyMatrixTransform(id, at(2), 'Move by 2'); // the step that Ctrl+Z took back under the mouse
    tool().setActiveTool('gizmo');
    stop = watchDrags();
    drag();
  });
  afterEach(() => {
    stop();
    registerViewportEngine(null);
    vi.unstubAllGlobals();
  });

  function drag(): void {
    const t = scene().entities[id].transform;
    startDrag({
      kind: 'gizmo-axis', mode: 'translate', entityId: id, axisIndex: 0, axisDir: [1, 0, 0], pivot: [0, 0, 0], startParam: 0,
      startAngleRad: 0, origTransform: t, latestTransform: t, displayOffset: [0, 0, 0],
    });
    moveGizmoDrag(currentGizmoDrag()!, at(9));
    expect(shown[id]).toEqual(at(9));
    expect(leftDragDisabled).toBe(true);
  }
  const x = () => scene().entities[id]?.transform[3];
  const over = () => {
    expect(currentDrag()).toBeNull();
    expect(held).toBeNull();
    expect(leftDragDisabled).toBe(false);
    if (scene().entities[id]) expect(shown[id]).toEqual(displayTransformOf(scene().entities[id], scene().sceneOrigin));
  };

  it('Ctrl+Z takes back the drag, not the step before it', () => {
    press('z', true);
    expect(x()).toBe(2);
    over();
    finishDrag(); // the button is released later
    expect(x()).toBe(2);
    press('z', true);
    expect(x()).toBe(0);
  });

  it('Esc takes back the drag and keeps the tool; the next Esc ends the tool', () => {
    press('Escape');
    expect(x()).toBe(2);
    expect(tool().activeTool).toBe('gizmo');
    over();
    press('Escape');
    expect(tool().activeTool).toBe('navigate');
  });

  it('S pressed during a move is for the next drag', () => {
    tool().setGizmoMode('scale');
    expect(currentGizmoDrag()!.mode).toBe('translate');
    finishDrag();
    expect(x()).toBe(9);
    expect(useHistoryStore.getState().undoStack.at(-1)!.label).toContain('translate');
    over();
  });

  it('another change of its place wins, and is not overwritten at the release', () => {
    scene().applyMatrixTransform(id, at(30), 'ICP');
    over();
    finishDrag();
    expect(x()).toBe(32);
  });

  it('deleting the item, changing the tool and closing the view end the drag', () => {
    scene().removeEntities([id]);
    over();
    expect(shown[id]).toBeNull();
    useHistoryStore.getState().undo();
    drag();
    tool().setActiveTool('segment-lasso');
    expect(currentDrag()).toBeNull();
    expect(x()).toBe(2);
    expect(leftDragDisabled).toBe(true); // the lasso draws with the left button
    tool().setActiveTool('gizmo');
    drag();
    stop();
    over();
    expect(x()).toBe(2);
  });

  it('a change of another item leaves the drag alone; a press without a move is no undo step', () => {
    const other = addCloud(2);
    scene().applyMatrixTransform(other, at(5), 'Other');
    expect(currentGizmoDrag()).not.toBeNull();
    finishDrag();
    expect(x()).toBe(9);
    const steps = useHistoryStore.getState().undoStack.length;
    const t = scene().entities[id].transform;
    startDrag({ kind: 'gizmo-axis', mode: 'translate', entityId: id, axisIndex: 0, axisDir: [1, 0, 0], pivot: [0, 0, 0], startParam: 0, startAngleRad: 0, origTransform: t, latestTransform: t, displayOffset: [0, 0, 0] });
    finishDrag();
    expect(useHistoryStore.getState().undoStack).toHaveLength(steps);
  });

  it('the clip box goes back to its size, and a cancelled brush drag loses only its own dabs', () => {
    cancelDrag();
    tool().setClipBoxEnabled(true);
    const { center, halfExtents } = tool().clipBox;
    startDrag({ kind: 'clip-center', planeNormal: [0, 0, 1], startHit: [0, 0, 0], origCenter: [...center] });
    tool().updateClipBox({ center: [5, 5, 5] });
    expect(press('Escape')).toBe(true);
    expect(tool().clipBox).toMatchObject({ center, halfExtents });

    tool().setActiveTool('segment-brush');
    tool().pushBrushStroke({ center: [0, 0, 0], radius: 1, erase: false });
    const brush = { kind: 'brush' as const, strokesBefore: tool().brushStrokes, cancelled: false };
    startDrag(brush);
    tool().pushBrushStroke({ center: [9, 0, 0], radius: 1, erase: false });
    press('Escape');
    expect(tool().brushStrokes.map((s) => s.center[0])).toEqual([0]);
    expect(brush.cancelled).toBe(true); // a dab still being looked up does not land
    press('Escape');
    expect(tool().brushStrokes).toEqual([]);
    expect(tool().activeTool).toBe('segment-brush');
  });
});

describe('F-03: a dragged item stays under the mouse while other things change', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('for clouds, meshes and lines', () => {
    const target = { addEventListener: () => {}, removeEventListener: () => {} };
    vi.stubGlobal('window', target);
    vi.stubGlobal('requestAnimationFrame', () => 1);
    vi.stubGlobal('cancelAnimationFrame', () => {});
    const canvas = { ...target, clientWidth: 800, clientHeight: 600, width: 800, height: 600 };
    const engine = Reflect.construct(ViewportEngine, [canvas, null, null, () => new Promise(() => {}), {}, 1 << 20]) as ViewportEngine;
    const inside = engine as unknown as Record<'layers' | 'meshLayers' | 'lineLayers', Map<string, { layer: { transform: number[] } }>>;

    const octreeMeta = { octreeId: 1, nodes: [], localBounds: bounds, globalShift: [0, 0, 0] };
    const cloud = { entityId: 'c', visible: true, transform: at(0), octreeMeta, display: {} } as unknown as SceneCloudLayer;
    const mesh = { entityId: 'm', visible: true, transform: at(0), meshId: 1, meshSummary: { localBounds: bounds } } as unknown as SceneMeshLayer;
    const line = { entityId: 'l', visible: true, transform: at(0), geometry: { vertices: new Float32Array(0) } } as unknown as SceneLineLayer;
    const sync = () => {
      engine.syncSceneLayers([cloud]);
      engine.syncMeshLayers([mesh], () => new Promise(() => {}));
      engine.syncLineLayers([line]);
    };
    const placeOf = (kind: 'layers' | 'meshLayers' | 'lineLayers', id: string) => inside[kind].get(id)!.layer.transform[3];
    sync();
    for (const [kind, id] of [['layers', 'c'], ['meshLayers', 'm'], ['lineLayers', 'l']] as const) {
      engine.moveLayer(id, at(7));
      sync(); // another item loaded, a colour changed …
      expect(placeOf(kind, id), kind).toBe(7);
      engine.dropLayer(id, at(3));
      expect(placeOf(kind, id), kind).toBe(3);
      sync();
      expect(placeOf(kind, id), kind).toBe(0); // it follows the store again
    }
  });
});

describe('F-04: two writes of one file at the same moment', () => {
  it('both finish, and nothing is left behind', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'cnori-f04-'));
    const clock = vi.spyOn(Date, 'now').mockReturnValue(1_700_000_000_000);
    try {
      const file = path.join(dir, 'recipe.json');
      await fs.writeFile(file, 'old');
      const results = await Promise.allSettled(['first', 'second'].map((t) => writeFileSafely(file, t)));
      // Windows may refuse one of two renames onto one name; a clash of the temporary names is the bug.
      for (const r of results) if (r.status === 'rejected') expect(String(r.reason)).not.toContain('EEXIST');
      expect(['first', 'second']).toContain(await fs.readFile(file, 'utf8'));
      expect(await fs.readdir(dir)).toEqual(['recipe.json']);
    } finally {
      clock.mockRestore();
      await fs.rm(dir, { recursive: true, force: true });
    }
  });
});

describe('F-05: waiting for a WebGL 2 frame always ends', () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => void vi.useRealTimers());

  const waiting = (status: () => number | null) => {
    const deleted = vi.fn();
    const gl = {
      SYNC_GPU_COMMANDS_COMPLETE: 1, SYNC_STATUS: 2, SIGNALED: 0x9119, UNSIGNALED: 0x9118,
      fenceSync: () => ({}), flush: () => {}, isContextLost: () => false, getSyncParameter: status, deleteSync: deleted,
    };
    const self = { gl, disposed: false };
    const done = vi.fn();
    void (WebGl2PointRenderer.prototype.frameDone as (this: unknown) => Promise<void>).call(self).then(done);
    return { self, done, deleted };
  };

  it('when the frame is done, the fence is bad, or the renderer is gone', async () => {
    let status: number | null = 0x9118;
    const a = waiting(() => status);
    await vi.advanceTimersByTimeAsync(50);
    expect(a.done).not.toHaveBeenCalled();
    status = 0x9119;
    await vi.advanceTimersByTimeAsync(5);
    expect(a.done).toHaveBeenCalled();

    const b = waiting(() => null);
    await vi.advanceTimersByTimeAsync(5);
    expect(b.done).toHaveBeenCalled();

    const c = waiting(() => 0x9118);
    c.self.disposed = true;
    await vi.advanceTimersByTimeAsync(5);
    expect(c.done).toHaveBeenCalled();
    expect(c.deleted).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(0);
  });
});
