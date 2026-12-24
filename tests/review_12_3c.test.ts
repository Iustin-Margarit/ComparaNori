/** Drags in the 3D view (F-01 to F-04) and what leaves Recent Files (F-05). */
import fs from 'node:fs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ENGINE_RESTARTED_ERROR_PREFIX, ENGINE_UNAVAILABLE_ERROR_PREFIX } from '@shared/engineProtocol';
import type { CloudSummary, OctreeMeta } from '@shared/ipc';
import type { BoxFaceHandle } from '@engine/tools/interactiveMath';
import type { ViewportEngine } from '@engine/viewportEngine';
import { forgetIfBroken, registerViewportEngine } from '@ui/actions/workspaceActions';
import { explainError } from '@ui/feedback';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import { buttonReleased, cancelDrag, currentDrag, currentGizmoDrag, finishDrag, moveGizmoDrag, startDrag, stillDragging, watchDrags } from '@ui/viewportDrag';

const bounds = { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true };
const at = (x: number): number[] => [1, 0, 0, x, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const scene = () => useSceneStore.getState();
const tool = () => useToolStore.getState();
const LEFT = 1;
const RIGHT = 2;

describe('drags in the 3D view', () => {
  let held: string | null; // the item the engine keeps under the mouse
  let stop: () => void;
  let id: string;

  beforeEach(() => {
    vi.stubGlobal('window', { cnori: new Proxy({}, { get: () => async () => undefined }) });
    scene().resetStore();
    tool().resetToolStore();
    useHistoryStore.getState().clear();
    held = null;
    registerViewportEngine({
      setLeftDragDisabled: () => {},
      moveLayer: (e: string) => (held = e),
      dropLayer: () => (held = null),
    } as unknown as ViewportEngine);
    const octreeMeta = { octreeId: 101, totalPoints: 10, localBounds: bounds, globalShift: [0, 0, 0], nodes: [] } as unknown as OctreeMeta;
    const cloudSummary = { id: 1, name: 'c', pointCount: 10, version: 1, scalarFieldNames: [], globalShift: [0, 0, 0], localBounds: bounds, globalBounds: bounds } as unknown as CloudSummary;
    id = scene().addPointCloudEntity({ name: 'c', cloudId: 1, octreeMeta, cloudSummary, recordUndo: false });
    stop = watchDrags();
  });
  afterEach(() => {
    stop();
    registerViewportEngine(null);
    vi.unstubAllGlobals();
  });

  const dragCloud = (x: number) => {
    tool().setActiveTool('gizmo');
    const t = scene().entities[id].transform;
    startDrag({
      kind: 'gizmo-axis', mode: 'translate', entityId: id, axisIndex: 0, axisDir: [1, 0, 0], pivot: [0, 0, 0], startParam: 0,
      startAngleRad: 0, origTransform: t, latestTransform: t, displayOffset: [0, 0, 0],
    });
    moveGizmoDrag(currentGizmoDrag()!, at(x));
  };
  const dragBoxFace = () => {
    const { center, halfExtents } = tool().clipBox;
    startDrag({ kind: 'clip-face', handle: {} as BoxFaceHandle, startParam: 0, origCenter: [...center], origHalf: [...halfExtents] });
  };
  const placeX = () => scene().entities[id].transform[3];

  it('F-01: letting go of the right or the middle button does not end a left-button drag', () => {
    dragCloud(9);
    expect(stillDragging(LEFT | RIGHT)).toBe(true);
    buttonReleased(2);
    buttonReleased(1);
    expect(currentGizmoDrag()).not.toBeNull();
    expect(useHistoryStore.getState().undoStack).toHaveLength(0);
    buttonReleased(0);
    expect(currentDrag()).toBeNull();
    expect(placeX()).toBe(9);
  });

  it('F-01: a left release that was not seen ends it, also with the right button still down', () => {
    dragCloud(9);
    expect(stillDragging(RIGHT)).toBe(false);
    expect(placeX()).toBe(9);
    expect(held).toBeNull();
  });

  it('F-02: a new drag ends the one before it, so the engine lets go of its item', () => {
    dragCloud(9);
    expect(held).toBe(id);
    tool().setClipBoxEnabled(true);
    dragBoxFace();
    expect(held).toBeNull();
    expect(placeX()).toBe(9); // as if the release had been seen
    expect(currentDrag()?.kind).toBe('clip-face');
    finishDrag();
  });

  it('F-03: switching the clip box off, or a new scene, ends a drag of its handles', () => {
    tool().setClipBoxEnabled(true);
    dragBoxFace();
    tool().setClipBoxEnabled(false);
    expect(currentDrag()).toBeNull();

    tool().resetToolStore();
    const fresh = tool().clipBox;
    for (const activeTool of ['navigate', 'gizmo'] as const) {
      tool().setActiveTool(activeTool);
      tool().setClipBoxEnabled(true);
      tool().updateClipBox({ center: [700, 0, 0] });
      dragBoxFace();
      tool().updateClipBox({ center: [710, 0, 0] });
      tool().resetToolStore(); // Ctrl+N
      expect(currentDrag(), activeTool).toBeNull();
      expect(tool().clipBox, activeTool).toEqual(fresh); // nothing of the old scene's box is left
    }
  });

  it('F-03: dabs of the old scene do not return when a new scene ends a brush drag', () => {
    tool().setActiveTool('segment-brush');
    tool().pushBrushStroke({ center: [0, 0, 0], radius: 1, erase: false });
    const brush = { kind: 'brush' as const, strokesBefore: tool().brushStrokes, cancelled: false };
    startDrag(brush);
    tool().resetToolStore();
    expect(currentDrag()).toBeNull();
    expect(brush.cancelled).toBe(true);
    expect(tool().brushStrokes).toEqual([]);
  });

  it('F-04: a new renderer starts without a drag, and the old one lets go first', () => {
    const src = fs.readFileSync('src/ui/components/ViewportPanel.tsx', 'utf8');
    const cleanup = src.slice(src.indexOf('window.clearInterval(hudTimer)'), src.indexOf('[preferredBackend, canvasKey]'));
    expect(cleanup.indexOf('cancelDrag()')).toBeGreaterThan(0);
    expect(cleanup.indexOf('cancelDrag()')).toBeLessThan(cleanup.indexOf('registerViewportEngine(null)'));
    dragCloud(9);
    cancelDrag();
    expect(held).toBeNull();
    expect(placeX()).toBe(0);
  });

  it('the 3D view asks these rules at every press, move and release', () => {
    const src = fs.readFileSync('src/ui/components/ViewportOverlay.tsx', 'utf8').replace(/\r\n/g, '\n');
    expect(src).toMatch(/const onMouseDown = \(e: MouseEvent\) => \{\n\s*if \(e\.button === 0\) finishDrag\(\);/);
    expect(src).toContain('!stillDragging(e.buttons)');
    expect(src).toContain('buttonReleased(e.button);');
    expect(src.match(/finishDrag\(\)/g)).toHaveLength(1);
  });
});

describe('F-05: only a file that is itself broken leaves Recent Files', () => {
  const scan = 'C:\\Scans\\engine_room\\out of memory\\hall.las';
  const forgets = async (reason: string): Promise<boolean> => {
    const forgetRecentFile = vi.fn(async () => {});
    vi.stubGlobal('window', { cnori: { forgetRecentFile } });
    await forgetIfBroken(scan, 'no-such-job', reason);
    vi.unstubAllGlobals();
    return forgetRecentFile.mock.calls.length > 0;
  };

  it.each([
    'bad allocation',
    'Array buffer allocation failed',
    'Out of memory allocating ArrayBuffer backing store',
    `Failed to open file: ${scan}`, // another program has it open
    `Cannot open file: ${scan}`,
    `MapViewOfFile failed for: ${scan}`,
    'Failed to create file: C:\\Temp\\cnori\\a.spill (Windows error 112)',
    'Failed to write the ingest spill file',
    'Not enough free disk space to stream this file into C:\\Temp (needs about 9.1 GB, 2.0 GB free). Free some space on that drive and open the file again.',
    `EBUSY: resource busy or locked, open '${scan}'`,
    'EMFILE: too many open files',
    'EIO: i/o error, read',
    `fstat failed for: ${scan}`,
    "glTF/GLB instances a mesh too large for this computer's memory",
    'Short write while saving project archive',
    'Native engine control channel failed',
    'ingestCloudToCache: the engine has no cache folder',
    'Octree not found: 12',
    `${ENGINE_RESTARTED_ERROR_PREFIX}Native engine connection was reset; the request was lost.`,
    `${ENGINE_UNAVAILABLE_ERROR_PREFIX}Native engine stopped`,
  ])('keeps it: %s', async (reason) => {
    expect(await forgets(reason)).toBe(false);
  });

  it.each([
    `Invalid LAS/LAZ file (missing LASF magic header): ${scan}`,
    `LAS point data is truncated: ${scan}`,
    'Invalid E57 signature',
    `Unsupported LAS point format 9: ${scan}`,
    'Something nobody has seen before',
  ])('forgets it: %s', async (reason) => {
    expect(await forgets(reason)).toBe(true);
  });

  it('says in plain words that the disk is full', () => {
    const e = explainError('Not enough free disk space to stream this file into C:\\Temp (needs about 9.1 GB, 2.0 GB free). Free some space on that drive and open the file again.');
    expect(e).toMatchObject({ text: 'There is not enough free disk space.', retry: true });
  });
});
