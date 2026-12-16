/**
 * Lab 2 parity & b91d181 self-review regression tests:
 *  - historyStore: undo group folds even when stack is at maxEntries; clear() resets groupDepth;
 *    synchronous runInUndoGroup after await never swallows unrelated edits made during async jobs.
 *  - showScalarFieldAction: custom named "Intensity" field without native intensity passes
 *    scalarField="Intensity"; extraDisplayPatch records a single undo step.
 *  - Polygon segmentation: rubber-band line only renders while open and cursor is inside canvas;
 *    segPolyClosed / popSegPolyVertex / clearSegSelection state transitions.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CloudSummary, OctreeMeta } from '../src/shared/ipc';
import { runInUndoGroup, useHistoryStore } from '../src/ui/stores/historyStore';
import { useSceneStore } from '../src/ui/stores/sceneStore';
import { useToolStore } from '../src/ui/stores/toolStore';
import { useJobStore } from '../src/ui/stores/jobStore';
import { filterOutliersSelectedAction, showScalarFieldAction } from '../src/ui/actions/workspaceActions';
import { shouldDrawPolygonRubberBand, shouldDrawSegPolygonOverlay } from '../src/ui/components/ViewportOverlay';

function makeMeta(octreeId: number, overrides: Partial<OctreeMeta> = {}): OctreeMeta {
  return {
    octreeId,
    name: `o-${octreeId}`,
    sourcePath: '',
    totalPoints: 100,
    nodeCount: 1,
    maxDepth: 0,
    payloadBytes: 2000,
    localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 2, valid: true },
    rootSize: 2,
    scalarMin: 0,
    scalarMax: 1,
    hasRgb: true,
    hasIntensity: false,
    scalarName: 'Z',
    isMmapBacked: false,
    globalShift: [0, 0, 0],
    nodes: [],
    ...overrides,
  };
}

function makeSummary(id: number, overrides: Partial<CloudSummary> = {}): CloudSummary {
  return {
    id,
    version: 1,
    name: `c-${id}`,
    sourcePath: '',
    pointCount: 100,
    hasRgb: true,
    hasNormals: false,
    hasIntensity: false,
    hasClassification: false,
    hasLabels: false,
    hasSensorPose: false,
    scalarFieldNames: [],
    globalShift: [0, 0, 0],
    localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 2, valid: true },
    globalBounds: { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 2, valid: true },
    memoryBytes: 1200,
    crsWkt: '',
    gridCols: 0,
    gridRows: 0,
    ...overrides,
  };
}

describe('Lab 2 & b91d181 self-review fixes', () => {
  beforeEach(() => {
    useSceneStore.getState().resetStore();
    useHistoryStore.getState().clear();
    useToolStore.getState().resetToolStore();
    useJobStore.setState({ jobs: [] });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    delete (globalThis as any).window;
  });

  it('folds an undo group even when undoStack is already at maxEntries (100)', () => {
    const h = useHistoryStore.getState();
    let x = 0;
    for (let i = 0; i < h.maxEntries; i++) {
      h.executeCommand({ label: `seed-${i}`, execute: () => { x += 1; }, undo: () => { x -= 1; } });
    }
    expect(useHistoryStore.getState().undoStack).toHaveLength(h.maxEntries);

    runInUndoGroup('Overflow group', () => {
      useHistoryStore.getState().executeCommand({ label: 'step-a', execute: () => { x += 10; }, undo: () => { x -= 10; } });
      useHistoryStore.getState().executeCommand({ label: 'step-b', execute: () => { x += 20; }, undo: () => { x -= 20; } });
    });

    const stack = useHistoryStore.getState().undoStack;
    expect(stack[stack.length - 1].label).toBe('Overflow group');
    const beforeUndo = x;
    useHistoryStore.getState().undo();
    expect(x).toBe(beforeUndo - 30);
  });

  it('clear() resets an unbalanced groupDepth so later groups still fold', () => {
    useHistoryStore.getState().beginGroup();
    useHistoryStore.getState().clear();
    let v = 0;
    runInUndoGroup('Fresh group', () => {
      useHistoryStore.getState().executeCommand({ label: 'a', execute: () => { v += 1; }, undo: () => { v -= 1; } });
      useHistoryStore.getState().executeCommand({ label: 'b', execute: () => { v += 2; }, undo: () => { v -= 2; } });
    });
    expect(useHistoryStore.getState().undoStack).toHaveLength(1);
    expect(useHistoryStore.getState().undoStack[0].label).toBe('Fresh group');
    useHistoryStore.getState().undo();
    expect(v).toBe(0);
  });

  it('unrelated user edit during an async filter job is NOT swallowed into the filter undo step', async () => {
    const srcId = useSceneStore.getState().addPointCloudEntity({
      name: 'sw1',
      cloudId: 1,
      octreeMeta: makeMeta(10),
      cloudSummary: makeSummary(1, { name: 'sw1' }),
      recordUndo: false,
    });
    const otherId = useSceneStore.getState().addPointCloudEntity({
      name: 'other',
      cloudId: 2,
      octreeMeta: makeMeta(20),
      cloudSummary: makeSummary(2, { name: 'other' }),
      recordUndo: false,
    });
    useSceneStore.getState().selectEntity(srcId, false);

    let releaseFilter!: () => void;
    const filterGate = new Promise<void>((r) => { releaseFilter = r; });

    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (globalThis as any).window = {
      cnori: {
        bindNextCall: () => {},
        filterOutliers: async () => {
          await filterGate;
          return {
            clouds: [makeSummary(3, { name: 'sw1.sor' })],
            removedCount: 5,
            thresholdUsed: 0.1,
            elapsedMs: 12,
          };
        },
        buildOctree: async () => ({ meta: makeMeta(30, { name: 'sw1.sor' }), elapsedMs: 3 }),
      },
    };

    const jobPromise = filterOutliersSelectedAction({ method: 'sor', k: 6, nSigma: 1.0 });
    await Promise.resolve();

    // User renames an unrelated cloud while the native filter runs
    useSceneStore.getState().renameEntity(otherId, 'other-renamed');

    releaseFilter();
    await jobPromise;

    // Two distinct undo steps: Rename + Outlier filter
    expect(useHistoryStore.getState().undoStack.map((c) => c.label)).toEqual([
      'Rename "other" -> "other-renamed"',
      'Outlier filter',
    ]);

    // Undoing the filter removes sw1.sor and restores sw1 visibility WITHOUT reverting the rename!
    useHistoryStore.getState().undo();
    expect(useSceneStore.getState().entities[otherId].name).toBe('other-renamed');
    expect(useSceneStore.getState().entities[srcId].visible).toBe(true);
    expect(Object.keys(useSceneStore.getState().entities)).toHaveLength(2);
  });

  it('showScalarFieldAction passes custom "Intensity" field name when hasIntensity is false, and merges extraDisplayPatch into one undo step', async () => {
    const eid = useSceneStore.getState().addPointCloudEntity({
      name: 'custom-int',
      cloudId: 7,
      octreeMeta: makeMeta(70, { hasIntensity: false, scalarName: 'Z' }),
      cloudSummary: makeSummary(7, { name: 'custom-int', hasIntensity: false, scalarFieldNames: ['Intensity'] }),
      recordUndo: false,
    });

    const buildOctree = vi.fn(async (_cid: number, opts?: { scalarField?: string }) => ({
      meta: makeMeta(71, { hasIntensity: false, scalarName: opts?.scalarField || 'Z', scalarMin: 0.1, scalarMax: 0.9 }),
      elapsedMs: 2,
    }));
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (globalThis as any).window = { cnori: { bindNextCall: () => {}, buildOctree } };

    const ok = await showScalarFieldAction(eid, 'Intensity', {
      hideOutsideScalarRange: true,
      scalarDisplayMin: 0.2,
      scalarDisplayMax: 0.8,
    });
    expect(ok).toBe(true);
    expect(buildOctree).toHaveBeenCalledWith(7, { scalarField: 'Intensity' });
    // Single undo step for switching field + enabling Hide Outside Range + carrying over range
    expect(useHistoryStore.getState().undoStack).toHaveLength(1);
    const disp = useSceneStore.getState().entities[eid].display;
    expect(disp.colorMode).toBe('scalar');
    expect(disp.hideOutsideScalarRange).toBe(true);
    expect(disp.scalarDisplayMin).toBe(0.2);
    expect(disp.scalarDisplayMax).toBe(0.8);
  });

  it('polygon segmentation rubber-band stays off when closed or when cursor leaves canvas', () => {
    expect(shouldDrawPolygonRubberBand('segment-polygon', false, { x: 100, y: 100 }, 800, 600)).toBe(true);
    expect(shouldDrawPolygonRubberBand('segment-polygon', true, { x: 100, y: 100 }, 800, 600)).toBe(false);
    expect(shouldDrawPolygonRubberBand('segment-polygon', false, { x: -5, y: 100 }, 800, 600)).toBe(false);
    expect(shouldDrawPolygonRubberBand('segment-polygon', false, { x: 100, y: -1 }, 800, 600)).toBe(false);
    expect(shouldDrawPolygonRubberBand('segment-polygon', false, { x: 805, y: 100 }, 800, 600)).toBe(false);
    expect(shouldDrawPolygonRubberBand('segment-polygon', false, { x: 100, y: 605 }, 800, 600)).toBe(false);
    expect(shouldDrawPolygonRubberBand('segment-polygon', false, null, 800, 600)).toBe(false);
    expect(shouldDrawPolygonRubberBand('segment-rect', false, { x: 100, y: 100 }, 800, 600)).toBe(false);

    const ts = useToolStore.getState();
    ts.setActiveTool('segment-polygon');
    ts.appendSegPolyVertex(0.1, 0.1);
    ts.appendSegPolyVertex(0.5, 0.1);
    ts.appendSegPolyVertex(0.5, 0.5);
    ts.setSegPolyClosed(true);
    expect(useToolStore.getState().segPolyClosed).toBe(true);

    ts.popSegPolyVertex();
    expect(useToolStore.getState().segPolyNdc).toHaveLength(2);
    expect(useToolStore.getState().segPolyClosed).toBe(false);

    ts.setSegPolyClosed(true);
    ts.clearSegSelection();
    expect(useToolStore.getState().segPolyClosed).toBe(false);
    expect(useToolStore.getState().segPolyNdc).toHaveLength(0);
  });

  it('leaving Segment mode clears polygon/brush selection and never renders overlay outside 2D segment tools', () => {
    const ts = useToolStore.getState();
    ts.setActiveTool('segment-polygon');
    ts.appendSegPolyVertex(-0.5, -0.5);
    ts.appendSegPolyVertex(0.5, -0.5);
    ts.appendSegPolyVertex(0.0, 0.5);
    ts.setSegPolyClosed(true);

    expect(shouldDrawSegPolygonOverlay('segment-polygon', 3)).toBe(true);
    expect(shouldDrawSegPolygonOverlay('segment-rect', 4)).toBe(true);
    expect(shouldDrawSegPolygonOverlay('segment-lasso', 5)).toBe(true);
    expect(shouldDrawSegPolygonOverlay('navigate', 3)).toBe(false);
    expect(shouldDrawSegPolygonOverlay('pick-inspect', 3)).toBe(false);
    expect(shouldDrawSegPolygonOverlay('segment-polygon', 0)).toBe(false);

    // Exiting via Done / Orbit clears the stored polygon so it never sticks on screen
    ts.setActiveTool('navigate');
    expect(useToolStore.getState().segPolyNdc).toHaveLength(0);
    expect(useToolStore.getState().segPolyClosed).toBe(false);

    // Leaving 3D brush mode also clears brush strokes
    ts.setActiveTool('segment-brush');
    ts.pushBrushStroke({ center: [0, 0, 0], radius: 1, erase: false });
    expect(useToolStore.getState().brushStrokes).toHaveLength(1);
    ts.setActiveTool('navigate');
    expect(useToolStore.getState().brushStrokes).toHaveLength(0);
  });
});
