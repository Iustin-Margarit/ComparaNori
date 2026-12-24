import { create } from 'zustand';
import type {
  BrushStrokeParam,
  ElevationProfileResult,
  RayPickHit,
  SliceContour,
} from '@shared/ipc';
import type { OrientedBoxState, Vec3 } from '@engine/tools/interactiveMath';
import { withCorner, withStroke, type NdcPoint, type OutlineView } from '@engine/tools/segmentShape';
import { useHistoryStore } from './historyStore';

export type ActiveToolMode =
  | 'navigate'
  | 'pick-inspect'
  | 'measure-2pt'
  | 'measure-3pt'
  | 'measure-polyline'
  | 'clip-box'
  | 'segment-polygon'
  | 'segment-rect'
  | 'segment-lasso'
  | 'segment-brush'
  | 'gizmo';

export type GizmoMode = 'translate' | 'rotate' | 'scale';
export type GizmoSpace = 'world' | 'local';

export interface PersistentAnnotation {
  id: string;
  label: string;
  entityId: string;
  entityName: string;
  localXyz: Vec3;
  worldXyz: Vec3;
  globalXyz: Vec3;
  rgb: [number, number, number];
  hasRgb: boolean;
  scalar: number;
  visible: boolean;
}

export interface PickedMeasurePoint {
  worldXyz: Vec3;
  globalXyz: Vec3;
  entityId: string;
}

export interface RepeatSliceConfig {
  axisPreset: 'z' | 'x' | 'y' | 'custom';
  customAxis: Vec3;
  step: number;
  thickness: number;
  extractContours: boolean;
}

export interface ScreenshotConfig {
  scale: 1 | 2 | 4;
  transparentBg: boolean;
  showScaleBar: boolean;
  showTriad: boolean;
  showColorBar: boolean;
}

export type ToolsTab = 'measure' | 'clip' | 'segment' | 'gizmo';

interface ToolState {
  activeTool: ActiveToolMode;
  /** The tab the Tools panel shows. */
  toolsTab: ToolsTab;

  // 4.1 Picking, Measuring & Persistent Annotations
  lastPickHit: (RayPickHit & { entityId: string; entityName: string }) | null;
  annotations: PersistentAnnotation[];
  measurePoints: PickedMeasurePoint[];
  polylineClosed: boolean;
  corridorWidth: number;
  elevationProfile: ElevationProfileResult | null;

  // 4.2 Interactive 3D Clipping Box & Repeat-Slice
  clipBoxEnabled: boolean;
  clipBoxShowHandles: boolean;
  clipBox: OrientedBoxState;
  repeatSlice: RepeatSliceConfig;
  sliceContours: SliceContour[];

  // 4.3 Interactive Segmentation (Scissors / Rect / Lasso / 3D Brush)
  /** The outline's corners, in the coordinates of `segView`, the view it was drawn in (BL-145). */
  segPolyNdc: NdcPoint[];
  segView: OutlineView | null;
  segPolyClosed: boolean;
  segPreviewHighlight: boolean;
  brushRadius: number;
  brushEraseMode: boolean;
  brushStrokes: BrushStrokeParam[];
  brushCursorWorld: Vec3 | null;

  // 4.4 Interactive 3D Transform Gizmo
  gizmoMode: GizmoMode;
  gizmoSpace: GizmoSpace;
  gizmoSnapEnabled: boolean;
  gizmoTranslateSnap: number;
  gizmoRotateSnapDeg: number;
  gizmoScaleSnap: number;

  // 4.5 High-Res Screenshot Config
  screenshotConfig: ScreenshotConfig;

  // Actions
  setActiveTool: (mode: ActiveToolMode) => void;
  setToolsTab: (tab: ToolsTab) => void;
  setLastPickHit: (hit: (RayPickHit & { entityId: string; entityName: string }) | null) => void;
  addAnnotation: (ann: Omit<PersistentAnnotation, 'id'>) => string;
  removeAnnotation: (id: string) => void;
  clearAnnotations: () => void;
  setAnnotations: (annotations: PersistentAnnotation[]) => void;

  pushMeasurePoint: (pt: PickedMeasurePoint) => void;
  clearMeasurePoints: () => void;
  setPolylineClosed: (closed: boolean) => void;
  setCorridorWidth: (w: number) => void;
  setElevationProfile: (prof: ElevationProfileResult | null) => void;

  setClipBoxEnabled: (enabled: boolean) => void;
  setClipBoxShowHandles: (show: boolean) => void;
  updateClipBox: (patch: Partial<OrientedBoxState>) => void;
  setRepeatSliceConfig: (patch: Partial<RepeatSliceConfig>) => void;
  setSliceContours: (contours: SliceContour[]) => void;

  setSegPolyNdc: (pts: NdcPoint[], view: OutlineView) => void;
  appendSegPolyVertex: (ndcX: number, ndcY: number) => void;
  popSegPolyVertex: () => void;
  setSegPolyClosed: (closed: boolean) => void;
  clearSegSelection: () => void;
  setSegPreviewHighlight: (on: boolean) => void;
  setBrushRadius: (r: number) => void;
  setBrushEraseMode: (erase: boolean) => void;
  pushBrushStroke: (stroke: BrushStrokeParam) => void;
  setBrushCursorWorld: (pt: Vec3 | null) => void;

  setGizmoMode: (mode: GizmoMode) => void;
  setGizmoSpace: (space: GizmoSpace) => void;
  setGizmoSnapEnabled: (on: boolean) => void;
  updateGizmoSnaps: (patch: { translate?: number; rotateDeg?: number; scale?: number }) => void;

  updateScreenshotConfig: (patch: Partial<ScreenshotConfig>) => void;
  resetToolStore: () => void;
}

let nextAnnSeq = 1;

const INITIAL_CLIP_BOX: OrientedBoxState = {
  center: [0, 0, 0],
  halfExtents: [10, 10, 10],
  rotDeg: [0, 0, 0],
  invert: false,
};

export const useToolStore = create<ToolState>((set, get) => ({
  activeTool: 'navigate',
  toolsTab: 'measure',

  lastPickHit: null,
  annotations: [],
  measurePoints: [],
  polylineClosed: false,
  corridorWidth: 1.0,
  elevationProfile: null,

  clipBoxEnabled: false,
  clipBoxShowHandles: true,
  clipBox: { ...INITIAL_CLIP_BOX },
  repeatSlice: {
    axisPreset: 'z',
    customAxis: [0, 0, 1],
    step: 1.0,
    thickness: 0.25,
    extractContours: true,
  },
  sliceContours: [],

  segPolyNdc: [],
  segView: null,
  segPolyClosed: false,
  segPreviewHighlight: true,
  brushRadius: 1.5,
  brushEraseMode: false,
  brushStrokes: [],
  brushCursorWorld: null,

  gizmoMode: 'translate',
  gizmoSpace: 'world',
  gizmoSnapEnabled: false,
  gizmoTranslateSnap: 0.25,
  gizmoRotateSnapDeg: 5,
  gizmoScaleSnap: 0.1,

  screenshotConfig: {
    scale: 2,
    transparentBg: false,
    showScaleBar: true,
    showTriad: true,
    showColorBar: true,
  },

  setToolsTab: (toolsTab) => set({ toolsTab }),

  setActiveTool: (activeTool) =>
    set((s) => {
      const changed = activeTool !== s.activeTool;
      return {
        activeTool,
        // Leaving or switching away from a segmentation tool clears any in-progress polygon / brush
        // selection so stale shapes never remain stuck on screen after clicking Done / Orbit / etc.
        segPolyNdc: changed ? [] : s.segPolyNdc,
        segView: changed ? null : s.segView,
        segPolyClosed: changed ? false : s.segPolyClosed,
        brushStrokes: changed ? [] : s.brushStrokes,
        brushCursorWorld: changed ? null : s.brushCursorWorld,
        measurePoints:
          activeTool === 'measure-2pt' ||
          activeTool === 'measure-3pt' ||
          activeTool === 'measure-polyline'
            ? changed
              ? []
              : s.measurePoints
            : s.measurePoints,
      };
    }),

  setLastPickHit: (lastPickHit) => set({ lastPickHit }),

  addAnnotation: (ann) => {
    const id = `ann-${nextAnnSeq++}`;
    const item: PersistentAnnotation = { ...ann, id };
    useHistoryStore.getState().executeCommand({
      label: `Add Label "${item.label}"`,
      execute: () => set((s) => ({ annotations: [...s.annotations, item] })),
      undo: () => set((s) => ({ annotations: s.annotations.filter((a) => a.id !== id) })),
    });
    return id;
  },

  removeAnnotation: (id) => {
    const existing = get().annotations.find((a) => a.id === id);
    if (!existing) return;
    useHistoryStore.getState().executeCommand({
      label: `Remove Label "${existing.label}"`,
      execute: () => set((s) => ({ annotations: s.annotations.filter((a) => a.id !== id) })),
      undo: () => set((s) => ({ annotations: [...s.annotations, existing] })),
    });
  },

  clearAnnotations: () => {
    const prev = [...get().annotations];
    if (prev.length === 0) return;
    useHistoryStore.getState().executeCommand({
      label: `Clear ${prev.length} Labels`,
      execute: () => set({ annotations: [] }),
      undo: () => set({ annotations: prev }),
    });
  },

  // New ids: the saved ones would collide with the labels this session adds next.
  setAnnotations: (annotations) => set({ annotations: annotations.map((a) => ({ ...a, id: `ann-${nextAnnSeq++}` })) }),

  pushMeasurePoint: (pt) =>
    set((s) => {
      if (s.activeTool === 'measure-2pt') {
        const next = s.measurePoints.length >= 2 ? [pt] : [...s.measurePoints, pt];
        return { measurePoints: next };
      }
      if (s.activeTool === 'measure-3pt') {
        const next = s.measurePoints.length >= 3 ? [pt] : [...s.measurePoints, pt];
        return { measurePoints: next };
      }
      return { measurePoints: [...s.measurePoints, pt] };
    }),

  clearMeasurePoints: () => set({ measurePoints: [], elevationProfile: null }),
  setPolylineClosed: (polylineClosed) => set({ polylineClosed }),
  setCorridorWidth: (corridorWidth) => set({ corridorWidth: Math.max(0.05, corridorWidth) }),
  setElevationProfile: (elevationProfile) => set({ elevationProfile }),

  setClipBoxEnabled: (clipBoxEnabled) => set({ clipBoxEnabled }),
  setClipBoxShowHandles: (clipBoxShowHandles) => set({ clipBoxShowHandles }),
  updateClipBox: (patch) => set((s) => ({ clipBox: { ...s.clipBox, ...patch } })),
  setRepeatSliceConfig: (patch) =>
    set((s) => ({ repeatSlice: { ...s.repeatSlice, ...patch } })),
  setSliceContours: (sliceContours) => set({ sliceContours }),

  setSegPolyNdc: (segPolyNdc, segView) => set({ segPolyNdc, segView, segPolyClosed: false }),
  appendSegPolyVertex: (x, y) =>
    set((s) => ({ segPolyNdc: withCorner(s.segPolyNdc, { x, y }), segPolyClosed: false })),
  popSegPolyVertex: () =>
    set((s) => ({ segPolyNdc: s.segPolyNdc.slice(0, -1), segPolyClosed: false })),
  setSegPolyClosed: (segPolyClosed) => set({ segPolyClosed }),
  clearSegSelection: () =>
    set({ segPolyNdc: [], segView: null, segPolyClosed: false, brushStrokes: [], brushCursorWorld: null }),
  setSegPreviewHighlight: (segPreviewHighlight) => set({ segPreviewHighlight }),
  setBrushRadius: (brushRadius) => set({ brushRadius: Math.max(0.05, brushRadius) }),
  setBrushEraseMode: (brushEraseMode) => set({ brushEraseMode }),
  pushBrushStroke: (stroke) =>
    set((s) => ({ brushStrokes: withStroke(s.brushStrokes, stroke) })),
  setBrushCursorWorld: (brushCursorWorld) => set({ brushCursorWorld }),

  setGizmoMode: (gizmoMode) => set({ gizmoMode }),
  setGizmoSpace: (gizmoSpace) => set({ gizmoSpace }),
  setGizmoSnapEnabled: (gizmoSnapEnabled) => set({ gizmoSnapEnabled }),
  updateGizmoSnaps: (patch) =>
    set((s) => ({
      gizmoTranslateSnap: patch.translate ?? s.gizmoTranslateSnap,
      gizmoRotateSnapDeg: patch.rotateDeg ?? s.gizmoRotateSnapDeg,
      gizmoScaleSnap: patch.scale ?? s.gizmoScaleSnap,
    })),

  updateScreenshotConfig: (patch) =>
    set((s) => ({ screenshotConfig: { ...s.screenshotConfig, ...patch } })),

  resetToolStore: () =>
    set({
      activeTool: 'navigate',
      lastPickHit: null,
      annotations: [],
      measurePoints: [],
      polylineClosed: false,
      elevationProfile: null,
      clipBoxEnabled: false,
      clipBox: { ...INITIAL_CLIP_BOX },
      sliceContours: [],
      segPolyNdc: [],
      segView: null,
      segPolyClosed: false,
      brushStrokes: [],
      brushCursorWorld: null,
    }),
}));
