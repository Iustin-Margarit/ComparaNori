import { currentUnit } from '@shared/units';
import React, { useEffect, useRef } from 'react';
import {
  BOX_EDGE_INDICES,
  buildEulerBasis,
  closestParamOnAxisToRay,
  computePolylineMetrics,
  computeThreePointMeasurement,
  computeTwoPointMeasurement,
  getOrientedBoxCorners,
  getOrientedBoxFaceHandles,
  gizmoDelta,
  intersectRayPlane,
  projectClippedSegmentToScreen,
  projectWorldToScreen,
  screenToWorldRay,
  vec3Add,
  vec3Cross,
  vec3Dot,
  vec3Normalize,
  vec3Scale,
  vec3Sub,
  type BoxFaceHandle,
  type Vec3,
} from '@engine/tools/interactiveMath';
import {
  computeElevationProfileAction,
  getViewportEngine,
  pickPointAtCssPixelAction,
} from '@ui/actions/workspaceActions';
import { isViewportBgLight, useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import { displayOffset, entityDeltaFromDisplay, translateRowMajor } from '@engine/scene/sceneFrame';
import {
  displayTransformOf,
  entityGlobalShift,
  expandGroupSelection,
  isEntityEffectivelyVisible,
  targetMarkersOf,
  multiplyMat4RowMajor,
  useSceneStore,
} from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import {
  buttonReleased,
  currentDrag,
  currentGizmoDrag,
  drawsWithLeftButton,
  finishDrag,
  moveGizmoDrag,
  startDrag,
  stillDragging,
  watchDrags,
  type GizmoDrag,
} from '@ui/viewportDrag';
import type { ViewportEngine } from '@engine/viewportEngine';
import { MAX_BRUSH_STROKES, outlineSeenFrom, outlineViewOf, type NdcPoint } from '@engine/tools/segmentShape';
import { flythroughPath, useFlythroughStore } from '@ui/stores/flythroughStore';
import { useDockVisibilityStore } from '@ui/dockApi';
import { drawFilmFrame, drawTrip } from '@ui/components/viewport/flythroughOverlay';
import { niceScaleBar } from '@engine/camera/scaleBar';
import { startIdleLoop } from '@engine/idleLoop';
import { formatHeading, formatTilt, viewAngles } from '@engine/camera/viewAngles';

/** `moved`: the item being dragged, whose new place the store does not know yet. */
function getSelectedCloudCenterAndAxes(moved: Pick<GizmoDrag, 'entityId' | 'latestTransform'> | null = null): {
  entityId: string;
  pivot: Vec3;
  axes: [Vec3, Vec3, Vec3];
  transform: number[];
  displayOffset: Vec3;
} | null {
  const scene = useSceneStore.getState();
  const sel = scene.selectedIds
    .map((id) => scene.entities[id])
    .find((e) => e?.kind === 'pointcloud' && e.octreeMeta);
  if (!sel || !sel.octreeMeta) return null;
  const b = sel.octreeMeta.localBounds;
  if (!b.valid) return null;
  const cx = 0.5 * (b.minX + b.maxX);
  const cy = 0.5 * (b.minY + b.maxY);
  const cz = 0.5 * (b.minZ + b.maxZ);
  // BL-074: the pivot is where the cloud is drawn, in the scene frame.
  const offset = displayOffset(entityGlobalShift(sel), scene.sceneOrigin);
  const transform = moved?.entityId === sel.id ? moved.latestTransform : sel.transform;
  const m = translateRowMajor(transform, offset);
  const pivot: Vec3 = [
    m[0] * cx + m[1] * cy + m[2] * cz + m[3],
    m[4] * cx + m[5] * cy + m[6] * cz + m[7],
    m[8] * cx + m[9] * cy + m[10] * cz + m[11],
  ];
  const space = useToolStore.getState().gizmoSpace;
  const axes: [Vec3, Vec3, Vec3] =
    space === 'local'
      ? [
          vec3Normalize([m[0], m[4], m[8]]),
          vec3Normalize([m[1], m[5], m[9]]),
          vec3Normalize([m[2], m[6], m[10]]),
        ]
      : [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
        ];
  return { entityId: sel.id, pivot, axes, transform, displayOffset: offset };
}

/** Pure check: only render the 2D segmentation polygon overlay while a 2D segment tool is active. */
export function shouldDrawSegPolygonOverlay(activeTool: string, vertexCount: number): boolean {
  if (vertexCount <= 0) return false;
  return (
    activeTool === 'segment-polygon' ||
    activeTool === 'segment-rect' ||
    activeTool === 'segment-lasso'
  );
}

/** Pure check: only show the live polygon rubber-band edge while open and the cursor is inside the canvas. */
export function shouldDrawPolygonRubberBand(
  activeTool: string,
  segPolyClosed: boolean,
  hover: { x: number; y: number } | null,
  width: number,
  height: number
): boolean {
  if (activeTool !== 'segment-polygon' || segPolyClosed || !hover) return false;
  return hover.x >= 0 && hover.x <= width && hover.y >= 0 && hover.y <= height;
}

/**
 * BL-145: the outline in the coordinates of the view on screen, which becomes the view it belongs
 * to: a new corner goes where the mouse is. Null when there is none, or part of it is behind the camera.
 */
function outlineHere(engine: ViewportEngine, w: number, h: number): NdcPoint[] | null {
  const { segPolyNdc, segView, setSegPolyNdc } = useToolStore.getState();
  if (!segView || segPolyNdc.length === 0) return null;
  const corners = outlineSeenFrom(segView, segPolyNdc, engine.camera, w, h);
  if (corners) setSegPolyNdc(corners, outlineViewOf(engine.camera, w, h));
  return corners;
}

function distPointToSegment2d(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number
): number {
  const dx = bx - ax;
  const dy = by - ay;
  const l2 = dx * dx + dy * dy;
  if (l2 < 1e-6) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / l2));
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

export const ViewportOverlay: React.FC = () => {
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const hoverCssRef = useRef<{ x: number; y: number } | null>(null);
  const lastBrushTsRef = useRef(0);

  const activeTool = useToolStore((s) => s.activeTool);

  // Sync left-drag navigation suppression on ViewportEngine based on active tool
  useEffect(() => {
    const engine = getViewportEngine();
    if (!engine) return;
    engine.setLeftDragDisabled(drawsWithLeftButton());
    return () => {
      getViewportEngine()?.setLeftDragDisabled(false);
    };
  }, [activeTool]);

  // Pointer interaction on the overlay canvas
  useEffect(() => {
    const canvas = overlayRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    if (!parent) return;

    const getLocalCss = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      return {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
        w: Math.max(1, rect.width),
        h: Math.max(1, rect.height),
      };
    };

    const paintBrushAt = async (cssX: number, cssY: number) => {
      const now = performance.now();
      if (now - lastBrushTsRef.current < 45) return;
      lastBrushTsRef.current = now;
      const drag = currentDrag();
      const hit = await pickPointAtCssPixelAction(cssX, cssY, { recordPick: false, quiet: true });
      const ts = useToolStore.getState();
      if (hit && ts.activeTool === 'segment-brush' && !(drag?.kind === 'brush' && drag.cancelled)) {
        ts.setBrushCursorWorld(hit.worldXyz);
        ts.pushBrushStroke({
          center: hit.worldXyz,
          radius: ts.brushRadius,
          erase: ts.brushEraseMode,
        });
        const painted = useToolStore.getState().brushStrokes;
        if (painted.length === MAX_BRUSH_STROKES && painted !== ts.brushStrokes) {
          useSceneStore.getState().log('warn', 'The brush selection is full. Press Extract or Remove, then paint the rest.');
        }
      }
    };

    let rmbDownPos: { x: number; y: number } | null = null;

    const onMouseDown = (e: MouseEvent) => {
      if (e.button === 0) finishDrag(); // pressed again: its release never reached the window
      if (useFlythroughStore.getState().jobId !== null) return; // the video has the camera
      // Lab 2: short right-click closes an open segmentation polygon (like CloudCompare), while
      // right-drag still pans the camera undisturbed.
      if (e.button === 2) {
        if ((e.target as HTMLElement)?.closest('.viewport-toolbar, .vp-hud')) return;
        const tool = useToolStore.getState();
        if (tool.activeTool === 'segment-polygon' && tool.segPolyNdc.length >= 3 && !tool.segPolyClosed) {
          rmbDownPos = { x: e.clientX, y: e.clientY };
        }
        return;
      }
      if (e.button !== 0 || e.shiftKey) return;
      // Ignore clicks on floating toolbar / HUD controls inside viewport-container
      if ((e.target as HTMLElement)?.closest('.viewport-toolbar, .vp-hud')) return;

      const engine = getViewportEngine();
      if (!engine) return;
      const { x, y, w, h } = getLocalCss(e);
      const tool = useToolStore.getState();
      const ray = screenToWorldRay(engine.camera, x, y, w, h);

      // 1. Check 3D Transform Gizmo hit when gizmo mode is active
      if (tool.activeTool === 'gizmo') {
        const g = getSelectedCloudCenterAndAxes();
        if (g) {
          const originScr = projectWorldToScreen(engine.camera, g.pivot, w, h);
          const armWorld = Math.max(engine.camera.distance * 0.16, 0.25);
          if (originScr.visible) {
            let hitAxis: (0 | 1 | 2) | null = null;
            let bestDist = 18;
            for (let a = 0; a < 3; ++a) {
              const axis = g.axes[a];
              if (tool.gizmoMode === 'rotate') {
                // Sample ring points around axis
                const ref: Vec3 = Math.abs(axis[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1];
                const u = vec3Normalize(vec3Cross(axis, ref));
                const v = vec3Normalize(vec3Cross(axis, u));
                for (let k = 0; k < 24; ++k) {
                  const ang = (k / 24) * Math.PI * 2;
                  const pt = vec3Add(
                    g.pivot,
                    vec3Add(vec3Scale(u, Math.cos(ang) * armWorld * 0.85), vec3Scale(v, Math.sin(ang) * armWorld * 0.85))
                  );
                  const sp = projectWorldToScreen(engine.camera, pt, w, h);
                  const d = Math.hypot(x - sp.x, y - sp.y);
                  if (d < bestDist) {
                    bestDist = d;
                    hitAxis = a as 0 | 1 | 2;
                  }
                }
              } else {
                const tip = vec3Add(g.pivot, vec3Scale(axis, armWorld));
                const tipScr = projectWorldToScreen(engine.camera, tip, w, h);
                const d = distPointToSegment2d(x, y, originScr.x, originScr.y, tipScr.x, tipScr.y);
                if (d < bestDist) {
                  bestDist = d;
                  hitAxis = a as 0 | 1 | 2;
                }
              }
            }

            if (hitAxis !== null) {
              e.stopPropagation();
              const axisDir = g.axes[hitAxis];
              const startParam = closestParamOnAxisToRay(g.pivot, axisDir, ray.origin, ray.dir);
              let startAngleRad = 0;
              const planeHit = intersectRayPlane(ray.origin, ray.dir, g.pivot, axisDir);
              if (planeHit) {
                const ref: Vec3 = Math.abs(axisDir[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1];
                const u = vec3Normalize(vec3Cross(axisDir, ref));
                const v = vec3Normalize(vec3Cross(axisDir, u));
                const rel = vec3Sub(planeHit, g.pivot);
                startAngleRad = Math.atan2(vec3Dot(rel, v), vec3Dot(rel, u));
              }
              startDrag({
                kind: 'gizmo-axis',
                mode: tool.gizmoMode,
                entityId: g.entityId,
                axisIndex: hitAxis,
                axisDir,
                pivot: g.pivot,
                startParam,
                startAngleRad,
                origTransform: g.transform,
                latestTransform: g.transform,
                displayOffset: g.displayOffset,
              });
              return;
            }
          }
        }
      }

      // 2. Check 3D Clipping Box draggable face handles & center handle
      if (tool.clipBoxEnabled && tool.clipBoxShowHandles) {
        const handles = getOrientedBoxFaceHandles(tool.clipBox);
        let bestHandle: BoxFaceHandle | null = null;
        let bestD = 16;
        for (const hnd of handles) {
          const sp = projectWorldToScreen(engine.camera, hnd.worldPos, w, h);
          if (!sp.visible) continue;
          const d = Math.hypot(x - sp.x, y - sp.y);
          if (d < bestD) {
            bestD = d;
            bestHandle = hnd;
          }
        }
        if (bestHandle) {
          e.stopPropagation();
          const startParam = closestParamOnAxisToRay(
            tool.clipBox.center,
            bestHandle.worldNormal,
            ray.origin,
            ray.dir
          );
          startDrag({
            kind: 'clip-face',
            handle: bestHandle,
            startParam,
            origCenter: [...tool.clipBox.center],
            origHalf: [...tool.clipBox.halfExtents],
          });
          return;
        }

        const cScr = projectWorldToScreen(engine.camera, tool.clipBox.center, w, h);
        if (cScr.visible && Math.hypot(x - cScr.x, y - cScr.y) < 15) {
          e.stopPropagation();
          const planeNormal = engine.camera.getBasis().forward;
          const startHit = intersectRayPlane(ray.origin, ray.dir, tool.clipBox.center, planeNormal);
          if (startHit) {
            startDrag({
              kind: 'clip-center',
              planeNormal,
              startHit,
              origCenter: [...tool.clipBox.center],
            });
            return;
          }
        }
      }

      // 3. Scissors / Rect / Lasso / 3D Sphere Brush tools
      const ndcX = (x / w) * 2 - 1;
      const ndcY = 1 - (y / h) * 2;
      const at = { x: ndcX, y: ndcY };
      if (tool.activeTool === 'segment-polygon') {
        if (!tool.segPolyClosed && outlineHere(engine, w, h)) tool.appendSegPolyVertex(ndcX, ndcY);
        else tool.setSegPolyNdc([at], outlineViewOf(engine.camera, w, h));
        return;
      }
      if (tool.activeTool === 'segment-rect') {
        startDrag({ kind: 'rect' });
        tool.setSegPolyNdc([at, at, at, at], outlineViewOf(engine.camera, w, h));
        return;
      }
      if (tool.activeTool === 'segment-lasso') {
        startDrag({ kind: 'lasso' });
        tool.setSegPolyNdc([at], outlineViewOf(engine.camera, w, h));
        return;
      }
      if (tool.activeTool === 'segment-brush') {
        startDrag({ kind: 'brush', strokesBefore: tool.brushStrokes, cancelled: false });
        void paintBrushAt(x, y);
        return;
      }

      // 4. Precision Picking & Measuring (single click)
      if (
        tool.activeTool === 'pick-inspect' ||
        tool.activeTool === 'measure-2pt' ||
        tool.activeTool === 'measure-3pt' ||
        tool.activeTool === 'measure-polyline'
      ) {
        const downX = x;
        const downY = y;
        const onClickUp = (upEv: MouseEvent) => {
          window.removeEventListener('mouseup', onClickUp);
          const upPos = getLocalCss(upEv);
          // Only trigger pick if user clicked (not orbited)
          if (Math.hypot(upPos.x - downX, upPos.y - downY) > 4) return;
          void (async () => {
            const hit = await pickPointAtCssPixelAction(upPos.x, upPos.y);
            if (!hit) return;
            const ts = useToolStore.getState();
            if (ts.activeTool === 'pick-inspect') {
              useSceneStore
                .getState()
                .log(
                  'ok',
                  `Picked ${hit.entityName}: Global (${hit.globalXyz[0].toFixed(4)}, ${hit.globalXyz[1].toFixed(4)}, ${hit.globalXyz[2].toFixed(4)}) | Scalar=${hit.scalar.toFixed(4)}`,
                  { quiet: true } // the pick panel shows it
                );
            } else {
              ts.pushMeasurePoint({
                worldXyz: hit.worldXyz,
                globalXyz: hit.globalXyz,
                entityId: hit.entityId,
              });
              if (ts.activeTool === 'measure-polyline' && useToolStore.getState().measurePoints.length >= 2) {
                void computeElevationProfileAction();
              }
            }
          })();
        };
        window.addEventListener('mouseup', onClickUp);
      }
    };

    const onMouseMove = (e: MouseEvent) => {
      const { x, y, w, h } = getLocalCss(e);
      hoverCssRef.current = { x, y };
      const drag = currentDrag();
      const engine = getViewportEngine();
      if (!engine || !drag || !stillDragging(e.buttons)) return;

      const ndcX = (x / w) * 2 - 1;
      const ndcY = 1 - (y / h) * 2;
      const tool = useToolStore.getState();

      if (drag.kind === 'rect') {
        const start = outlineHere(engine, w, h)?.[0];
        if (!start) return;
        tool.setSegPolyNdc(
          [start, { x: ndcX, y: start.y }, { x: ndcX, y: ndcY }, { x: start.x, y: ndcY }],
          outlineViewOf(engine.camera, w, h)
        );
        return;
      }

      if (drag.kind === 'lasso') {
        const last = outlineHere(engine, w, h)?.at(-1);
        if (last && Math.hypot(ndcX - last.x, ndcY - last.y) > 0.025) {
          tool.appendSegPolyVertex(ndcX, ndcY);
        }
        return;
      }

      if (drag.kind === 'brush') {
        void paintBrushAt(x, y);
        return;
      }

      const ray = screenToWorldRay(engine.camera, x, y, w, h);

      if (drag.kind === 'clip-face') {
        const curParam = closestParamOnAxisToRay(
          drag.origCenter,
          drag.handle.worldNormal,
          ray.origin,
          ray.dir
        );
        const delta = curParam - drag.startParam;
        const ai = drag.handle.axisIndex;
        const nextHalf: Vec3 = [...drag.origHalf];
        const proposedHalf = Math.max(0.05, drag.origHalf[ai] + delta * 0.5);
        const actualDelta = (proposedHalf - drag.origHalf[ai]) * 2.0;
        nextHalf[ai] = proposedHalf;
        const shift = vec3Scale(drag.handle.worldNormal, actualDelta * 0.5);
        tool.updateClipBox({
          center: vec3Add(drag.origCenter, shift),
          halfExtents: nextHalf,
        });
        return;
      }

      if (drag.kind === 'clip-center') {
        const hit = intersectRayPlane(ray.origin, ray.dir, drag.origCenter, drag.planeNormal);
        if (hit) {
          const delta = vec3Sub(hit, drag.startHit);
          tool.updateClipBox({ center: vec3Add(drag.origCenter, delta) });
        }
        return;
      }

      if (drag.kind === 'gizmo-axis') {
        const deltaMat = gizmoDelta(drag, ray, {
          armWorld: Math.max(engine.camera.distance * 0.16, 0.25),
          allAxes: e.shiftKey,
          snapEnabled: tool.gizmoSnapEnabled,
          translateSnap: tool.gizmoTranslateSnap,
          rotateSnapDeg: tool.gizmoRotateSnapDeg,
          scaleSnap: tool.gizmoScaleSnap,
        });
        // BL-074: D' = Δ·D in the scene frame means M' = T(−t)·Δ·T(t)·M for the stored matrix.
        moveGizmoDrag(drag, multiplyMat4RowMajor(entityDeltaFromDisplay(deltaMat, drag.displayOffset), drag.origTransform));
      }
    };

    const onMouseUp = (e: MouseEvent) => {
      if (e.button === 2 && rmbDownPos) {
        const moved = Math.hypot(e.clientX - rmbDownPos.x, e.clientY - rmbDownPos.y);
        rmbDownPos = null;
        if (moved <= 4) {
          const tool = useToolStore.getState();
          if (tool.activeTool === 'segment-polygon' && tool.segPolyNdc.length >= 3) {
            tool.setSegPolyClosed(true);
          }
        }
        return;
      }
      buttonReleased(e.button);
    };

    // CloudCompare-style Double-Click Pick Rotation Center in Navigate mode
    const onDoubleClick = (e: MouseEvent) => {
      if (e.button !== 0 || useFlythroughStore.getState().jobId !== null) return;
      if ((e.target as HTMLElement)?.closest('.viewport-toolbar, .vp-hud')) return;
      if (useToolStore.getState().activeTool !== 'navigate') return;
      const engine = getViewportEngine();
      if (!engine) return;
      const { x, y } = getLocalCss(e);
      void pickPointAtCssPixelAction(x, y, { recordPick: false }).then((hit) => {
        if (!hit) return;
        const eng = getViewportEngine();
        if (!eng) return;
        eng.camera.setTargetPreserveEye(hit.worldXyz);
        useSceneStore
          .getState()
          .log(
            'info',
            `Orbit pivot set to [${hit.globalXyz[0].toFixed(2)}, ${hit.globalXyz[1].toFixed(2)}, ${hit.globalXyz[2].toFixed(2)}]`
          );
      });
    };

    const onMouseLeave = () => {
      hoverCssRef.current = null;
    };

    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      const tool = useToolStore.getState();
      if (tool.activeTool !== 'segment-polygon') return;
      if (e.key === 'Backspace' && tool.segPolyNdc.length > 0) {
        e.preventDefault();
        tool.popSegPolyVertex();
      }
    };

    parent.addEventListener('mousedown', onMouseDown, true);
    parent.addEventListener('dblclick', onDoubleClick);
    parent.addEventListener('mouseleave', onMouseLeave);
    window.addEventListener('mousemove', onMouseMove);
    window.addEventListener('mouseup', onMouseUp);
    window.addEventListener('keydown', onKeyDown);
    const stopWatching = watchDrags();
    return () => {
      stopWatching();
      parent.removeEventListener('mousedown', onMouseDown, true);
      parent.removeEventListener('dblclick', onDoubleClick);
      parent.removeEventListener('mouseleave', onMouseLeave);
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  // Synchronized 2D Overlay Render Loop (annotations, measurements, clip box, gizmo, compass, scale bar)
  // Dirty-checked on camera/tool/scene/theme signature so idle frames spend ~0 ms/s on the main thread.
  useEffect(() => {
    let cachedThemeKey = '';
    let cachedInk = '#e2e8f0';
    let cachedBgHalo = '#090b0e';
    let cachedAccentInk = '#f59e0b';
    let lastDrawSig = '';
    let lastToolRef: unknown = null;
    let lastEntitiesRef: unknown = null;
    let lastSelectedRef: unknown = null;
    let lastEngineRef: unknown = null;
    let lastTripRef: unknown = null;
    let lastMovedRef: unknown = null;

    const draw = (): boolean => {
      const canvas = overlayRef.current;
      const engine = getViewportEngine();
      if (!canvas || !engine) return false;
      {
        const w = Math.max(1, canvas.clientWidth);
        const h = Math.max(1, canvas.clientHeight);
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const pw = Math.round(w * dpr);
        const ph = Math.round(h * dpr);
        const cam = engine.camera;
        const tool = useToolStore.getState();
        const sceneState = useSceneStore.getState();
        const prefs = useUiPrefsStore.getState();
        const hover = hoverCssRef.current;
        const themeKey = `${prefs.theme}|${prefs.accent}|${prefs.viewportBgPreset}`;
        const moved = currentGizmoDrag();
        const film = useFlythroughStore.getState();
        const trip = useDockVisibilityStore.getState().visible.video ? flythroughPath(film, sceneState.sceneOrigin) : null;
        // The line would run through the picture while the camera flies along it.
        const filmSig = trip ? (film.playing || film.exporting ? 'fly' : 'plan') : '';
        const drawSig =
          `${filmSig}|${pw}x${ph}@${dpr}|${themeKey}|${prefs.showPivotReticle ? 1 : 0}|${prefs.showSelectionBBox ? 1 : 0}|${prefs.showTargetLabels ? 1 : 0}|` +
          `${cam.yaw.toFixed(5)},${cam.pitch.toFixed(5)},${cam.distance.toFixed(4)},` +
          `${cam.target[0].toFixed(4)},${cam.target[1].toFixed(4)},${cam.target[2].toFixed(4)},` +
          `${cam.fovDeg},${cam.projection}|${hover ? `${hover.x.toFixed(1)},${hover.y.toFixed(1)}` : ''}`;

        const dirty =
          canvas.width !== pw ||
          canvas.height !== ph ||
          drawSig !== lastDrawSig ||
          tool !== lastToolRef ||
          sceneState.entities !== lastEntitiesRef ||
          sceneState.selectedIds !== lastSelectedRef ||
          trip !== lastTripRef ||
          moved?.latestTransform !== lastMovedRef ||
          engine !== lastEngineRef;

        if (!dirty) return false;
        lastDrawSig = drawSig;
        lastToolRef = tool;
        lastEntitiesRef = sceneState.entities;
        lastSelectedRef = sceneState.selectedIds;
        lastEngineRef = engine;
        lastTripRef = trip;
        lastMovedRef = moved?.latestTransform;

        if (themeKey !== cachedThemeKey) {
          cachedThemeKey = themeKey;
          const vpIsLight = isViewportBgLight(prefs.viewportBgPreset, prefs.theme);
          cachedInk = vpIsLight ? '#0f172a' : '#eef2f7';
          cachedBgHalo = vpIsLight ? '#f8fafc' : '#050911';
          cachedAccentInk = vpIsLight ? '#b45309' : '#fbbf24';
        }

        if (canvas.width !== pw || canvas.height !== ph) {
          canvas.width = pw;
          canvas.height = ph;
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, w, h);

          const drawPill = (tx: number, ty: number, text: string, accent = '#38bdf8') => {
            ctx.save();
            ctx.font = '600 11px Consolas, monospace';
            const tw = ctx.measureText(text).width;
            const bx = tx - tw * 0.5 - 6;
            const by = ty - 18;
            ctx.fillStyle = 'rgba(11, 17, 27, 0.88)';
            ctx.strokeStyle = accent;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.roundRect(bx, by, tw + 12, 18, 4);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = '#f8fafc';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(text, tx, by + 9);
            ctx.restore();
          };

          if (trip) {
            const filmInk = { accent: cachedAccentInk, halo: cachedBgHalo };
            drawFilmFrame(ctx, w, h, filmInk, filmSig === 'plan');
            if (filmSig === 'plan') drawTrip(ctx, cam, trip, w, h, filmInk);
          }

          // A0. CloudCompare-style 3D Yellow Selection Bounding Box (shows full scan extent incl. far outliers)
          if (prefs.showSelectionBBox && sceneState.selectedIds.length > 0) {
            const vp = cam.getViewProjectionMatrix(Math.max(w, 1) / Math.max(h, 1), true);
            const bboxColor = isViewportBgLight(prefs.viewportBgPreset, prefs.theme) ? '#d97706' : '#facc15';
            ctx.save();
            ctx.strokeStyle = bboxColor;
            ctx.lineWidth = 1.25;
            ctx.globalAlpha = 0.92;
            for (const eid of expandGroupSelection(sceneState.entities, sceneState.selectedIds)) {
              const ent = sceneState.entities[eid];
              if (!ent || !isEntityEffectivelyVisible(sceneState.entities, eid)) continue;
              const bounds =
                ent.kind === 'pointcloud'
                  ? ent.octreeMeta?.localBounds ?? ent.cloudSummary?.localBounds
                  : ent.kind === 'mesh'
                    ? ent.meshSummary?.localBounds
                    : ent.kind === 'polylines'
                      ? ent.vectorData?.geometry.localBounds
                      : undefined;
              if (!bounds || !bounds.valid) continue;

              const m = displayTransformOf(
                moved?.entityId === eid ? { ...ent, transform: moved.latestTransform } : ent,
                sceneState.sceneOrigin
              );
              const xs = [bounds.minX, bounds.maxX];
              const ys = [bounds.minY, bounds.maxY];
              const zs = [bounds.minZ, bounds.maxZ];
              // Corner ordering matching BOX_EDGE_INDICES (bit0=x, bit1=y, bit2=z):
              // 0:(-,-,-), 1:(+,-,-), 2:(-,+,-), 3:(+,+,-), 4:(-,-,+), 5:(+,-,+), 6:(-,+,+), 7:(+,+,+)
              const localCorners: Vec3[] = [
                [xs[0], ys[0], zs[0]],
                [xs[1], ys[0], zs[0]],
                [xs[0], ys[1], zs[0]],
                [xs[1], ys[1], zs[0]],
                [xs[0], ys[0], zs[1]],
                [xs[1], ys[0], zs[1]],
                [xs[0], ys[1], zs[1]],
                [xs[1], ys[1], zs[1]],
              ];
              const worldCorners: Vec3[] = localCorners.map(([lx, ly, lz]) => [
                m[0] * lx + m[1] * ly + m[2] * lz + m[3],
                m[4] * lx + m[5] * ly + m[6] * lz + m[7],
                m[8] * lx + m[9] * ly + m[10] * lz + m[11],
              ]);

              ctx.beginPath();
              for (const [ia, ib] of BOX_EDGE_INDICES) {
                const seg = projectClippedSegmentToScreen(vp, worldCorners[ia], worldCorners[ib], w, h);
                if (!seg) continue;
                ctx.moveTo(seg.x0, seg.y0);
                ctx.lineTo(seg.x1, seg.y1);
              }
              ctx.stroke();
            }
            ctx.restore();
          }

          // A1. 10.13 L2: labeled target points (TargetID): a ring and the ID, so a 5-point target
          // cloud is visible at any point size and pairs can be checked by eye.
          if (prefs.showTargetLabels) {
            const markers = targetMarkersOf(sceneState.entities, sceneState.sceneOrigin);
            if (markers.length > 0) {
              ctx.save();
              ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
              ctx.textAlign = 'left';
              ctx.textBaseline = 'bottom';
              for (const mk of markers) {
                const sp = projectWorldToScreen(cam, mk.world, w, h);
                if (!sp.visible || sp.x < -20 || sp.y < -20 || sp.x > w + 20 || sp.y > h + 20) continue;
                const col = mk.color
                  ? `rgb(${Math.round(mk.color[0] * 255)}, ${Math.round(mk.color[1] * 255)}, ${Math.round(mk.color[2] * 255)})`
                  : cachedAccentInk;
                ctx.lineWidth = 3.4;
                ctx.strokeStyle = cachedBgHalo;
                ctx.beginPath();
                ctx.arc(sp.x, sp.y, 5, 0, Math.PI * 2);
                ctx.stroke();
                ctx.lineWidth = 1.6;
                ctx.strokeStyle = col;
                ctx.beginPath();
                ctx.arc(sp.x, sp.y, 5, 0, Math.PI * 2);
                ctx.stroke();
                ctx.lineWidth = 2.8;
                ctx.strokeStyle = cachedBgHalo;
                ctx.strokeText(mk.label, sp.x + 7, sp.y - 5);
                ctx.fillStyle = col;
                ctx.fillText(mk.label, sp.x + 7, sp.y - 5);
              }
              ctx.restore();
            }
          }

          // A. Repeat-Slice 3D Contours
          if (tool.sliceContours.length > 0) {
            ctx.save();
            ctx.strokeStyle = 'rgba(52, 211, 153, 0.9)';
            ctx.lineWidth = 1.6;
            for (const c of tool.sliceContours) {
              if (c.worldPoints.length < 2) continue;
              ctx.beginPath();
              let started = false;
              for (const wp of c.worldPoints) {
                const sp = projectWorldToScreen(cam, wp, w, h);
                if (!sp.visible) continue;
                if (!started) {
                  ctx.moveTo(sp.x, sp.y);
                  started = true;
                } else {
                  ctx.lineTo(sp.x, sp.y);
                }
              }
              if (started && c.worldPoints.length >= 3) ctx.closePath();
              ctx.stroke();
            }
            ctx.restore();
          }

          // B. Interactive 3D Clipping Box Wireframe & Draggable Face Handles
          if (tool.clipBoxEnabled) {
            const corners = getOrientedBoxCorners(tool.clipBox);
            const scrCorners = corners.map((c) => projectWorldToScreen(cam, c, w, h));

            ctx.save();
            ctx.strokeStyle = tool.clipBox.invert ? '#f87171' : '#38bdf8';
            ctx.lineWidth = 1.6;
            ctx.setLineDash([5, 3]);
            for (const [a, b] of BOX_EDGE_INDICES) {
              const pa = scrCorners[a];
              const pb = scrCorners[b];
              if (!pa.visible && !pb.visible) continue;
              ctx.beginPath();
              ctx.moveTo(pa.x, pa.y);
              ctx.lineTo(pb.x, pb.y);
              ctx.stroke();
            }
            ctx.setLineDash([]);

            if (tool.clipBoxShowHandles) {
              const handles = getOrientedBoxFaceHandles(tool.clipBox);
              for (const hnd of handles) {
                const sp = projectWorldToScreen(cam, hnd.worldPos, w, h);
                if (!sp.visible) continue;
                ctx.fillStyle = hnd.color;
                ctx.strokeStyle = '#0b111b';
                ctx.lineWidth = 1.5;
                ctx.beginPath();
                ctx.arc(sp.x, sp.y, 6, 0, Math.PI * 2);
                ctx.fill();
                ctx.stroke();
              }
              const cSp = projectWorldToScreen(cam, tool.clipBox.center, w, h);
              if (cSp.visible) {
                ctx.fillStyle = '#fbbf24';
                ctx.strokeStyle = '#0b111b';
                ctx.lineWidth = 1.5;
                ctx.beginPath();
                ctx.arc(cSp.x, cSp.y, 6.5, 0, Math.PI * 2);
                ctx.fill();
                ctx.stroke();
              }
            }
            ctx.restore();
          }

          // C. Measurement Overlays (2-pt, 3-pt, Polyline / Polygon)
          if (tool.measurePoints.length > 0) {
            const scrPts = tool.measurePoints.map((p) => projectWorldToScreen(cam, p.worldXyz, w, h));
            ctx.save();
            if (
              (tool.activeTool === 'measure-3pt' && scrPts.length === 3) ||
              (tool.activeTool === 'measure-polyline' && tool.polylineClosed && scrPts.length >= 3)
            ) {
              ctx.fillStyle = 'rgba(56, 189, 248, 0.16)';
              ctx.beginPath();
              scrPts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
              ctx.closePath();
              ctx.fill();
            }

            ctx.strokeStyle = '#fbbf24';
            ctx.lineWidth = 2;
            ctx.beginPath();
            scrPts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
            if (
              (tool.activeTool === 'measure-3pt' && scrPts.length === 3) ||
              (tool.activeTool === 'measure-polyline' && tool.polylineClosed && scrPts.length >= 3)
            ) {
              ctx.closePath();
            }
            ctx.stroke();

            scrPts.forEach((p, idx) => {
              if (!p.visible) return;
              ctx.fillStyle = '#fbbf24';
              ctx.strokeStyle = '#0b111b';
              ctx.lineWidth = 2;
              ctx.beginPath();
              ctx.arc(p.x, p.y, 4.5, 0, Math.PI * 2);
              ctx.fill();
              ctx.stroke();
              drawPill(p.x, p.y - 4, `P${idx + 1}`, '#fbbf24');
            });

            if (tool.activeTool === 'measure-2pt' && tool.measurePoints.length === 2) {
              const m = computeTwoPointMeasurement(
                tool.measurePoints[0].globalXyz,
                tool.measurePoints[1].globalXyz
              );
              const mx = 0.5 * (scrPts[0].x + scrPts[1].x);
              const my = 0.5 * (scrPts[0].y + scrPts[1].y);
              drawPill(
                mx,
                my,
                `D=${m.dist3d.toFixed(3)}${currentUnit()} | H=${m.distHoriz.toFixed(3)}${currentUnit()} | dZ=${m.dz.toFixed(3)}${currentUnit()} | ${m.slopeDeg.toFixed(1)}°`,
                '#34d399'
              );
            } else if (tool.activeTool === 'measure-3pt' && tool.measurePoints.length === 3) {
              const m = computeThreePointMeasurement(
                tool.measurePoints[0].globalXyz,
                tool.measurePoints[1].globalXyz,
                tool.measurePoints[2].globalXyz
              );
              drawPill(
                scrPts[1].x,
                scrPts[1].y + 26,
                `∠B=${m.angleDeg.toFixed(2)}° | Area=${m.area.toFixed(3)} ${currentUnit()}²`,
                '#34d399'
              );
            } else if (tool.activeTool === 'measure-polyline' && tool.measurePoints.length >= 2) {
              const m = computePolylineMetrics(
                tool.measurePoints.map((p) => p.globalXyz),
                tool.polylineClosed
              );
              const last = scrPts[scrPts.length - 1];
              drawPill(
                last.x,
                last.y + 26,
                tool.polylineClosed
                  ? `Perim=${m.totalLength3d.toFixed(2)}${currentUnit()} | Area3D=${m.polygonArea3d.toFixed(2)} ${currentUnit()}²`
                  : `Len=${m.totalLength3d.toFixed(2)}${currentUnit()} | +${m.elevGain.toFixed(2)}${currentUnit()} / -${m.elevLoss.toFixed(2)}${currentUnit()}`,
                '#38bdf8'
              );
            }
            ctx.restore();
          }

          // D. Last Picked Point Highlight & Persistent 3D Annotations
          if (tool.lastPickHit && tool.lastPickHit.hit) {
            const sp = projectWorldToScreen(cam, tool.lastPickHit.worldXyz, w, h);
            if (sp.visible) {
              ctx.save();
              ctx.strokeStyle = '#38bdf8';
              ctx.lineWidth = 1.6;
              ctx.beginPath();
              ctx.arc(sp.x, sp.y, 7, 0, Math.PI * 2);
              ctx.moveTo(sp.x - 11, sp.y);
              ctx.lineTo(sp.x + 11, sp.y);
              ctx.moveTo(sp.x, sp.y - 11);
              ctx.lineTo(sp.x, sp.y + 11);
              ctx.stroke();
              ctx.restore();
            }
          }

          for (const ann of tool.annotations) {
            if (!ann.visible) continue;
            const sp = projectWorldToScreen(cam, ann.worldXyz, w, h);
            if (!sp.visible) continue;
            ctx.save();
            ctx.fillStyle = '#34d399';
            ctx.strokeStyle = '#0b111b';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(sp.x, sp.y, 4.5, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
            ctx.strokeStyle = 'rgba(52, 211, 153, 0.7)';
            ctx.beginPath();
            ctx.moveTo(sp.x, sp.y);
            ctx.lineTo(sp.x + 14, sp.y - 18);
            ctx.stroke();
            drawPill(
              sp.x + 14,
              sp.y - 18,
              `${ann.label} (${ann.globalXyz[0].toFixed(2)}, ${ann.globalXyz[1].toFixed(2)}, ${ann.globalXyz[2].toFixed(2)})`,
              '#34d399'
            );
            ctx.restore();
          }

          // E. 2D Scissors / Rect / Lasso Selection Overlay
          const outline =
            tool.segView && shouldDrawSegPolygonOverlay(tool.activeTool, tool.segPolyNdc.length)
              ? outlineSeenFrom(tool.segView, tool.segPolyNdc, cam, w, h)
              : null;
          if (outline) {
            ctx.save();
            const pxPts = outline.map((p) => ({
              x: (p.x * 0.5 + 0.5) * w,
              y: (0.5 - p.y * 0.5) * h,
            }));
            ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
            ctx.strokeStyle = '#22d3ee';
            ctx.lineWidth = 1.8;
            ctx.setLineDash([6, 4]);
            ctx.beginPath();
            pxPts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
            if (shouldDrawPolygonRubberBand(tool.activeTool, tool.segPolyClosed, hoverCssRef.current, w, h)) {
              ctx.lineTo(hoverCssRef.current!.x, hoverCssRef.current!.y);
            }
            if (pxPts.length >= 3) {
              ctx.closePath();
              ctx.fill();
            }
            ctx.stroke();
            ctx.setLineDash([]);
            if (tool.activeTool === 'segment-polygon') {
              ctx.fillStyle = '#22d3ee';
              for (const p of pxPts) {
                ctx.beginPath();
                ctx.arc(p.x, p.y, 3.5, 0, Math.PI * 2);
                ctx.fill();
              }
            }
            ctx.restore();
          }

          // F. 3D Sphere Brush Strokes Overlay
          if (tool.activeTool === 'segment-brush' && tool.brushStrokes.length > 0) {
            const worldPerPx =
              (2 * cam.distance * Math.tan(((cam.fovDeg * Math.PI) / 180) * 0.5)) / h;
            ctx.save();
            for (const st of tool.brushStrokes) {
              const sp = projectWorldToScreen(cam, st.center, w, h);
              if (!sp.visible) continue;
              const rPx = Math.max(4, Math.min(200, st.radius / Math.max(worldPerPx, 1e-6)));
              ctx.strokeStyle = st.erase ? 'rgba(248,113,113,0.7)' : 'rgba(34,211,238,0.65)';
              ctx.lineWidth = 1.5;
              ctx.beginPath();
              ctx.arc(sp.x, sp.y, rPx, 0, Math.PI * 2);
              ctx.stroke();
            }
            ctx.restore();
          }

          // G. Interactive 3D Transform Gizmo (Translate / Rotate / Scale)
          if (tool.activeTool === 'gizmo') {
            const g = getSelectedCloudCenterAndAxes(moved);
            const gizmoMode = moved?.mode ?? tool.gizmoMode;
            if (g) {
              const originScr = projectWorldToScreen(cam, g.pivot, w, h);
              const armWorld = Math.max(cam.distance * 0.16, 0.25);
              const colors = ['#f87171', '#4ade80', '#38bdf8'];
              const names = ['X', 'Y', 'Z'];
              if (originScr.visible) {
                ctx.save();
                for (let a = 0; a < 3; ++a) {
                  const axis = g.axes[a];
                  ctx.strokeStyle = colors[a];
                  ctx.fillStyle = colors[a];
                  if (gizmoMode === 'rotate') {
                    const ref: Vec3 = Math.abs(axis[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1];
                    const u = vec3Normalize(vec3Cross(axis, ref));
                    const v = vec3Normalize(vec3Cross(axis, u));
                    ctx.lineWidth = 2.4;
                    ctx.beginPath();
                    for (let k = 0; k <= 32; ++k) {
                      const ang = (k / 32) * Math.PI * 2;
                      const pt = vec3Add(
                        g.pivot,
                        vec3Add(
                          vec3Scale(u, Math.cos(ang) * armWorld * 0.85),
                          vec3Scale(v, Math.sin(ang) * armWorld * 0.85)
                        )
                      );
                      const sp = projectWorldToScreen(cam, pt, w, h);
                      if (k === 0) ctx.moveTo(sp.x, sp.y);
                      else ctx.lineTo(sp.x, sp.y);
                    }
                    ctx.stroke();
                  } else {
                    const tip = vec3Add(g.pivot, vec3Scale(axis, armWorld));
                    const tipScr = projectWorldToScreen(cam, tip, w, h);
                    ctx.lineWidth = 2.6;
                    ctx.beginPath();
                    ctx.moveTo(originScr.x, originScr.y);
                    ctx.lineTo(tipScr.x, tipScr.y);
                    ctx.stroke();

                    if (gizmoMode === 'translate') {
                      const ang = Math.atan2(tipScr.y - originScr.y, tipScr.x - originScr.x);
                      ctx.beginPath();
                      ctx.moveTo(tipScr.x, tipScr.y);
                      ctx.lineTo(tipScr.x - 10 * Math.cos(ang - 0.4), tipScr.y - 10 * Math.sin(ang - 0.4));
                      ctx.lineTo(tipScr.x - 10 * Math.cos(ang + 0.4), tipScr.y - 10 * Math.sin(ang + 0.4));
                      ctx.closePath();
                      ctx.fill();
                    } else {
                      ctx.fillRect(tipScr.x - 5, tipScr.y - 5, 10, 10);
                    }
                    ctx.font = '700 11px Consolas, monospace';
                    ctx.fillText(names[a], tipScr.x + 7, tipScr.y + 4);
                  }
                }
                ctx.fillStyle = '#f8fafc';
                ctx.beginPath();
                ctx.arc(originScr.x, originScr.y, 4, 0, Math.PI * 2);
                ctx.fill();
                ctx.restore();
              }
            }
          }

          // H. Borderless Bottom-Right 3D Orientation Triad, Scale Bar & 3D Orbit Pivot Reticle
          const hasEntities = Object.keys(sceneState.entities).length > 0;
          const ink = cachedInk;
          const bgHalo = cachedBgHalo;
          const accentInk = cachedAccentInk;

          // H1. Subtle 3D Orbit Pivot Reticle at camera target (toggleable from ViewStrip / View menu)
          if (hasEntities && prefs.showPivotReticle) {
            const pivotScr = projectWorldToScreen(cam, cam.target, w, h);
            if (pivotScr.visible && pivotScr.x > 12 && pivotScr.x < w - 12 && pivotScr.y > 12 && pivotScr.y < h - 12) {
              ctx.save();
              ctx.strokeStyle = accentInk;
              ctx.globalAlpha = 0.42;
              ctx.lineWidth = 1;
              ctx.setLineDash([3, 3]);
              ctx.beginPath();
              ctx.arc(pivotScr.x, pivotScr.y, 13, 0, Math.PI * 2);
              ctx.stroke();
              ctx.setLineDash([]);
              ctx.beginPath();
              ctx.moveTo(pivotScr.x - 9, pivotScr.y);
              ctx.lineTo(pivotScr.x - 3, pivotScr.y);
              ctx.moveTo(pivotScr.x + 3, pivotScr.y);
              ctx.lineTo(pivotScr.x + 9, pivotScr.y);
              ctx.moveTo(pivotScr.x, pivotScr.y - 9);
              ctx.lineTo(pivotScr.x, pivotScr.y - 3);
              ctx.moveTo(pivotScr.x, pivotScr.y + 3);
              ctx.lineTo(pivotScr.x, pivotScr.y + 9);
              ctx.stroke();
              ctx.restore();
            }
          }

          // H2. Borderless 3D XYZ Orientation Triad (bottom-right, CloudCompare style — zero box)
          {
            const { right, up, forward } = cam.getBasis();
            const cx = w - 34;
            const cy = h - 34;
            const arm = 22;
            const axes: Array<{ label: string; vec: [number, number, number]; color: string }> = [
              { label: 'X', vec: [1, 0, 0], color: '#ef4444' },
              { label: 'Y', vec: [0, 1, 0], color: '#22c55e' },
              { label: 'Z', vec: [0, 0, 1], color: '#0ea5e9' },
            ];
            const projected = axes
              .map((a) => ({
                ...a,
                sx: a.vec[0] * right[0] + a.vec[1] * right[1] + a.vec[2] * right[2],
                sy: -(a.vec[0] * up[0] + a.vec[1] * up[1] + a.vec[2] * up[2]),
                depth: -(a.vec[0] * forward[0] + a.vec[1] * forward[1] + a.vec[2] * forward[2]),
              }))
              .sort((a, b) => a.depth - b.depth);

            ctx.save();
            ctx.font = '700 10px "Cascadia Mono", Consolas, monospace';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            for (const a of projected) {
              const ex = cx + a.sx * arm;
              const ey = cy + a.sy * arm;
              ctx.strokeStyle = a.color;
              ctx.lineWidth = 1.8;
              ctx.beginPath();
              ctx.moveTo(cx, cy);
              ctx.lineTo(ex, ey);
              ctx.stroke();

              const lx = cx + a.sx * (arm + 8);
              const ly = cy + a.sy * (arm + 8);
              ctx.lineWidth = 2.5;
              ctx.strokeStyle = bgHalo;
              ctx.strokeText(a.label, lx, ly);
              ctx.fillStyle = a.color;
              ctx.fillText(a.label, lx, ly);
            }
            ctx.fillStyle = ink;
            ctx.fillRect(cx - 1.5, cy - 1.5, 3, 3);

            // Heading and tilt of the camera, above the axes they describe.
            if (hasEntities) {
              const { heading, tilt } = viewAngles(cam.yaw, cam.pitch);
              ctx.font = '11px "Cascadia Mono", Consolas, monospace';
              ctx.lineWidth = 2.5;
              ctx.strokeStyle = bgHalo;
              ctx.fillStyle = ink;
              const rows = [
                ['HDG', formatHeading(heading)],
                ['TILT', formatTilt(tilt)],
              ];
              rows.forEach(([name, value], i) => {
                const y = h - 98 + i * 15;
                ctx.textAlign = 'left';
                ctx.globalAlpha = 0.72;
                ctx.strokeText(name, w - 84, y);
                ctx.fillText(name, w - 84, y);
                ctx.textAlign = 'right';
                ctx.globalAlpha = 1;
                ctx.strokeText(value, w - 14, y);
                ctx.fillText(value, w - 14, y);
              });
            }
            ctx.restore();
          }

          // H3. Borderless Live Metric Scale Bar (bottom-right beside XYZ triad — zero box, zero collision).
          // 10.12 P2-7: orthographic only, like CloudCompare: in perspective no single length is
          // right across the view, and the old bar was only true at the pivot depth.
          const worldPerPx = hasEntities ? cam.worldPerPixel(h) : null;
          const bar = worldPerPx !== null ? niceScaleBar(worldPerPx, 110) : null;
          if (bar) {
            ctx.save();
            const barPx = bar.px;
            const sx1 = w - 76;
            const sx0 = sx1 - barPx;
            const sy0 = h - 24;

            if (sx0 > 12) {
              // Subtle halo behind rule so it stays crisp on both light and dark viewports
              ctx.strokeStyle = bgHalo;
              ctx.lineWidth = 3.2;
              ctx.beginPath();
              ctx.moveTo(sx0, sy0 - 5);
              ctx.lineTo(sx0, sy0);
              ctx.lineTo(sx1, sy0);
              ctx.lineTo(sx1, sy0 - 5);
              ctx.stroke();

              ctx.strokeStyle = ink;
              ctx.lineWidth = 1.5;
              ctx.beginPath();
              ctx.moveTo(sx0, sy0 - 5);
              ctx.lineTo(sx0, sy0);
              ctx.lineTo(sx1, sy0);
              ctx.lineTo(sx1, sy0 - 5);
              ctx.moveTo(sx0 + barPx * 0.5, sy0 - 3);
              ctx.lineTo(sx0 + barPx * 0.5, sy0);
              ctx.stroke();

              const label = bar.label;
              ctx.font = '700 10.5px "Cascadia Mono", Consolas, monospace';
              ctx.textAlign = 'center';
              ctx.textBaseline = 'top';
              ctx.lineWidth = 2.8;
              ctx.strokeStyle = bgHalo;
              ctx.strokeText(label, sx0 + barPx * 0.5, sy0 + 4);
              ctx.fillStyle = ink;
              ctx.fillText(label, sx0 + barPx * 0.5, sy0 + 4);
            }
            ctx.restore();
          }
        }
      }
      return true;
    };

    return startIdleLoop(draw);
  }, []);

  // Keep reference to buildEulerBasis in module scope clean
  void buildEulerBasis;

  return (
    <canvas
      ref={overlayRef}
      className="viewport-overlay-canvas"
    />
  );
};
