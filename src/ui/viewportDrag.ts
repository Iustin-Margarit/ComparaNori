/**
 * The drag that is going on in the 3D view. `ViewportOverlay` starts and moves it. It lives here so
 * that whatever happens meanwhile can end it properly: Esc and Ctrl+Z take it back, and so does
 * anything that moves or removes the dragged item or changes the tool.
 */
import type { BoxFaceHandle, Vec3 } from '@engine/tools/interactiveMath';
import type { BrushStrokeParam } from '@shared/ipc';
import { translateRowMajor } from '@engine/scene/sceneFrame';
import { getViewportEngine } from '@ui/actions/workspaceActions';
import { displayTransformOf, useSceneStore } from '@ui/stores/sceneStore';
import { useToolStore, type GizmoMode } from '@ui/stores/toolStore';

export interface GizmoDrag {
  kind: 'gizmo-axis';
  /** The mode it started in: G, R and S pressed meanwhile are for the next drag. */
  mode: GizmoMode;
  entityId: string;
  axisIndex: 0 | 1 | 2;
  axisDir: Vec3;
  pivot: Vec3;
  startParam: number;
  startAngleRad: number;
  /** The very matrix the scene store holds; another one there means that something else moved the item. */
  origTransform: number[];
  latestTransform: number[];
  /** BL-074: the entity's `shift − sceneOrigin`; the drag's delta is built in the scene frame. */
  displayOffset: Vec3;
}

export type ViewportDrag =
  | { kind: 'rect' }
  | { kind: 'lasso' }
  /** `cancelled`: a dab whose point is still being looked up must not land any more. */
  | { kind: 'brush'; strokesBefore: BrushStrokeParam[]; cancelled: boolean }
  | { kind: 'clip-face'; handle: BoxFaceHandle; startParam: number; origCenter: Vec3; origHalf: Vec3 }
  | { kind: 'clip-center'; planeNormal: Vec3; startHit: Vec3; origCenter: Vec3 }
  | GizmoDrag;

let drag: ViewportDrag | null = null;

export const currentDrag = (): ViewportDrag | null => drag;
export const currentGizmoDrag = (): GizmoDrag | null => (drag?.kind === 'gizmo-axis' ? drag : null);

export function startDrag(next: ViewportDrag): void {
  finishDrag(); // one at a time: the engine would hold the earlier item where it was dragged to
  drag = next;
  getViewportEngine()?.setLeftDragDisabled(true);
}

/** Shows the dragged item at a new place. Only the picture changes; the store waits for the release. */
export function moveGizmoDrag(d: GizmoDrag, transform: number[]): void {
  d.latestTransform = transform;
  getViewportEngine()?.moveLayer(d.entityId, translateRowMajor(transform, d.displayOffset));
}

/** The Segment tools draw with the left button; with every other tool it turns the view. */
export function drawsWithLeftButton(): boolean {
  return useToolStore.getState().activeTool.startsWith('segment-');
}

function letGo(): ViewportDrag | null {
  const ended = drag;
  drag = null;
  if (ended) getViewportEngine()?.setLeftDragDisabled(drawsWithLeftButton());
  return ended;
}

/** The mouse button was released: what was dragged stays where it is now. */
export function finishDrag(): void {
  const ended = letGo();
  if (ended?.kind !== 'gizmo-axis') return;
  getViewportEngine()?.dropLayer(ended.entityId, translateRowMajor(ended.latestTransform, ended.displayOffset));
  if (ended.latestTransform === ended.origTransform) return; // pressed and released without a move
  useSceneStore
    .getState()
    .commitEntityTransform(ended.entityId, ended.origTransform, ended.latestTransform, `Gizmo ${ended.mode}`);
}

/** Only the left button drags; the right and the middle one can move the view meanwhile. */
export function buttonReleased(button: number): void {
  if (button === 0) finishDrag();
}

/** Ends the drag when the left button went up where the window could not see it (another window came to the front). */
export function stillDragging(buttonsHeld: number): boolean {
  if ((buttonsHeld & 1) === 0) finishDrag();
  return drag !== null;
}

/**
 * Takes the drag back. False when there is none. A clip box that was switched off and a brush that
 * was put away have already been cleared by the store: their old state must not return.
 */
export function cancelDrag(): boolean {
  const ended = letGo();
  if (!ended) return false;
  const tool = useToolStore.getState();
  if (ended.kind === 'gizmo-axis') {
    const { entities, sceneOrigin } = useSceneStore.getState();
    const item = entities[ended.entityId];
    getViewportEngine()?.dropLayer(ended.entityId, item ? displayTransformOf(item, sceneOrigin) : null);
  } else if (ended.kind === 'clip-face') {
    if (tool.clipBoxEnabled) tool.updateClipBox({ center: ended.origCenter, halfExtents: ended.origHalf });
  } else if (ended.kind === 'clip-center') {
    if (tool.clipBoxEnabled) tool.updateClipBox({ center: ended.origCenter });
  } else if (ended.kind === 'brush') {
    ended.cancelled = true;
    if (tool.activeTool === 'segment-brush') useToolStore.setState({ brushStrokes: ended.strokesBefore, brushCursorWorld: null });
  } else {
    tool.clearSegSelection(); // a new outline replaced the earlier one when it was started
  }
  return true;
}

/** Watches for what may not happen under a drag. Returns the function that stops watching. */
export function watchDrags(): () => void {
  const offScene = useSceneStore.subscribe((s) => {
    const d = currentGizmoDrag();
    if (d && s.entities[d.entityId]?.transform !== d.origTransform) cancelDrag();
  });
  const offTool = useToolStore.subscribe((s, before) => {
    const boxGone = !s.clipBoxEnabled && (drag?.kind === 'clip-face' || drag?.kind === 'clip-center');
    if (boxGone || s.activeTool !== before.activeTool) cancelDrag();
  });
  return () => {
    offScene();
    offTool();
    cancelDrag();
  };
}
