/**
 * BL-145: the outline of the Segment tool belongs to the view it was drawn in, so it keeps choosing
 * the same points while the view moves. Its corners are in the normalised coordinates (-1 to 1) of
 * that view. In another view they are shown on a plane that faces the old one and goes through the
 * point the camera now turns around: there the outline and the chosen points match.
 */
import { CadCamera } from '@engine/camera/cadCamera';
import { applyViewToCamera, viewOfCamera, type CameraView } from '@engine/film/cameraPath';
import type { Vec3 } from '@engine/tools/interactiveMath';
import type { BrushStrokeParam } from '@shared/ipc';

export interface NdcPoint {
  x: number;
  y: number;
}

/** A camera and the shape (width / height) of the window it looked through. */
export interface OutlineView {
  camera: CameraView;
  aspect: number;
}

/** What the GPU and the engine take. */
export const MAX_OUTLINE_CORNERS = 64;
/** What the GPU can highlight (WebGL 2 promises room for 256 vectors in all). */
export const MAX_BRUSH_STROKES = 128;

const TO_RAD = Math.PI / 180;

export function outlineViewOf(camera: CadCamera, width: number, height: number): OutlineView {
  return { camera: viewOfCamera(camera), aspect: Math.max(width, 1) / Math.max(height, 1) };
}

/** Column-major view-projection of the view the outline belongs to. */
export function outlineViewProjection(view: OutlineView, depthZeroToOne: boolean): Float32Array {
  return cameraOf(view).getViewProjectionMatrix(view.aspect, depthZeroToOne);
}

function cameraOf(view: OutlineView): CadCamera {
  const c = new CadCamera();
  applyViewToCamera(c, view.camera);
  return c;
}

const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const from = (o: Vec3, p: readonly [number, number, number]): Vec3 => [p[0] - o[0], p[1] - o[1], p[2] - o[2]];

/** Half the height of what the camera sees at `depth` in front of it. */
const halfHeightAt = (c: CadCamera, depth: number): number =>
  c.projection === 'orthographic' ? c.orthoHalfHeight() : depth * Math.tan(c.fovDeg * TO_RAD * 0.5);

/** The same outline in the coordinates of `camera`; null when a corner is behind it. */
export function outlineSeenFrom(
  view: OutlineView,
  corners: readonly NdcPoint[],
  camera: CadCamera,
  width: number,
  height: number
): NdcPoint[] | null {
  const now = outlineViewOf(camera, width, height);
  if (sameView(view, now)) return [...corners];
  const own = cameraOf(view);
  const a = own.getBasis();
  const b = camera.getBasis();
  const near = own.getClipPlanes().near;
  const pivotDepth = dot(from(a.eye, camera.target), a.forward);
  const depth = pivotDepth > near ? pivotDepth : own.distance;
  const halfA = halfHeightAt(own, depth);

  const out: NdcPoint[] = [];
  for (const c of corners) {
    const sx = c.x * halfA * view.aspect;
    const sy = c.y * halfA;
    const world: Vec3 = [0, 1, 2].map((i) => a.eye[i] + a.forward[i] * depth + a.right[i] * sx + a.up[i] * sy) as Vec3;
    const rel = from(b.eye, world);
    const d = dot(rel, b.forward);
    if (camera.projection === 'perspective' && d <= camera.getClipPlanes().near) return null;
    const halfB = halfHeightAt(camera, d);
    out.push({ x: dot(rel, b.right) / (halfB * now.aspect), y: dot(rel, b.up) / halfB });
  }
  return out;
}

function sameView(a: OutlineView, b: OutlineView): boolean {
  const [p, q] = [a.camera, b.camera];
  return (
    a.aspect === b.aspect &&
    p.yaw === q.yaw &&
    p.pitch === q.pitch &&
    p.distance === q.distance &&
    p.fovDeg === q.fovDeg &&
    p.projection === q.projection &&
    p.target.every((v, i) => v === q.target[i])
  );
}

/**
 * Adds a corner. Past the limit, the corner that matters least for the shape goes; dropping the
 * oldest one instead cut off the start of a long lasso.
 */
export function withCorner(corners: readonly NdcPoint[], p: NdcPoint): NdcPoint[] {
  const next = [...corners, p];
  if (next.length <= MAX_OUTLINE_CORNERS) return next;
  let least = 1;
  let leastArea = Infinity;
  for (let i = 1; i < next.length - 1; ++i) {
    const [u, v, w] = [next[i - 1], next[i], next[i + 1]];
    const area = Math.abs((v.x - u.x) * (w.y - u.y) - (w.x - u.x) * (v.y - u.y));
    if (area < leastArea) {
      leastArea = area;
      least = i;
    }
  }
  next.splice(least, 1);
  return next;
}

/**
 * BL-146: adds a dab of the 3D brush. One that covers next to nothing new is left out, and a full
 * selection takes no more: dropping the oldest dabs lost the start of what was painted.
 */
export function withStroke(strokes: BrushStrokeParam[], next: BrushStrokeParam): BrushStrokeParam[] {
  if (strokes.length >= MAX_BRUSH_STROKES) return strokes;
  for (let i = strokes.length - 1; i >= 0; --i) {
    const s = strokes[i];
    if (Boolean(s.erase) !== Boolean(next.erase)) break; // it may have undone the ones before it
    const d = Math.hypot(...from(s.center, next.center));
    if (d + next.radius <= s.radius * 1.2) return strokes;
  }
  return [...strokes, next];
}
