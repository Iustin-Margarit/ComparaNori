/**
 * Phase 8.7: a smooth camera trip through the views a person picked.
 *
 * The camera passes exactly through every view at its time, with a continuous speed. What happens
 * between two views depends on what they look at: views around the same thing are joined by an arc
 * around it (never a short cut through it), views from the same spot by a turn on the spot, and the
 * rest by a smooth line. Angles take the short way round and never swing past a view and back.
 */
import type { CadCamera, ProjectionMode } from '@engine/camera/cadCamera';

export type Vec3 = [number, number, number];

/** Everything that decides what the camera shows (see `CadCamera`). */
export interface CameraView {
  target: Vec3;
  yaw: number;
  pitch: number;
  distance: number;
  fovDeg: number;
  projection: ProjectionMode;
  sceneRadius: number;
}

export interface PathKey {
  view: CameraView;
  /** Seconds from this view to the next one (not used for the last view). */
  seconds: number;
}

export interface CameraPath {
  /** Seconds. */
  readonly duration: number;
  /** When the camera is at each view, in seconds. */
  readonly times: readonly number[];
  /** The camera at `t` seconds; clamped to the trip. */
  at(t: number): CameraView;
}

export const MIN_GAP_SECONDS = 0.2;
export const MAX_GAP_SECONDS = 120;
const MAX_PITCH = (89.5 * Math.PI) / 180;

/** The same view within what the camera itself allows: a project file can hold anything. */
export function limitView(v: CameraView): CameraView {
  return {
    ...v,
    pitch: Math.min(MAX_PITCH, Math.max(-MAX_PITCH, v.pitch)),
    distance: Math.max(v.distance, 1e-6),
    sceneRadius: Math.max(v.sceneRadius, 1e-6),
  };
}

export function viewOfCamera(c: CadCamera): CameraView {
  return {
    target: [...c.target],
    yaw: c.yaw,
    pitch: c.pitch,
    distance: c.distance,
    fovDeg: c.fovDeg,
    projection: c.projection,
    sceneRadius: c.sceneRadius,
  };
}

export function applyViewToCamera(c: CadCamera, v: CameraView): void {
  c.target = [...v.target];
  c.yaw = v.yaw;
  c.pitch = v.pitch;
  c.distance = v.distance;
  c.fovDeg = v.fovDeg;
  c.projection = v.projection;
  c.sceneRadius = v.sceneRadius;
}

/** True while the camera is exactly where `applyViewToCamera(c, v)` left it. */
export function cameraIsAt(c: CadCamera, v: CameraView): boolean {
  return (
    c.yaw === v.yaw &&
    c.pitch === v.pitch &&
    c.distance === v.distance &&
    c.projection === v.projection &&
    c.target[0] === v.target[0] &&
    c.target[1] === v.target[1] &&
    c.target[2] === v.target[2]
  );
}

const add = (a: Vec3, b: Vec3, k = 1): Vec3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const sub = (a: Vec3, b: Vec3): Vec3 => add(a, b, -1);
const scale = (a: Vec3, k: number): Vec3 => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);

/** View direction, as in `CadCamera.getBasis`. */
export function forwardOf(yaw: number, pitch: number): Vec3 {
  const cp = Math.cos(pitch);
  return [-cp * Math.cos(yaw), -cp * Math.sin(yaw), -Math.sin(pitch)];
}

/** How fast the view direction changes when yaw and pitch change at `dYaw` and `dPitch`. */
function forwardRate(yaw: number, pitch: number, dYaw: number, dPitch: number): Vec3 {
  const [cp, sp, cy, sy] = [Math.cos(pitch), Math.sin(pitch), Math.cos(yaw), Math.sin(yaw)];
  return [sp * cy * dPitch + cp * sy * dYaw, sp * sy * dPitch - cp * cy * dYaw, -cp * dPitch];
}

export function eyeOf(v: CameraView): Vec3 {
  return add(v.target, forwardOf(v.yaw, v.pitch), -v.distance);
}

/** `to`, moved by whole turns so that it is at most half a turn from `from`. */
export function nearestAngle(from: number, to: number): number {
  const turn = Math.PI * 2;
  let d = (to - from) % turn;
  if (d > Math.PI) d -= turn;
  else if (d <= -Math.PI) d += turn;
  return from + d;
}

/**
 * How far in front of both cameras the thing is that they both look at: the camera swings around
 * that point between the two views. 0 = nothing in common, the camera goes straight from one place
 * to the other (or turns on the spot).
 *
 * It is the smaller distance to the point where the two lines of sight pass closest. Two cameras
 * `gap` apart whose directions differ by an angle can share a point no farther than
 * `gap / (2 sin(angle / 2))`; lines that only nearly meet are held to that too.
 */
export function sharedDepth(eyeA: Vec3, dirA: Vec3, eyeB: Vec3, dirB: Vec3): number {
  const gap = sub(eyeB, eyeA);
  const c = dot(dirA, dirB);
  const s2 = 1 - c * c;
  let depth: number;
  if (s2 < 1e-9) {
    if (c > 0) return 0; // same direction: a straight move at any depth
    depth = dot(gap, dirA) / 2; // face to face
  } else {
    const a = dot(gap, dirA);
    const b = dot(gap, dirB);
    depth = Math.min((a - c * b) / s2, (c * a - b) / s2);
  }
  const halfSine = Math.sqrt(Math.max(0, (1 - c) / 2));
  return Math.max(0, Math.min(depth, len(gap) / (2 * halfSine)));
}

/**
 * How far in front of each camera the pivot of the move between them is. When both look at about
 * the same thing (an overview and a detail of it, or two sides of it) that is its real distance from
 * each, so the camera keeps looking at it while it comes closer. Otherwise see `sharedDepth`.
 */
export function pivotDepths(a: CameraView, b: CameraView): [number, number] {
  const [eyeA, eyeB] = [eyeOf(a), eyeOf(b)];
  const shift = len(sub(b.target, a.target));
  if (shift < len(sub(eyeB, eyeA)) && shift <= Math.max(a.distance, b.distance)) return [a.distance, b.distance];
  const d = sharedDepth(eyeA, forwardOf(a.yaw, a.pitch), eyeB, forwardOf(b.yaw, b.pitch));
  return [d, d];
}

const h00 = (u: number): number => (1 + 2 * u) * (1 - u) * (1 - u);
const h10 = (u: number): number => u * (1 - u) * (1 - u);
const h01 = (u: number): number => u * u * (3 - 2 * u);
const h11 = (u: number): number => u * u * (u - 1);
const hermite = (a: number, b: number, ra: number, rb: number, T: number, u: number): number =>
  h00(u) * a + h01(u) * b + T * (h10(u) * ra + h11(u) * rb);

/**
 * Rates at the keys for values that must not overshoot (Fritsch-Carlson): zero where the direction
 * changes, and never more than three times the slower neighbour.
 */
function steadyRates(values: readonly number[], gaps: readonly number[], gentle: boolean): number[] {
  const slope = gaps.map((T, i) => (values[i + 1] - values[i]) / T);
  return values.map((_, i) => {
    if (i === 0) return gentle ? 0 : slope[0];
    if (i === values.length - 1) return gentle ? 0 : slope[i - 1];
    const [l, r] = [slope[i - 1], slope[i]];
    if (l * r <= 0) return 0;
    const mean = (gaps[i] * l + gaps[i - 1] * r) / (gaps[i - 1] + gaps[i]);
    return Math.sign(mean) * Math.min(Math.abs(mean), 3 * Math.min(Math.abs(l), Math.abs(r)));
  });
}

/** Speed at a key between two pieces: their mean, never more than three times the slower one. */
function joinVelocity(left: Vec3, right: Vec3, leftGap: number, rightGap: number): Vec3 {
  const mean = add(scale(left, rightGap / (leftGap + rightGap)), right, leftGap / (leftGap + rightGap));
  const limit = 3 * Math.min(len(left), len(right));
  const speed = len(mean);
  return speed > limit ? scale(mean, limit / speed) : mean;
}

/**
 * `gentle`: start and stop slowly. Without it the camera moves from the first frame to the last,
 * which a video that repeats needs.
 *
 * The whole trip uses the projection of the first view: there is no picture halfway between
 * perspective and orthographic.
 */
export function buildCameraPath(keys: readonly PathKey[], gentle: boolean): CameraPath {
  const n = keys.length;
  if (n === 0) throw new Error('A camera path needs at least one view');
  const views = keys.map((k) => limitView(k.view));
  const gaps = keys.slice(0, -1).map((k) => Math.min(MAX_GAP_SECONDS, Math.max(MIN_GAP_SECONDS, k.seconds)));
  const times = [0];
  for (const T of gaps) times.push(times[times.length - 1] + T);
  const duration = times[n - 1];
  const projection = views[0].projection;
  if (n === 1) return { duration, times, at: () => ({ ...views[0], target: [...views[0].target] }) };

  const yaw = [views[0].yaw];
  for (let i = 1; i < n; ++i) yaw.push(nearestAngle(yaw[i - 1], views[i].yaw));
  const pitch = views.map((v) => v.pitch);
  const logDist = views.map((v) => Math.log(v.distance));
  const logRadius = views.map((v) => Math.log(v.sceneRadius));
  const fov = views.map((v) => v.fovDeg);
  const [rYaw, rPitch, rDist, rRadius, rFov] = [yaw, pitch, logDist, logRadius, fov].map((v) => steadyRates(v, gaps, gentle));

  // Orthographic views are framed by their target and size, perspective ones by where the eye is.
  const ortho = projection === 'orthographic';
  const anchors = ortho ? views.map((v) => v.target) : views.map(eyeOf);
  const dirs = views.map((v) => forwardOf(v.yaw, v.pitch));
  const dirRates = views.map((_, i) => forwardRate(yaw[i], pitch[i], rYaw[i], rPitch[i]));

  // Each piece moves a pivot in front of the anchor; the anchor swings around the pivot. `s` runs
  // from 0 to 1 along a piece: the anchor comes closer to the pivot (or backs off) by the same factor
  // every second, and the pivot moves in step with that, so what both views show stays in the picture.
  const pieces = gaps.map((T, i) => {
    const [d0, d1] = ortho ? [0, 0] : pivotDepths(views[i], views[i + 1]);
    const p0 = add(anchors[i], dirs[i], d0);
    const p1 = add(anchors[i + 1], dirs[i + 1], d1);
    const logRatio = ortho ? logDist[i + 1] - logDist[i] : d0 === d1 ? 0 : Math.log(d1 / d0);
    const even = Math.abs(logRatio) < 1e-6;
    const rate: [number, number] = [gentle && i === 0 ? 0 : 1 / T, gentle && i === n - 2 ? 0 : 1 / T];
    /** How far the pivot has moved, 0 to 1, and how fast it does at the two ends. */
    const moved = (s: number): number => (even ? s : Math.expm1(logRatio * s) / Math.expm1(logRatio));
    const movedRate = [0, 1].map((e) => rate[e] * (even ? 1 : (logRatio * Math.exp(logRatio * e)) / Math.expm1(logRatio)));
    /** Speed of the anchor at an end: the pivot moves, the direction turns, the depth changes. */
    const speed = (e: 0 | 1): Vec3 => {
      const d = e === 0 ? d0 : d1;
      const k = i + e;
      return add(add(scale(sub(p1, p0), movedRate[e]), dirRates[k], -d), dirs[k], -d * logRatio * rate[e]);
    };
    return { d0, p0, p1, logRatio, rate, moved, speed };
  });
  const velocity = views.map((_, i): Vec3 => {
    if (i > 0 && i < n - 1) return joinVelocity(pieces[i - 1].speed(1), pieces[i].speed(0), gaps[i - 1], gaps[i]);
    return gentle ? [0, 0, 0] : i === 0 ? pieces[0].speed(0) : pieces[n - 2].speed(1);
  });

  return {
    duration,
    times,
    at: (t) => {
      const tc = Math.min(duration, Math.max(0, Number.isFinite(t) ? t : 0));
      let i = 0;
      while (i < n - 2 && tc >= times[i + 1]) ++i;
      const T = gaps[i];
      const u = Math.min(1, (tc - times[i]) / T);
      const track = (v: readonly number[], r: readonly number[]): number => hermite(v[i], v[i + 1], r[i], r[i + 1], T, u);

      const y = track(yaw, rYaw);
      const p = Math.min(MAX_PITCH, Math.max(-MAX_PITCH, track(pitch, rPitch)));
      const distance = Math.exp(track(logDist, rDist));
      const dir = forwardOf(y, p);

      const piece = pieces[i];
      const s = hermite(0, 1, ...piece.rate, T, u);
      // The speed at each end is shared with the next piece; the difference fades in and out.
      const [e0, e1] = [sub(velocity[i], piece.speed(0)), sub(velocity[i + 1], piece.speed(1))];
      const pivot = add(add(add(piece.p0, sub(piece.p1, piece.p0), piece.moved(s)), e0, T * h10(u)), e1, T * h11(u));
      const anchor = add(pivot, dir, -piece.d0 * Math.exp(piece.logRatio * s));
      return {
        target: ortho ? anchor : add(anchor, dir, distance),
        yaw: y,
        pitch: p,
        distance,
        fovDeg: track(fov, rFov),
        projection,
        sceneRadius: Math.exp(track(logRadius, rRadius)),
      };
    },
  };
}

/** One full circle around what the camera looks at, starting and ending with the view it has now. */
export function turnAroundViews(start: CameraView, stops = 4): CameraView[] {
  return Array.from({ length: stops + 1 }, (_, i) => ({
    ...start,
    target: [...start.target] as Vec3,
    yaw: start.yaw + (i * Math.PI * 2) / stops,
  }));
}
