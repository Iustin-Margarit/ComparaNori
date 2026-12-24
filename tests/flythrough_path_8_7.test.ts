/** Phase 8.7: the camera path of a flythrough. */
import { describe, expect, it } from 'vitest';
import { CadCamera } from '@engine/camera/cadCamera';
import {
  applyViewToCamera,
  buildCameraPath,
  cameraIsAt,
  eyeOf,
  forwardOf,
  nearestAngle,
  sharedDepth,
  turnAroundViews,
  viewOfCamera,
  type CameraView,
  type Vec3,
} from '@engine/film/cameraPath';

const view = (over: Partial<CameraView> = {}): CameraView => ({
  target: [0, 0, 0],
  yaw: 0,
  pitch: 0.4,
  distance: 100,
  fovDeg: 50,
  projection: 'perspective',
  sceneRadius: 80,
  ...over,
});
/** A camera at `eye` looking along yaw / pitch. */
const from = (eye: Vec3, yaw: number, pitch: number, distance = 50): CameraView => {
  const f = forwardOf(yaw, pitch);
  return view({ yaw, pitch, distance, target: [0, 1, 2].map((k) => eye[k] + f[k] * distance) as Vec3 });
};
const dist = (a: Vec3, b: Vec3): number => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const trip = (views: CameraView[], seconds = 3, gentle = true) => buildCameraPath(views.map((v) => ({ view: v, seconds })), gentle);

const WALK = [
  from([0, 0, 2], 0.1, 0.1),
  from([10, 4, 2], 1.4, -0.2),
  from([22, 3, 6], 3.0, 0.5, 20),
  from([22, 3, 6], -2.6, 0.2, 20), // same place, another direction
  from([-15, 30, 40], -1.0, 0.9, 200),
];

describe('8.7 camera path', () => {
  it.each([true, false])('passes exactly through every view at its time (gentle %s)', (gentle) => {
    const p = buildCameraPath(WALK.map((v, i) => ({ view: v, seconds: 1 + i })), gentle);
    expect(p.times).toEqual([0, 1, 3, 6, 10]);
    expect(p.duration).toBe(10);
    WALK.forEach((v, i) => {
      const at = p.at(p.times[i]);
      expect(dist(eyeOf(at), eyeOf(v))).toBeLessThan(1e-6);
      expect(dist(at.target, v.target)).toBeLessThan(1e-6);
      expect(dist(forwardOf(at.yaw, at.pitch), forwardOf(v.yaw, v.pitch))).toBeLessThan(1e-9);
      expect(at.distance).toBeCloseTo(v.distance, 6);
    });
  });

  it.each([true, false])('never jumps in place, direction or speed (gentle %s)', (gentle) => {
    const p = trip(WALK, 3, gentle);
    const dt = 1 / 240;
    const eyes: Vec3[] = [];
    const dirs: Vec3[] = [];
    for (let t = 0; t <= p.duration; t += dt) {
      const v = p.at(t);
      eyes.push(eyeOf(v));
      dirs.push(forwardOf(v.yaw, v.pitch));
    }
    const speed = (list: Vec3[]): Vec3[] => list.slice(1).map((v, i) => [0, 1, 2].map((k) => (v[k] - list[i][k]) / dt) as Vec3);
    for (const list of [eyes, dirs]) {
      const v = speed(list);
      const top = Math.max(...v.map((x) => Math.hypot(...x)));
      // The speed changes a little from one step to the next, also where two pieces meet.
      for (let i = 1; i < v.length; ++i) expect(dist(v[i], v[i - 1])).toBeLessThan(top * 0.06);
    }
  });

  it('turns the short way round', () => {
    expect(nearestAngle(3.0, -3.0)).toBeCloseTo(2 * Math.PI - 3, 9);
    expect(nearestAngle(6.5 * Math.PI, 0)).toBeCloseTo(6 * Math.PI, 9);
    const p = trip([view({ yaw: 3.0 }), view({ yaw: -3.0 })]);
    for (let t = 0; t <= 3; t += 0.1) expect(Math.abs(p.at(t).yaw - Math.PI)).toBeLessThan(0.15);
  });

  it('never tilts, zooms or turns past a view and back', () => {
    const p = trip([view({ yaw: 0, pitch: 0.2, distance: 10 }), view({ yaw: 1, pitch: 1.2, distance: 500 }), view({ yaw: 1, pitch: 1.2, distance: 500 }), view({ yaw: 1.1, pitch: 0.3, distance: 20 })]);
    for (let t = 0; t <= p.duration; t += 0.02) {
      const v = p.at(t);
      expect(v.pitch).toBeGreaterThan(0.2 - 1e-9);
      expect(v.pitch).toBeLessThan(1.2 + 1e-9);
      expect(v.distance).toBeGreaterThan(10 - 1e-6);
      expect(v.distance).toBeLessThan(500 + 1e-6);
      expect(v.yaw).toBeLessThan(1.1 + 1e-9);
    }
  });

  it('goes around what two views share, not through it', () => {
    const p = trip([view({ yaw: 0 }), view({ yaw: Math.PI / 2 })]);
    for (let t = 0; t <= 3; t += 0.05) expect(dist(eyeOf(p.at(t)), [0, 0, 0])).toBeCloseTo(100, 6);
  });

  it.each([
    [300, 100, 5],
    [-1800, 900, 5],
  ] as Vec3[])('keeps looking at the place while it dives from an overview to a detail at %d, %d, %d', (...target) => {
    const detail = view({ yaw: 2.1, pitch: 0.35, distance: 400, target });
    const p = trip([view({ yaw: 0, pitch: 0.5, distance: 7000 }), detail]);
    for (let t = 0; t <= 3; t += 0.05) {
      const v = p.at(t);
      const eye = eyeOf(v);
      const f = forwardOf(v.yaw, v.pitch);
      const to = [0, 1, 2].map((k) => detail.target[k] - eye[k]);
      const cos = (f[0] * to[0] + f[1] * to[1] + f[2] * to[2]) / Math.hypot(...to);
      expect(cos).toBeGreaterThan(Math.cos((25 * Math.PI) / 180)); // inside the picture
    }
  });

  it('zooms an orthographic view in without losing the place', () => {
    const top = view({ projection: 'orthographic', distance: 5000 });
    const p = trip([top, { ...top, distance: 200, target: [1500, 0, 0] }]);
    for (let t = 0; t <= 3; t += 0.05) {
      const v = p.at(t);
      expect(Math.abs(1500 - v.target[0]) / v.distance).toBeLessThan(0.45); // half the picture is tan(25°)
    }
  });

  it('turns on the spot between two directions from one place', () => {
    const eye: Vec3 = [5, 6, 7];
    const p = trip([from(eye, 0, 0.1), from(eye, 2, -0.3)]);
    for (let t = 0; t <= 3; t += 0.05) expect(dist(eyeOf(p.at(t)), eye)).toBeLessThan(1e-6);
  });

  it('holds still between two copies of a view', () => {
    const a = from([1, 2, 3], 0.4, 0.2);
    const p = trip([from([9, 9, 9], 1, 0), a, a, from([-9, 0, 3], 2, 0.4)]);
    for (let t = 3; t <= 6; t += 0.1) expect(dist(eyeOf(p.at(t)), [1, 2, 3])).toBeLessThan(1e-6);
  });

  it('starts and stops slowly only when asked', () => {
    const v = [view({ yaw: 0 }), view({ yaw: 1 })];
    const step = (gentle: boolean): number => trip(v, 3, gentle).at(0.05).yaw;
    expect(step(true)).toBeLessThan(0.002);
    expect(step(false)).toBeCloseTo(0.05 / 3, 6);
  });

  it('a full circle ends where it began, at one speed', () => {
    const start = view({ yaw: 0.7, target: [3, 4, 5] });
    const views = turnAroundViews(start);
    expect(views).toHaveLength(5);
    const p = trip(views, 4, false);
    expect(dist(eyeOf(p.at(p.duration)), eyeOf(start))).toBeLessThan(1e-6);
    for (let t = 0; t <= 16; t += 0.1) expect(p.at(t).yaw).toBeCloseTo(0.7 + (t / 16) * 2 * Math.PI, 9);
  });

  it('keeps the projection of the first view and stays finite for odd input', () => {
    const p = trip([view({ projection: 'orthographic' }), view({ target: [50, 0, 0], yaw: 2 }), view({ pitch: 1.6, distance: 1e-9 })]);
    for (const t of [-5, 0, 1.7, 4.2, 6, 99, NaN]) {
      const v = p.at(t);
      expect(v.projection).toBe('orthographic');
      expect([...v.target, v.yaw, v.pitch, v.distance, v.fovDeg, v.sceneRadius].every(Number.isFinite)).toBe(true);
    }
    expect(() => buildCameraPath([], true)).toThrow();
    expect(trip([view()]).at(3)).toEqual(view());
  });

  it('does not jump at a view tilted past straight down, or one without a distance', () => {
    // A camera made by the app stops at 89.5 degrees; a project file edited by hand may not.
    for (const pitch of [Math.PI / 2, 1.6, -1.6]) {
      const p = trip([view({ distance: 300 }), view({ yaw: 1, pitch, target: [40, 0, 0] }), view({ yaw: 2, distance: 20 })]);
      const [before, after] = [p.at(3 - 1e-7), p.at(3)];
      expect(dist(eyeOf(before), eyeOf(after))).toBeLessThan(1e-3);
      expect(dist(after.target, [40, 0, 0])).toBeLessThan(1e-6);
      expect(Math.abs(trip([view({ pitch })]).at(0).pitch)).toBeLessThan(Math.PI / 2);
    }
    const p = trip([view({ distance: 0 }), view({ yaw: 1 })]);
    for (const t of [0, 1, 3]) expect([...eyeOf(p.at(t)), ...p.at(t).target].every(Number.isFinite)).toBe(true);
  });

  it('has nothing to swing around when the views share nothing', () => {
    expect(sharedDepth([0, 0, 0], [1, 0, 0], [0, 5, 0], [1, 0, 0])).toBe(0); // side by side
    expect(sharedDepth([0, 0, 0], [1, 0, 0], [0, 5, 0], [0, 1, 0])).toBe(0); // apart
    expect(sharedDepth([-10, 0, 0], [1, 0, 0], [0, -10, 0], [0, 1, 0])).toBeCloseTo(10, 9);
  });

  it('a camera takes a view and gives it back; any move is noticed', () => {
    const cam = new CadCamera();
    applyViewToCamera(cam, WALK[2]);
    expect(viewOfCamera(cam)).toEqual(WALK[2]);
    expect(cameraIsAt(cam, WALK[2])).toBe(true);
    cam.orbit(3, 0);
    expect(cameraIsAt(cam, WALK[2])).toBe(false);
  });
});
