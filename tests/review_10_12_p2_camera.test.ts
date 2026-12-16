import { describe, expect, it } from 'vitest';
import { CadCamera, SURFACE_ZOOM_MIN_DIST } from '@engine/camera/cadCamera';
import { formatScaleLength, niceScaleBar } from '@engine/camera/scaleBar';

function eyeOf(cam: CadCamera): number[] {
  return cam.getEyePosition().map((v) => Math.round(v * 1e6) / 1e6);
}

function distTo(a: readonly number[], b: readonly number[]): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

/** A camera 100 m from its pivot on a big scan (sceneRadius 100), looking at a wall 20 m away. */
function farPivotCamera(): { cam: CadCamera; wallPoint: [number, number, number] } {
  const cam = new CadCamera();
  cam.sceneRadius = 100;
  cam.target = [0, 0, 0];
  cam.distance = 100;
  cam.yaw = 0;
  cam.pitch = 0;
  const { eye, forward } = cam.getBasis();
  const wallPoint: [number, number, number] = [
    eye[0] + forward[0] * 20,
    eye[1] + forward[1] * 20,
    eye[2] + forward[2] * 20,
  ];
  return { cam, wallPoint };
}

describe('10.12 P2-7: cursor zoom re-anchors on the geometry under the cursor', () => {
  it('setPivotDepthPreserveEye moves the pivot without moving the eye or turning the view', () => {
    const { cam } = farPivotCamera();
    const eyeBefore = eyeOf(cam);
    const fwdBefore = cam.getBasis().forward;
    cam.setPivotDepthPreserveEye(20);
    expect(eyeOf(cam)).toEqual(eyeBefore);
    const fwd = cam.getBasis().forward;
    expect(fwd[0]).toBeCloseTo(fwdBefore[0], 9);
    expect(fwd[1]).toBeCloseTo(fwdBefore[1], 9);
    expect(fwd[2]).toBeCloseTo(fwdBefore[2], 9);
    expect(cam.distance).toBe(20);
    expect(cam.isPivotOnSurface()).toBe(true);
  });

  it('with the pivot on the wall, zoom closes in to a few cm, then steps through in small steps', () => {
    const { cam, wallPoint } = farPivotCamera();
    cam.setPivotDepthPreserveEye(20);
    let steps = 0;
    while (cam.distance > SURFACE_ZOOM_MIN_DIST * 1.001 && steps < 500) {
      cam.dollyAtCursor(-120, 0, 0, 1.6);
      steps++;
      // Never past the wall while closing in.
      expect(distTo(cam.getEyePosition(), wallPoint)).toBeGreaterThanOrEqual(SURFACE_ZOOM_MIN_DIST - 1e-9);
    }
    // Exponential approach: 20 m -> 3 cm in a few dozen wheel notches (the old push-through
    // stalled at 1.5 m and then jumped 0.8 m per notch on a 100 m scene).
    expect(steps).toBeLessThan(60);
    expect(cam.isPivotOnSurface()).toBe(true);
    const eye = cam.getEyePosition();
    cam.dollyAtCursor(-120, 0, 0, 1.6);
    const advanced = distTo(cam.getEyePosition(), eye);
    expect(advanced).toBeGreaterThan(0.005);
    expect(advanced).toBeLessThan(0.05);
    expect(cam.isPivotOnSurface()).toBe(false);
  });

  it('without a measured pivot (empty air), the old push-through still advances the camera', () => {
    const { cam } = farPivotCamera();
    cam.distance = 1.0; // below the 1.5 m push threshold for a 100 m scene
    const before = cam.getEyePosition();
    cam.dollyAtCursor(-120, 0, 0, 1.6);
    expect(cam.isPivotOnSurface()).toBe(false);
    expect(distTo(cam.getEyePosition(), before)).toBeGreaterThan(0.5);
  });

  it('a pan ends the surface anchor', () => {
    const { cam } = farPivotCamera();
    cam.setPivotDepthPreserveEye(20);
    cam.pan(10, 0, 600);
    expect(cam.isPivotOnSurface()).toBe(false);
  });

  it('cursor zoom off-centre keeps the anchored surface point under the cursor', () => {
    const { cam } = farPivotCamera();
    cam.setPivotDepthPreserveEye(20);
    const ndcX = 0.4;
    const ndcY = -0.3;
    const aspect = 1.6;
    const tanHalf = Math.tan((cam.fovDeg * Math.PI) / 360);
    const { eye, forward, right, up } = cam.getBasis();
    // The point on the pivot plane under the cursor.
    const p = [0, 1, 2].map(
      (k) => eye[k] + forward[k] * 20 + right[k] * ndcX * tanHalf * aspect * 20 + up[k] * ndcY * tanHalf * 20
    );
    for (let i = 0; i < 30; i++) cam.dollyAtCursor(-120, ndcX, ndcY, aspect);
    const b = cam.getBasis();
    const rel = [0, 1, 2].map((k) => p[k] - b.eye[k]);
    const z = rel[0] * b.forward[0] + rel[1] * b.forward[1] + rel[2] * b.forward[2];
    const x = rel[0] * b.right[0] + rel[1] * b.right[1] + rel[2] * b.right[2];
    const y = rel[0] * b.up[0] + rel[1] * b.up[1] + rel[2] * b.up[2];
    expect(x / (z * tanHalf * aspect)).toBeCloseTo(ndcX, 6);
    expect(y / (z * tanHalf)).toBeCloseTo(ndcY, 6);
    expect(z).toBeLessThan(20);
  });
});

describe('10.12 P2-7: scale bar only where exact, with mm units', () => {
  it('worldPerPixel is null in perspective and matches the ortho projection otherwise', () => {
    const cam = new CadCamera();
    cam.distance = 10;
    expect(cam.worldPerPixel(500)).toBeNull();
    cam.projection = 'orthographic';
    const proj = cam.getProjectionMatrix(1, true);
    // proj[5] = 1 / halfH, so the view is 2 / proj[5] world units tall.
    expect(cam.worldPerPixel(500)).toBeCloseTo(2 / proj[5] / 500, 9);
  });

  it('formats m, cm and mm', () => {
    expect(formatScaleLength(5)).toBe('5 m');
    expect(formatScaleLength(0.2)).toBe('20 cm');
    expect(formatScaleLength(0.005)).toBe('5 mm');
    expect(formatScaleLength(0.0002)).toBe('0.2 mm');
  });

  it('niceScaleBar picks a 1/2/5 length no longer than the target and its exact pixel length', () => {
    const bar = niceScaleBar(0.0001, 110)!; // 0.1 mm per px -> 11 mm raw
    expect(bar.meters).toBeCloseTo(0.01, 12);
    expect(bar.label).toBe('1 cm');
    expect(bar.px).toBeCloseTo(100, 9);
    const small = niceScaleBar(0.00004, 110)!; // 4.4 mm raw
    expect(small.label).toBe('2 mm');
    expect(niceScaleBar(0, 110)).toBeNull();
  });
});
