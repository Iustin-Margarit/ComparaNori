/** BL-145: an outline of the Segment tool belongs to the view it was drawn in. BL-146: the 3D brush. */
import { beforeEach, describe, expect, it } from 'vitest';
import { CadCamera } from '@engine/camera/cadCamera';
import {
  MAX_BRUSH_STROKES,
  MAX_OUTLINE_CORNERS,
  outlineSeenFrom,
  outlineViewOf,
  outlineViewProjection,
  withCorner,
  withStroke,
  type NdcPoint,
} from '@engine/tools/segmentShape';
import { projectWorldToScreen, type Vec3 } from '@engine/tools/interactiveMath';
import { handleAppKeyDown } from '@ui/shortcuts';
import { useToolStore } from '@ui/stores/toolStore';

const W = 1600;
const H = 900;
const BOX: NdcPoint[] = [{ x: -0.3, y: -0.2 }, { x: 0.4, y: -0.2 }, { x: 0.4, y: 0.5 }, { x: -0.3, y: 0.5 }];

function camera(over: Partial<CadCamera> = {}): CadCamera {
  return Object.assign(new CadCamera(), { target: [3, 4, 5], distance: 30, yaw: 0.7, pitch: 0.4 }, over);
}
/** Where a point lands with a column-major view-projection. */
function project(vp: ArrayLike<number>, p: Vec3): NdcPoint {
  const row = (r: number) => vp[r] * p[0] + vp[4 + r] * p[1] + vp[8 + r] * p[2] + vp[12 + r];
  return { x: row(0) / row(3), y: row(1) / row(3) };
}
function inside(shape: readonly NdcPoint[], p: NdcPoint): boolean {
  let odd = false;
  for (let i = 0, j = shape.length - 1; i < shape.length; j = i++) {
    const [a, b] = [shape[i], shape[j]];
    if (a.y > p.y !== b.y > p.y && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x) odd = !odd;
  }
  return odd;
}
const close = (a: readonly NdcPoint[], b: readonly NdcPoint[]) =>
  a.forEach((p, i) => {
    expect(p.x).toBeCloseTo(b[i].x, 5);
    expect(p.y).toBeCloseTo(b[i].y, 5);
  });

describe('BL-145: the outline and the view', () => {
  it('the same view gives the same corners, and the way there and back too', () => {
    const cam = camera();
    const view = outlineViewOf(cam, W, H);
    expect(outlineSeenFrom(view, BOX, cam, W, H)).toEqual(BOX);
    for (const projection of ['perspective', 'orthographic'] as const) {
      const moved = camera({ yaw: 1.1, distance: 22, projection });
      const there = outlineSeenFrom(view, BOX, moved, W, H)!;
      expect(there[0].x).not.toBeCloseTo(BOX[0].x, 2);
      close(outlineSeenFrom(outlineViewOf(moved, W, H), there, moved, W, H)!, there);
    }
  });

  it.each([
    ['zoomed in', { distance: 12 }],
    ['moved', { target: [6, 2, 5] as [number, number, number] }],
    ['turned', { yaw: 1.2, pitch: 0.7 }],
    ['switched to the flat view', { projection: 'orthographic' as const }],
  ])('in a view that was %s, points at the turning point keep their place in the shape', (_what, over) => {
    const cam = camera();
    const view = outlineViewOf(cam, W, H);
    const next = camera(over);
    const seen = outlineSeenFrom(view, BOX, next, W, H)!;
    // Points on the plane through the camera's turning point that faces the first view.
    const { right, up } = cam.getBasis();
    const vp = outlineViewProjection(view, true);
    let chosen = 0;
    for (let i = -8; i <= 8; ++i) {
      for (let j = -8; j <= 8; ++j) {
        const p = next.target.map((t, k) => t + right[k] * i * 1.37 + up[k] * j * 0.91) as Vec3;
        const was = inside(BOX, project(vp, p));
        const now = projectWorldToScreen(next, p, W, H);
        expect(inside(seen, { x: (now.x / W) * 2 - 1, y: 1 - (now.y / H) * 2 }), `${i},${j}`).toBe(was);
        if (was) ++chosen;
      }
    }
    expect(chosen).toBeGreaterThan(5);
  });

  it('a window of another shape keeps the outline on the same things', () => {
    const cam = camera();
    const seen = outlineSeenFrom(outlineViewOf(cam, W, H), BOX, cam, 800, H)!;
    close(seen, BOX.map((p) => ({ x: p.x * 2, y: p.y })));
  });

  it('is not drawn when part of it is behind the camera', () => {
    const cam = camera();
    expect(outlineSeenFrom(outlineViewOf(cam, W, H), BOX, camera({ target: [3, 4, 5], distance: 0.5, yaw: 0.7 + Math.PI / 2, pitch: 0 }), W, H)).toBeNull();
  });
});

describe('BL-145: a long lasso', () => {
  it('keeps its start and its shape within the limit', () => {
    let pts: NdcPoint[] = [];
    const n = 400;
    for (let i = 0; i < n; ++i) pts = withCorner(pts, { x: 0.8 * Math.cos((i / n) * 2 * Math.PI), y: 0.8 * Math.sin((i / n) * 2 * Math.PI) });
    expect(pts).toHaveLength(MAX_OUTLINE_CORNERS);
    expect(pts[0]).toEqual({ x: 0.8, y: 0 }); // the oldest corners used to go
    for (let i = 0; i < 90; ++i) {
      const a = (i / 90) * 2 * Math.PI;
      expect(inside(pts, { x: 0.72 * Math.cos(a), y: 0.72 * Math.sin(a) }), `${i}`).toBe(true);
      expect(inside(pts, { x: 0.82 * Math.cos(a), y: 0.82 * Math.sin(a) }), `${i}`).toBe(false);
    }
  });
});

describe('BL-145: Esc', () => {
  const esc = () =>
    handleAppKeyDown({ key: 'Escape', ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, target: null, defaultPrevented: false, preventDefault: () => {} });
  beforeEach(() => useToolStore.getState().resetToolStore());

  it('clears the shape first, then ends the tool', () => {
    const tool = useToolStore.getState;
    tool().setActiveTool('segment-polygon');
    tool().setSegPolyNdc([BOX[0]], outlineViewOf(camera(), W, H));
    expect(esc()).toBe(true);
    expect(tool()).toMatchObject({ activeTool: 'segment-polygon', segPolyNdc: [], segView: null });
    expect(esc()).toBe(true);
    expect(tool().activeTool).toBe('navigate');
  });
});

describe('BL-146: the 3D brush keeps the start of what was painted', () => {
  const dab = (x: number, erase = false, radius = 1) => ({ center: [x, 0, 0] as Vec3, radius, erase });
  const paint = (dabs: ReturnType<typeof dab>[]) => dabs.reduce(withStroke, [] as ReturnType<typeof dab>[]);

  it('a dab that covers nothing new takes no place', () => {
    expect(paint([dab(0), dab(0), dab(0.1), dab(3), dab(0.05)])).toEqual([dab(0), dab(3)]);
    expect(paint([dab(0), dab(0.5)])).toHaveLength(2);
    expect(paint([dab(0), dab(0, false, 2)])).toHaveLength(2); // a bigger ball
    expect(paint([dab(0), dab(0, true), dab(0)])).toHaveLength(3); // painted again after erasing
  });

  it('a full selection takes no more', () => {
    const many = paint(Array.from({ length: MAX_BRUSH_STROKES + 40 }, (_, i) => dab(i * 2)));
    expect(many).toHaveLength(MAX_BRUSH_STROKES);
    expect(many[0]).toEqual(dab(0)); // it used to be the last 32
  });
});
