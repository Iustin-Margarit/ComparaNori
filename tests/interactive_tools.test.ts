import { beforeEach, describe, expect, it } from 'vitest';
import { CadCamera } from '@engine/camera/cadCamera';
import {
  buildAxisAngleMatrixAroundPivot,
  buildScaleMatrixAroundPivot,
  closestParamOnAxisToRay,
  computeClipBoxParams,
  computePolylineMetrics,
  computeThreePointMeasurement,
  computeTwoPointMeasurement,
  generateAnnotationsCsv,
  generateElevationProfileCsv,
  generateElevationProfileSvg,
  getOrientedBoxCorners,
  getOrientedBoxFaceHandles,
  projectClippedSegmentToScreen,
  projectWorldToScreen,
  screenToWorldRay,
  snapValue,
} from '@engine/tools/interactiveMath';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useToolStore } from '@ui/stores/toolStore';

describe('Phase 4 Interactive 3D Math (Picking, Measuring, Clipping, Gizmos, Exports)', () => {
  it('computes exact perspective and orthographic rays & screen projection round-trip', () => {
    const cam = new CadCamera();
    cam.target = [10, 5, 2];
    cam.distance = 20;
    cam.yaw = -Math.PI * 0.25;
    cam.pitch = 0.4;

    const w = 1280;
    const h = 720;
    const scr = projectWorldToScreen(cam, cam.target, w, h);
    expect(scr.visible).toBe(true);
    expect(scr.x).toBeCloseTo(w * 0.5, 2);
    expect(scr.y).toBeCloseTo(h * 0.5, 2);

    const rayP = screenToWorldRay(cam, scr.x, scr.y, w, h);
    expect(rayP.isOrtho).toBe(false);
    // Target lies along rayP at distance == cam.distance
    const hitX = rayP.origin[0] + rayP.dir[0] * cam.distance;
    const hitY = rayP.origin[1] + rayP.dir[1] * cam.distance;
    const hitZ = rayP.origin[2] + rayP.dir[2] * cam.distance;
    expect(hitX).toBeCloseTo(cam.target[0], 3);
    expect(hitY).toBeCloseTo(cam.target[1], 3);
    expect(hitZ).toBeCloseTo(cam.target[2], 3);

    cam.projection = 'orthographic';
    const rayO = screenToWorldRay(cam, w * 0.5, h * 0.5, w, h);
    expect(rayO.isOrtho).toBe(true);
    expect(rayO.orthoRadius).toBeGreaterThan(0);
  });

  it('computes exact 2-point distance/slope, 3-point angle/area, and polyline/polygon metrics', () => {
    const m2 = computeTwoPointMeasurement([0, 0, 0], [3, 4, 5]);
    expect(m2.distHoriz).toBeCloseTo(5, 6);
    expect(m2.dist3d).toBeCloseTo(Math.hypot(5, 5), 6);
    expect(m2.slopeDeg).toBeCloseTo(45, 5);
    expect(m2.gradePct).toBeCloseTo(100, 5);

    const m3 = computeThreePointMeasurement([4, 0, 0], [0, 0, 0], [0, 3, 0]);
    expect(m3.angleDeg).toBeCloseTo(90, 5);
    expect(m3.area).toBeCloseTo(6, 6);
    expect(m3.perimeter).toBeCloseTo(12, 6);

    const poly = computePolylineMetrics(
      [
        [0, 0, 1],
        [10, 0, 2],
        [10, 5, 2],
        [0, 5, 1],
      ],
      true
    );
    expect(poly.polygonArea2d).toBeCloseTo(50, 5);
    expect(poly.totalLengthHoriz).toBeCloseTo(30, 5);
    expect(poly.elevGain).toBeCloseTo(1, 5);
    expect(poly.elevLoss).toBeCloseTo(1, 5);
  });

  it('computes oriented clipping box corners, face handles, and exact inverse matrix', () => {
    const box = {
      center: [4, -2, 3] as [number, number, number],
      halfExtents: [2, 3, 4] as [number, number, number],
      rotDeg: [0, 0, 90] as [number, number, number],
      invert: false,
    };
    const params = computeClipBoxParams(box);
    const corners = getOrientedBoxCorners(box);
    const handles = getOrientedBoxFaceHandles(box);
    expect(corners.length).toBe(8);
    expect(handles.length).toBe(6);

    // Every corner mapped by invMatrix must land at (+/-hx, +/-hy, +/-hz)
    const m = params.invMatrix;
    for (const c of corners) {
      const lx = m[0] * c[0] + m[1] * c[1] + m[2] * c[2] + m[3];
      const ly = m[4] * c[0] + m[5] * c[1] + m[6] * c[2] + m[7];
      const lz = m[8] * c[0] + m[9] * c[1] + m[10] * c[2] + m[11];
      expect(Math.abs(lx)).toBeCloseTo(2, 5);
      expect(Math.abs(ly)).toBeCloseTo(3, 5);
      expect(Math.abs(lz)).toBeCloseTo(4, 5);
    }
  });

  it('computes gizmo pivot rotation/scale matrices, ray-axis param, and numeric snap', () => {
    const pivot: [number, number, number] = [5, 0, 0];
    const rot90 = buildAxisAngleMatrixAroundPivot([0, 0, 1], Math.PI * 0.5, pivot);
    // Point (6, 0, 0) rotated 90 deg around Z through (5, 0, 0) -> (5, 1, 0)
    const rx = rot90[0] * 6 + rot90[1] * 0 + rot90[2] * 0 + rot90[3];
    const ry = rot90[4] * 6 + rot90[5] * 0 + rot90[6] * 0 + rot90[7];
    expect(rx).toBeCloseTo(5, 5);
    expect(ry).toBeCloseTo(1, 5);

    const sc = buildScaleMatrixAroundPivot(2, 1, 1, pivot);
    expect(sc[0] * 6 + sc[3]).toBeCloseTo(7, 5); // 5 + (6-5)*2 = 7

    const param = closestParamOnAxisToRay([0, 0, 0], [1, 0, 0], [4.5, 0, 10], [0, 0, -1]);
    expect(param).toBeCloseTo(4.5, 5);
    expect(snapValue(1.37, 0.25, true)).toBeCloseTo(1.25, 5);
    expect(snapValue(1.37, 0.25, false)).toBeCloseTo(1.37, 5);
  });

  it('generates valid CSV/SVG elevation profiles and annotations CSV', () => {
    const prof = {
      ok: true,
      totalLength: 10,
      minZ: 1,
      maxZ: 5,
      globalZShift: 100,
      totalSamples: 50,
      elapsedMs: 0.4,
      bins: [
        { distance: 2, minZ: 1, meanZ: 2, maxZ: 3, worldX: 2, worldY: 0, count: 25 },
        { distance: 8, minZ: 3, meanZ: 4, maxZ: 5, worldX: 8, worldY: 0, count: 25 },
      ],
    };
    const csv = generateElevationProfileCsv(prof);
    expect(csv).toContain('Distance_m,MinZ_Local');
    expect(csv).toContain('102.0000');

    const svg = generateElevationProfileSvg(prof);
    expect(svg).toContain('<svg');
    expect(svg).toContain('<polyline');

    const annCsv = generateAnnotationsCsv([
      { label: 'Target A', localXyz: [1, 2, 3], globalXyz: [500001, 4500002, 103], scalar: 0.75 },
    ]);
    expect(annCsv).toContain('"Target A"');
    expect(annCsv).toContain('500001.000000');
  });

  it('clips 3D selection bounding-box edges cleanly against the camera near plane', () => {
    const cam = new CadCamera();
    cam.target = [0, 0, 0];
    cam.distance = 10;
    cam.setStandardView('front');
    const vp = cam.getViewProjectionMatrix(16 / 9, true);
    const { eye, forward } = cam.getBasis();

    // Segment entirely behind camera returns null
    const behindA: [number, number, number] = [eye[0] - forward[0] * 5, eye[1] - forward[1] * 5, eye[2] - forward[2] * 5];
    const behindB: [number, number, number] = [eye[0] - forward[0] * 10, eye[1] - forward[1] * 10, eye[2] - forward[2] * 10];
    expect(projectClippedSegmentToScreen(vp, behindA, behindB, 1280, 720)).toBeNull();

    // Segment crossing the near plane clips cleanly to finite screen coords
    const inFront: [number, number, number] = [eye[0] + forward[0] * 8, eye[1] + forward[1] * 8, eye[2] + forward[2] * 8];
    const clipped = projectClippedSegmentToScreen(vp, behindA, inFront, 1280, 720);
    expect(clipped).not.toBeNull();
    expect(Number.isFinite(clipped!.x0)).toBe(true);
    expect(Number.isFinite(clipped!.y0)).toBe(true);
    expect(clipped!.x1).toBeCloseTo(640, 1);
    expect(clipped!.y1).toBeCloseTo(360, 1);
  });
});

describe('Phase 4 ToolStore & Undoable Annotations', () => {
  beforeEach(() => {
    useHistoryStore.getState().clear();
    useToolStore.getState().resetToolStore();
  });

  it('records persistent 3D annotations cleanly on the Undo/Redo stack', () => {
    const ts = useToolStore.getState();
    const id = ts.addAnnotation({
      label: 'CP_01',
      entityId: 'ent-1',
      entityName: 'Scan1',
      localXyz: [1, 2, 3],
      worldXyz: [1, 2, 3],
      globalXyz: [500001, 4500002, 103],
      rgb: [255, 200, 100],
      hasRgb: true,
      scalar: 0.5,
      visible: true,
    });
    expect(useToolStore.getState().annotations.length).toBe(1);
    expect(useToolStore.getState().annotations[0].id).toBe(id);

    useHistoryStore.getState().undo();
    expect(useToolStore.getState().annotations.length).toBe(0);

    useHistoryStore.getState().redo();
    expect(useToolStore.getState().annotations.length).toBe(1);
  });
});
