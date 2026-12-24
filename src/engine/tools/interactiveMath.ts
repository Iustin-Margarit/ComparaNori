import { currentUnit } from '@shared/units';
import type { Aabb3, ClipBoxParams, ElevationProfileResult } from '@shared/ipc';
import type { CadCamera } from '@engine/camera/cadCamera';

export type Vec3 = [number, number, number];

export interface WorldRay {
  origin: Vec3;
  dir: Vec3;
  isOrtho: boolean;
  coneTanHalfAngle: number;
  orthoRadius: number;
}

export interface ScreenPoint {
  x: number;
  y: number;
  ndcZ: number;
  visible: boolean;
}

export interface TwoPointMeasurement {
  dx: number;
  dy: number;
  dz: number;
  dist3d: number;
  distHoriz: number;
  slopeDeg: number;
  gradePct: number;
}

export interface ThreePointMeasurement {
  angleDeg: number; // angle at vertex B (between BA and BC)
  area: number;
  perimeter: number;
  edgeAB: number;
  edgeBC: number;
  edgeCA: number;
}

export interface PolylineMetrics {
  totalLength3d: number;
  totalLengthHoriz: number;
  polygonArea2d: number;
  polygonArea3d: number;
  minZ: number;
  maxZ: number;
  elevGain: number;
  elevLoss: number;
}

export interface OrientedBoxState {
  center: Vec3;
  halfExtents: Vec3;
  rotDeg: Vec3; // Euler XYZ degrees (Rz * Ry * Rx)
  invert: boolean;
}

export interface BoxFaceHandle {
  id: 'px' | 'nx' | 'py' | 'ny' | 'pz' | 'nz';
  axisIndex: 0 | 1 | 2;
  sign: 1 | -1;
  worldPos: Vec3;
  worldNormal: Vec3;
  color: string;
}

export interface AnnotationExportRow {
  label: string;
  localXyz: Vec3;
  globalXyz: Vec3;
  scalar: number;
}

const DEG2RAD = Math.PI / 180;

export function vec3Add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function vec3Sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vec3Scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function vec3Dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vec3Cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function vec3Len(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function vec3Normalize(a: Vec3): Vec3 {
  const len = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / len, a[1] / len, a[2] / len];
}

/**
 * Generates an exact world-space pick ray from viewport CSS pixel coordinates (px, py),
 * handling both Perspective and Orthographic camera projections accurately.
 */
export function screenToWorldRay(
  camera: CadCamera,
  cssX: number,
  cssY: number,
  viewportW: number,
  viewportH: number,
  pickRadiusPx = 9
): WorldRay {
  const w = Math.max(1, viewportW);
  const h = Math.max(1, viewportH);
  const aspect = w / h;
  const ndcX = (cssX / w) * 2 - 1;
  const ndcY = 1 - (cssY / h) * 2;
  const { eye, forward, right, up } = camera.getBasis();
  const tanHalfFov = Math.tan((camera.fovDeg * DEG2RAD) * 0.5);

  if (camera.projection === 'orthographic') {
    const halfH = Math.max(camera.distance * tanHalfFov, 0.05);
    const halfW = halfH * aspect;
    const ox = eye[0] + right[0] * (ndcX * halfW) + up[0] * (ndcY * halfH);
    const oy = eye[1] + right[1] * (ndcX * halfW) + up[1] * (ndcY * halfH);
    const oz = eye[2] + right[2] * (ndcX * halfW) + up[2] * (ndcY * halfH);
    const worldPerPx = (2 * halfH) / h;
    return {
      origin: [ox, oy, oz],
      dir: forward,
      isOrtho: true,
      coneTanHalfAngle: 0,
      orthoRadius: Math.max(worldPerPx * pickRadiusPx, 1e-4),
    };
  }

  const dx = forward[0] + right[0] * (ndcX * tanHalfFov * aspect) + up[0] * (ndcY * tanHalfFov);
  const dy = forward[1] + right[1] * (ndcX * tanHalfFov * aspect) + up[1] * (ndcY * tanHalfFov);
  const dz = forward[2] + right[2] * (ndcX * tanHalfFov * aspect) + up[2] * (ndcY * tanHalfFov);
  const dir = vec3Normalize([dx, dy, dz]);
  // Angular radius in tan(halfAngle) corresponding to pickRadiusPx pixels
  const coneTan = Math.max((2 * tanHalfFov * pickRadiusPx) / h, 0.002);

  return {
    origin: eye,
    dir,
    isOrtho: false,
    coneTanHalfAngle: coneTan,
    orthoRadius: 0,
  };
}

/** Projects a 3D world point into viewport CSS pixel coordinates. */
export function projectWorldToScreen(
  camera: CadCamera,
  worldPt: Vec3,
  viewportW: number,
  viewportH: number
): ScreenPoint {
  const w = Math.max(1, viewportW);
  const h = Math.max(1, viewportH);
  const vp = camera.getViewProjectionMatrix(w / h, true);
  const x = worldPt[0], y = worldPt[1], z = worldPt[2];

  const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
  const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
  const cz = vp[2] * x + vp[6] * y + vp[10] * z + vp[14];
  const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];

  if (cw <= 1e-5) {
    return { x: -9999, y: -9999, ndcZ: 2, visible: false };
  }
  const ndcX = cx / cw;
  const ndcY = cy / cw;
  const ndcZ = cz / cw;
  const visible = ndcZ >= 0 && ndcZ <= 1 && Math.abs(ndcX) <= 1.5 && Math.abs(ndcY) <= 1.5;
  return {
    x: (ndcX * 0.5 + 0.5) * w,
    y: (0.5 - ndcY * 0.5) * h,
    ndcZ,
    visible,
  };
}

/**
 * Clips a 3D world-space segment against the WebGPU [0, 1] near plane in clip space
 * before projecting to CSS pixels, so zooming inside a bounding box never produces
 * inverted/wraparound lines.
 */
export function projectClippedSegmentToScreen(
  vp: ArrayLike<number>,
  a: Vec3,
  b: Vec3,
  viewportW: number,
  viewportH: number
): { x0: number; y0: number; x1: number; y1: number } | null {
  let ax = vp[0] * a[0] + vp[4] * a[1] + vp[8] * a[2] + vp[12];
  let ay = vp[1] * a[0] + vp[5] * a[1] + vp[9] * a[2] + vp[13];
  let az = vp[2] * a[0] + vp[6] * a[1] + vp[10] * a[2] + vp[14];
  let aw = vp[3] * a[0] + vp[7] * a[1] + vp[11] * a[2] + vp[15];

  let bx = vp[0] * b[0] + vp[4] * b[1] + vp[8] * b[2] + vp[12];
  let by = vp[1] * b[0] + vp[5] * b[1] + vp[9] * b[2] + vp[13];
  let bz = vp[2] * b[0] + vp[6] * b[1] + vp[10] * b[2] + vp[14];
  let bw = vp[3] * b[0] + vp[7] * b[1] + vp[11] * b[2] + vp[15];

  // In WebGPU [0, 1] clip space, the near plane is z >= 0 (and w > 0).
  const aOut = az < 0 || aw <= 1e-6;
  const bOut = bz < 0 || bw <= 1e-6;
  if (aOut && bOut) return null;

  if (aOut) {
    const denom = az - bz;
    if (Math.abs(denom) < 1e-9) return null;
    const t = az / denom;
    ax = ax + (bx - ax) * t;
    ay = ay + (by - ay) * t;
    az = 0;
    aw = aw + (bw - aw) * t;
  } else if (bOut) {
    const denom = bz - az;
    if (Math.abs(denom) < 1e-9) return null;
    const t = bz / denom;
    bx = bx + (ax - bx) * t;
    by = by + (ay - by) * t;
    bz = 0;
    bw = bw + (aw - bw) * t;
  }

  if (aw <= 1e-6 || bw <= 1e-6) return null;

  const w = Math.max(1, viewportW);
  const h = Math.max(1, viewportH);
  return {
    x0: ((ax / aw) * 0.5 + 0.5) * w,
    y0: (0.5 - (ay / aw) * 0.5) * h,
    x1: ((bx / bw) * 0.5 + 0.5) * w,
    y1: (0.5 - (by / bw) * 0.5) * h,
  };
}

/** 2-Point 3D distance, horizontal distance, slope angle, and grade %. */
export function computeTwoPointMeasurement(a: Vec3, b: Vec3): TwoPointMeasurement {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const dz = b[2] - a[2];
  const distHoriz = Math.hypot(dx, dy);
  const dist3d = Math.hypot(distHoriz, dz);
  const slopeDeg = distHoriz > 1e-12 ? (Math.atan2(Math.abs(dz), distHoriz) * 180) / Math.PI : (Math.abs(dz) > 1e-12 ? 90 : 0);
  const gradePct = distHoriz > 1e-12 ? (Math.abs(dz) / distHoriz) * 100 : (Math.abs(dz) > 1e-12 ? Infinity : 0);
  return { dx, dy, dz, dist3d, distHoriz, slopeDeg, gradePct };
}

/** 3-Point interior angle at vertex B and 3D triangle area. */
export function computeThreePointMeasurement(a: Vec3, b: Vec3, c: Vec3): ThreePointMeasurement {
  const ba = vec3Sub(a, b);
  const bc = vec3Sub(c, b);
  const ca = vec3Sub(a, c);
  const edgeAB = vec3Len(ba);
  const edgeBC = vec3Len(bc);
  const edgeCA = vec3Len(ca);
  const denom = edgeAB * edgeBC;
  let angleDeg = 0;
  if (denom > 1e-12) {
    const cosTheta = Math.max(-1, Math.min(1, vec3Dot(ba, bc) / denom));
    angleDeg = (Math.acos(cosTheta) * 180) / Math.PI;
  }
  const area = 0.5 * vec3Len(vec3Cross(ba, bc));
  return { angleDeg, area, perimeter: edgeAB + edgeBC + edgeCA, edgeAB, edgeBC, edgeCA };
}

/** Computes polyline length, elevation gain/loss, and closed 2D/3D polygon area. */
export function computePolylineMetrics(points: readonly Vec3[], closed: boolean): PolylineMetrics {
  if (points.length === 0) {
    return {
      totalLength3d: 0,
      totalLengthHoriz: 0,
      polygonArea2d: 0,
      polygonArea3d: 0,
      minZ: 0,
      maxZ: 0,
      elevGain: 0,
      elevLoss: 0,
    };
  }

  let totalLength3d = 0;
  let totalLengthHoriz = 0;
  let minZ = points[0][2];
  let maxZ = points[0][2];
  let elevGain = 0;
  let elevLoss = 0;

  const segCount = closed && points.length >= 3 ? points.length : Math.max(0, points.length - 1);
  for (let i = 0; i < segCount; ++i) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dz = b[2] - a[2];
    const h = Math.hypot(dx, dy);
    totalLengthHoriz += h;
    totalLength3d += Math.hypot(h, dz);
    if (dz > 0) elevGain += dz;
    else elevLoss += -dz;
  }
  for (const p of points) {
    if (p[2] < minZ) minZ = p[2];
    if (p[2] > maxZ) maxZ = p[2];
  }

  let polygonArea2d = 0;
  let polygonArea3d = 0;
  if (points.length >= 3) {
    // 2D Shoelace area in XY plane
    let sum2 = 0;
    for (let i = 0; i < points.length; ++i) {
      const a = points[i];
      const b = points[(i + 1) % points.length];
      sum2 += a[0] * b[1] - b[0] * a[1];
    }
    polygonArea2d = 0.5 * Math.abs(sum2);

    // 3D Newell fan area (exact for planar polygons, clean approximation for nearly-planar)
    const p0 = points[0];
    let ax = 0, ay = 0, az = 0;
    for (let i = 1; i + 1 < points.length; ++i) {
      const e1 = vec3Sub(points[i], p0);
      const e2 = vec3Sub(points[i + 1], p0);
      const cr = vec3Cross(e1, e2);
      ax += cr[0];
      ay += cr[1];
      az += cr[2];
    }
    polygonArea3d = 0.5 * Math.hypot(ax, ay, az);
  }

  return {
    totalLength3d,
    totalLengthHoriz,
    polygonArea2d,
    polygonArea3d,
    minZ,
    maxZ,
    elevGain,
    elevLoss,
  };
}

/** Builds orthonormal rotation basis (ux, uy, uz) from Euler XYZ degrees (Rz * Ry * Rx). */
export function buildEulerBasis(rotDeg: Vec3): [Vec3, Vec3, Vec3] {
  const cx = Math.cos(rotDeg[0] * DEG2RAD), sx = Math.sin(rotDeg[0] * DEG2RAD);
  const cy = Math.cos(rotDeg[1] * DEG2RAD), sy = Math.sin(rotDeg[1] * DEG2RAD);
  const cz = Math.cos(rotDeg[2] * DEG2RAD), sz = Math.sin(rotDeg[2] * DEG2RAD);

  const ux: Vec3 = [cz * cy, sz * cy, -sy];
  const uy: Vec3 = [cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx];
  const uz: Vec3 = [cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx];
  return [ux, uy, uz];
}

/** Computes exact world -> box-local inverse rigid 4x4 row-major matrix for an OrientedBoxState. */
export function computeClipBoxParams(box: OrientedBoxState): ClipBoxParams {
  const [ux, uy, uz] = buildEulerBasis(box.rotDeg);
  const c = box.center;
  // R^T * (p - c) = [ux . (p - c), uy . (p - c), uz . (p - c)]
  const tx = -(ux[0] * c[0] + ux[1] * c[1] + ux[2] * c[2]);
  const ty = -(uy[0] * c[0] + uy[1] * c[1] + uy[2] * c[2]);
  const tz = -(uz[0] * c[0] + uz[1] * c[1] + uz[2] * c[2]);

  return {
    invMatrix: [
      ux[0], ux[1], ux[2], tx,
      uy[0], uy[1], uy[2], ty,
      uz[0], uz[1], uz[2], tz,
      0, 0, 0, 1,
    ],
    halfExtents: [
      Math.max(1e-4, box.halfExtents[0]),
      Math.max(1e-4, box.halfExtents[1]),
      Math.max(1e-4, box.halfExtents[2]),
    ],
    invert: box.invert,
  };
}

/** Returns the 8 world-space corner positions of an OrientedBoxState. */
export function getOrientedBoxCorners(box: OrientedBoxState): Vec3[] {
  const [ux, uy, uz] = buildEulerBasis(box.rotDeg);
  const [hx, hy, hz] = box.halfExtents;
  const c = box.center;
  const corners: Vec3[] = [];
  for (const sz of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sx of [-1, 1]) {
        corners.push([
          c[0] + ux[0] * (sx * hx) + uy[0] * (sy * hy) + uz[0] * (sz * hz),
          c[1] + ux[1] * (sx * hx) + uy[1] * (sy * hy) + uz[1] * (sz * hz),
          c[2] + ux[2] * (sx * hx) + uy[2] * (sy * hy) + uz[2] * (sz * hz),
        ]);
      }
    }
  }
  return corners;
}

export const BOX_EDGE_INDICES: readonly [number, number][] = [
  [0, 1], [1, 3], [3, 2], [2, 0], // bottom face
  [4, 5], [5, 7], [7, 6], [6, 4], // top face
  [0, 4], [1, 5], [2, 6], [3, 7], // vertical pillars
];

export function getOrientedBoxFaceHandles(box: OrientedBoxState): BoxFaceHandle[] {
  const [ux, uy, uz] = buildEulerBasis(box.rotDeg);
  const c = box.center;
  const [hx, hy, hz] = box.halfExtents;
  return [
    { id: 'px', axisIndex: 0, sign: 1, worldPos: vec3Add(c, vec3Scale(ux, hx)), worldNormal: ux, color: '#f87171' },
    { id: 'nx', axisIndex: 0, sign: -1, worldPos: vec3Add(c, vec3Scale(ux, -hx)), worldNormal: vec3Scale(ux, -1), color: '#f87171' },
    { id: 'py', axisIndex: 1, sign: 1, worldPos: vec3Add(c, vec3Scale(uy, hy)), worldNormal: uy, color: '#4ade80' },
    { id: 'ny', axisIndex: 1, sign: -1, worldPos: vec3Add(c, vec3Scale(uy, -hy)), worldNormal: vec3Scale(uy, -1), color: '#4ade80' },
    { id: 'pz', axisIndex: 2, sign: 1, worldPos: vec3Add(c, vec3Scale(uz, hz)), worldNormal: uz, color: '#38bdf8' },
    { id: 'nz', axisIndex: 2, sign: -1, worldPos: vec3Add(c, vec3Scale(uz, -hz)), worldNormal: vec3Scale(uz, -1), color: '#38bdf8' },
  ];
}

/** Creates an OrientedBoxState neatly wrapping an AABB3. */
export function createBoxFromBounds(bounds: Aabb3): OrientedBoxState {
  if (!bounds.valid) {
    return { center: [0, 0, 0], halfExtents: [5, 5, 5], rotDeg: [0, 0, 0], invert: false };
  }
  return {
    center: [
      0.5 * (bounds.minX + bounds.maxX),
      0.5 * (bounds.minY + bounds.maxY),
      0.5 * (bounds.minZ + bounds.maxZ),
    ],
    halfExtents: [
      Math.max(0.1, 0.5 * (bounds.maxX - bounds.minX)),
      Math.max(0.1, 0.5 * (bounds.maxY - bounds.minY)),
      Math.max(0.1, 0.5 * (bounds.maxZ - bounds.minZ)),
    ],
    rotDeg: [0, 0, 0],
    invert: false,
  };
}

/**
 * Closest scalar parameter `s` along a 3D line (axisOrigin + s * axisDir) to a camera ray.
 * Used for smooth 3D Gizmo translation/scaling and Clipping Box face-handle dragging!
 */
export function closestParamOnAxisToRay(
  axisOrigin: Vec3,
  axisDir: Vec3,
  rayOrigin: Vec3,
  rayDir: Vec3
): number {
  const u = vec3Normalize(axisDir);
  const v = vec3Normalize(rayDir);
  const w0 = vec3Sub(axisOrigin, rayOrigin);
  const a = 1.0; // u . u
  const b = vec3Dot(u, v);
  const c = 1.0; // v . v
  const d = vec3Dot(u, w0);
  const e = vec3Dot(v, w0);
  const denom = a * c - b * b;
  if (Math.abs(denom) < 1e-6) return 0;
  return (b * e - c * d) / denom;
}

/** Intersects a ray with a 3D plane (planePoint, planeNormal). Returns intersection point or null. */
export function intersectRayPlane(
  rayOrigin: Vec3,
  rayDir: Vec3,
  planePoint: Vec3,
  planeNormal: Vec3
): Vec3 | null {
  const denom = vec3Dot(rayDir, planeNormal);
  if (Math.abs(denom) < 1e-6) return null;
  const t = vec3Dot(vec3Sub(planePoint, rayOrigin), planeNormal) / denom;
  if (t < 0) return null;
  return vec3Add(rayOrigin, vec3Scale(rayDir, t));
}

/** Builds a row-major 4x4 rotation matrix around an arbitrary unit axis passing through `pivot`. */
export function buildAxisAngleMatrixAroundPivot(
  axisUnit: Vec3,
  angleRad: number,
  pivot: Vec3
): number[] {
  const [ux, uy, uz] = vec3Normalize(axisUnit);
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);
  const t = 1 - c;

  const r00 = t * ux * ux + c;
  const r01 = t * ux * uy - s * uz;
  const r02 = t * ux * uz + s * uy;
  const r10 = t * ux * uy + s * uz;
  const r11 = t * uy * uy + c;
  const r12 = t * uy * uz - s * ux;
  const r20 = t * ux * uz - s * uy;
  const r21 = t * uy * uz + s * ux;
  const r22 = t * uz * uz + c;

  const [px, py, pz] = pivot;
  const tx = px - (r00 * px + r01 * py + r02 * pz);
  const ty = py - (r10 * px + r11 * py + r12 * pz);
  const tz = pz - (r20 * px + r21 * py + r22 * pz);

  return [
    r00, r01, r02, tx,
    r10, r11, r12, ty,
    r20, r21, r22, tz,
    0, 0, 0, 1,
  ];
}

/** Builds a row-major 4x4 non-uniform scale matrix along world/local axes around `pivot`. */
export function buildScaleMatrixAroundPivot(
  sx: number,
  sy: number,
  sz: number,
  pivot: Vec3
): number[] {
  const [px, py, pz] = pivot;
  return [
    sx, 0, 0, px * (1 - sx),
    0, sy, 0, py * (1 - sy),
    0, 0, sz, pz * (1 - sz),
    0, 0, 0, 1,
  ];
}

/** The axis of a gizmo drag and where on it the mouse went down. */
export interface GizmoGrip {
  mode: 'translate' | 'rotate' | 'scale';
  axisIndex: 0 | 1 | 2;
  axisDir: Vec3;
  pivot: Vec3;
  startParam: number;
  startAngleRad: number;
}

/** What a gizmo drag has done to the item so far: a row-major matrix in the scene frame. */
export function gizmoDelta(
  grip: GizmoGrip,
  ray: Pick<WorldRay, 'origin' | 'dir'>,
  opts: {
    /** Length of a gizmo arm: dragging by one arm scales by one. */
    armWorld: number;
    allAxes: boolean;
    snapEnabled: boolean;
    translateSnap: number;
    rotateSnapDeg: number;
    scaleSnap: number;
  }
): number[] {
  const { axisDir, pivot } = grip;
  if (grip.mode === 'rotate') {
    const hit = intersectRayPlane(ray.origin, ray.dir, pivot, axisDir);
    if (!hit) return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const ref: Vec3 = Math.abs(axisDir[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1];
    const u = vec3Normalize(vec3Cross(axisDir, ref));
    const v = vec3Normalize(vec3Cross(axisDir, u));
    const rel = vec3Sub(hit, pivot);
    const deg = ((Math.atan2(vec3Dot(rel, v), vec3Dot(rel, u)) - grip.startAngleRad) * 180) / Math.PI;
    const snapped = snapValue(deg, opts.rotateSnapDeg, opts.snapEnabled);
    return buildAxisAngleMatrixAroundPivot(axisDir, (snapped * Math.PI) / 180, pivot);
  }
  const moved = closestParamOnAxisToRay(pivot, axisDir, ray.origin, ray.dir) - grip.startParam;
  if (grip.mode === 'translate') {
    const t = vec3Scale(axisDir, snapValue(moved, opts.translateSnap, opts.snapEnabled));
    return [1, 0, 0, t[0], 0, 1, 0, t[1], 0, 0, 1, t[2], 0, 0, 0, 1];
  }
  const raw = Math.max(0.05, 1 + moved / opts.armWorld);
  const factor = Math.max(0.05, snapValue(raw, opts.scaleSnap, opts.snapEnabled));
  const along = (axis: number): number => (opts.allAxes || grip.axisIndex === axis ? factor : 1);
  return buildScaleMatrixAroundPivot(along(0), along(1), along(2), pivot);
}

export function snapValue(value: number, step: number, enabled: boolean): number {
  if (!enabled || step <= 0) return value;
  return Math.round(value / step) * step;
}

/** Generates a clean CSV file from an ElevationProfileResult (including exact global Z). */
export function generateElevationProfileCsv(profile: ElevationProfileResult): string {
  const lines = [
    `Distance_${currentUnit()},MinZ_Local,MeanZ_Local,MaxZ_Local,MeanZ_Global,WorldX,WorldY,SampleCount`,
  ];
  for (const b of profile.bins) {
    if (b.count === 0) continue;
    lines.push(
      [
        b.distance.toFixed(4),
        b.minZ.toFixed(4),
        b.meanZ.toFixed(4),
        b.maxZ.toFixed(4),
        (b.meanZ + profile.globalZShift).toFixed(4),
        b.worldX.toFixed(4),
        b.worldY.toFixed(4),
        String(b.count),
      ].join(',')
    );
  }
  return lines.join('\n') + '\n';
}

/** Generates a standalone vector SVG chart from an ElevationProfileResult. */
export function generateElevationProfileSvg(profile: ElevationProfileResult, width = 640, height = 240): string {
  const padL = 56, padR = 16, padT = 22, padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const valid = profile.bins.filter((b) => b.count > 0);
  const minZ = profile.minZ + profile.globalZShift;
  const maxZ = profile.maxZ + profile.globalZShift;
  const zRange = Math.max(maxZ - minZ, 1e-4);
  const len = Math.max(profile.totalLength, 1e-4);

  const toX = (d: number) => padL + (d / len) * plotW;
  const toY = (z: number) => padT + plotH - ((z - minZ) / zRange) * plotH;

  const meanPts = valid
    .map((b) => `${toX(b.distance).toFixed(1)},${toY(b.meanZ + profile.globalZShift).toFixed(1)}`)
    .join(' ');
  const envTop = valid
    .map((b) => `${toX(b.distance).toFixed(1)},${toY(b.maxZ + profile.globalZShift).toFixed(1)}`)
    .join(' ');
  const envBot = [...valid]
    .reverse()
    .map((b) => `${toX(b.distance).toFixed(1)},${toY(b.minZ + profile.globalZShift).toFixed(1)}`)
    .join(' ');

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`,
    `<rect width="${width}" height="${height}" fill="#0d131d"/>`,
    `<text x="${padL}" y="15" fill="#93c5fd" font-family="sans-serif" font-size="11" font-weight="600">ComparaNori 2D Elevation Profile (Length: ${profile.totalLength.toFixed(2)} ${currentUnit()}, Samples: ${profile.totalSamples.toLocaleString()})</text>`,
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#334155"/>`,
    `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#334155"/>`,
    valid.length >= 2
      ? `<polygon points="${envTop} ${envBot}" fill="rgba(56,189,248,0.22)" stroke="none"/>`
      : '',
    valid.length >= 2
      ? `<polyline points="${meanPts}" fill="none" stroke="#38bdf8" stroke-width="2"/>`
      : '',
    `<text x="${padL - 6}" y="${padT + 8}" fill="#cbd5e1" font-family="monospace" font-size="10" text-anchor="end">${maxZ.toFixed(2)}</text>`,
    `<text x="${padL - 6}" y="${padT + plotH}" fill="#cbd5e1" font-family="monospace" font-size="10" text-anchor="end">${minZ.toFixed(2)}</text>`,
    `<text x="${padL}" y="${height - 12}" fill="#94a3b8" font-family="monospace" font-size="10">0.0 ${currentUnit()}</text>`,
    `<text x="${padL + plotW}" y="${height - 12}" fill="#94a3b8" font-family="monospace" font-size="10" text-anchor="end">${profile.totalLength.toFixed(2)} ${currentUnit()}</text>`,
    `</svg>`,
  ].join('\n');
}

/** Generates a CSV export of persistent 3D annotations / picked point list. */
export function generateAnnotationsCsv(rows: readonly AnnotationExportRow[]): string {
  const lines = ['Label,GlobalX,GlobalY,GlobalZ,LocalX,LocalY,LocalZ,Scalar'];
  for (const r of rows) {
    lines.push(
      [
        `"${r.label.replace(/"/g, '""')}"`,
        r.globalXyz[0].toFixed(6),
        r.globalXyz[1].toFixed(6),
        r.globalXyz[2].toFixed(6),
        r.localXyz[0].toFixed(6),
        r.localXyz[1].toFixed(6),
        r.localXyz[2].toFixed(6),
        r.scalar.toFixed(6),
      ].join(',')
    );
  }
  return lines.join('\n') + '\n';
}
