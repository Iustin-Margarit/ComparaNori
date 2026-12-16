import type { Aabb3 } from '@shared/ipc';

/** 10.12 P2-7: closest cursor zoom gets to a pivot measured on geometry (metres). */
export const SURFACE_ZOOM_MIN_DIST = 0.03;

export type ProjectionMode = 'perspective' | 'orthographic';
export type StandardView = 'top' | 'bottom' | 'front' | 'back' | 'left' | 'right' | 'iso';

export interface FrustumPlane {
  a: number;
  b: number;
  c: number;
  d: number;
}

const DEG2RAD = Math.PI / 180;
const MAX_PITCH = 89.5 * DEG2RAD;

/**
 * Z-up CAD Orbit / Pan / Zoom / First-Person Fly camera matching CloudCompare & Leica Cyclone conventions.
 * Supports both WebGPU ([0, 1] NDC depth) and WebGL 2 ([-1, 1] NDC depth) projections.
 */
export class CadCamera {
  target: [number, number, number] = [0, 0, 0];
  yaw = -Math.PI * 0.25;   // Azimuth around +Z
  pitch = 0.48;            // Elevation from XY plane
  distance = 25.0;
  fovDeg = 50.0;
  projection: ProjectionMode = 'perspective';
  sceneRadius = 20.0;

  getEyePosition(): [number, number, number] {
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    return [
      this.target[0] + this.distance * cp * cy,
      this.target[1] + this.distance * cp * sy,
      this.target[2] + this.distance * sp,
    ];
  }

  getBasis(): {
    eye: [number, number, number];
    forward: [number, number, number];
    right: [number, number, number];
    up: [number, number, number];
  } {
    const eye = this.getEyePosition();
    const fx = this.target[0] - eye[0];
    const fy = this.target[1] - eye[1];
    const fz = this.target[2] - eye[2];
    const fLen = Math.hypot(fx, fy, fz) || 1;
    const forward: [number, number, number] = [fx / fLen, fy / fLen, fz / fLen];

    // World up = +Z; handle near-vertical views cleanly using yaw direction
    let worldUp: [number, number, number] = [0, 0, 1];
    if (Math.abs(forward[2]) > 0.999) {
      worldUp = [-Math.cos(this.yaw), -Math.sin(this.yaw), 0];
    }

    // right = normalize(forward x worldUp)
    const rxRaw = forward[1] * worldUp[2] - forward[2] * worldUp[1];
    const ryRaw = forward[2] * worldUp[0] - forward[0] * worldUp[2];
    const rzRaw = forward[0] * worldUp[1] - forward[1] * worldUp[0];
    const rLen = Math.hypot(rxRaw, ryRaw, rzRaw) || 1;
    const right: [number, number, number] = [rxRaw / rLen, ryRaw / rLen, rzRaw / rLen];

    // up = right x forward
    const up: [number, number, number] = [
      right[1] * forward[2] - right[2] * forward[1],
      right[2] * forward[0] - right[0] * forward[2],
      right[0] * forward[1] - right[1] * forward[0],
    ];

    return { eye, forward, right, up };
  }

  getClipPlanes(): { near: number; far: number } {
    const scale = Math.max(this.distance, this.sceneRadius, 0.5);
    const near = Math.max(0.01, Math.min(this.distance * 0.004, scale * 0.002));
    const far = Math.max(this.distance + this.sceneRadius * 6.0, near * 5000.0);
    return { near, far };
  }

  getViewMatrix(): Float32Array {
    const { eye, forward, right, up } = this.getBasis();
    // Column-major view matrix (OpenGL / WebGPU right-handed camera looking down -Z)
    const zx = -forward[0];
    const zy = -forward[1];
    const zz = -forward[2];

    return new Float32Array([
      right[0], up[0], zx, 0,
      right[1], up[1], zy, 0,
      right[2], up[2], zz, 0,
      -(right[0] * eye[0] + right[1] * eye[1] + right[2] * eye[2]),
      -(up[0] * eye[0] + up[1] * eye[1] + up[2] * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
      1,
    ]);
  }

  /** Orthographic half view height in world units (same clamp as the projection matrix). */
  orthoHalfHeight(): number {
    return Math.max(this.distance * Math.tan((this.fovDeg * DEG2RAD) * 0.5), 0.05);
  }

  /**
   * 10.12 P2-7: world units per CSS pixel, or null when there is no single answer: in perspective
   * the scale depends on depth, so a scale bar there would only be right at the pivot depth.
   */
  worldPerPixel(viewportHeightPx: number): number | null {
    if (this.projection !== 'orthographic') return null;
    return (2 * this.orthoHalfHeight()) / Math.max(viewportHeightPx, 1);
  }

  /**
   * 10.12 P2-7: moves the pivot along the view axis to `depth` in front of the eye, without moving
   * the eye or turning the view (nothing on screen changes). Cursor zoom calls it with the depth of
   * the geometry under the cursor, so zooming slows down as it nears a real surface instead of
   * crawling toward a pivot far behind it, or diving through a pivot in empty air.
   */
  setPivotDepthPreserveEye(depth: number): void {
    if (!Number.isFinite(depth) || depth <= 1e-4) return;
    const eye = this.getEyePosition();
    const { forward } = this.getBasis();
    this.target = [eye[0] + forward[0] * depth, eye[1] + forward[1] * depth, eye[2] + forward[2] * depth];
    this.distance = depth;
    this.surfacePivot = [this.target[0], this.target[1], this.target[2]];
  }

  /**
   * The pivot last placed on real geometry by `setPivotDepthPreserveEye`. It only counts while the
   * target is still exactly there: any pan, fly, fit or view change moves the target and so ends it.
   */
  private surfacePivot: [number, number, number] | null = null;

  /** True while the pivot sits on geometry measured under the cursor (zoom may close in on it). */
  isPivotOnSurface(): boolean {
    const p = this.surfacePivot;
    return p !== null && p[0] === this.target[0] && p[1] === this.target[1] && p[2] === this.target[2];
  }

  getProjectionMatrix(aspect: number, depthZeroToOne: boolean): Float32Array {
    const safeAspect = Math.max(aspect, 0.05);
    const { near, far } = this.getClipPlanes();
    const out = new Float32Array(16);

    if (this.projection === 'perspective') {
      const f = 1.0 / Math.tan((this.fovDeg * DEG2RAD) * 0.5);
      out[0] = f / safeAspect;
      out[5] = f;
      out[11] = -1;
      if (depthZeroToOne) {
        out[10] = far / (near - far);
        out[14] = (far * near) / (near - far);
      } else {
        out[10] = (far + near) / (near - far);
        out[14] = (2 * far * near) / (near - far);
      }
    } else {
      const halfH = this.orthoHalfHeight();
      const halfW = halfH * safeAspect;
      out[0] = 1.0 / halfW;
      out[5] = 1.0 / halfH;
      out[15] = 1.0;
      if (depthZeroToOne) {
        out[10] = -1.0 / (far - near);
        out[14] = -near / (far - near);
      } else {
        out[10] = -2.0 / (far - near);
        out[14] = -(far + near) / (far - near);
      }
    }
    return out;
  }

  getViewProjectionMatrix(aspect: number, depthZeroToOne: boolean): Float32Array {
    const p = this.getProjectionMatrix(aspect, depthZeroToOne);
    const v = this.getViewMatrix();
    const out = new Float32Array(16);
    for (let c = 0; c < 4; ++c) {
      for (let r = 0; r < 4; ++r) {
        out[c * 4 + r] =
          p[0 * 4 + r] * v[c * 4 + 0] +
          p[1 * 4 + r] * v[c * 4 + 1] +
          p[2 * 4 + r] * v[c * 4 + 2] +
          p[3 * 4 + r] * v[c * 4 + 3];
      }
    }
    return out;
  }

  orbit(dxPx: number, dyPx: number): void {
    const sens = 0.0065;
    this.yaw -= dxPx * sens;
    this.pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, this.pitch + dyPx * sens));
  }

  pan(dxPx: number, dyPx: number, viewportHeight: number): void {
    const { right, up } = this.getBasis();
    const h = Math.max(viewportHeight, 1);
    const worldPerPx = (2.0 * this.distance * Math.tan((this.fovDeg * DEG2RAD) * 0.5)) / h;
    const tx = -dxPx * worldPerPx;
    const ty = dyPx * worldPerPx;
    this.target[0] += right[0] * tx + up[0] * ty;
    this.target[1] += right[1] * tx + up[1] * ty;
    this.target[2] += right[2] * tx + up[2] * ty;
  }

  dolly(wheelDeltaY: number): void {
    const factor = Math.pow(1.0014, wheelDeltaY);
    const minDist = Math.max(0.02, this.sceneRadius * 0.001);
    const maxDist = Math.max(100.0, this.sceneRadius * 25.0);
    this.distance = Math.max(minDist, Math.min(maxDist, this.distance * factor));
  }

  /**
   * CloudCompare / CAD cursor-aware zoom with smooth push-through:
   * - Keeps the 3D region under the mouse cursor anchored as you zoom in/out.
   * - Never traps the camera at an invisible wall in empty air when a scan has far-away outliers:
   *   once `distance` reaches the push threshold while zooming in, smoothly glides `target`
   *   forward along the cursor ray so you can inspect millimeter detail anywhere in the scan.
   */
  dollyAtCursor(wheelDeltaY: number, ndcX: number, ndcY: number, aspect: number): void {
    const safeAspect = Math.max(aspect, 0.05);
    const factor = Math.pow(1.0014, wheelDeltaY);
    const tanHalf = Math.tan((this.fovDeg * DEG2RAD) * 0.5);
    const { forward, right, up } = this.getBasis();
    const maxDist = Math.max(100.0, this.sceneRadius * 25.0);
    const prevDist = this.distance;

    if (this.projection === 'orthographic') {
      const minDist = Math.max(0.02, this.sceneRadius * 0.0005);
      const nextDist = Math.max(minDist, Math.min(maxDist, prevDist * factor));
      const deltaHalfH = (prevDist - nextDist) * tanHalf;
      const sx = ndcX * deltaHalfH * safeAspect;
      const sy = ndcY * deltaHalfH;
      this.target[0] += right[0] * sx + up[0] * sy;
      this.target[1] += right[1] * sx + up[1] * sy;
      this.target[2] += right[2] * sx + up[2] * sy;
      this.distance = nextDist;
      return;
    }

    // On measured geometry, zoom closes in exponentially down to a few cm; the push-through
    // below is only for a pivot in empty air (no depth under the cursor, or WebGL 2).
    const onSurface = this.isPivotOnSurface();
    const pushThreshold = onSurface ? 0 : Math.max(0.35, this.sceneRadius * 0.015);
    const rx = forward[0] + right[0] * (ndcX * tanHalf * safeAspect) + up[0] * (ndcY * tanHalf);
    const ry = forward[1] + right[1] * (ndcX * tanHalf * safeAspect) + up[1] * (ndcY * tanHalf);
    const rz = forward[2] + right[2] * (ndcX * tanHalf * safeAspect) + up[2] * (ndcY * tanHalf);
    const rLen = Math.hypot(rx, ry, rz) || 1;
    const rayX = rx / rLen;
    const rayY = ry / rLen;
    const rayZ = rz / rLen;

    if (onSurface && wheelDeltaY < 0 && prevDist <= SURFACE_ZOOM_MIN_DIST * 1.001) {
      // Already a few cm from the surface: step through it in small steps; the next depth read
      // anchors the pivot on whatever is behind.
      const step = Math.max(prevDist * (1 - factor), 0.01);
      this.target[0] += rayX * step;
      this.target[1] += rayY * step;
      this.target[2] += rayZ * step;
      return;
    }

    if (wheelDeltaY < 0 && prevDist <= pushThreshold) {
      // Smoothly push forward along cursor ray past an empty-air target instead of stalling.
      const step = Math.max(prevDist * (1 - factor), this.sceneRadius * 0.008, 0.05);
      this.target[0] += rayX * step;
      this.target[1] += rayY * step;
      this.target[2] += rayZ * step;
      return;
    }

    const minDist = onSurface ? SURFACE_ZOOM_MIN_DIST : Math.max(0.02, pushThreshold * 0.5);
    const nextDist = Math.max(minDist, Math.min(maxDist, prevDist * factor));
    const deltaDist = prevDist - nextDist;
    // Anchor the cursor ray on the target plane so zooming pulls toward what the user points at.
    const planeShiftX = ndcX * tanHalf * safeAspect * deltaDist;
    const planeShiftY = ndcY * tanHalf * deltaDist;
    this.target[0] += right[0] * planeShiftX + up[0] * planeShiftY;
    this.target[1] += right[1] * planeShiftX + up[1] * planeShiftY;
    this.target[2] += right[2] * planeShiftX + up[2] * planeShiftY;
    this.distance = nextDist;
    if (onSurface) this.surfacePivot = [this.target[0], this.target[1], this.target[2]];
  }

  /**
   * Moves the orbit pivot to `newTarget` while preserving the exact camera eye position
   * (CloudCompare-style Pick Rotation Center).
   */
  setTargetPreserveEye(newTarget: readonly [number, number, number]): void {
    const eye = this.getEyePosition();
    const vx = eye[0] - newTarget[0];
    const vy = eye[1] - newTarget[1];
    const vz = eye[2] - newTarget[2];
    const dist = Math.hypot(vx, vy, vz);
    this.target = [newTarget[0], newTarget[1], newTarget[2]];
    if (dist < 1e-4) {
      this.distance = Math.max(this.distance, 0.2);
      return;
    }
    this.distance = dist;
    this.yaw = Math.atan2(vy, vx);
    this.pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, Math.asin(Math.max(-1, Math.min(1, vz / dist)))));
  }

  fly(forwardStep: number, rightStep: number, upStep: number): void {
    const { forward, right } = this.getBasis();
    const step = Math.max(this.distance * 0.15, this.sceneRadius * 0.02);
    const dx = (forward[0] * forwardStep + right[0] * rightStep) * step;
    const dy = (forward[1] * forwardStep + right[1] * rightStep) * step;
    const dz = (forward[2] * forwardStep + right[2] * rightStep + upStep) * step;
    this.target[0] += dx;
    this.target[1] += dy;
    this.target[2] += dz;
  }

  fitToBounds(bounds: Aabb3): void {
    if (!bounds.valid) return;
    const cx = 0.5 * (bounds.minX + bounds.maxX);
    const cy = 0.5 * (bounds.minY + bounds.maxY);
    const cz = 0.5 * (bounds.minZ + bounds.maxZ);
    const dx = bounds.maxX - bounds.minX;
    const dy = bounds.maxY - bounds.minY;
    const dz = bounds.maxZ - bounds.minZ;
    const radius = Math.max(0.5 * Math.hypot(dx, dy, dz), 0.1);

    this.target = [cx, cy, cz];
    this.sceneRadius = radius;
    const halfFov = (this.fovDeg * DEG2RAD) * 0.5;
    this.distance = (radius / Math.sin(halfFov)) * 1.15;
  }

  setStandardView(view: StandardView): void {
    switch (view) {
      case 'top':
        this.yaw = -Math.PI * 0.5;
        this.pitch = MAX_PITCH;
        break;
      case 'bottom':
        this.yaw = -Math.PI * 0.5;
        this.pitch = -MAX_PITCH;
        break;
      case 'front':
        this.yaw = -Math.PI * 0.5;
        this.pitch = 0;
        break;
      case 'back':
        this.yaw = Math.PI * 0.5;
        this.pitch = 0;
        break;
      case 'right':
        this.yaw = 0;
        this.pitch = 0;
        break;
      case 'left':
        this.yaw = Math.PI;
        this.pitch = 0;
        break;
      case 'iso':
        this.yaw = -Math.PI * 0.25;
        this.pitch = 0.52;
        break;
    }
  }
}

/**
 * Extracts 6 normalized frustum planes from a column-major view-projection matrix (Gribb-Hartmann).
 */
export function extractFrustumPlanes(vp: ArrayLike<number>, depthZeroToOne: boolean): FrustumPlane[] {
  // Row access helpers for column-major 4x4 matrix
  const r0 = [vp[0], vp[4], vp[8], vp[12]];
  const r1 = [vp[1], vp[5], vp[9], vp[13]];
  const r2 = [vp[2], vp[6], vp[10], vp[14]];
  const r3 = [vp[3], vp[7], vp[11], vp[15]];

  const raw: [number, number, number, number][] = [
    [r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]], // Left
    [r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]], // Right
    [r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]], // Bottom
    [r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]], // Top
    depthZeroToOne
      ? [r2[0], r2[1], r2[2], r2[3]]                               // Near (z >= 0)
      : [r3[0] + r2[0], r3[1] + r2[1], r3[2] + r2[2], r3[3] + r2[3]],
    [r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]], // Far
  ];

  return raw.map(([a, b, c, d]) => {
    const invLen = 1.0 / (Math.hypot(a, b, c) || 1.0);
    return { a: a * invLen, b: b * invLen, c: c * invLen, d: d * invLen };
  });
}

export function isSphereInFrustum(
  planes: readonly FrustumPlane[],
  cx: number,
  cy: number,
  cz: number,
  radius: number
): boolean {
  for (let i = 0; i < planes.length; ++i) {
    const p = planes[i];
    if (p.a * cx + p.b * cy + p.c * cz + p.d < -radius) {
      return false;
    }
  }
  return true;
}
