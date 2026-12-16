/**
 * H-17: High-Quality Splatting blends every point whose depth lies within a slab behind the
 * nearest one. The slab is defined in LINEAR view depth, relative to that depth, so it is the
 * same fraction of the distance up close and far away. (A fixed NDC epsilon is not: with the
 * near/far ratio this camera uses, NDC depth is extremely non-linear, so a fixed 0.00018 was
 * sub-millimetre near the camera and metres wide in the distance.)
 *
 * The WGSL in computeRasterizer.ts mirrors these functions exactly (WGSL_HQS_DEPTH).
 */

/** Slab thickness as a fraction of the nearest point's linear depth (1% of the distance). */
export const HQS_RELATIVE_DEPTH_EPSILON = 0.01;

/** NDC depth in [0, 1] (WebGPU convention) to linear view depth. */
export function linearizeDepth01(ndcZ: number, near: number, far: number, isOrtho: boolean): number {
  if (isOrtho) return near + ndcZ * (far - near);
  return (near * far) / Math.max(far - ndcZ * (far - near), 1e-4);
}

/** Inverse of linearizeDepth01 for perspective / ortho (test helper). */
export function depth01FromLinear(linZ: number, near: number, far: number, isOrtho: boolean): number {
  if (isOrtho) return (linZ - near) / (far - near);
  return (far - (near * far) / linZ) / (far - near);
}

/** True when a point at NDC depth `ndcZ` belongs to the HQS slab of the nearest depth `minNdcZ`. */
export function hqsInSlab(
  ndcZ: number,
  minNdcZ: number,
  near: number,
  far: number,
  isOrtho: boolean,
  relEps: number = HQS_RELATIVE_DEPTH_EPSILON
): boolean {
  const lin = linearizeDepth01(ndcZ, near, far, isOrtho);
  const linMin = linearizeDepth01(minNdcZ, near, far, isOrtho);
  return lin <= linMin * (1 + relEps);
}

export const WGSL_HQS_DEPTH = /* wgsl */ `
fn linearizeDepth(ndcZ : f32, nearP : f32, farP : f32, isOrtho : u32) -> f32 {
  if (isOrtho != 0u) {
    return nearP + ndcZ * (farP - nearP);
  }
  return (nearP * farP) / max(farP - ndcZ * (farP - nearP), 0.0001);
}

fn hqsInSlab(depth : f32, minD : f32, u : FrameUniforms) -> bool {
  let lin = linearizeDepth(depth, u.viewport.z, u.viewport.w, u.modeFlags.w);
  let linMin = linearizeDepth(minD, u.viewport.z, u.viewport.w, u.modeFlags.w);
  return lin <= linMin * (1.0 + u.boundsZ.z);
}
`;
