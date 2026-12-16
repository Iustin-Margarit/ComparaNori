/**
 * BL-074: the shared scene frame.
 *
 * Every entity stores float32 coordinates relative to its own double-precision `globalShift`
 * (absolute = transform · local + shift). The viewport draws everything in one scene frame whose
 * absolute origin is `sceneOrigin` (double): scene = absolute − origin. An entity's display model
 * matrix is therefore `T(shift − origin) · transform`. The subtraction happens here in double, before
 * any float32 conversion, and the renderers multiply view-projection by this matrix in double too.
 *
 * Everything that works in viewport world space (picking, the clipping box, segmentation, slices,
 * profiles, the gizmo, fit-to-view) uses the display matrix, so all of it agrees with what is drawn.
 */

export type Vec3d = readonly [number, number, number];

/** `shift − origin`, the translation that places an entity in the scene frame. Zero without an origin. */
export function displayOffset(shift: Vec3d | null | undefined, origin: Vec3d | null | undefined): [number, number, number] {
  if (!shift || !origin) return [0, 0, 0];
  return [shift[0] - origin[0], shift[1] - origin[1], shift[2] - origin[2]];
}

/** `T(t) · m` for a row-major 4×4 `m`. */
export function translateRowMajor(m: readonly number[], t: Vec3d): number[] {
  const out = [...m];
  for (let r = 0; r < 3; ++r) {
    for (let c = 0; c < 4; ++c) out[r * 4 + c] = m[r * 4 + c] + t[r] * m[12 + c];
  }
  return out;
}

/** The display model matrix of an entity: `T(shift − origin) · transform` (row-major). */
export function displayTransform(
  transform: readonly number[],
  shift: Vec3d | null | undefined,
  origin: Vec3d | null | undefined
): number[] {
  const t = displayOffset(shift, origin);
  if (t[0] === 0 && t[1] === 0 && t[2] === 0) return [...transform];
  return translateRowMajor(transform, t);
}

/**
 * The gizmo builds a delta `Δ` in the scene frame and wants `D' = Δ · D` with `D = T(t) · M`.
 * The entity stores `M`, so `M' = T(−t) · Δ · T(t) · M`. Returns `T(−t) · Δ · T(t)`.
 */
export function entityDeltaFromDisplay(delta: readonly number[], t: Vec3d): number[] {
  // Δ · T(t): the translation column gains Δ's linear part times t.
  const right = [...delta];
  for (let r = 0; r < 4; ++r) {
    right[r * 4 + 3] = delta[r * 4 + 3] + delta[r * 4] * t[0] + delta[r * 4 + 1] * t[1] + delta[r * 4 + 2] * t[2];
  }
  return translateRowMajor(right, [-t[0], -t[1], -t[2]]);
}

/**
 * The scene origin after a change of the scene's entities. It is sticky: once set, it stays while
 * any entity with a shift remains, so deleting the first cloud does not move everything else on
 * screen. With no entity left it is cleared; the next entity's shift becomes the new origin.
 * `firstShift` is the shift a new origin should take (the preferred entity's), or undefined.
 */
export function reconcileSceneOrigin(
  prev: [number, number, number] | null,
  anyShifted: boolean,
  firstShift: Vec3d | undefined
): [number, number, number] | null {
  if (!anyShifted) return null;
  if (prev) return prev;
  return firstShift ? [firstShift[0], firstShift[1], firstShift[2]] : null;
}
