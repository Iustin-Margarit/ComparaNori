/** Most device pixels to look away from the pointer when reading depth. */
export const MAX_DEPTH_REACH = 20;

/**
 * BL-097: the depth of the drawn pixel nearest to (cx, cy) in a `cols` wide block of the depth
 * buffer; of two equally near ones, the one in front. Empty pixels are NaN (all bits set).
 */
export function nearestDrawnDepth(depth: Float32Array, cols: number, cx: number, cy: number): number | null {
  let best: number | null = null;
  let bestD2 = Infinity;
  for (let i = 0; i < depth.length; ++i) {
    const z = depth[i];
    if (!(z >= 0 && z <= 1)) continue;
    const dx = (i % cols) - cx;
    const dy = Math.floor(i / cols) - cy;
    const d2 = dx * dx + dy * dy;
    if (d2 < bestD2 || (d2 === bestD2 && best !== null && z < best)) {
      best = z;
      bestD2 = d2;
    }
  }
  return best;
}
