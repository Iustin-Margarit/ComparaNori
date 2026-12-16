/**
 * Line-pass geometry shared by the WebGPU and WebGL 2 mesh paths.
 *
 * A mesh's wireframe draws every triangle's three edges. H-34 polylines bring their own segment
 * list (packed by the engine) and have no triangles; both go through the same line pass.
 */

/** Line-list indices for every triangle's edges (6 per triangle). */
export function triangleEdgeLines(indices: Uint32Array): Uint32Array {
  const triCount = Math.floor(indices.length / 3);
  const lineIdx = new Uint32Array(triCount * 6);
  for (let t = 0; t < triCount; ++t) {
    const a = indices[t * 3 + 0];
    const b = indices[t * 3 + 1];
    const c = indices[t * 3 + 2];
    lineIdx[t * 6 + 0] = a;
    lineIdx[t * 6 + 1] = b;
    lineIdx[t * 6 + 2] = b;
    lineIdx[t * 6 + 3] = c;
    lineIdx[t * 6 + 4] = c;
    lineIdx[t * 6 + 5] = a;
  }
  return lineIdx;
}

/** Which passes draw a mesh batch: triangles if it has any; lines if wireframe is on or it is lines only. */
export function meshPasses(batch: {
  indexCount: number;
  lineIndexCount: number;
  wireframe: boolean;
  lineColor?: 'wire' | 'vertex';
}): { solid: boolean; lines: boolean } {
  return {
    solid: batch.indexCount > 0,
    lines: batch.lineIndexCount > 0 && (batch.wireframe || batch.lineColor === 'vertex'),
  };
}
