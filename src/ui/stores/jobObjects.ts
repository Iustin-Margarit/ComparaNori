/**
 * BL-035: which native objects an engine call creates, read from its result.
 *
 * `jobApi` hands every result of a call bound to a UI job to `recordJobResult` (nativeResources),
 * which keeps the ids listed here until the job ends and then releases those no entity or history
 * step reached. Methods that only commit a new version of an existing cloud or mesh (ADR-0002: same
 * id) are listed in `IN_PLACE_METHODS` instead; their id already belongs to an entity.
 *
 * The compile-time check at the bottom fails when an engine method whose result holds a
 * `CloudSummary`, `MeshSummary` or `OctreeMeta` is in neither list, so a new operator cannot leak
 * its outputs silently.
 */
import type { CnoriBridgeApi, CloudSummary, MeshSummary, OctreeMeta } from '@shared/ipc';
import type { EngineMethod } from '@shared/engineProtocol';

export interface CreatedObjects {
  clouds: number[];
  octrees: number[];
  meshes: number[];
}

type ResultOf<M extends EngineMethod> = Awaited<ReturnType<CnoriBridgeApi[M]>>;

const objects = (
  clouds: readonly (CloudSummary | undefined | null)[] = [],
  meshes: readonly (MeshSummary | undefined | null)[] = [],
  octrees: readonly (OctreeMeta | undefined | null)[] = []
): CreatedObjects => ({
  clouds: clouds.flatMap((c) => (c ? [c.id] : [])),
  meshes: meshes.flatMap((m) => (m ? [m.id] : [])),
  octrees: octrees.flatMap((o) => (o ? [o.octreeId] : [])),
});

/** Engine methods that register new clouds, octrees or meshes, and where their result names them. */
export const CREATED_BY = {
  loadCloud: (r) => objects(r.clouds),
  generateSyntheticCloud: (r) => objects([r.cloud]),
  buildOctree: (r) => objects([], [], [r.meta]),
  openCnoriCache: (r) => objects([r.cloud], [], [r.meta]),
  finishCnoriOpen: (r) => objects([r.cloud]),
  ingestCloudToCache: (r) => objects(r.scans.map((s) => s.cloud), [], r.scans.map((s) => s.meta)),
  filterCloudByScalar: (r) => objects(r.clouds),
  cloneCloud: (r) => objects([r]),
  mergeClouds: (r) => objects([r]),
  clipCloudByBox: (r) => objects(r.clouds),
  repeatSliceCloud: (r) => objects(r.clouds),
  segmentCloudPolygon: (r) => objects(r.clouds),
  segmentCloudBrush: (r) => objects(r.clouds),
  subsampleCloud: (r) => objects([r.cloud]),
  filterOutliers: (r) => objects(r.clouds),
  extractConnectedComponents: (r) => objects([r.labeledCloud, ...r.splitClouds]),
  regionGrowSmoothSurfaces: (r) => objects([r.labeledCloud, ...r.splitClouds]),
  loadMesh: (r) => objects([], [r.mesh]),
  moveMesh: (r) => objects([], [r]),
  createDemoMesh: (r) => objects([], [r]),
  samplePointsOnMesh: (r) => objects([r.cloud]),
  runCsf: (r) => objects([r.groundCloud, r.offGroundCloud], [r.clothMesh]),
  rasterizeCloud: (r) => objects([r.rasterCloud], [r.rasterMesh]),
  computeVolume2d5: (r) => objects([r.diffCloud], [r.diffMesh]),
  reconstructDelaunay2d5: (r) => objects([], [r.mesh]),
  reconstructScreenedPoisson: (r) => objects([], [r.mesh]),
  detectRansacPrimitives: (r) => objects([r.labeledCloud, ...r.subsetClouds], r.primitiveMeshes),
  extractFacets: (r) => objects([r.labeledCloud], [r.facetsMesh]),
  runVirtualBroom: (r) => objects([r.cleanCloud, r.removedCloud]),
  labelConnectedSurfaces: (r) => objects([r.labeledCloud, ...r.splitClouds]),
} satisfies { [M in EngineMethod]?: (r: ResultOf<M>) => CreatedObjects };

/** Methods whose result names an object that already exists (a new version under the same id, or a listing). */
export const IN_PLACE_METHODS = [
  'listClouds',
  'restoreCloudVersion',
  'applyTransformToCloud',
  'applyTransformToMesh',
  'estimateNormals',
  'computeGeometricFeatures',
  'evaluateSfExpression',
  'computeC2CDistance',
  'computeC2MDistance',
  'computeM3C2Distance',
  'runIcp',
  'alignPointPairs',
  'alignByTargetLabels',
] as const satisfies readonly EngineMethod[];

/** The objects a call of `method` created, or null when the method creates none (or its result is odd). */
export function createdObjectsOf(method: string, result: unknown): CreatedObjects | null {
  const extract = (CREATED_BY as Record<string, ((r: unknown) => CreatedObjects) | undefined>)[method];
  if (!extract || result == null || typeof result !== 'object') return null;
  try {
    const out = extract(result);
    return out.clouds.length + out.octrees.length + out.meshes.length > 0 ? out : null;
  } catch {
    return null; // a result that does not have the declared shape names nothing we can release
  }
}

// ---------------------------------------------------------------------------------------------
// Compile-time exhaustiveness
// ---------------------------------------------------------------------------------------------

type NativeObject = CloudSummary | MeshSummary | OctreeMeta;
type Elem<T> = T extends readonly (infer E)[] ? E : T;
type Leaf = ArrayBufferView | ArrayBuffer | string | number | boolean | bigint;
/** Whether a value of type `T` holds a native object: itself, in an array, or in a field (3 levels). */
type Holds<T, D extends unknown[] = []> = D['length'] extends 3
  ? false
  : Elem<NonNullable<T>> extends infer E
    ? [E] extends [never]
      ? false
      : true extends (E extends NativeObject ? true : false)
        ? true
        : E extends Leaf
          ? false
          : E extends object
            ? true extends { [K in keyof E]-?: Holds<E[K], [...D, 1]> }[keyof E]
              ? true
              : false
            : false
    : false;

type ObjectReturningMethod = { [M in EngineMethod]: Holds<ResultOf<M>> extends true ? M : never }[EngineMethod];
type UnclassifiedMethods = Exclude<ObjectReturningMethod, keyof typeof CREATED_BY | (typeof IN_PLACE_METHODS)[number]>;
// Adding an engine method that returns a cloud / mesh / octree without classifying it fails typecheck.
export const CREATED_BY_EXHAUSTIVE: [UnclassifiedMethods] extends [never] ? true : UnclassifiedMethods = true;
