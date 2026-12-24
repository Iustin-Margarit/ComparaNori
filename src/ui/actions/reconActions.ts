import { currentUnit } from '@shared/units';
import type {
  CloudSummary,
  CsfParams,
  CsfResult,
  Delaunay2d5Params,
  FacetsParams,
  FacetsResult,
  LabelConnectedSurfacesParams,
  LabelConnectedSurfacesResult,
  MeshSummary,
  OctreeMeta,
  RansacParams,
  RansacResult,
  RasterizeParams,
  RasterizeResult,
  ScreenedPoissonParams,
  VirtualBroomParams,
  VirtualBroomResult,
} from '@shared/ipc';
import { IDENTITY_MAT4, isEntityEffectivelyVisible, shownTransform, useSceneStore, type SceneEntity } from '@ui/stores/sceneStore';
import { useJobStore } from '@ui/stores/jobStore';
import { runInUndoGroup } from '@ui/stores/historyStore';
import { undoStepAction } from '@ui/feedback';
import { fitCameraToSelectionOrAll } from '@ui/actions/workspaceActions';
import { jobApi, type EngineApi } from '@ui/actions/jobApi';

/**
 * GIS / reconstruction runs (CSF, 2.5D Delaunay, Screened Poisson, RANSAC) shared by the
 * GeoRecon panel and the Command Palette.
 *
 * BL-082: the palette used to call the engine directly (`void window.cnori.x().then(...)`):
 * no job, so no cancel or progress, unhandled rejections, and outputs leaked when a later step
 * failed (the RANSAC labelled cloud was never mounted at all). Each run is now one job: every
 * engine call goes through `jobApi`, the job ends on every path, and whatever the job created
 * but did not mount is released when it ends (BL-035).
 */

type CloudEntity = SceneEntity & { cloudId: number };

function cloudEntity(entityId: string): CloudEntity | null {
  const state = useSceneStore.getState();
  const e = state.entities[entityId];
  if (!e || e.kind !== 'pointcloud' || e.cloudId === null) return null;
  if (!isEntityEffectivelyVisible(state.entities, e.id)) {
    state.log('warn', `"${e.name}" is hidden. Show it in the DB Tree before running operators.`);
    return null;
  }
  return e as CloudEntity;
}

interface BuiltCloud {
  cloud: CloudSummary;
  oct: OctreeMeta;
}

/** Builds the octrees of a job's output clouds inside the job (nothing is added to the scene yet). */
async function buildJobClouds(api: EngineApi, clouds: ReadonlyArray<CloudSummary | null | undefined>): Promise<BuiltCloud[]> {
  const built: BuiltCloud[] = [];
  for (const cloud of clouds) {
    if (cloud) built.push({ cloud, oct: (await api.buildOctree(cloud.id)).meta });
  }
  return built;
}

/** Adds an output cloud next to `src`, with its transform: outputs are in `src`'s local frame (BL-079). */
function addDerivedCloud({ cloud, oct }: BuiltCloud, src: SceneEntity, transform: number[] = src.transform): string {
  return useSceneStore.getState().addPointCloudEntity({
    name: cloud.name,
    cloudId: cloud.id,
    octreeMeta: oct,
    cloudSummary: cloud,
    parentId: src.parentId,
    transform,
    recordUndo: true,
  });
}

/**
 * Adds everything a run produced as one undo step. Called once all octrees are built, so a run that
 * fails or is cancelled half way adds nothing (the job then releases what it made). `transform` is
 * the source's own, unless the outputs were already made where the scene shows it (BL-125).
 */
function mountOutputs(
  label: string,
  src: SceneEntity,
  clouds: BuiltCloud[],
  mesh?: MeshSummary | null,
  transform: number[] = src.transform
): void {
  runInUndoGroup(`${label} ${src.name}`, () => {
    for (const c of clouds) addDerivedCloud(c, src, transform);
    if (mesh) addDerivedMesh(mesh, src, transform);
  });
}

/** Adds a mesh built from `src`'s local points next to `src`, with its transform (BL-079). */
function addDerivedMesh(mesh: MeshSummary, src: SceneEntity, transform: number[] = src.transform): string {
  return useSceneStore
    .getState()
    .addMeshEntity({ name: mesh.name, meshSummary: mesh, parentId: src.parentId, transform });
}

/**
 * Runs `body` as a UI job: `finishJob` once it returns, `failJob` (which reports a cancel as
 * 'cancelled') on any error. Returns the body's result, or null on failure.
 */
async function runAsJob<T extends { elapsedMs: number }>(
  label: string,
  stage: string,
  failLabel: string,
  body: (api: EngineApi, mountApi: EngineApi) => Promise<T>,
  onDone: (res: T) => string,
  /** 11.8: the notification; every run ends by adding its outputs as one step, so it can be undone. */
  summary: (res: T) => { title: string; message?: string }
): Promise<T | null> {
  const jobs = useJobStore.getState();
  const jid = jobs.startJob(label, stage);
  try {
    // The main call reports into 0–0.8 of the bar, the output octree builds into 0.8–1.
    const res = await body(jobApi(jid, 0, 0.8), jobApi(jid, 0.8, 1));
    const action = undoStepAction();
    useJobStore.getState().finishJob(jid, res.elapsedMs);
    useSceneStore.getState().log('ok', onDone(res), { ...summary(res), ...(action ? { action } : {}) });
    return res;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    useJobStore.getState().failJob(jid, msg);
    useSceneStore.getState().log('error', `${failLabel} failed: ${msg}`);
    return null;
  }
}

export async function runCsfAction(entityId: string, params: CsfParams): Promise<CsfResult | null> {
  const src = cloudEntity(entityId);
  if (!src) return null;
  const preset = params.preset ?? 'relief';
  return runAsJob(
    `CSF Ground (${preset})`,
    'Simulating cloth & classifying ground...',
    'CSF',
    async (api, mountApi) => {
      const res = await api.runCsf(src.cloudId, params);
      mountOutputs('CSF', src, await buildJobClouds(mountApi, [res.groundCloud, res.offGroundCloud]), res.clothMesh);
      return res;
    },
    (res) =>
      `CSF (${preset}): ${res.groundCount.toLocaleString()} ground / ${res.offGroundCount.toLocaleString()} off-ground (${res.clothCols}x${res.clothRows} cloth, ${res.iterationsRun} iters) in ${res.elapsedMs.toFixed(1)} ms`,
    (res) => ({ title: `Ground separated on ${src.name}`, message: `${res.groundCount.toLocaleString()} ground points, ${res.offGroundCount.toLocaleString()} other points` })
  );
}

export async function reconstructDelaunayAction(entityId: string, params: Delaunay2d5Params) {
  const src = cloudEntity(entityId);
  if (!src) return null;
  const res = await runAsJob(
    '2.5D Delaunay Mesh',
    'Triangulating point cloud...',
    'Delaunay',
    async (api) => {
      const r = await api.reconstructDelaunay2d5(src.cloudId, params);
      addDerivedMesh(r.mesh, src);
      return r;
    },
    (r) =>
      `2.5D Delaunay Mesh: ${r.mesh.vertexCount.toLocaleString()} verts, ${r.mesh.triangleCount.toLocaleString()} tris (${r.trimmedTriangles} long edges trimmed) in ${r.elapsedMs.toFixed(1)} ms`,
    (r) => ({ title: 'Mesh created', message: `${r.mesh.triangleCount.toLocaleString()} triangles` })
  );
  if (res) fitCameraToSelectionOrAll();
  return res;
}

export async function reconstructPoissonAction(entityId: string, params: ScreenedPoissonParams) {
  const src = cloudEntity(entityId);
  if (!src) return null;
  const depth = params.octreeDepth;
  const res = await runAsJob(
    `Screened Poisson (d=${depth ?? 'auto'})`,
    'Solving 3D multigrid & Marching Cubes...',
    'Screened Poisson',
    async (api) => {
      const r = await api.reconstructScreenedPoisson(src.cloudId, params);
      addDerivedMesh(r.mesh, src);
      return r;
    },
    (r) =>
      `Screened Poisson (depth ${depth ?? 'auto'}): ${r.mesh.vertexCount.toLocaleString()} verts, ${r.mesh.triangleCount.toLocaleString()} tris (Area=${r.mesh.surfaceArea.toFixed(2)} ${currentUnit()}²) in ${r.elapsedMs.toFixed(1)} ms`,
    (r) => ({ title: 'Mesh created', message: `${r.mesh.triangleCount.toLocaleString()} triangles` })
  );
  if (res) fitCameraToSelectionOrAll();
  return res;
}

export async function detectRansacAction(entityId: string, params: RansacParams): Promise<RansacResult | null> {
  const src = cloudEntity(entityId);
  if (!src) return null;
  // 11.0 review U-07: the shapes go into one group (hide or delete them in one click), the whole
  // run is one undo step (grouped synchronously after awaits), and the source cloud stays selected.
  return runAsJob(
    'RANSAC Primitive Detection',
    'Fitting planes/spheres/cylinders/cones/tori...',
    'RANSAC',
    async (api, mountApi) => {
      const res = await api.detectRansacPrimitives(src.cloudId, params);
      const [labeled, ...subsets] = await buildJobClouds(mountApi, [res.labeledCloud, ...res.subsetClouds]);
      runInUndoGroup(`RANSAC ${src.name}`, () => {
        addDerivedCloud(labeled, src);
        const shapeIds: string[] = [];
        for (const m of res.primitiveMeshes) shapeIds.push(addDerivedMesh(m, src));
        for (const c of subsets) shapeIds.push(addDerivedCloud(c, src));
        if (shapeIds.length > 1) useSceneStore.getState().createGroup(`${src.name}_RANSAC_Shapes`, shapeIds);
        if (useSceneStore.getState().entities[src.id]) useSceneStore.getState().selectEntity(src.id, false);
      });
      return res;
    },
    (res) => `RANSAC found ${res.primitives.length} primitives (${res.assignedPoints.toLocaleString()} assigned pts) in ${res.elapsedMs.toFixed(1)} ms`,
    (res) => ({ title: `Found ${res.primitives.length} shape${res.primitives.length === 1 ? '' : 's'}`, message: `${res.assignedPoints.toLocaleString()} points belong to them` })
  );
}

/** BL-033: said when contour lines stop at the engine's level limit instead of leaving some out in silence. */
export function warnContourLimit(levelsSkipped: number): void {
  if (levelsSkipped <= 0) return;
  useSceneStore
    .getState()
    .log('warn', `Contour lines stop after 500 heights: the ${levelsSkipped.toLocaleString()} highest were left out. A larger contour interval includes them.`);
}

export async function rasterizeCloudAction(
  entityId: string,
  params: RasterizeParams
): Promise<RasterizeResult | null> {
  const src = cloudEntity(entityId);
  if (!src) return null;
  const shown = shownTransform(src);
  const out = await runAsJob(
    '2.5D Rasterize / DEM',
    'Projecting grid, filling gaps & hillshading...',
    'Rasterize',
    async (api, mountApi) => {
      const res = await api.rasterizeCloud(src.cloudId, params, shown);
      let clouds: BuiltCloud[];
      try {
        clouds = await buildJobClouds(mountApi, [res.rasterCloud]);
      } catch (err) {
        // The caller owns the raster, but only sees it when the run succeeds; unlike clouds and
        // meshes, the job does not collect it (H-07).
        void window.cnori.removeRaster(res.rasterId);
        throw err;
      }
      // BL-125: made where the scene shows the cloud, so the outputs need no transform of their own.
      mountOutputs('Rasterize', src, clouds, res.rasterMesh, [...IDENTITY_MAT4]);
      return res;
    },
    (res) =>
      `DEM Raster ${res.width}x${res.height} (step=${res.gridStep} ${currentUnit()}, Z=[${res.minHeight.toFixed(2)}, ${res.maxHeight.toFixed(2)}], ${res.contourCount} contours) in ${res.elapsedMs.toFixed(1)} ms`,
    (res) => ({ title: 'Raster created', message: `${res.width} × ${res.height} cells, ${res.contourCount} contour lines` })
  );
  if (out) warnContourLimit(out.contourLevelsSkipped);
  return out;
}

export async function extractFacetsAction(
  entityId: string,
  params: FacetsParams
): Promise<FacetsResult | null> {
  const src = cloudEntity(entityId);
  if (!src) return null;
  return runAsJob(
    '3D Facets (Dip / Dip-Dir)',
    'Subdividing & merging coplanar facets...',
    '3D Facets',
    async (api, mountApi) => {
      const res = await api.extractFacets(src.cloudId, params);
      mountOutputs('3D Facets', src, await buildJobClouds(mountApi, [res.labeledCloud]), res.facetsMesh);
      return res;
    },
    (res) => `Extracted ${res.facets.length} 3D facets in ${res.elapsedMs.toFixed(1)} ms`,
    (res) => ({ title: `Found ${res.facets.length} facet${res.facets.length === 1 ? '' : 's'}` })
  );
}

export async function runVirtualBroomAction(
  entityId: string,
  params: VirtualBroomParams
): Promise<VirtualBroomResult | null> {
  const src = cloudEntity(entityId);
  if (!src) return null;
  return runAsJob(
    'Virtual Broom',
    'Sweeping surface corridor & separating clutter...',
    'Virtual Broom',
    async (api, mountApi) => {
      const res = await api.runVirtualBroom(src.cloudId, params);
      mountOutputs(
        'Virtual Broom',
        src,
        await buildJobClouds(mountApi, [res.cleanCloud, res.removedCount > 0 ? res.removedCloud : null])
      );
      return res;
    },
    (res) =>
      `Virtual Broom (${res.windowsSwept} windows): ${res.cleanCount.toLocaleString()} clean / ${res.removedCount.toLocaleString()} clutter in ${res.elapsedMs.toFixed(1)} ms`,
    (res) => ({ title: `Swept ${src.name}`, message: `${res.removedCount.toLocaleString()} clutter points separated` })
  );
}

export async function labelConnectedSurfacesAction(
  entityId: string,
  params: LabelConnectedSurfacesParams
): Promise<LabelConnectedSurfacesResult | null> {
  const src = cloudEntity(entityId);
  if (!src) return null;
  return runAsJob(
    'Label Connected Surfaces',
    'Growing normal-consistent surfaces...',
    'Label Connected Surfaces',
    async (api, mountApi) => {
      const res = await api.labelConnectedSurfaces(src.cloudId, params);
      mountOutputs('Connected surfaces', src, await buildJobClouds(mountApi, [res.labeledCloud]));
      return res;
    },
    (res) =>
      `Labeled ${res.surfaces.length} connected surfaces (${res.assignedPoints.toLocaleString()} pts) in ${res.elapsedMs.toFixed(1)} ms`,
    (res) => ({ title: `Found ${res.surfaces.length} connected surface${res.surfaces.length === 1 ? '' : 's'}` })
  );
}
