import type {
  CloudSummary,
  CsfParams,
  CsfResult,
  Delaunay2d5Params,
  MeshSummary,
  OctreeMeta,
  RansacParams,
  RansacResult,
  ScreenedPoissonParams,
} from '@shared/ipc';
import { isEntityEffectivelyVisible, useSceneStore, type SceneEntity } from '@ui/stores/sceneStore';
import { useJobStore } from '@ui/stores/jobStore';
import { runInUndoGroup } from '@ui/stores/historyStore';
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

/**
 * Builds the octree of a job's output cloud inside the job and adds it to the scene next to
 * `src`, with `src`'s transform: the outputs are in `src`'s local frame (BL-079).
 */
async function mountJobCloud(api: EngineApi, cloud: CloudSummary, src: SceneEntity): Promise<string> {
  const oct = await api.buildOctree(cloud.id);
  return useSceneStore.getState().addPointCloudEntity({
    name: cloud.name,
    cloudId: cloud.id,
    octreeMeta: oct.meta,
    cloudSummary: cloud,
    parentId: src.parentId,
    transform: src.transform,
    recordUndo: true,
  });
}

/** Adds a mesh built from `src`'s local points next to `src`, with its transform (BL-079). */
function addDerivedMesh(mesh: MeshSummary, src: SceneEntity): string {
  return useSceneStore
    .getState()
    .addMeshEntity({ name: mesh.name, meshSummary: mesh, parentId: src.parentId, transform: src.transform });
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
  onDone: (res: T) => string
): Promise<T | null> {
  const jobs = useJobStore.getState();
  const jid = jobs.startJob(label, stage);
  try {
    // The main call reports into 0–0.8 of the bar, the output octree builds into 0.8–1.
    const res = await body(jobApi(jid, 0, 0.8), jobApi(jid, 0.8, 1));
    useJobStore.getState().finishJob(jid, res.elapsedMs);
    useSceneStore.getState().log('ok', onDone(res));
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
      await mountJobCloud(mountApi, res.groundCloud, src);
      await mountJobCloud(mountApi, res.offGroundCloud, src);
      if (res.clothMesh) {
        addDerivedMesh(res.clothMesh, src);
      }
      return res;
    },
    (res) =>
      `CSF (${preset}): ${res.groundCount.toLocaleString()} ground / ${res.offGroundCount.toLocaleString()} off-ground (${res.clothCols}x${res.clothRows} cloth, ${res.iterationsRun} iters) in ${res.elapsedMs.toFixed(1)} ms`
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
      `2.5D Delaunay Mesh: ${r.mesh.vertexCount.toLocaleString()} verts, ${r.mesh.triangleCount.toLocaleString()} tris (${r.trimmedTriangles} long edges trimmed) in ${r.elapsedMs.toFixed(1)} ms`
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
      `Screened Poisson (depth ${depth ?? 'auto'}): ${r.mesh.vertexCount.toLocaleString()} verts, ${r.mesh.triangleCount.toLocaleString()} tris (Area=${r.mesh.surfaceArea.toFixed(2)} m²) in ${r.elapsedMs.toFixed(1)} ms`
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
      const labeledOct = await mountApi.buildOctree(res.labeledCloud.id);
      const subsetBuilt: Array<{ c: CloudSummary; oct: OctreeMeta }> = [];
      for (const sc of res.subsetClouds) {
        const oct = await mountApi.buildOctree(sc.id);
        subsetBuilt.push({ c: sc, oct: oct.meta });
      }
      runInUndoGroup(`RANSAC ${src.name}`, () => {
        const scene = useSceneStore.getState();
        scene.addPointCloudEntity({
          name: res.labeledCloud.name,
          cloudId: res.labeledCloud.id,
          octreeMeta: labeledOct.meta,
          cloudSummary: res.labeledCloud,
          parentId: src.parentId,
          transform: src.transform,
          recordUndo: true,
        });
        const shapeIds: string[] = [];
        for (const m of res.primitiveMeshes) shapeIds.push(addDerivedMesh(m, src));
        for (const { c, oct } of subsetBuilt) {
          shapeIds.push(
            scene.addPointCloudEntity({
              name: c.name,
              cloudId: c.id,
              octreeMeta: oct,
              cloudSummary: c,
              parentId: src.parentId,
              transform: src.transform,
              recordUndo: true,
            })
          );
        }
        if (shapeIds.length > 1) useSceneStore.getState().createGroup(`${src.name}_RANSAC_Shapes`, shapeIds);
        if (useSceneStore.getState().entities[src.id]) useSceneStore.getState().selectEntity(src.id, false);
      });
      return res;
    },
    (res) => `RANSAC found ${res.primitives.length} primitives (${res.assignedPoints.toLocaleString()} assigned pts) in ${res.elapsedMs.toFixed(1)} ms`
  );
}
