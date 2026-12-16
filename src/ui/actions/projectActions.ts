/**
 * Whole-project save/open (.cnoriproj), folder/multi-selection standard batch export,
 * and New Scene actions.
 *
 * Standard industry formats (LAS/LAZ, E57, PLY, XYZ, PCD, OBJ, STL, GLB) remain the primary
 * export path for single items and folders/multi-selections; `.cnoriproj` is the optional
 * single-file whole-workspace snapshot preserving folders, styling, transforms, camera, and picks.
 */
import { APP_NAME, PROJECT_EXT, defaultCloudExportExt } from '@shared/appIdentity';
import type {
  BatchExportItemSpec,
  CloudDisplaySettings,
  ProjectAssetSpec,
} from '@shared/ipc';
import type { ProjectionMode } from '@engine/camera/cadCamera';
import { useAlignResultStore } from '@ui/stores/alignResultStore';
import { useJobStore } from '@ui/stores/jobStore';
import {
  IDENTITY_MAT4,
  collectSaveableEntityIds,
  defaultDisplayForOctree,
  useSceneStore,
  type MeshDisplaySettings,
  type SceneEntity,
  type VectorLayerData,
} from '@ui/stores/sceneStore';
import { notifyToast } from '@ui/stores/toastStore';
import { useToolStore, type PersistentAnnotation } from '@ui/stores/toolStore';
import { jobApi } from './jobApi';
import { getViewportEngine } from './workspaceActions';

export interface ProjectCameraManifest {
  target: [number, number, number];
  yaw: number;
  pitch: number;
  distance: number;
  fovDeg: number;
  projection: ProjectionMode;
  sceneRadius: number;
}

export interface ProjectPolylineDataManifest {
  sourcePath: string;
  crsWkt: string;
  polylineCount: number;
  vertexCount: number;
  globalShift: [number, number, number];
  layers: string[];
  vertices: number[];
  lineIndices: number[];
  localBounds: VectorLayerData['geometry']['localBounds'];
}

export interface ProjectEntityManifest {
  id: string;
  kind: SceneEntity['kind'];
  name: string;
  parentId: string | null;
  visible: boolean;
  expanded: boolean;
  transform: number[];
  display: CloudDisplaySettings;
  meshDisplay?: MeshDisplaySettings;
  /** Archive entry name inside `.cnoriproj`, e.g. `assets/a_0_ent_1.cnori` */
  assetEntry?: string;
  /** Inline vector polyline geometry (DXF/SHP contours). */
  vectorData?: ProjectPolylineDataManifest;
}

export interface ProjectManifestV1 {
  formatVersion: 1;
  appName: string;
  savedAt: string;
  rootOrder: string[];
  childOrder: Record<string, string[]>;
  entities: ProjectEntityManifest[];
  camera?: ProjectCameraManifest;
  annotations?: PersistentAnnotation[];
}

function defaultMeshExportExt(sourcePath: string): 'glb' | 'obj' | 'stl' | 'ply' {
  const m = /\.([a-z0-9]+)$/i.exec(sourcePath);
  const ext = m ? m[1].toLowerCase() : '';
  if (ext === 'obj' || ext === 'stl' || ext === 'ply' || ext === 'glb') return ext;
  return 'glb';
}

function defaultProjectFileName(currentProjectPath: string | null, rootOrder: string[], entities: Record<string, SceneEntity>): string {
  if (currentProjectPath) {
    const base = currentProjectPath.split(/[\\/]/).pop() ?? 'workspace';
    return base.replace(new RegExp(`\\.${PROJECT_EXT}$`, 'i'), '') || 'workspace';
  }
  const first = rootOrder.length > 0 ? entities[rootOrder[0]]?.name : undefined;
  return first ? first.replace(/\.[a-z0-9]{1,8}$/i, '') || 'workspace' : 'workspace';
}

/**
 * Clears the workspace cleanly (releasing all native clouds, octrees, meshes via H-07 mark-and-sweep).
 * Prompts when `projectDirty` is true unless `skipConfirm` is set.
 */
export function newSceneAction(opts?: { skipConfirm?: boolean }): boolean {
  const scene = useSceneStore.getState();
  const hasEntities = Object.keys(scene.entities).length > 0;
  if (!opts?.skipConfirm && scene.projectDirty && hasEntities) {
    const ok =
      typeof window !== 'undefined' && typeof window.confirm === 'function'
        ? window.confirm('Start a new empty scene? Unsaved changes in the current workspace will be discarded.')
        : true;
    if (!ok) return false;
  }

  scene.clearScene();
  useToolStore.getState().resetToolStore();
  useAlignResultStore.getState().setResult(null);
  if (typeof window !== 'undefined' && window.cnori?.setDirtyState) {
    void window.cnori.setDirtyState(false);
  }
  if (!opts?.skipConfirm) {
    scene.log('info', 'Started a new empty workspace.');
  }
  return true;
}

/**
 * Exports all clouds & meshes in the current selection (expanding selected folders recursively)
 * to a user-chosen folder in standard industry formats (LAZ/E57/PLY/XYZ/PCD for clouds,
 * GLB/OBJ/STL/PLY for meshes) so they open directly in CloudCompare, QGIS, Blender, etc.
 */
export async function batchExportSelectionAction(explicitEntityIds?: string[]): Promise<boolean> {
  const scene = useSceneStore.getState();
  const sourceIds = explicitEntityIds ?? scene.selectedIds;
  const saveableIds = collectSaveableEntityIds(scene.entities, sourceIds);
  if (saveableIds.length === 0) {
    const msg = 'Select a point cloud, mesh, or non-empty folder to export.';
    scene.log('warn', msg);
    notifyToast({ kind: 'warn', title: 'Nothing to Export', message: msg });
    return false;
  }

  const specs: BatchExportItemSpec[] = [];
  const skipped: string[] = [];
  for (const id of saveableIds) {
    const ent = scene.entities[id];
    if (!ent) continue;
    if (ent.kind === 'pointcloud') {
      if (ent.cloudId == null) {
        skipped.push(ent.name);
        continue;
      }
      specs.push({
        id: ent.id,
        name: ent.name,
        kind: 'pointcloud',
        ext: defaultCloudExportExt(ent.cloudSummary?.sourcePath ?? ''),
      });
    } else if (ent.kind === 'mesh') {
      if (ent.meshId == null) {
        skipped.push(ent.name);
        continue;
      }
      specs.push({
        id: ent.id,
        name: ent.name,
        kind: 'mesh',
        ext: defaultMeshExportExt(ent.meshSummary?.sourcePath ?? ''),
      });
    }
  }

  if (specs.length === 0) {
    const msg =
      skipped.length > 0
        ? `Selected cloud(s) are still loading (${skipped.join(', ')}); wait a moment and try again.`
        : 'No exportable point clouds or meshes found in selection.';
    scene.log('warn', msg);
    notifyToast({ kind: 'warn', title: 'Export Unavailable', message: msg });
    return false;
  }

  const plan = await window.cnori.chooseBatchExportPaths(specs);
  if (!plan) return false;

  const jobs = useJobStore.getState();
  const jid = jobs.startJob(
    `Export ${plan.targets.length} item${plan.targets.length > 1 ? 's' : ''}`,
    `Writing standard files to ${plan.directory}...`
  );
  const t0 = performance.now();
  let exported = 0;

  try {
    const n = plan.targets.length;
    for (let i = 0; i < n; i++) {
      const target = plan.targets[i];
      const ent = useSceneStore.getState().entities[target.id];
      if (!ent) continue;
      const from = i / n;
      const to = (i + 1) / n;
      const fname = target.filePath.split(/[\\/]/).pop() ?? ent.name;
      jobs.updateJob(jid, { stage: `Exporting ${i + 1}/${n}: ${fname}` });

      if (ent.kind === 'pointcloud' && ent.cloudId != null) {
        await jobApi(jid, from, to).saveCloudFile(ent.cloudId, target.filePath, true);
        exported++;
      } else if (ent.kind === 'mesh' && ent.meshId != null) {
        await jobApi(jid, from, to).saveMesh(ent.meshId, target.filePath);
        exported++;
      }
    }

    const elapsedMs = performance.now() - t0;
    jobs.finishJob(jid, elapsedMs);
    const msg = `Exported ${exported} file${exported > 1 ? 's' : ''} in standard format(s) to ${plan.directory}`;
    scene.log('ok', `${msg} (${elapsedMs.toFixed(0)} ms).`);
    notifyToast({ kind: 'success', title: 'Export Complete', message: msg });
    return true;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Batch export failed: ${msg}`);
    return false;
  }
}

/**
 * Saves the entire workspace (all folders, clouds, meshes, polylines, styling, transforms,
 * camera view, and picked annotations) into a single `.cnoriproj` file.
 */
export async function saveProjectAction(opts?: { closeAfterSave?: boolean }): Promise<boolean> {
  const scene = useSceneStore.getState();
  const allEntities = Object.values(scene.entities);
  if (allEntities.length === 0) {
    const msg = 'Workspace is empty — open a file or generate a scene before saving a project.';
    scene.log('warn', msg);
    notifyToast({ kind: 'warn', title: 'Empty Workspace', message: msg });
    return false;
  }

  const assets: ProjectAssetSpec[] = [];
  const entityArchiveName = new Map<string, string>();
  let assetIndex = 0;

  for (const ent of allEntities) {
    if (ent.kind === 'pointcloud') {
      if (!ent.octreeMeta) continue;
      assets.push({ id: ent.id, ext: 'cnori' });
      entityArchiveName.set(ent.id, `assets/a_${assetIndex}_${ent.id}.cnori`);
      assetIndex++;
    } else if (ent.kind === 'mesh') {
      if (ent.meshId == null) continue;
      assets.push({ id: ent.id, ext: 'glb' });
      entityArchiveName.set(ent.id, `assets/a_${assetIndex}_${ent.id}.glb`);
      assetIndex++;
    } else if (ent.kind === 'polylines' && ent.vectorData) {
      // Polylines are stored inline in the manifest (compact JSON); no binary asset needed.
    }
  }

  const defaultName = defaultProjectFileName(scene.currentProjectPath, scene.rootOrder, scene.entities);
  const begin = await window.cnori.beginProjectSave(defaultName, assets);
  if (!begin) return false;

  const jobs = useJobStore.getState();
  const jid = jobs.startJob(
    `Save Project (${begin.projectPath.split(/[\\/]/).pop()})`,
    'Staging project assets...'
  );
  const t0 = performance.now();

  try {
    const totalAssets = Math.max(1, assets.length);
    for (let i = 0; i < assets.length; i++) {
      const a = assets[i];
      const ent = useSceneStore.getState().entities[a.id];
      const stagedPath = begin.assetPaths[a.id];
      if (!ent || !stagedPath) continue;
      const from = (i / totalAssets) * 0.9;
      const to = ((i + 1) / totalAssets) * 0.9;
      jobs.updateJob(jid, { stage: `Saving ${i + 1}/${assets.length}: ${ent.name}` });

      if (ent.kind === 'pointcloud' && ent.octreeMeta) {
        await jobApi(jid, from, to).saveCnoriCache(
          ent.octreeMeta.octreeId,
          stagedPath,
          ent.cloudId ?? undefined
        );
      } else if (ent.kind === 'mesh' && ent.meshId != null) {
        await jobApi(jid, from, to).saveMesh(ent.meshId, stagedPath);
      }
    }

    jobs.updateJob(jid, { stage: 'Packing project file...' });

    const eng = getViewportEngine();
    const camera: ProjectCameraManifest | undefined = eng
      ? {
          target: [...eng.camera.target],
          yaw: eng.camera.yaw,
          pitch: eng.camera.pitch,
          distance: eng.camera.distance,
          fovDeg: eng.camera.fovDeg,
          projection: eng.camera.projection,
          sceneRadius: eng.camera.sceneRadius,
        }
      : undefined;

    const latestScene = useSceneStore.getState();
    const manifestEntities: ProjectEntityManifest[] = Object.values(latestScene.entities).map((e) => ({
      id: e.id,
      kind: e.kind,
      name: e.name,
      parentId: e.parentId,
      visible: e.visible,
      expanded: e.expanded,
      transform: [...e.transform],
      display: { ...e.display, uniformColor: [...e.display.uniformColor] },
      ...(e.meshDisplay
        ? { meshDisplay: { ...e.meshDisplay, uniformColor: [...e.meshDisplay.uniformColor] } }
        : {}),
      ...(entityArchiveName.has(e.id) ? { assetEntry: entityArchiveName.get(e.id) } : {}),
      ...(e.kind === 'polylines' && e.vectorData
        ? {
            vectorData: {
              sourcePath: e.vectorData.sourcePath,
              crsWkt: e.vectorData.crsWkt,
              polylineCount: e.vectorData.polylineCount,
              vertexCount: e.vectorData.vertexCount,
              globalShift: [...e.vectorData.globalShift],
              layers: [...e.vectorData.layers],
              vertices: Array.from(e.vectorData.geometry.vertices),
              lineIndices: Array.from(e.vectorData.geometry.lineIndices),
              localBounds: e.vectorData.geometry.localBounds,
            },
          }
        : {}),
    }));

    const manifest: ProjectManifestV1 = {
      formatVersion: 1,
      appName: APP_NAME,
      savedAt: new Date().toISOString(),
      rootOrder: [...latestScene.rootOrder],
      childOrder: Object.fromEntries(
        Object.entries(latestScene.childOrder).map(([k, v]) => [k, [...v]])
      ),
      entities: manifestEntities,
      camera,
      annotations: useToolStore.getState().annotations,
    };

    const committed = await window.cnori.commitProjectSave(begin.token, JSON.stringify(manifest));
    const elapsedMs = performance.now() - t0;
    jobs.finishJob(jid, elapsedMs);

    useSceneStore.getState().setProjectState(false, committed.projectPath);
    if (typeof window !== 'undefined' && window.cnori?.setDirtyState) {
      void window.cnori.setDirtyState(false);
    }

    const mb = (committed.fileBytes / (1024 * 1024)).toFixed(1);
    const fname = committed.projectPath.split(/[\\/]/).pop() ?? committed.projectPath;
    scene.log('ok', `Saved project ${fname} (${mb} MB, ${manifestEntities.length} items) in ${elapsedMs.toFixed(0)} ms.`);
    notifyToast({ kind: 'success', title: 'Project Saved', message: `${fname} (${mb} MB)` });

    if (opts?.closeAfterSave) {
      await window.cnori.confirmCloseNow();
    }
    return true;
  } catch (err) {
    await window.cnori.abortProjectSave(begin.token).catch(() => {});
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Save Project failed: ${msg}`);
    return false;
  }
}

export async function openProjectDialogAction(): Promise<boolean> {
  const picked = await window.cnori.openProjectDialog();
  if (!picked) return false;
  return openProjectFromPathAction(picked);
}

/**
 * Opens a `.cnoriproj` single-file project, restoring all folders, clouds, meshes, styling,
 * transforms, camera view, and picked annotations.
 */
export async function openProjectFromPathAction(projectPath: string): Promise<boolean> {
  const scene = useSceneStore.getState();
  const hasEntities = Object.keys(scene.entities).length > 0;
  if (scene.projectDirty && hasEntities) {
    const ok =
      typeof window !== 'undefined' && typeof window.confirm === 'function'
        ? window.confirm('Open this project and replace the current workspace? Unsaved changes will be lost.')
        : true;
    if (!ok) return false;
  }

  const fname = projectPath.split(/[\\/]/).pop() ?? projectPath;
  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Open Project (${fname})`, 'Unpacking project archive...');
  const t0 = performance.now();

  let sessionToken: string | null = null;
  try {
    const extracted = await window.cnori.extractProject(projectPath);
    sessionToken = extracted.token;

    const manifest = JSON.parse(extracted.manifestJson) as ProjectManifestV1;
    if (!manifest || manifest.formatVersion !== 1 || !Array.isArray(manifest.entities)) {
      throw new Error('Unrecognized or unsupported project manifest format');
    }

    // Clear current workspace before loading the project's entities cleanly.
    newSceneAction({ skipConfirm: true });

    const restoredEntities: Record<string, SceneEntity> = {};
    const total = Math.max(1, manifest.entities.length);

    for (let i = 0; i < manifest.entities.length; i++) {
      const m = manifest.entities[i];
      const from = 0.05 + (i / total) * 0.95;
      const to = 0.05 + ((i + 1) / total) * 0.95;
      jobs.updateJob(jid, { stage: `Loading ${i + 1}/${manifest.entities.length}: ${m.name}` });

      const transform = Array.isArray(m.transform) && m.transform.length === 16 ? [...m.transform] : [...IDENTITY_MAT4];

      if (m.kind === 'group') {
        restoredEntities[m.id] = {
          id: m.id,
          kind: 'group',
          name: m.name,
          parentId: m.parentId ?? null,
          visible: m.visible ?? true,
          expanded: m.expanded ?? true,
          cloudId: null,
          octreeMeta: null,
          cloudSummary: null,
          labels: [],
          transform,
          display: m.display ?? {
            colorMode: 'auto',
            colorRamp: 'bgyr',
            scalarDisplayMin: 0,
            scalarDisplayMax: 1,
            hideOutsideScalarRange: false,
            uniformColor: [0.78, 0.88, 0.98],
          },
        };
      } else if (m.kind === 'pointcloud' && m.assetEntry) {
        const filePath = extracted.extractedPaths[m.assetEntry];
        if (!filePath) throw new Error(`Project is missing cloud asset '${m.assetEntry}'`);
        const opened = await jobApi(jid, from, to).openCnoriCache(filePath);
        const cloud = opened.cloud ?? null;
        const labels = cloud?.hasLabels ? await window.cnori.getCloudLabels(cloud.id) : [];
        restoredEntities[m.id] = {
          id: m.id,
          kind: 'pointcloud',
          name: m.name,
          parentId: m.parentId ?? null,
          visible: m.visible ?? true,
          expanded: m.expanded ?? true,
          cloudId: cloud?.id ?? null,
          octreeMeta: opened.meta,
          cloudSummary: cloud,
          labels,
          transform,
          display: m.display ?? defaultDisplayForOctree(opened.meta),
        };
      } else if (m.kind === 'mesh' && m.assetEntry) {
        const filePath = extracted.extractedPaths[m.assetEntry];
        if (!filePath) throw new Error(`Project is missing mesh asset '${m.assetEntry}'`);
        const loadedMesh = await jobApi(jid, from, to).loadMesh(filePath);
        const meshSummary = loadedMesh.mesh;
        restoredEntities[m.id] = {
          id: m.id,
          kind: 'mesh',
          name: m.name,
          parentId: m.parentId ?? null,
          visible: m.visible ?? true,
          expanded: m.expanded ?? true,
          cloudId: null,
          octreeMeta: null,
          cloudSummary: null,
          meshId: meshSummary.id,
          meshSummary,
          meshVersion: 1,
          meshDisplay: m.meshDisplay ?? {
            shadingMode: 'smooth',
            wireframe: false,
            colorRamp: 'bgyr',
            uniformColor: [0.68, 0.78, 0.88],
          },
          labels: [],
          transform,
          display: m.display ?? {
            colorMode: 'auto',
            colorRamp: 'bgyr',
            scalarDisplayMin: 0,
            scalarDisplayMax: 1,
            hideOutsideScalarRange: false,
            uniformColor: [0.68, 0.78, 0.88],
          },
        };
      } else if (m.kind === 'polylines' && m.vectorData) {
        restoredEntities[m.id] = {
          id: m.id,
          kind: 'polylines',
          name: m.name,
          parentId: m.parentId ?? null,
          visible: m.visible ?? true,
          expanded: m.expanded ?? true,
          cloudId: null,
          octreeMeta: null,
          cloudSummary: null,
          vectorData: {
            sourcePath: m.vectorData.sourcePath,
            crsWkt: m.vectorData.crsWkt,
            polylineCount: m.vectorData.polylineCount,
            vertexCount: m.vectorData.vertexCount,
            globalShift: [...m.vectorData.globalShift],
            layers: [...m.vectorData.layers],
            geometry: {
              vertices: new Float32Array(m.vectorData.vertices),
              lineIndices: new Uint32Array(m.vectorData.lineIndices),
              localBounds: m.vectorData.localBounds,
            },
          },
          labels: [],
          transform,
          display: m.display ?? {
            colorMode: 'auto',
            colorRamp: 'bgyr',
            scalarDisplayMin: 0,
            scalarDisplayMax: 1,
            hideOutsideScalarRange: false,
            uniformColor: [0.78, 0.88, 0.98],
          },
        };
      }
    }

    // Keep only valid IDs in rootOrder and childOrder
    const validRoot = (manifest.rootOrder ?? []).filter((id) => Boolean(restoredEntities[id]));
    for (const ent of Object.values(restoredEntities)) {
      if (ent.parentId && !restoredEntities[ent.parentId]) {
        ent.parentId = null;
      }
      if (ent.parentId === null && !validRoot.includes(ent.id)) {
        validRoot.push(ent.id);
      }
    }
    const validChildOrder: Record<string, string[]> = {};
    for (const [gid, list] of Object.entries(manifest.childOrder ?? {})) {
      if (!restoredEntities[gid] || !Array.isArray(list)) continue;
      validChildOrder[gid] = list.filter((cid) => restoredEntities[cid]?.parentId === gid);
    }

    useSceneStore.getState().restoreProjectTree({
      entities: restoredEntities,
      rootOrder: validRoot,
      childOrder: validChildOrder,
      projectPath,
    });

    if (Array.isArray(manifest.annotations)) {
      useToolStore.getState().setAnnotations(manifest.annotations);
    }

    if (manifest.camera) {
      const c = manifest.camera;
      const eng = getViewportEngine();
      if (eng) {
        eng.camera.target = [...c.target];
        eng.camera.yaw = c.yaw;
        eng.camera.pitch = c.pitch;
        eng.camera.distance = c.distance;
        eng.camera.fovDeg = c.fovDeg;
        eng.camera.projection = c.projection;
        eng.camera.sceneRadius = c.sceneRadius;
        useSceneStore.getState().setProjection(c.projection);
      }
    } else if (validRoot.length > 0) {
      setTimeout(() => {
        getViewportEngine()?.fitToEntities();
      }, 40);
    }

    const elapsedMs = performance.now() - t0;
    jobs.finishJob(jid, elapsedMs);
    if (typeof window !== 'undefined' && window.cnori?.setDirtyState) {
      void window.cnori.setDirtyState(false);
    }
    useSceneStore.getState().log(
      'ok',
      `Opened project ${fname} (${Object.keys(restoredEntities).length} items) in ${elapsedMs.toFixed(0)} ms.`
    );
    notifyToast({ kind: 'success', title: 'Project Opened', message: fname });
    return true;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    useSceneStore.getState().log('error', `Open Project failed: ${msg}`);
    return false;
  } finally {
    if (sessionToken) {
      // H-27c3: mapped .cnori files on Windows open with FILE_SHARE_DELETE so staging can unlink immediately.
      void window.cnori.cleanupProjectSession(sessionToken).catch(() => {});
    }
  }
}
