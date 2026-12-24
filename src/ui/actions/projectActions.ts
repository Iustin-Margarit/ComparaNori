/**
 * Whole-project save/open (.cnoriproj), folder/multi-selection standard batch export,
 * and New Scene actions.
 *
 * Standard industry formats (LAS/LAZ, E57, PLY, XYZ, PCD, OBJ, STL, GLB) remain the primary
 * export path for single items and folders/multi-selections; `.cnoriproj` is the optional
 * single-file whole-workspace snapshot preserving folders, styling, transforms, camera, and picks.
 */
import { APP_NAME, PROJECT_EXT, defaultCloudExportExt } from '@shared/appIdentity';
import type { BatchExportItemSpec, BatchExportPlan, LineGeometry, ProjectAssetSpec } from '@shared/ipc';
import { isLengthUnit } from '@shared/units';
import { useAlignResultStore } from '@ui/stores/alignResultStore';
import { useJobStore } from '@ui/stores/jobStore';
import {
  IDENTITY_MAT4,
  collectSaveableEntityIds,
  defaultDisplayForOctree,
  newEntityId,
  useSceneStore,
  type SceneEntity,
} from '@ui/stores/sceneStore';
import { displayFromProject } from '@ui/components/colorRange';
import { carriedScalarField } from '@ui/components/histogramBinding';
import { explainError, savedNote } from '@ui/feedback';
import { useToolStore } from '@ui/stores/toolStore';
import { useFlythroughStore } from '@ui/stores/flythroughStore';
import { jobApi } from './jobApi';
import {
  PROJECT_FORMAT_VERSIONS,
  buildProjectTree,
  flythroughFromManifest,
  flythroughToManifest,
  scalarFieldToRestore,
  toVec3,
  transformForShift,
  type ProjectCameraManifest,
  type ProjectEntityManifest,
  type ProjectManifest,
} from './projectManifest';
import { forgetIfBroken, getViewportEngine, warnExportLosses } from './workspaceActions';
import { clearFlythrough } from './flythroughActions';
import { refuseLostItems } from './lostItemActions';

const fileNameOf = (filePath: string): string => filePath.split(/[\\/]/).pop() ?? '';

/** The file an entity came from: remembered by a reopened project, whose assets are temporary files. */
export function entitySourceName(ent: SceneEntity): string {
  return ent.sourceName ?? fileNameOf(ent.cloudSummary?.sourcePath ?? ent.meshSummary?.sourcePath ?? '');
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
 * Annotations and video views are part of a project but live in stores of their own: a change to
 * them makes the workspace unsaved, like any scene edit. Returns the unsubscribe function.
 */
export function trackAnnotationEdits(): () => void {
  const edited = (): void => {
    const scene = useSceneStore.getState();
    if (Object.keys(scene.entities).length > 0 && !scene.projectDirty) scene.setProjectState(true);
  };
  const offs = [
    useToolStore.subscribe((s, prev) => s.annotations !== prev.annotations && edited()),
    useFlythroughStore.subscribe(
      (s, prev) => (s.views !== prev.views || s.gaps !== prev.gaps || s.gentle !== prev.gentle) && edited()
    ),
  ];
  return () => offs.forEach((off) => off());
}

/** What a project keeps besides the scene items; compared by reference to notice edits. */
function sideEdits(): readonly unknown[] {
  const { views, gaps, gentle } = useFlythroughStore.getState();
  return [useToolStore.getState().annotations, views, gaps, gentle];
}

const editedSince = (before: readonly unknown[]): boolean => sideEdits().some((v, i) => v !== before[i]);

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

  clearFlythrough();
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
    return false;
  }
  if (refuseLostItems(saveableIds)) return false;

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
        ext: defaultCloudExportExt(entitySourceName(ent)),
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
        ext: defaultMeshExportExt(entitySourceName(ent)),
      });
    }
  }

  if (specs.length === 0) {
    const msg =
      skipped.length > 0
        ? `Selected cloud(s) are still loading (${skipped.join(', ')}); wait a moment and try again.`
        : 'No exportable point clouds or meshes found in selection.';
    scene.log('warn', msg, { title: 'Nothing was exported', message: msg });
    return false;
  }

  let plan: BatchExportPlan | null;
  try {
    plan = await window.cnori.chooseBatchExportPaths(specs);
  } catch (err) {
    scene.log('error', `Batch export failed: ${err instanceof Error ? err.message : String(err)}`); // e.g. an unreadable folder
    return false;
  }
  if (!plan) return false;

  const jobs = useJobStore.getState();
  const jid = jobs.startJob(
    `Export ${plan.targets.length} item${plan.targets.length > 1 ? 's' : ''}`,
    `Writing standard files to ${plan.directory}...`
  );
  const t0 = performance.now();
  const exported: Array<{ ent: SceneEntity; filePath: string }> = [];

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
        exported.push({ ent, filePath: target.filePath });
      } else if (ent.kind === 'mesh' && ent.meshId != null) {
        await jobApi(jid, from, to).saveMesh(ent.meshId, target.filePath);
        exported.push({ ent, filePath: target.filePath });
      }
    }

    const elapsedMs = performance.now() - t0;
    jobs.finishJob(jid, elapsedMs);
    const msg = `Exported ${exported.length} file${exported.length > 1 ? 's' : ''} in standard format(s) to ${plan.directory}`;
    scene.log(
      'ok',
      `${msg} (${elapsedMs.toFixed(0)} ms).`,
      exported.length > 0
        ? savedNote(exported[0].filePath, `Exported ${exported.length} file${exported.length > 1 ? 's' : ''}`)
        : { title: 'Nothing was exported', message: 'The items were removed before they could be written.' }
    );
    warnExportLosses(exported);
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
    scene.log('warn', msg, { title: 'There is nothing to save yet', message: 'Open a file first, then save the project.' });
    return false;
  }
  if (refuseLostItems(allEntities.map((e) => e.id))) return false;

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
      // BL-114: PLY keeps vertex colours and double coordinates; our GLB is positions only.
      assets.push({ id: ent.id, ext: 'ply' });
      entityArchiveName.set(ent.id, `assets/a_${assetIndex}_${ent.id}.ply`);
      assetIndex++;
    } else if (ent.kind === 'polylines' && ent.vectorData) {
      // BL-121: the manifest is limited to 32 MiB, which large vector files do not fit in.
      assets.push({ id: ent.id, ext: 'ply' });
      entityArchiveName.set(ent.id, `assets/a_${assetIndex}_${ent.id}.ply`);
      assetIndex++;
    }
  }

  const defaultName = defaultProjectFileName(scene.currentProjectPath, scene.rootOrder, scene.entities);
  const begin = await window.cnori.beginProjectSave(defaultName, assets);
  if (!begin) return false;

  const jobs = useJobStore.getState();
  const sideAtStart = sideEdits();
  const jid = jobs.startJob(
    `Save ${begin.projectPath.split(/[\\/]/).pop()}`,
    'Collecting the scene...'
  );
  const t0 = performance.now();

  try {
    const totalAssets = Math.max(1, assets.length);
    const written = new Set<string>();
    // BL-139: items can be deleted, or brought back with Undo, while this runs. Every item known at
    // the start and still in the scene when the loop ends has its file; the manifest below is made
    // from the same moment and leaves out what has none (items that came later).
    for (;;) {
      const a = assets.find((x) => !written.has(x.id) && useSceneStore.getState().entities[x.id]);
      if (!a) break;
      const i = written.size;
      written.add(a.id);
      const ent = useSceneStore.getState().entities[a.id];
      const stagedPath = begin.assetPaths[a.id];
      if (!stagedPath) throw new Error(`No place was prepared for ${ent.name}`);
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
      } else if (ent.kind === 'polylines' && ent.vectorData) {
        const { vertices, lineIndices } = ent.vectorData.geometry;
        await jobApi(jid, from, to).saveLineGeometry(vertices, lineIndices, stagedPath);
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
    const annotations = useToolStore.getState().annotations;
    const kept = Object.values(latestScene.entities).filter((e) => e.kind === 'group' || written.has(e.id));
    const keptIds = new Set(kept.map((e) => e.id));
    const manifestEntities: ProjectEntityManifest[] = kept.map((e) => ({
      id: e.id,
      kind: e.kind,
      name: e.name,
      parentId: e.parentId,
      visible: e.visible,
      expanded: e.expanded,
      transform: [...e.transform],
      display: { ...e.display, uniformColor: [...e.display.uniformColor] },
      ...(e.kind === 'pointcloud' && e.display.colorMode === 'elevation' ? { heightRange: true as const } : {}),
      ...(e.meshDisplay
        ? { meshDisplay: { ...e.meshDisplay, uniformColor: [...e.meshDisplay.uniformColor] } }
        : {}),
      ...(entityArchiveName.has(e.id) ? { assetEntry: entityArchiveName.get(e.id) } : {}),
      ...(e.octreeMeta?.scalarName ? { scalarField: e.octreeMeta.scalarName } : {}),
      ...(entitySourceName(e) ? { sourceName: entitySourceName(e) } : {}),
      ...(e.meshSummary ? { globalShift: [...e.meshSummary.globalShift] as [number, number, number] } : {}),
      ...(e.kind === 'polylines' && e.vectorData
        ? {
            vectorData: {
              sourcePath: e.vectorData.sourcePath,
              crsWkt: e.vectorData.crsWkt,
              polylineCount: e.vectorData.polylineCount,
              vertexCount: e.vectorData.vertexCount,
              globalShift: [...e.vectorData.globalShift],
              layers: [...e.vectorData.layers],
              localBounds: e.vectorData.geometry.localBounds,
            },
          }
        : {}),
    }));

    const manifest: ProjectManifest = {
      formatVersion: manifestEntities.some((e) => e.vectorData) ? 2 : 1,
      appName: APP_NAME,
      savedAt: new Date().toISOString(),
      rootOrder: latestScene.rootOrder.filter((id) => keptIds.has(id)),
      childOrder: Object.fromEntries(
        Object.entries(latestScene.childOrder).map(([k, v]) => [k, v.filter((id) => keptIds.has(id))])
      ),
      entities: manifestEntities,
      camera,
      sceneOrigin: latestScene.sceneOrigin,
      lengthUnit: latestScene.lengthUnit,
      annotations,
      flythrough: flythroughToManifest(useFlythroughStore.getState(), useFlythroughStore.getState().pictures),
    };

    const committed = await window.cnori.commitProjectSave(begin.token, JSON.stringify(manifest));
    const elapsedMs = performance.now() - t0;
    jobs.finishJob(jid, elapsedMs);

    // Edits made while the save ran are not in the file (its assets were written one by one from the
    // start), so the workspace stays unsaved for them.
    const editedMeanwhile =
      useSceneStore.getState().entities !== scene.entities || editedSince(sideAtStart);
    useSceneStore.getState().setProjectState(editedMeanwhile, committed.projectPath);
    if (typeof window !== 'undefined' && window.cnori?.setDirtyState) {
      void window.cnori.setDirtyState(editedMeanwhile);
    }
    if (editedMeanwhile) {
      scene.log('warn', 'The workspace changed while the project was being saved; save again to include those changes.', {
        title: 'The scene changed while it was being saved',
        message: 'Save again to include the latest changes.',
        action: { label: 'Save Again', onClick: () => void saveProjectAction() },
      });
    }

    const mb = (committed.fileBytes / (1024 * 1024)).toFixed(1);
    const fname = committed.projectPath.split(/[\\/]/).pop() ?? committed.projectPath;
    scene.log('ok', `Saved project ${fname} (${mb} MB, ${manifestEntities.length} items) in ${elapsedMs.toFixed(0)} ms.`, savedNote(committed.projectPath));

    if (opts?.closeAfterSave && !editedMeanwhile) {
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
 *
 * BL-123: everything that can fail comes first. The workspace is replaced in one synchronous step
 * once the whole project is loaded, so a damaged file, a cancel or an engine error leaves the current
 * scene (its undo history, labels and project path included) as it was. What a failed open had
 * already loaded is released when its job ends (BL-035).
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
  const jid = jobs.startJob(`Open ${fname}`, 'Unpacking the project...', undefined, { kind: 'open' });
  const t0 = performance.now();
  const sideAtStart = sideEdits();

  let sessionToken: string | null = null;
  try {
    const extracted = await window.cnori.extractProject(projectPath);
    sessionToken = extracted.token;

    const manifest = JSON.parse(extracted.manifestJson) as ProjectManifest;
    if (!manifest || !PROJECT_FORMAT_VERSIONS.includes(manifest.formatVersion) || !Array.isArray(manifest.entities)) {
      throw new Error('Unrecognized or unsupported project manifest format');
    }

    // BL-114: the saved ids belong to the session that wrote the file. Keeping them let the next
    // file opened here take the same id and silently replace a project item, so every item gets a
    // new one and all references follow.
    const ids = new Map<string, string>();
    for (const m of manifest.entities) ids.set(m.id, newEntityId(m.kind === 'group' ? 'grp' : 'ent'));
    const idOf = (saved: string | null | undefined): string | null => (saved ? (ids.get(saved) ?? null) : null);

    const restoredEntities: Record<string, SceneEntity> = {};
    const total = Math.max(1, manifest.entities.length);

    for (let i = 0; i < manifest.entities.length; i++) {
      const m = manifest.entities[i];
      const id = ids.get(m.id)!;
      const from = 0.05 + (i / total) * 0.95;
      const to = 0.05 + ((i + 1) / total) * 0.95;
      jobs.updateJob(jid, { stage: `Loading ${i + 1}/${manifest.entities.length}: ${m.name}` });

      const transform = Array.isArray(m.transform) && m.transform.length === 16 && m.transform.every(Number.isFinite) ? [...m.transform] : [...IDENTITY_MAT4];

      if (m.kind === 'group') {
        restoredEntities[id] = {
          id,
          kind: 'group',
          name: m.name,
          parentId: idOf(m.parentId),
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
        const mid = from + (to - from) * 0.5;
        const opened = await jobApi(jid, from, mid).openCnoriCache(filePath);
        const cloud = opened.cloud ?? null;
        // BL-114: a `.cnori` opens on intensity; show the field the project was saved with.
        const field = scalarFieldToRestore(m, opened.meta, cloud);
        const octreeMeta =
          field && cloud ? (await jobApi(jid, mid, to).buildOctree(cloud.id, { scalarField: field })).meta : opened.meta;
        let display = m.display
          ? displayFromProject(m.display, octreeMeta, m.heightRange === true)
          : defaultDisplayForOctree(octreeMeta);
        if (m.scalarField && m.scalarField !== carriedScalarField(octreeMeta) && display.colorMode !== 'elevation') {
          const { scalarDisplayMin, scalarDisplayMax } = defaultDisplayForOctree(octreeMeta);
          display = { ...display, scalarDisplayMin, scalarDisplayMax }; // the saved range is another field's
        }
        const labels = cloud?.hasLabels ? await window.cnori.getCloudLabels(cloud.id) : [];
        restoredEntities[id] = {
          id,
          kind: 'pointcloud',
          name: m.name,
          parentId: idOf(m.parentId),
          visible: m.visible ?? true,
          expanded: m.expanded ?? true,
          cloudId: cloud?.id ?? null,
          octreeMeta,
          cloudSummary: cloud,
          labels,
          transform,
          display,
          ...(m.sourceName ? { sourceName: m.sourceName } : {}),
        };
      } else if (m.kind === 'mesh' && m.assetEntry) {
        const filePath = extracted.extractedPaths[m.assetEntry];
        if (!filePath) throw new Error(`Project is missing mesh asset '${m.assetEntry}'`);
        const loadedMesh = await jobApi(jid, from, to).loadMesh(filePath);
        const meshSummary = loadedMesh.mesh;
        const savedShift = toVec3(m.globalShift);
        restoredEntities[id] = {
          id,
          kind: 'mesh',
          name: m.name,
          parentId: idOf(m.parentId),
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
          transform: savedShift ? transformForShift(transform, savedShift, meshSummary.globalShift) : transform,
          ...(m.sourceName ? { sourceName: m.sourceName } : {}),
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
        let geometry: LineGeometry;
        if (m.assetEntry) {
          const filePath = extracted.extractedPaths[m.assetEntry];
          if (!filePath) throw new Error(`Project is missing polyline asset '${m.assetEntry}'`);
          geometry = await jobApi(jid, from, to).loadLineGeometry(filePath);
        } else {
          const { vertices, lineIndices, localBounds } = m.vectorData; // written before BL-121
          if (!Array.isArray(vertices) || !Array.isArray(lineIndices)) {
            throw new Error('Malformed project: a polyline item has no geometry');
          }
          geometry = { vertices: new Float32Array(vertices), lineIndices: new Uint32Array(lineIndices), localBounds };
        }
        restoredEntities[id] = {
          id,
          kind: 'polylines',
          name: m.name,
          parentId: idOf(m.parentId),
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
            geometry,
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

    const mapIds = (list: unknown): string[] =>
      Array.isArray(list) ? list.map((x) => idOf(x as string)).filter((x): x is string => x !== null) : [];
    const { rootOrder, childOrder } = buildProjectTree(
      restoredEntities,
      mapIds(manifest.rootOrder),
      Object.fromEntries(
        Object.entries(manifest.childOrder ?? {}).flatMap(([gid, list]) => {
          const g = idOf(gid);
          return g ? [[g, mapIds(list)]] : [];
        })
      )
    );

    const annotations = Array.isArray(manifest.annotations)
      ? manifest.annotations.map((a) => {
          if (!a || typeof a !== 'object' || !toVec3(a.worldXyz)) throw new Error('Malformed project: unreadable annotation');
          return { ...a, entityId: idOf(a.entityId) ?? a.entityId };
        })
      : null;
    const flythrough = flythroughFromManifest(manifest.flythrough);
    const savedCamera = manifest.camera;
    const cameraTarget = toVec3(savedCamera?.target);

    // The question above was about the workspace as it was then; loading can take a while.
    const now = useSceneStore.getState();
    const editedMeanwhile = now.entities !== scene.entities || editedSince(sideAtStart);
    if (
      editedMeanwhile &&
      now.projectDirty &&
      Object.keys(now.entities).length > 0 &&
      typeof window.confirm === 'function' &&
      !window.confirm('The current workspace changed while the project was loading. Replace it anyway? Those changes will be lost.')
    ) {
      jobs.failJob(jid, '[cancelled] The current workspace was kept');
      scene.log('info', `${fname} was not opened; the current workspace was kept.`, {
        title: `${fname} was not opened`,
        message: 'Your current scene was kept.',
      });
      return false;
    }

    // From here on nothing is awaited and nothing can fail.
    newSceneAction({ skipConfirm: true });

    // BL-114: the camera and the annotations were saved in this frame. Items deleted before the save
    // may have set it, so it cannot be worked out again from the items in the file.
    useSceneStore.getState().restoreProjectTree({
      entities: restoredEntities,
      rootOrder,
      childOrder,
      projectPath,
      sceneOrigin: toVec3(manifest.sceneOrigin),
      ...(isLengthUnit(manifest.lengthUnit) ? { lengthUnit: manifest.lengthUnit } : {}),
    });

    if (annotations) useToolStore.getState().setAnnotations(annotations);
    if (flythrough) useFlythroughStore.getState().restore(flythrough.trip, flythrough.pictures);
    if (annotations || flythrough) {
      useSceneStore.getState().setProjectState(false); // restoring them is not an edit (trackAnnotationEdits)
    }

    if (savedCamera && cameraTarget) {
      const c = savedCamera;
      const eng = getViewportEngine();
      if (eng) {
        eng.camera.target = cameraTarget;
        eng.camera.yaw = c.yaw;
        eng.camera.pitch = c.pitch;
        eng.camera.distance = c.distance;
        eng.camera.fovDeg = c.fovDeg;
        eng.camera.projection = c.projection;
        eng.camera.sceneRadius = c.sceneRadius;
        useSceneStore.getState().setProjection(c.projection);
      }
    } else if (rootOrder.length > 0) {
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
      `Opened project ${fname} (${Object.keys(restoredEntities).length} items) in ${elapsedMs.toFixed(0)} ms.`,
      { title: `Opened ${fname}`, message: `${Object.keys(restoredEntities).length} items` }
    );
    return true;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    await forgetIfBroken(projectPath, jid, msg);
    useSceneStore
      .getState()
      .log(
        'error',
        `Open Project failed: ${msg}`,
        hasEntities ? { message: `${explainError(msg).text} Your current scene was not changed.` } : undefined
      );
    return false;
  } finally {
    if (sessionToken) {
      // H-27c3: mapped .cnori files on Windows open with FILE_SHARE_DELETE so staging can unlink immediately.
      void window.cnori.cleanupProjectSession(sessionToken).catch(() => {});
    }
  }
}
