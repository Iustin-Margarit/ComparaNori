import { currentUnit, shortLength, shortNumber } from '@shared/units';
import type { ViewportEngine } from '@engine/viewportEngine';
import type { ColorBarMeta } from '@engine/snapshotOverlays';
import { PROJECT_EXT, cloudSaveFileName, defaultCloudExportExt, normalsSaved, scalarFieldsNotSaved } from '@shared/appIdentity';
import type { StandardView } from '@engine/camera/cadCamera';
import type {
  Aabb3,
  CloudDisplaySettings,
  CloudDnaReport,
  CloudSummary,
  CnoriFinishResult,
  CnoriOpenResult,
  ConnectedComponentsParams,
  NormalEstimationParams,
  OctreeMeta,
  OutlierFilterParams,
  RegionGrowParams,
  SegmentModeStr,
  SubsampleParams,
} from '@shared/ipc';
import {
  computeClipBoxParams,
  createBoxFromBounds,
  generateAnnotationsCsv,
  generateElevationProfileCsv,
  generateElevationProfileSvg,
  screenToWorldRay,
  type Vec3,
} from '@engine/tools/interactiveMath';
import { outlineViewOf, outlineViewProjection } from '@engine/tools/segmentShape';
import { useJobStore } from '@ui/stores/jobStore';
import { runInUndoGroup, useHistoryStore } from '@ui/stores/historyStore';
import { mountRebuiltOctree, releaseNativeNow } from '@ui/stores/nativeResources';
import {
  collectSaveableEntityIds,
  displayTransformOf,
  entityGlobalShift,
  expandGroupSelection,
  hasUnbakedTransform,
  isEntityEffectivelyVisible,
  preferredSceneShift,
  shownTransform,
  useSceneStore,
  type SceneEntity,
} from '@ui/stores/sceneStore';
import { batchExportSelectionAction, entitySourceName, openProjectFromPathAction } from './projectActions';
import { resolveActiveCloudTarget } from '@ui/stores/activeTarget';
import { commitCloudEdit, transformAfterBake } from './cloudEdits';
import { refuseLostItems } from './lostItemActions';
import { classifyFile, shouldIngest } from './fileRouting';
import { detailsAction, explainError, openSummary, savedNote, undoStepAction, type OpenResult } from '@ui/feedback';
import type { LogNote } from '@ui/stores/toastStore';
import { useToolStore } from '@ui/stores/toolStore';
import { colorBarRange, rampField } from '@ui/components/colorRange';
import { scalarHudTitle } from '@ui/components/histogramBinding';
import { jobApi, type EngineApi } from './jobApi';

// Shared controller reference to the active 3D ViewportEngine instance
let activeEngine: ViewportEngine | null = null;
let reloadViewportCb: (() => void) | null = null;

export function registerViewportEngine(
  engine: ViewportEngine | null,
  onRequestRemount?: () => void
): void {
  activeEngine = engine;
  if (onRequestRemount) reloadViewportCb = onRequestRemount;
}

let viewportReadyEpochMs: number | null = null;

/**
 * 9.3b: wall-clock time (ms since the epoch) when the first viewport frame finished on the GPU:
 * the "interactive viewport" end of the cold-start SLA. Set once per app run.
 */
export function markViewportReady(): void {
  if (viewportReadyEpochMs === null) viewportReadyEpochMs = performance.timeOrigin + performance.now();
}

export function getViewportReadyEpochMs(): number | null {
  return viewportReadyEpochMs;
}

export function getViewportEngine(): ViewportEngine | null {
  return activeEngine;
}

export function requestViewportRemount(): void {
  reloadViewportCb?.();
}

export function setCameraStandardView(view: StandardView): void {
  activeEngine?.setStandardView(view);
}

export function fitCameraToSelectionOrAll(): void {
  const { selectedIds, entities } = useSceneStore.getState();
  const expanded = expandGroupSelection(entities, selectedIds);
  const sel = expanded.filter(
    (id) => entities[id]?.kind === 'pointcloud' || entities[id]?.kind === 'mesh' || entities[id]?.kind === 'polylines'
  );
  activeEngine?.fitToEntities(sel.length > 0 ? sel : undefined);
}

export function toggleCameraProjection(): void {
  if (!activeEngine) return;
  const next = activeEngine.toggleProjection();
  useSceneStore.getState().setProjection(next);
}

const pointsText = (n: number, noun = 'point'): string => `${n.toLocaleString()} ${noun}${n === 1 ? '' : 's'}`;

/** "Inside: 1,204 points, Outside: 880 points". */
const cloudsText = (clouds: ReadonlyArray<{ name: string; pointCount: number }>): string =>
  clouds.map((c) => `${c.name}: ${pointsText(c.pointCount)}`).join(', ');

/** Notification for something that came into the scene; `quiet` in a multi-file open, which sums up. */
const openedNote = (name: string, message: string, quiet: boolean, verb = 'Opened'): LogNote => ({
  title: `${verb} ${name}`,
  message,
  ...(quiet ? { quiet } : {}),
});

/** Says which cloud an operator needs, by what is in the scene now. `purpose` completes "… to …". */
function warnNeedsCloud(purpose: string): void {
  const scene = useSceneStore.getState();
  const hasCloud = Object.values(scene.entities).some((e) => e.kind === 'pointcloud');
  if (hasCloud) scene.log('warn', `Select a visible point cloud in the DB Tree to ${purpose}.`);
  else
    scene.log('warn', `Open a point cloud first to ${purpose}.`, {
      action: { label: 'Open File…', onClick: () => void openFilesAction() },
    });
}

/**
 * BL-076: verifies the rest of a `.cnori` opened with `deferVerify`, then gives its entity the
 * cloud. Until then the entity is view-only, so no operator or export reads unverified data. On a
 * checksum mismatch or a cancel the entity is removed and the error rethrown.
 */
async function finishDeferredCnoriOpen(jid: string, eid: string, res: CnoriOpenResult, quiet: boolean): Promise<void> {
  const octreeId = res.meta.octreeId;
  let fin: CnoriFinishResult;
  try {
    fin = await jobApi(jid, 0.05, 1).finishCnoriOpen(octreeId);
  } catch (err) {
    // No history step: undo must not bring a damaged or cancelled open back, and the sweep
    // releases its octree at once (review F-01).
    useSceneStore.getState().discardEntity(eid);
    throw err;
  }
  const cloud = fin.cloud;
  const labels = cloud.hasLabels ? await window.cnori.getCloudLabels(cloud.id) : [];
  const scene = useSceneStore.getState();
  const jobs = useJobStore.getState();
  const attached = scene.attachVerifiedCloud(eid, octreeId, cloud, labels);
  if (attached) scene.recordEntityAdd(eid);
  if (!attached) {
    // Marked handled, so the job's end does not release it a second time (BL-035 review F-03).
    releaseNativeNow('clouds', cloud.id);
    jobs.finishJob(jid, res.elapsedMs + fin.elapsedMs);
    scene.log('warn', `${res.meta.name}.cnori was removed before its data was verified; its cloud was released`);
    return;
  }
  jobs.finishJob(jid, res.elapsedMs + fin.elapsedMs);
  scene.log(
    'ok',
    `Opened ${res.meta.name}.cnori: ${res.meta.totalPoints.toLocaleString()} pts with ${cloud.scalarFieldNames.length} scalar field(s), shown after ${res.elapsedMs.toFixed(1)} ms, verified in ${fin.elapsedMs.toFixed(1)} ms`,
    openedNote(`${res.meta.name}.cnori`, pointsText(res.meta.totalPoints), quiet)
  );
}

/**
 * BL-143: a file that could not be opened is not offered again under Recent Files. Only the file's
 * own fault counts: not Cancel, a stopped engine, a full disk, too little memory or a file another
 * program has open. Its path is taken out first, since a folder can be called anything.
 */
export async function forgetIfBroken(filePath: string, jobId: string, reason: string): Promise<void> {
  const cancelled = useJobStore.getState().jobs.find((j) => j.id === jobId)?.status === 'cancelled';
  if (cancelled || explainError(reason.replaceAll(filePath, '')).notTheFile) return;
  await window.cnori.forgetRecentFile?.(filePath).catch(() => {});
}

export async function openFilesAction(explicitPaths?: string[]): Promise<void> {
  const paths = explicitPaths ?? (await window.cnori.openFileDialog());
  if (paths.length === 0) return;

  const scene = useSceneStore.getState();
  const jobs = useJobStore.getState();
  const newlyAddedIds: string[] = [];

  // A project replaces the workspace: opened after other files of the same drop, it discarded them.
  const isProject = (p: string): boolean => p.toLowerCase().endsWith(`.${PROJECT_EXT}`);
  const ordered = [...paths.filter(isProject), ...paths.filter((p) => !isProject(p))];

  // 11.8: several files report once at the end, and one click can skip those still waiting.
  const results: OpenResult[] = [];
  const fileCount = ordered.filter((p) => !isProject(p)).length;
  const quiet = fileCount > 1;
  let restCancelled = false;
  let index = 0;

  for (const filePath of ordered) {
    if (isProject(filePath)) {
      await openProjectFromPathAction(filePath); // reports itself (it can also be declined)
      continue;
    }
    index++;
    const fname = filePath.split(/[\\/]/).pop() ?? filePath;
    const record = (outcome: OpenResult['outcome'], reason?: string): void => {
      results.push({ name: fname, outcome, ...(reason ? { reason } : {}) });
    };
    if (restCancelled) {
      record('cancelled');
      continue;
    }
    const opened = (): void => record('opened');
    /** One notification per file: the last scan's entry carries it, with the totals. */
    const scanNote = (i: number, scans: ReadonlyArray<{ pointCount: number }>): LogNote => {
      const total = pointsText(scans.reduce((n, c) => n + c.pointCount, 0));
      return openedNote(fname, scans.length > 1 ? `${scans.length} scans, ${total}` : total, quiet || i < scans.length - 1);
    };
    const jid = jobs.startJob(`Open ${fname}`, 'Reading file...', undefined, {
      kind: 'open',
      ...(quiet
        ? {
            batch: {
              index,
              total: fileCount,
              cancelRest: () => {
                restCancelled = true;
              },
            },
          }
        : {}),
    });
    try {
      const kind = await classifyFile(filePath, (p) => window.cnori.probePly(p));
      if (kind === 'cnori') {
        // BL-076: the octree comes back before the node data is verified, so the first frame
        // reads the root tiles only; the cloud (for operators) follows once all of it checks out.
        const res = await jobApi(jid, 0, 0.05).openCnoriCache(filePath, { deferVerify: true });
        if (res.pendingVerify) {
          // Not undoable yet: the "Add" step is recorded once the data is verified (review F-01).
          const eid = scene.addPointCloudEntity({
            name: res.meta.name,
            cloudId: null,
            octreeMeta: res.meta,
            recordUndo: false,
          });
          newlyAddedIds.push(eid);
          setTimeout(() => activeEngine?.fitToEntities([eid]), 30); // frame it while it verifies
          scene.log('info', `Showing ${res.meta.name}.cnori after ${res.elapsedMs.toFixed(1)} ms; verifying its data`);
          await finishDeferredCnoriOpen(jid, eid, res, quiet);
          opened();
          continue;
        }
        // H-27: a v2 file is a full cloud (every attribute, editable); a v1 file is view-only.
        const cloud = res.cloud;
        const labels = cloud?.hasLabels ? await window.cnori.getCloudLabels(cloud.id) : [];
        const eid = scene.addPointCloudEntity({
          name: res.meta.name,
          cloudId: cloud ? cloud.id : null,
          octreeMeta: res.meta,
          ...(cloud ? { cloudSummary: cloud, labels } : {}),
          recordUndo: true,
        });
        newlyAddedIds.push(eid);
        jobs.finishJob(jid, res.elapsedMs);
        scene.log(
          'ok',
          cloud
            ? `Opened ${res.meta.name}.cnori: ${res.meta.totalPoints.toLocaleString()} pts with ${cloud.scalarFieldNames.length} scalar field(s) in ${res.elapsedMs.toFixed(1)} ms`
            : `Opened ${res.meta.name}.cnori (v1, view-only: re-save to keep it editable): ${res.meta.totalPoints.toLocaleString()} pts (${res.meta.nodeCount} nodes) in ${res.elapsedMs.toFixed(2)} ms`,
          openedNote(`${res.meta.name}.cnori`, `${pointsText(res.meta.totalPoints)}${cloud ? '' : ', view only'}`, quiet)
        );
      } else if (kind === 'mesh') {
        const res = await jobApi(jid).loadMesh(filePath);
        const eid = scene.addMeshEntity({
          name: res.mesh.name,
          meshSummary: res.mesh,
          recordUndo: true,
        });
        newlyAddedIds.push(eid);
        jobs.finishJob(jid, res.elapsedMs);
        scene.log(
          'ok',
          `Loaded mesh ${res.mesh.name}: ${res.mesh.vertexCount.toLocaleString()} verts, ${res.mesh.triangleCount.toLocaleString()} tris (Area=${res.mesh.surfaceArea.toFixed(2)} ${currentUnit()}²) in ${res.elapsedMs.toFixed(1)} ms`,
          openedNote(fname, `${res.mesh.triangleCount.toLocaleString()} triangle${res.mesh.triangleCount === 1 ? '' : 's'}`, quiet)
        );
        if (res.skippedParts > 0) {
          scene.log(
            'warn',
            `${fname}: ${res.skippedParts.toLocaleString()} ${res.skippedParts === 1 ? 'part was' : 'parts were'} left out. Only plain triangles are read, not points, lines, triangle strips or fans.`
          );
        }
      } else if (kind === 'vector') {
        // H-34: shown in 3D as a polyline entity, in the scene's shift when the data is near it
        // (BL-074: the scene origin, so its display offset is zero and its float32 values small).
        const cur = useSceneStore.getState();
        const globalShift = cur.sceneOrigin ?? preferredSceneShift(cur.entities, cur.rootOrder);
        const vec = await jobApi(jid).loadVectorPolylines(filePath, globalShift ? { globalShift } : {});
        const eid = scene.addPolylineEntity({
          name: fname,
          vectorData: {
            sourcePath: filePath,
            crsWkt: vec.crsWkt,
            polylineCount: vec.polylineCount,
            vertexCount: vec.vertexCount,
            globalShift: vec.globalShift,
            layers: vec.layers,
            geometry: { vertices: vec.vertices, lineIndices: vec.lineIndices, localBounds: vec.localBounds },
          },
          recordUndo: true,
        });
        newlyAddedIds.push(eid);
        jobs.finishJob(jid, vec.elapsedMs);
        scene.log(
          'ok',
          `Loaded GIS vector ${fname}: ${vec.polylineCount.toLocaleString()} polylines (${vec.vertexCount.toLocaleString()} vertices, ${vec.layers.length} layer(s)${vec.crsWkt ? ', CRS WKT detected' : ''}) in ${vec.elapsedMs.toFixed(1)} ms`,
          openedNote(fname, `${vec.polylineCount.toLocaleString()} lines`, quiet)
        );
      } else {
        const loadOptions = { autoGlobalShift: true, skipPtxEmptyPoints: true };
        const probe = await window.cnori.probePointFile(filePath, loadOptions);
        if (shouldIngest(probe)) {
          // H-27b3: larger than the RAM budget: stream it into a mapped .cnori in the engine cache.
          const mb = (b: number): string => (b / 1024 ** 2).toFixed(0);
          jobs.updateJob(jid, { stage: 'Streaming into .cnori (larger than the RAM budget)...' });
          scene.log(
            'info',
            `${fname}: about ${mb(probe.estimatedBytes)} MB in RAM, over the ${mb(probe.ramBudgetBytes)} MB budget; streaming it into a mapped .cnori`
          );
          const res = await jobApi(jid).ingestCloudToCache(filePath, loadOptions);
          const preparedScans = await Promise.all(
            res.scans.map(async (sc) => ({
              sc,
              labels: sc.cloud.hasLabels ? await window.cnori.getCloudLabels(sc.cloud.id) : [],
            }))
          );
          if (preparedScans.length > 1) {
            runInUndoGroup(`Open ${fname} (${preparedScans.length} scans)`, () => {
              const groupId = scene.createGroup(fname, []);
              for (const { sc, labels } of preparedScans) {
                const eid = scene.addPointCloudEntity({
                  name: sc.cloud.name,
                  cloudId: sc.cloud.id,
                  octreeMeta: sc.meta,
                  cloudSummary: sc.cloud,
                  labels,
                  parentId: groupId,
                  recordUndo: true,
                });
                newlyAddedIds.push(eid);
              }
              scene.selectEntity(groupId, false);
            });
          } else {
            for (const { sc, labels } of preparedScans) {
              const eid = scene.addPointCloudEntity({
                name: sc.cloud.name,
                cloudId: sc.cloud.id,
                octreeMeta: sc.meta,
                cloudSummary: sc.cloud,
                labels,
                recordUndo: true,
              });
              newlyAddedIds.push(eid);
            }
          }
          for (const [i, { sc }] of preparedScans.entries()) {
            scene.log(
              'ok',
              `Streamed ${sc.cloud.name}: ${sc.cloud.pointCount.toLocaleString()} pts in ${sc.ingest.buckets} bucket(s)` +
                (sc.ingest.overBudget ? ' (one octree cell alone exceeded the RAM budget)' : ''),
              scanNote(i, preparedScans.map((p) => p.sc.cloud))
            );
          }
          jobs.finishJob(jid, res.elapsedMs);
          opened();
          continue;
        }
        const loaded = await jobApi(jid, 0, 0.7).loadCloud(filePath, loadOptions);
        jobs.updateJob(jid, { stage: 'Building Morton Octree...' });
        const builtScans: Array<{
          c: (typeof loaded.clouds)[number];
          oct: Awaited<ReturnType<ReturnType<typeof jobApi>['buildOctree']>>;
          labels: Awaited<ReturnType<typeof window.cnori.getCloudLabels>>;
        }> = [];
        for (const c of loaded.clouds) {
          const [oct, labels] = await Promise.all([
            jobApi(jid, 0.7, 1).buildOctree(c.id),
            c.hasLabels ? window.cnori.getCloudLabels(c.id) : Promise.resolve([]),
          ]);
          builtScans.push({ c, oct, labels });
        }
        if (builtScans.length > 1) {
          runInUndoGroup(`Open ${fname} (${builtScans.length} scans)`, () => {
            const groupId = scene.createGroup(fname, []);
            for (const { c, oct, labels } of builtScans) {
              const eid = scene.addPointCloudEntity({
                name: c.name,
                cloudId: c.id,
                octreeMeta: oct.meta,
                cloudSummary: c,
                labels,
                parentId: groupId,
                recordUndo: true,
              });
              newlyAddedIds.push(eid);
            }
            scene.selectEntity(groupId, false);
          });
        } else {
          for (const { c, oct, labels } of builtScans) {
            const eid = scene.addPointCloudEntity({
              name: c.name,
              cloudId: c.id,
              octreeMeta: oct.meta,
              cloudSummary: c,
              labels,
              recordUndo: true,
            });
            newlyAddedIds.push(eid);
          }
        }
        for (const [i, { c, oct, labels }] of builtScans.entries()) {
          scene.log(
            'ok',
            `Loaded ${c.name}: ${c.pointCount.toLocaleString()} pts (I/O ${loaded.elapsedMs.toFixed(1)} ms + Octree ${oct.elapsedMs.toFixed(1)} ms${c.hasLabels ? `, ${labels.length} labeled targets` : ''})`,
            scanNote(i, builtScans.map((b) => b.c))
          );
        }
        jobs.finishJob(jid);
      }
      opened();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      jobs.failJob(jid, msg);
      const cancelled = useJobStore.getState().jobs.find((j) => j.id === jid)?.status === 'cancelled';
      record(cancelled ? 'cancelled' : 'failed', cancelled ? undefined : explainError(msg).text);
      await forgetIfBroken(filePath, jid, msg);
      scene.log('error', `Failed to open ${fname}: ${msg}`, {
        ...(quiet ? { quiet } : {}),
        action: { label: 'Try Again', onClick: () => void openFilesAction([filePath]) },
        retryOnly: true,
      });
    }
  }
  if (quiet) {
    const { level, title, message } = openSummary(results);
    scene.log(level, message ? `${title}. ${message}` : title, {
      title,
      ...(message ? { message } : {}),
      ...(level === 'warn' ? { action: detailsAction() } : {}),
    });
  }

  if (newlyAddedIds.length > 0) {
    // Allow store->engine sync on next microtask, then frame newly loaded clouds
    setTimeout(() => {
      activeEngine?.fitToEntities(newlyAddedIds);
    }, 30);
  }
}

export async function openRecentFileAction(filePath: string): Promise<void> {
  const store = useSceneStore.getState();
  try {
    const trusted = await window.cnori.openRecentFile(filePath);
    if (!trusted) {
      store.log('warn', `Recent file is no longer available: ${filePath}`, {
        title: 'This file was moved or deleted',
        message: filePath,
        action: { label: 'Open File…', onClick: () => void openFilesAction() },
      });
      return;
    }
    await openFilesAction([trusted]);
  } catch (err) {
    store.log('error', `Failed to open recent file: ${err instanceof Error ? err.message : String(err)}`);
  }
}

export async function generateSyntheticAction(pointCount: number): Promise<void> {
  const scene = useSceneStore.getState();
  const jobs = useJobStore.getState();
  const label = `${(pointCount / 1e6).toFixed(pointCount >= 1e6 ? 0 : 1)}M Synthetic Scene`;
  const jid = jobs.startJob(label, 'Generating points...', undefined, { kind: 'open' });

  try {
    const syn = await jobApi(jid, 0, 0.7).generateSyntheticCloud({
      pointCount,
      includeRgb: true,
      includeIntensity: true,
    });
    jobs.updateJob(jid, { stage: 'Building Morton Octree...' });
    const oct = await jobApi(jid, 0.7, 1).buildOctree(syn.cloud.id);
    const eid = scene.addPointCloudEntity({
      name: syn.cloud.name,
      cloudId: syn.cloud.id,
      octreeMeta: oct.meta,
      cloudSummary: syn.cloud,
      recordUndo: true,
    });
    jobs.finishJob(jid, syn.elapsedMs + oct.elapsedMs);
    scene.log(
      'ok',
      `Generated ${syn.cloud.pointCount.toLocaleString()} pts in ${syn.elapsedMs.toFixed(1)} ms + Octree ${oct.elapsedMs.toFixed(1)} ms (${oct.meta.nodeCount} nodes)`,
      openedNote(syn.cloud.name, pointsText(syn.cloud.pointCount), false, 'Created')
    );
    setTimeout(() => {
      activeEngine?.fitToEntities([eid]);
    }, 30);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Synthetic generation failed: ${msg}`);
  }
}

/** BL-081: binary STL stores absolute float32 positions; a coarser step than this (1 mm) is worth a warning. */
const STL_WARN_STEP = 0.001;

/** The distance between neighbouring float32 values at the largest coordinate of `b`. */
export function float32Step(b: Aabb3): number {
  if (!b.valid) return 0;
  const largest = Math.max(...[b.minX, b.minY, b.minZ, b.maxX, b.maxY, b.maxZ].map(Math.abs));
  return largest > 0 && Number.isFinite(largest) ? 2 ** (Math.floor(Math.log2(largest)) - 23) : 0;
}

/**
 * Says what the files just written do not hold: a scene transform (BL-086: exports write the
 * engine's data, which a gizmo move does not change) and scalar fields the format has no place for
 * (BL-118). Without it the item silently jumps back, or the distances just computed are gone.
 */
export function warnExportLosses(exported: ReadonlyArray<{ ent: SceneEntity; filePath: string }>): void {
  const { log } = useSceneStore.getState();
  const moved = exported.filter(({ ent }) => hasUnbakedTransform(ent)).map(({ ent }) => ent.name);
  if (moved.length > 0) {
    log('warn', `Saved with original coordinates: ${moved.join(', ')}. The scene transform shown in Properties is not written to the file.`);
  }
  for (const { ent, filePath } of exported) {
    const ext = /\.([a-z0-9]+)$/i.exec(filePath)?.[1] ?? '';
    const lost = scalarFieldsNotSaved(ext, ent.cloudSummary?.scalarFieldNames ?? []);
    if (lost.length > 0) {
      log('warn', `${ent.name}: .${ext} does not store ${lost.join(', ')}. LAS, LAZ, E57, PLY, PCD and XYZ keep them.`);
    }
    if (ent.cloudSummary?.hasNormals && !normalsSaved(ext)) {
      log('warn', `${ent.name}: .${ext} does not store normals. PLY, E57 and PCD keep them.`);
    }
    const notKept = /^la[sz]$/i.test(ext) ? (ent.cloudSummary?.lasNotKept ?? []) : [];
    if (notKept.length > 0) {
      const names = { nir: 'near-infrared values', fineColor: 'finer (16-bit) colors', records: 'extra information records' };
      log('warn', `${ent.name}: the original file also has ${notKept.map((k) => names[k]).join(', ')}. This copy does not, so keep the original.`);
    }
    const step = ext.toLowerCase() === 'stl' && ent.meshSummary ? float32Step(ent.meshSummary.globalBounds) : 0;
    if (step > STL_WARN_STEP) {
      log('warn', `${ent.name}: STL rounds these coordinates to steps of up to ${currentUnit() === 'm' ? `${Number((step * 1000).toPrecision(2)).toLocaleString()} mm` : shortLength(step, 2)}. PLY, GLB and OBJ keep the detail.`);
    }
  }
}

/**
 * 11.0a: the main Save (toolbar, File menu, Ctrl+S). Always prioritizes industry-standard formats
 * usable in CloudCompare, QGIS, Blender, etc.:
 *   - 1 cloud (directly selected or sole item in a selected folder) -> LAS/LAZ, E57, PLY, XYZ, PCD
 *   - 1 mesh  (directly selected or sole item in a selected folder) -> OBJ, STL, PLY, GLB
 *   - 2+ items (multi-selection or multi-item folder) -> batch export all items in standard formats
 * Saving a single-file workspace snapshot (`.cnoriproj`) or fast `.cnori` cache is optional under File.
 */
export async function saveSelectedAction(entityId?: string): Promise<void> {
  const scene = useSceneStore.getState();
  // 11.0 review round 2 F-01: the DB Tree menu names the entity it was opened on.
  const ids = entityId ? [entityId] : scene.selectedIds;
  const saveableIds = collectSaveableEntityIds(scene.entities, ids);
  if (saveableIds.length === 0) {
    scene.log(
      'warn',
      'Select a point cloud, mesh, or non-empty folder to save (or use File → Save Project for the whole workspace).'
    );
    return;
  }
  if (saveableIds.length > 1) {
    await batchExportSelectionAction(saveableIds);
    return;
  }
  if (refuseLostItems(saveableIds)) return;
  const sel = scene.entities[saveableIds[0]];
  if (!sel) return;
  if (sel.kind === 'mesh') {
    await exportSelectedMeshAction(sel.id);
    return;
  }
  if (sel.cloudId == null) {
    scene.log('warn', `${sel.name} is still loading; save it once it is ready.`);
    return;
  }
  const ext = defaultCloudExportExt(entitySourceName(sel));
  const outPath = await window.cnori.saveGisDialog(cloudSaveFileName(sel.name, ext), 'cloud');
  if (!outPath) return;
  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Save ${sel.name}`, `Writing ${outPath.split(/[\\/]/).pop()}...`);
  try {
    // 11.0 review F-02: through jobApi, so the native writer gets the job's cancel token and progress.
    const res = await jobApi(jid).saveCloudFile(sel.cloudId, outPath, true);
    jobs.finishJob(jid, res.elapsedMs);
    scene.log('ok', `Saved ${sel.name} to ${outPath} (${res.elapsedMs.toFixed(0)} ms).`, savedNote(outPath));
    warnExportLosses([{ ent: sel, filePath: outPath }]);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Saving ${sel.name} failed: ${msg}`);
  }
}

export async function saveSelectedCnoriAction(entityId?: string): Promise<void> {
  const scene = useSceneStore.getState();
  const sel = (entityId ? [entityId] : scene.selectedIds)
    .map((id) => scene.entities[id])
    .find((e) => e?.kind === 'pointcloud' && e.octreeMeta);
  if (!sel || !sel.octreeMeta) {
    scene.log('warn', 'Select a point cloud first to save a .cnori cache.');
    return;
  }
  if (refuseLostItems([sel.id])) return;

  const outPath = await window.cnori.saveCnoriDialog(sel.name);
  if (!outPath) return;

  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Save ${sel.name}.cnori`, 'Writing binary cache...');
  try {
    const res = await jobApi(jid).saveCnoriCache(sel.octreeMeta.octreeId, outPath, sel.cloudId ?? undefined);
    jobs.finishJob(jid, res.elapsedMs);
    scene.log(
      'ok',
      `Saved ${sel.name}.cnori (${(res.fileBytes / (1024 * 1024)).toFixed(1)} MB, every attribute) in ${res.elapsedMs.toFixed(1)} ms`,
      savedNote(outPath)
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Save .cnori failed: ${msg}`);
  }
}

export async function cloneSelectedCloudAction(): Promise<void> {
  const scene = useSceneStore.getState();
  const sel = scene.selectedIds
    .map((id) => scene.entities[id])
    .find((e) => e?.kind === 'pointcloud' && e.cloudId !== null);
  if (!sel || sel.cloudId === null) {
    warnNeedsCloud('duplicate it');
    return;
  }

  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Clone ${sel.name}`, 'Copying points...');
  try {
    const cloned = await jobApi(jid, 0, 0.7).cloneCloud(sel.cloudId, `${sel.name} (Clone)`);
    const oct = await jobApi(jid, 0.7, 1).buildOctree(cloned.id);
    scene.addPointCloudEntity({
      name: cloned.name,
      cloudId: cloned.id,
      octreeMeta: oct.meta,
      cloudSummary: cloned,
      transform: sel.transform,
      parentId: sel.parentId,
      recordUndo: true,
    });
    jobs.finishJob(jid);
    scene.log('ok', `Cloned ${sel.name} -> ${cloned.name}`, { title: `Duplicated ${sel.name}`, action: undoStepAction() });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Clone failed: ${msg}`);
  }
}

export async function mergeSelectedCloudsAction(): Promise<void> {
  const scene = useSceneStore.getState();
  const clouds = scene.selectedIds
    .map((id) => scene.entities[id])
    .filter((e) => e?.kind === 'pointcloud' && e.cloudId !== null);
  if (clouds.length < 2) {
    scene.log('warn', 'Select two or more point clouds in the DB Tree (Ctrl+click) to merge them.');
    return;
  }

  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Merge ${clouds.length} clouds`, 'Merging points...');
  try {
    const ids = clouds.map((c) => c.cloudId!);
    const merged = await jobApi(jid, 0, 0.7).mergeClouds(ids, `Merged (${clouds.length} clouds)`, clouds.map(shownTransform));
    jobs.updateJob(jid, { stage: 'Building Morton Octree...' });
    const oct = await jobApi(jid, 0.7, 1).buildOctree(merged.id);
    scene.addPointCloudEntity({
      name: merged.name,
      cloudId: merged.id,
      octreeMeta: oct.meta,
      cloudSummary: merged,
      recordUndo: true,
    });
    jobs.finishJob(jid);
    scene.log(
      'ok',
      `Merged ${clouds.length} clouds -> ${merged.pointCount.toLocaleString()} pts (${oct.meta.nodeCount} nodes)`,
      { title: `Merged ${clouds.length} clouds`, message: pointsText(merged.pointCount), action: undoStepAction() }
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Merge failed: ${msg}`);
  }
}

export async function filterEntityByScalarAction(
  entityId: string,
  fieldName: string,
  minVal: number,
  maxVal: number,
  splitOutside: boolean
): Promise<void> {
  const scene = useSceneStore.getState();
  const ent = scene.entities[entityId];
  if (!ent || ent.cloudId === null) {
    scene.log('warn', 'This cloud is view-only or still loading, so it cannot be filtered yet.');
    return;
  }
  // 10.12 P1-2: operators never run on a hidden cloud (same rule as resolveActiveCloudTarget).
  if (!isEntityEffectivelyVisible(scene.entities, entityId)) {
    scene.log('warn', `"${ent.name}" is hidden. Show it in the DB Tree before running operators.`);
    return;
  }

  const jobs = useJobStore.getState();
  const off = fieldName === 'Z' ? (entityGlobalShift(ent)?.[2] ?? 0) : 0;
  const jid = jobs.startJob(
    `${splitOutside ? 'Split' : 'Extract'} ${ent.name} [${(minVal + off).toFixed(3)}, ${(maxVal + off).toFixed(3)}]`,
    'Filtering points...'
  );
  try {
    const res = await jobApi(jid, 0, 0.7).filterCloudByScalar(
      ent.cloudId,
      fieldName,
      minVal,
      maxVal,
      splitOutside
    );
    jobs.updateJob(jid, { stage: 'Indexing filtered clouds...' });
    const built: Array<{ c: CloudSummary; oct: OctreeMeta }> = [];
    for (const c of res.clouds) {
      const oct = await jobApi(jid, 0.7, 1).buildOctree(c.id);
      built.push({ c, oct: oct.meta });
    }
    runInUndoGroup('Filter by scalar', () => {
      const s = useSceneStore.getState();
      for (const { c, oct } of built) {
        s.addPointCloudEntity({
          name: c.name,
          cloudId: c.id,
          octreeMeta: oct,
          cloudSummary: c,
          transform: ent.transform,
          parentId: ent.parentId,
          recordUndo: true,
        });
      }
      // Hide source cloud automatically (just like CloudCompare!) — fully undoable via Ctrl+Z
      if (s.entities[ent.id]?.visible) s.toggleVisibility(ent.id);
    });

    jobs.finishJob(jid, res.elapsedMs);
    scene.log(
      'ok',
      `${splitOutside ? 'Split' : 'Extracted'} ${ent.name} on ${fieldName} -> ${res.clouds
        .map((c) => `${c.name} (${c.pointCount.toLocaleString()} pts)`)
        .join(' & ')} in ${res.elapsedMs.toFixed(1)} ms`,
      { title: `${splitOutside ? 'Split' : 'Extracted'} ${ent.name} by ${fieldName}`, message: cloudsText(res.clouds), action: undoStepAction() }
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Scalar filter failed: ${msg}`);
  }
}

// -----------------------------------------------------------------------------
// Phase 4 Interactive Tool Actions: Pick, Elevation Profile, Clip, Repeat-Slice,
// SIMD Segmentation (Polygon/Lasso/Rect/Brush), and High-Res Snapshot Export
// -----------------------------------------------------------------------------

export interface PickPointOptions {
  /**
   * 10.12 P2-8: store the hit as the Pick tool's result (`lastPickHit`, shown in the Pick panel and
   * marked in the viewport). Default true; the double-click pivot and the brush pass false so they
   * no longer overwrite what the user picked.
   */
  recordPick?: boolean;
  /** Skip the "no point within pick cone" console line (continuous brush moves). */
  quiet?: boolean;
}

export async function pickPointAtCssPixelAction(
  cssX: number,
  cssY: number,
  options: PickPointOptions = {}
): Promise<{
  worldXyz: Vec3;
  globalXyz: Vec3;
  localXyz: Vec3;
  entityId: string;
  entityName: string;
  rgb: [number, number, number];
  hasRgb: boolean;
  scalar: number;
} | null> {
  const engine = activeEngine;
  if (!engine) return null;

  const scene = useSceneStore.getState();
  const tool = useToolStore.getState();
  const { width, height } = engine.getCanvasCssSize();
  const ray = screenToWorldRay(engine.camera, cssX, cssY, width, height, 10);

  // GPU depth-buffer assist (WebGPU) disambiguates foreground surfaces cleanly
  const hintDepthT = await engine.sampleDepthHintT(cssX, cssY);
  const clipBoxParam = tool.clipBoxEnabled ? computeClipBoxParams(tool.clipBox) : undefined;

  const visibleClouds = Object.values(scene.entities).filter(
    (e) => e.kind === 'pointcloud' && e.octreeMeta && isEntityEffectivelyVisible(scene.entities, e.id)
  );
  if (visibleClouds.length === 0) return null;

  let bestHit: (Awaited<ReturnType<typeof window.cnori.pickPointOctree>> & {
    entityId: string;
    entityName: string;
  }) | null = null;

  for (const ent of visibleClouds) {
    const res = await window.cnori.pickPointOctree(ent.octreeMeta!.octreeId, ent.cloudId, {
      rayOrigin: ray.origin,
      rayDir: ray.dir,
      coneTanHalfAngle: ray.coneTanHalfAngle,
      orthoRadius: ray.orthoRadius,
      minT: 0,
      maxT: 1e30,
      hintDepthT: hintDepthT ?? undefined,
      // BL-074: the ray is in the scene frame; global = world + the scene origin.
      modelMatrix: displayTransformOf(ent, scene.sceneOrigin),
      worldOrigin: scene.sceneOrigin ?? undefined,
      clipBox: clipBoxParam,
    });
    if (res.hit) {
      if (!bestHit || res.rayT < bestHit.rayT) {
        bestHit = { ...res, entityId: ent.id, entityName: ent.name };
      }
    }
  }

  if (!bestHit) {
    if (!options.quiet) scene.log('info', 'Ray pick: no point within pick cone.');
    return null;
  }

  if (options.recordPick !== false) tool.setLastPickHit(bestHit);
  return {
    worldXyz: bestHit.worldXyz,
    globalXyz: bestHit.globalXyz,
    localXyz: bestHit.localXyz,
    entityId: bestHit.entityId,
    entityName: bestHit.entityName,
    rgb: bestHit.rgb,
    hasRgb: bestHit.hasRgb,
    scalar: bestHit.scalar,
  };
}

export async function computeElevationProfileAction(): Promise<void> {
  const scene = useSceneStore.getState();
  const tool = useToolStore.getState();
  if (tool.measurePoints.length < 2) {
    scene.log('warn', 'Pick at least 2 polyline points to sample an elevation profile.');
    return;
  }
  const targetEnt =
    scene.entities[tool.measurePoints[0].entityId] ??
    Object.values(scene.entities).find((e) => e.kind === 'pointcloud' && e.octreeMeta);
  if (!targetEnt || !targetEnt.octreeMeta) return;

  const polyWorld = tool.measurePoints.map((p) => p.worldXyz);
  if (tool.polylineClosed && polyWorld.length >= 3) {
    polyWorld.push(polyWorld[0]);
  }
  try {
    const prof = await window.cnori.sampleElevationProfile(
      targetEnt.octreeMeta.octreeId,
      polyWorld,
      tool.corridorWidth,
      128,
      displayTransformOf(targetEnt, scene.sceneOrigin),
      scene.sceneOrigin ?? undefined
    );
    tool.setElevationProfile(prof);
    scene.log(
      'ok',
      `Sampled 2D Elevation Profile: ${prof.totalSamples.toLocaleString()} pts along ${prof.totalLength.toFixed(2)} ${currentUnit()} in ${prof.elapsedMs.toFixed(2)} ms`,
      { quiet: true } // the chart shows it, and every new vertex samples again
    );
  } catch (err) {
    scene.log('error', `Elevation profile failed: ${err instanceof Error ? err.message : String(err)}`);
  }
}

export async function exportElevationProfileAction(format: 'csv' | 'svg'): Promise<void> {
  const scene = useSceneStore.getState();
  const prof = useToolStore.getState().elevationProfile;
  if (!prof || !prof.ok) {
    scene.log('warn', 'Draw a profile line first, then export it.');
    return;
  }
  const content =
    format === 'csv' ? generateElevationProfileCsv(prof) : generateElevationProfileSvg(prof);
  const saved = await window.cnori.saveTextFile('elevation_profile', format, content);
  if (saved) {
    scene.log('ok', `Exported 2D Elevation Profile (${format.toUpperCase()}) -> ${saved}`, savedNote(saved));
  }
}

export async function exportAnnotationsCsvAction(): Promise<void> {
  const scene = useSceneStore.getState();
  const anns = useToolStore.getState().annotations;
  if (anns.length === 0) {
    scene.log('warn', 'There are no picked points to export. Pick some with the Pick tool first.');
    return;
  }
  const csv = generateAnnotationsCsv(
    anns.map((a) => ({
      label: a.label,
      localXyz: a.localXyz,
      globalXyz: a.globalXyz,
      scalar: a.scalar,
    }))
  );
  const saved = await window.cnori.saveTextFile('picked_points', 'csv', csv);
  if (saved) {
    scene.log('ok', `Exported ${anns.length} picked point(s) -> ${saved}`, savedNote(saved));
  }
}

export function fitClipBoxToSelectionAction(): void {
  const scene = useSceneStore.getState();
  const tool = useToolStore.getState();

  const selClouds = scene.selectedIds
    .map((id) => scene.entities[id])
    .filter((e) => e?.kind === 'pointcloud' && e.octreeMeta);
  const candidates =
    selClouds.length > 0
      ? selClouds
      : Object.values(scene.entities).filter(
          (e) => e.kind === 'pointcloud' && e.octreeMeta && isEntityEffectivelyVisible(scene.entities, e.id)
        );
  if (candidates.length === 0) {
    scene.log('warn', 'Load a point cloud first to fit the 3D clipping box.');
    return;
  }

  const union: Aabb3 = {
    minX: Infinity, minY: Infinity, minZ: Infinity,
    maxX: -Infinity, maxY: -Infinity, maxZ: -Infinity,
    valid: false,
  };
  for (const ent of candidates) {
    const b = ent.octreeMeta!.localBounds;
    if (!b.valid) continue;
    const m = displayTransformOf(ent, scene.sceneOrigin);
    for (const x of [b.minX, b.maxX]) {
      for (const y of [b.minY, b.maxY]) {
        for (const z of [b.minZ, b.maxZ]) {
          const wx = m[0] * x + m[1] * y + m[2] * z + m[3];
          const wy = m[4] * x + m[5] * y + m[6] * z + m[7];
          const wz = m[8] * x + m[9] * y + m[10] * z + m[11];
          if (wx < union.minX) union.minX = wx;
          if (wy < union.minY) union.minY = wy;
          if (wz < union.minZ) union.minZ = wz;
          if (wx > union.maxX) union.maxX = wx;
          if (wy > union.maxY) union.maxY = wy;
          if (wz > union.maxZ) union.maxZ = wz;
          union.valid = true;
        }
      }
    }
  }
  if (!union.valid) return;
  const box = createBoxFromBounds(union);
  // Start slightly inset so user immediately sees clipping box handles nicely
  tool.updateClipBox(box);
  tool.setClipBoxEnabled(true);
  scene.log('info', 'Fitted 3D Clipping Box to selection bounds.');
}

export async function extractClipBoxAction(splitOutside: boolean): Promise<void> {
  const scene = useSceneStore.getState();
  const tool = useToolStore.getState();
  const sel = scene.selectedIds
    .map((id) => scene.entities[id])
    .find((e) => e?.kind === 'pointcloud' && e.cloudId !== null) ??
    Object.values(scene.entities).find((e) => e.kind === 'pointcloud' && e.cloudId !== null && isEntityEffectivelyVisible(scene.entities, e.id));

  if (!sel || sel.cloudId === null) {
    warnNeedsCloud('clip it');
    return;
  }

  const jobs = useJobStore.getState();
  const jid = jobs.startJob(
    `${splitOutside ? 'Split' : 'Clip'} ${sel.name}`,
    'Clipping points...'
  );
  try {
    const clipParams = computeClipBoxParams(tool.clipBox);
    const res = await jobApi(jid, 0, 0.7).clipCloudByBox(
      sel.cloudId,
      clipParams,
      displayTransformOf(sel, scene.sceneOrigin),
      splitOutside
    );
    jobs.updateJob(jid, { stage: 'Indexing clipped cloud(s)...' });
    const built: Array<{ c: CloudSummary; oct: OctreeMeta }> = [];
    for (const c of res.clouds) {
      const oct = await jobApi(jid, 0.7, 1).buildOctree(c.id);
      built.push({ c, oct: oct.meta });
    }
    runInUndoGroup('Clip box', () => {
      const s = useSceneStore.getState();
      for (const { c, oct } of built) {
        s.addPointCloudEntity({
          name: c.name,
          cloudId: c.id,
          octreeMeta: oct,
          cloudSummary: c,
          transform: sel.transform,
          parentId: sel.parentId,
          recordUndo: true,
        });
      }
      if (s.entities[sel.id]?.visible) s.toggleVisibility(sel.id);
    });
    tool.setClipBoxEnabled(false);
    jobs.finishJob(jid, res.elapsedMs);
    scene.log(
      'ok',
      `Clip Box extracted ${res.clouds.map((c) => `${c.name} (${c.pointCount.toLocaleString()} pts)`).join(' & ')} in ${res.elapsedMs.toFixed(1)} ms`,
      { title: `${splitOutside ? 'Split' : 'Clipped'} ${sel.name}`, message: cloudsText(res.clouds), action: undoStepAction() }
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Clip Box extraction failed: ${msg}`);
  }
}

export async function repeatSliceAction(): Promise<void> {
  const scene = useSceneStore.getState();
  const tool = useToolStore.getState();
  const sel = scene.selectedIds
    .map((id) => scene.entities[id])
    .find((e) => e?.kind === 'pointcloud' && e.cloudId !== null) ??
    Object.values(scene.entities).find((e) => e.kind === 'pointcloud' && e.cloudId !== null && isEntityEffectivelyVisible(scene.entities, e.id));

  if (!sel || sel.cloudId === null) {
    warnNeedsCloud('slice it');
    return;
  }

  const cfg = tool.repeatSlice;
  const axis: Vec3 =
    cfg.axisPreset === 'x' ? [1, 0, 0] : cfg.axisPreset === 'y' ? [0, 1, 0] : cfg.axisPreset === 'z' ? [0, 0, 1] : cfg.customAxis;
  const halfExtentAlong =
    cfg.axisPreset === 'x'
      ? tool.clipBox.halfExtents[0]
      : cfg.axisPreset === 'y'
        ? tool.clipBox.halfExtents[1]
        : tool.clipBox.halfExtents[2];

  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Repeat-Slice ${sel.name}`, 'Extracting cross-sections...');
  try {
    const res = await jobApi(jid, 0, 0.7).repeatSliceCloud(
      sel.cloudId,
      {
        origin: tool.clipBox.center,
        axis,
        startOffset: -halfExtentAlong,
        endOffset: halfExtentAlong,
        step: cfg.step,
        thickness: cfg.thickness,
        extractContours: cfg.extractContours,
        clipBox: tool.clipBoxEnabled ? computeClipBoxParams(tool.clipBox) : undefined,
      },
      displayTransformOf(sel, scene.sceneOrigin)
    );

    const createdIds: string[] = [];
    for (const c of res.clouds) {
      const oct = await jobApi(jid, 0.7, 1).buildOctree(c.id);
      const eid = scene.addPointCloudEntity({
        name: c.name,
        cloudId: c.id,
        octreeMeta: oct.meta,
        cloudSummary: c,
        transform: sel.transform,
        recordUndo: false,
      });
      createdIds.push(eid);
    }
    if (createdIds.length > 0) {
      scene.createGroup(`${sel.name} Slices (${createdIds.length})`, createdIds);
    }
    tool.setSliceContours(res.contours);
    jobs.finishJob(jid, res.elapsedMs);
    scene.log(
      'ok',
      `Repeat-Slice created ${res.clouds.length} cross-section cloud(s) & ${res.contours.length} contour(s) in ${res.elapsedMs.toFixed(1)} ms`,
      {
        title: `Created ${res.clouds.length} slice${res.clouds.length === 1 ? '' : 's'}`,
        ...(createdIds.length > 0 ? { action: undoStepAction() } : { message: 'The cloud has no points in the chosen slices.' }),
      }
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Repeat-Slice failed: ${msg}`);
  }
}

export async function executeSegmentationAction(mode: SegmentModeStr): Promise<void> {
  const engine = activeEngine;
  const scene = useSceneStore.getState();
  const tool = useToolStore.getState();
  if (!engine) return;

  const sel = scene.selectedIds
    .map((id) => scene.entities[id])
    .find((e) => e?.kind === 'pointcloud' && e.cloudId !== null) ??
    Object.values(scene.entities).find((e) => e.kind === 'pointcloud' && e.cloudId !== null && isEntityEffectivelyVisible(scene.entities, e.id));

  if (!sel || sel.cloudId === null) {
    warnNeedsCloud('segment it');
    return;
  }

  const isBrush = tool.activeTool === 'segment-brush';
  if (!isBrush && tool.segPolyNdc.length < 3) {
    scene.log('warn', 'Draw an outline around the points first (at least 3 corners).');
    return;
  }
  if (isBrush && tool.brushStrokes.length === 0) {
    scene.log('warn', 'Paint over the points with the brush first.');
    return;
  }

  const jobs = useJobStore.getState();
  const jid = jobs.startJob(
    `Segment (${mode.toUpperCase()}) ${sel.name}`,
    'Sorting points in and out of the outline...'
  );
  try {
    const clipBox = tool.clipBoxEnabled ? computeClipBoxParams(tool.clipBox) : undefined;
    let res;
    if (isBrush) {
      res = await jobApi(jid, 0, 0.7).segmentCloudBrush(sel.cloudId, {
        strokes: tool.brushStrokes,
        modelMatrix: displayTransformOf(sel, scene.sceneOrigin),
        mode,
        clipBox,
      });
    } else {
      const { width, height } = engine.getCanvasCssSize();
      const depthZ01 = engine.isDepthZeroToOne();
      // BL-145: from where the outline was drawn, not from where the view is now.
      const vp = Array.from(outlineViewProjection(tool.segView ?? outlineViewOf(engine.camera, width, height), depthZ01));
      res = await jobApi(jid, 0, 0.7).segmentCloudPolygon(sel.cloudId, {
        vpColMajor: vp,
        modelMatrix: displayTransformOf(sel, scene.sceneOrigin),
        polyNdcX: tool.segPolyNdc.map((p) => p.x),
        polyNdcY: tool.segPolyNdc.map((p) => p.y),
        depthZeroToOne: depthZ01,
        mode,
        clipBox,
      });
    }

    jobs.updateJob(jid, { stage: 'Building segmented octree(s)...' });
    const built: Array<{ c: CloudSummary; oct: OctreeMeta }> = [];
    for (const c of res.clouds) {
      const oct = await jobApi(jid, 0.7, 1).buildOctree(c.id);
      built.push({ c, oct: oct.meta });
    }
    runInUndoGroup('Segment', () => {
      const s = useSceneStore.getState();
      for (const { c, oct } of built) {
        s.addPointCloudEntity({
          name: c.name,
          cloudId: c.id,
          octreeMeta: oct,
          cloudSummary: c,
          transform: sel.transform,
          parentId: sel.parentId,
          recordUndo: true,
        });
      }
      if (s.entities[sel.id]?.visible && built.length > 0) {
        s.toggleVisibility(sel.id);
      }
    });
    tool.clearSegSelection();
    jobs.finishJob(jid, res.elapsedMs);
    scene.log(
      'ok',
      `SIMD Segmentation (${mode.toUpperCase()}): ${res.selectedCount.toLocaleString()} / ${res.totalCount.toLocaleString()} pts selected (${(res.bitmaskBytes / 1024).toFixed(1)} KB undo mask) in ${res.elapsedMs.toFixed(1)} ms`,
      built.length > 0
        ? { title: `Segmented ${sel.name}`, message: cloudsText(res.clouds), action: undoStepAction() }
        : { title: 'No points were selected', message: 'Draw around the points you want, then try again.' }
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Segmentation failed: ${msg}`);
  }
}

/**
 * The colour bar of the selected cloud, as next to the 3D view: null when no selected cloud on
 * screen is coloured by a ramp (a cloud in its own colours has no scale to show).
 */
export function shownColorBar(): ColorBarMeta | null {
  const { entities, selectedIds } = useSceneStore.getState();
  const e = selectedIds
    .map((id) => entities[id])
    .find((x) => x?.kind === 'pointcloud' && x.octreeMeta && isEntityEffectivelyVisible(entities, x.id));
  if (!e?.octreeMeta) return null;
  if (rampField(e.display.colorMode, e.octreeMeta) === null) return null;
  const range = colorBarRange(e);
  return {
    ramp: e.display.colorRamp,
    minVal: range.min,
    maxVal: range.max,
    title: scalarHudTitle(e),
  };
}

export async function captureAndSaveScreenshotAction(): Promise<void> {
  const engine = activeEngine;
  const scene = useSceneStore.getState();
  const cfg = useToolStore.getState().screenshotConfig;
  if (!engine) return;

  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Render ${cfg.scale}x PNG Snapshot`, 'Rasterizing high-res frame...');
  try {
    const snap = await engine.captureHighResSnapshot({
      scale: cfg.scale,
      transparentBg: cfg.transparentBg,
      showScaleBar: cfg.showScaleBar,
      showTriad: cfg.showTriad,
      showColorBar: cfg.showColorBar,
      colorBarMeta: shownColorBar(),
    });
    const savedPath = await window.cnori.savePngFile(
      `comparanori_${snap.width}x${snap.height}.png`,
      snap.pngBytes
    );
    jobs.finishJob(jid);
    if (savedPath) {
      scene.log(
        'ok',
        `Saved ${snap.width}x${snap.height} (${cfg.scale}x${cfg.transparentBg ? ', transparent' : ''}) render -> ${savedPath}`,
        savedNote(savedPath)
      );
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `High-res render export failed: ${msg}`);
  }
}

// -----------------------------------------------------------------------------
// Phase 5 Processing Actions: Subsampling, Filtering, Normals, Geometric Features,
// Connected Components, Smooth Surface Region Growing, SF Calculator & Cloud DNA
// -----------------------------------------------------------------------------

/** The cloud an operator runs on; without one it says what is missing (once) and returns null. */
function getActiveInMemoryCloud(purpose: string) {
  const scene = useSceneStore.getState();
  const target = resolveActiveCloudTarget(scene.entities, scene.selectedIds);
  if (!target.canRun || !target.entity || target.entity.cloudId === null) {
    if (target.status === 'hidden' || target.status === 'verifying') {
      scene.log('warn', target.reason ?? 'Selected point cloud is unavailable.');
    } else {
      warnNeedsCloud(purpose);
    }
    return null;
  }
  return target.entity;
}

export async function analyzeCloudDnaAction(): Promise<CloudDnaReport | null> {
  const scene = useSceneStore.getState();
  const sel = getActiveInMemoryCloud('profile it');
  if (!sel || sel.cloudId === null) return null;
  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Cloud DNA: ${sel.name}`, 'Profiling spacing, roughness & bimodality...');
  try {
    const dna = await jobApi(jid).computeCloudDna(sel.cloudId);
    jobs.finishJob(jid, dna.elapsedMs);
    scene.log(
      'ok',
      `Cloud DNA (${sel.name}): p50=${shortLength(dna.spacingP50)}, density=${shortNumber(dna.surfaceDensity)} pts/${currentUnit()}², rough=${shortLength(dna.medianRoughness)} (${dna.elapsedMs.toFixed(1)} ms)`,
      { title: `Cloud DNA of ${sel.name} is ready` }
    );
    return dna;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Cloud DNA failed: ${msg}`);
    return null;
  }
}

export async function subsampleSelectedAction(params: SubsampleParams): Promise<void> {
  const scene = useSceneStore.getState();
  const target = resolveActiveCloudTarget(scene.entities, scene.selectedIds, {
    allowOctreeOnly: params.mode === 'octree',
  });
  if (!target.canRun || !target.entity) {
    scene.log('warn', target.reason ?? 'Select a visible point cloud to subsample.');
    return;
  }
  const sel = target.entity;
  if (params.mode === 'octree' && !sel.octreeMeta) {
    scene.log('warn', 'This cloud is still loading; try again once it is ready.');
    return;
  }
  if (params.mode !== 'octree' && sel.cloudId === null) {
    scene.log('warn', 'This cloud is view-only or still loading. Use the Octree mode, or wait until it is ready.');
    return;
  }

  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Subsample (${params.mode}) ${sel.name}`, 'Thinning out points...');
  try {
    const res = await jobApi(jid, 0, 0.7).subsampleCloud(sel.cloudId, {
      ...params,
      octreeId: sel.octreeMeta?.octreeId,
    });
    const oct = await jobApi(jid, 0.7, 1).buildOctree(res.cloud.id);
    runInUndoGroup('Subsample', () => {
      const s = useSceneStore.getState();
      s.addPointCloudEntity({
        name: res.cloud.name,
        cloudId: res.cloud.id,
        octreeMeta: oct.meta,
        cloudSummary: res.cloud,
        transform: sel.transform,
        parentId: sel.parentId,
        recordUndo: true,
      });
      if (s.entities[sel.id]?.visible) s.toggleVisibility(sel.id);
    });
    jobs.finishJob(jid, res.elapsedMs);
    scene.log(
      'ok',
      `Subsampled (${params.mode}) ${sel.name} -> ${res.cloud.pointCount.toLocaleString()} pts in ${res.elapsedMs.toFixed(1)} ms`,
      {
        title: `Subsampled ${sel.name}`,
        message: `Kept ${pointsText(res.cloud.pointCount)}${sel.cloudSummary ? ` of ${sel.cloudSummary.pointCount.toLocaleString()}` : ''}. The original is hidden.`,
        action: undoStepAction(),
      }
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Subsampling failed: ${msg}`);
  }
}

export async function filterOutliersSelectedAction(params: OutlierFilterParams): Promise<void> {
  const scene = useSceneStore.getState();
  const sel = getActiveInMemoryCloud('filter it');
  if (!sel || sel.cloudId === null) return;
  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Filter (${params.method.toUpperCase()}) ${sel.name}`, 'Looking for outliers...');
  try {
    const res = await jobApi(jid, 0, 0.7).filterOutliers(sel.cloudId, params);
    jobs.updateJob(jid, { stage: 'Indexing cleaned cloud...' });
    const built: Array<{ c: CloudSummary; oct: OctreeMeta }> = [];
    for (const c of res.clouds) {
      const oct = await jobApi(jid, 0.7, 1).buildOctree(c.id);
      built.push({ c, oct: oct.meta });
    }
    runInUndoGroup('Outlier filter', () => {
      const s = useSceneStore.getState();
      for (const { c, oct } of built) {
        s.addPointCloudEntity({
          name: c.name,
          cloudId: c.id,
          octreeMeta: oct,
          cloudSummary: c,
          transform: sel.transform,
          parentId: sel.parentId,
          recordUndo: true,
        });
      }
      if (s.entities[sel.id]?.visible && built.length > 0) s.toggleVisibility(sel.id);
    });
    jobs.finishJob(jid, res.elapsedMs);
    scene.log(
      'ok',
      `${params.method.toUpperCase()} removed ${res.removedCount.toLocaleString()} outlier(s) (thresh=${res.thresholdUsed.toFixed(4)}) in ${res.elapsedMs.toFixed(1)} ms`,
      res.removedCount > 0
        ? { title: `Removed ${pointsText(res.removedCount, 'outlier')}`, message: 'The original is hidden.', action: undoStepAction() }
        : { title: 'No outliers found', message: 'Every point passed the filter.', action: undoStepAction() }
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Outlier filter failed: ${msg}`);
  }
}

export async function estimateNormalsSelectedAction(params: NormalEstimationParams): Promise<void> {
  const scene = useSceneStore.getState();
  const sel = getActiveInMemoryCloud('compute normals');
  if (!sel || sel.cloudId === null) return;
  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Normals (${params.model}) ${sel.name}`, 'Estimating surface directions...');
  try {
    const res = await jobApi(jid, 0, 0.7).estimateNormals(sel.cloudId, params);
    const oct = params.convertToDipHsv
      ? await rebuildAfterEdit(sel, keptScalarField(sel, res.cloud), jobApi(jid, 0.7, 1))
      : undefined;
    const recorded = commitCloudEdit(sel.id, `Normals (${params.model}) ${sel.name}`, { cloudSummary: res.cloud, octreeMeta: oct });
    jobs.finishJob(jid, res.elapsedMs);
    scene.log(
      'ok',
      `Estimated & oriented ${res.orientedCount.toLocaleString()} normals (${params.model}/${params.orient ?? 'mst'}${params.convertToDipHsv ? ' + Dip/HSV' : ''}) in ${res.elapsedMs.toFixed(1)} ms`,
      { title: `Normals ready for ${sel.name}`, message: pointsText(res.orientedCount), ...(recorded ? { action: undoStepAction() } : {}) }
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Normal estimation failed: ${msg}`);
  }
}

export async function computeGeomFeaturesSelectedAction(
  radius: number,
  featureMask: number
): Promise<void> {
  const scene = useSceneStore.getState();
  const sel = getActiveInMemoryCloud('compute its features');
  if (!sel || sel.cloudId === null) return;
  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Geometric Features (r=${radius}${currentUnit()})`, 'Measuring local shape...');
  try {
    const res = await jobApi(jid, 0, 0.8).computeGeometricFeatures(sel.cloudId, radius, featureMask);
    await commitFieldEdit(jid, sel, `Geometric features (r=${radius} ${currentUnit()}) ${sel.name}`, res.cloud, res.createdFields);
    jobs.finishJob(jid, res.elapsedMs);
    // 11.0 review U-01: show the first new feature, as CloudCompare does.
    if (res.createdFields[0]) await showScalarFieldAction(sel.id, res.createdFields[0]);
    scene.log(
      'ok',
      `Computed ${res.createdFields.length} geometric feature(s) [${res.createdFields.slice(0, 4).join(', ')}${res.createdFields.length > 4 ? '...' : ''}] in ${res.elapsedMs.toFixed(1)} ms`,
      { title: `${res.createdFields.length} geometric feature${res.createdFields.length === 1 ? '' : 's'} ready`, message: res.createdFields.join(', ') }
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Geometric features failed: ${msg}`);
  }
}

export async function extractComponentsSelectedAction(
  params: ConnectedComponentsParams
): Promise<void> {
  const scene = useSceneStore.getState();
  const sel = getActiveInMemoryCloud('split it into components');
  if (!sel || sel.cloudId === null) return;
  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Connected Components (${sel.name})`, 'Grouping connected points...');
  try {
    const res = await jobApi(jid, 0, 0.7).extractConnectedComponents(sel.cloudId, params);
    if (params.splitClouds && res.splitClouds.length > 0) {
      const built: Array<{ c: CloudSummary; oct: OctreeMeta }> = [];
      for (const c of res.splitClouds) {
        const oct = await jobApi(jid, 0.7, 1).buildOctree(c.id);
        built.push({ c, oct: oct.meta });
      }
      runInUndoGroup('Connected components', () => {
        const s = useSceneStore.getState();
        const ids: string[] = [];
        for (const { c, oct } of built) {
          ids.push(
            s.addPointCloudEntity({
              name: c.name,
              cloudId: c.id,
              octreeMeta: oct,
              cloudSummary: c,
              transform: sel.transform,
              recordUndo: false,
            })
          );
        }
        s.createGroup(`${sel.name} Components (${ids.length})`, ids);
        if (s.entities[sel.id]?.visible) s.toggleVisibility(sel.id);
      });
    } else if (res.labeledCloud) {
      const oct = await jobApi(jid, 0.7, 1).buildOctree(res.labeledCloud.id);
      runInUndoGroup('Connected components', () => {
        const s = useSceneStore.getState();
        s.addPointCloudEntity({
          name: res.labeledCloud!.name,
          cloudId: res.labeledCloud!.id,
          octreeMeta: oct.meta,
          cloudSummary: res.labeledCloud!,
          transform: sel.transform,
          parentId: sel.parentId,
          recordUndo: true,
        });
        if (s.entities[sel.id]?.visible) s.toggleVisibility(sel.id);
      });
    }
    jobs.finishJob(jid, res.elapsedMs);
    scene.log(
      'ok',
      `Connected Components found ${res.regionCount} component(s) (${res.assignedPoints.toLocaleString()} pts) in ${res.elapsedMs.toFixed(1)} ms`,
      { title: `Found ${res.regionCount.toLocaleString()} component${res.regionCount === 1 ? '' : 's'}`, ...(res.labeledCloud ? { action: undoStepAction() } : {}) }
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Connected Components failed: ${msg}`);
  }
}

export async function regionGrowSelectedAction(params: RegionGrowParams): Promise<void> {
  const scene = useSceneStore.getState();
  const sel = getActiveInMemoryCloud('find its surfaces');
  if (!sel || sel.cloudId === null) return;
  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Region Grow Surfaces (${sel.name})`, 'Growing smooth planar/curved surfaces...');
  try {
    const res = await jobApi(jid, 0, 0.7).regionGrowSmoothSurfaces(sel.cloudId, params);
    if (params.splitClouds && res.splitClouds.length > 0) {
      const built: Array<{ c: CloudSummary; oct: OctreeMeta }> = [];
      for (const c of res.splitClouds) {
        const oct = await jobApi(jid, 0.7, 1).buildOctree(c.id);
        built.push({ c, oct: oct.meta });
      }
      runInUndoGroup('Region growing', () => {
        const s = useSceneStore.getState();
        const ids: string[] = [];
        for (const { c, oct } of built) {
          ids.push(
            s.addPointCloudEntity({
              name: c.name,
              cloudId: c.id,
              octreeMeta: oct,
              cloudSummary: c,
              transform: sel.transform,
              recordUndo: false,
            })
          );
        }
        s.createGroup(`${sel.name} Smooth Surfaces (${ids.length})`, ids);
        if (s.entities[sel.id]?.visible) s.toggleVisibility(sel.id);
      });
    } else if (res.labeledCloud) {
      const oct = await jobApi(jid, 0.7, 1).buildOctree(res.labeledCloud.id);
      runInUndoGroup('Region growing', () => {
        const s = useSceneStore.getState();
        s.addPointCloudEntity({
          name: res.labeledCloud!.name,
          cloudId: res.labeledCloud!.id,
          octreeMeta: oct.meta,
          cloudSummary: res.labeledCloud!,
          transform: sel.transform,
          parentId: sel.parentId,
          recordUndo: true,
        });
        if (s.entities[sel.id]?.visible) s.toggleVisibility(sel.id);
      });
    }
    jobs.finishJob(jid, res.elapsedMs);
    scene.log(
      'ok',
      `Smooth Region Grow extracted ${res.regionCount} surface(s) (${res.assignedPoints.toLocaleString()} pts) in ${res.elapsedMs.toFixed(1)} ms`,
      { title: `Found ${res.regionCount.toLocaleString()} surface${res.regionCount === 1 ? '' : 's'}`, ...(res.labeledCloud ? { action: undoStepAction() } : {}) }
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Region growing failed: ${msg}`);
  }
}

export async function evalSfCalcSelectedAction(
  expression: string,
  outputFieldName: string
): Promise<void> {
  const scene = useSceneStore.getState();
  const sel = getActiveInMemoryCloud('calculate a field');
  if (!sel || sel.cloudId === null) return;
  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`SF Calc: ${outputFieldName}`, `Evaluating ${expression}...`);
  try {
    const res = await jobApi(jid, 0, 0.8).evaluateSfExpression(sel.cloudId, expression, outputFieldName);
    await commitFieldEdit(jid, sel, `SF Calculator "${res.fieldName}" ${sel.name}`, res.cloud, [res.fieldName]);
    jobs.finishJob(jid, res.elapsedMs);
    await showScalarFieldAction(sel.id, res.fieldName);
    scene.log(
      'ok',
      `SF Calculator created "${res.fieldName}" [${res.min.toFixed(4)}, ${res.max.toFixed(4)}] in ${res.elapsedMs.toFixed(1)} ms`,
      { title: `Created the field "${res.fieldName}"`, message: `Values from ${res.min.toFixed(4)} to ${res.max.toFixed(4)}` }
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `SF Calculator failed: ${msg}`);
  }
}

// =============================================================================
// Phase 6: Triangle Mesh & Registration/Comparison Refresh Actions
// =============================================================================

/**
 * Rebuilds a cloud's display tiles after a native edit committed a new version. When the rebuild
 * fails or is cancelled the edit is taken back in the engine too: the scene still shows the version
 * before it, and must not differ from what the next operator reads.
 */
async function rebuildAfterEdit(
  ent: SceneEntity,
  scalarField: string | undefined,
  api: Pick<EngineApi, 'buildOctree'> = window.cnori
): Promise<OctreeMeta> {
  const cloudId = ent.cloudId!;
  try {
    return (await api.buildOctree(cloudId, scalarField ? { scalarField } : undefined)).meta;
  } catch (err) {
    if (ent.cloudSummary && useSceneStore.getState().entities[ent.id]) {
      await window.cnori.restoreCloudVersion(cloudId, ent.cloudSummary.version).catch((e: unknown) => {
        useSceneStore
          .getState()
          .log('error', `${ent.name} could not be put back as it was: ${e instanceof Error ? e.message : String(e)}`);
      });
    }
    throw err;
  }
}

/** The field the tiles must keep showing after an edit: the one they carry, while the cloud has it. */
function keptScalarField(ent: SceneEntity, updated: CloudSummary): string | undefined {
  const shown = ent.octreeMeta?.scalarName;
  return shown && updated.scalarFieldNames.includes(shown) ? shown : undefined;
}

/**
 * BL-112: mounts an edit that wrote the scalar fields `written`. The tiles hold a copy of one
 * field: when it is among them, they are rebuilt within the same undo step (on `written[0]`, which
 * the caller shows next), or the cloud would go on showing the values of the earlier run.
 */
async function commitFieldEdit(
  jid: string,
  ent: SceneEntity,
  label: string,
  cloudSummary: CloudSummary,
  written: readonly string[]
): Promise<void> {
  const shown = ent.octreeMeta?.scalarName;
  const octreeMeta =
    shown && written.includes(shown) ? await rebuildAfterEdit(ent, written[0], jobApi(jid, 0.8, 1)) : undefined;
  commitCloudEdit(ent.id, label, { cloudSummary, octreeMeta });
}

/**
 * Mounts a native edit's result (rebuilding the octree) and records it as an undoable step (H-28).
 * `label` names the step in the history; it defaults to "Edit <cloud name>". Pass the job's `api`
 * (BL-085) so the rebuild reports progress and can be cancelled; a cancel undoes the edit.
 * An edit that moved the points from where the entity was shown passes `bakedTransform` (BL-086).
 */
export async function refreshCloudAfterNativeEdit(
  entityId: string,
  updatedSummary: CloudSummary,
  activateScalarField?: string,
  label?: string,
  api?: Pick<EngineApi, 'buildOctree'>,
  bakedTransform?: readonly number[]
): Promise<void> {
  const scene = useSceneStore.getState();
  const ent = scene.entities[entityId];
  if (!ent || ent.kind !== 'pointcloud' || ent.cloudId === null) return;

  // 11.0 review U-01: the tiles carry the field just computed, else keep the field the cloud
  // already shows (a baked transform must not swap a distance field back to intensity).
  const scalarField = activateScalarField ?? keptScalarField(ent, updatedSummary);
  // 10.13 L3: an edit can move labeled target points (a baked alignment), so re-read the labels.
  const [meta, labels] = await Promise.all([
    rebuildAfterEdit(ent, scalarField, api),
    updatedSummary.hasLabels ? window.cnori.getCloudLabels(ent.cloudId) : Promise.resolve(undefined),
  ]);
  const stepLabel = label ?? `Edit ${ent.name}`;
  if (!commitCloudEdit(entityId, stepLabel, { cloudSummary: updatedSummary, octreeMeta: meta, labels, bakedTransform })) return; // deleted meanwhile
  if (activateScalarField) {
    scene.updateCloudDisplay(
      entityId,
      {
        colorMode: 'scalar',
        colorRamp: 'turbo',
        scalarDisplayMin: meta.scalarMin,
        scalarDisplayMax: meta.scalarMax > meta.scalarMin ? meta.scalarMax : meta.scalarMin + 1,
      },
      false
    );
  }
}

/**
 * BL-086: moves a cloud's points by the absolute matrix `mat`, starting from where the scene shows
 * the cloud (a gizmo move included), as one undoable step.
 */
export async function moveCloudAction(ent: SceneEntity, mat: number[], label: string, api?: EngineApi): Promise<void> {
  if (ent.cloudId === null) return;
  const updated = await window.cnori.applyTransformToCloud(ent.cloudId, mat, true, shownTransform(ent));
  await refreshCloudAfterNativeEdit(ent.id, updated, undefined, label, api, ent.transform);
}

/**
 * BL-124: the same for a mesh. The engine returns a new mesh and the old one stays alive for undo
 * (`retains`), so undo is exact and the move is one step together with the transform it baked.
 */
export async function moveMeshAction(ent: SceneEntity, mat: number[], label: string): Promise<void> {
  if (ent.meshId == null || !ent.meshSummary) return;
  const before = { mesh: ent.meshSummary, transform: [...ent.transform] };
  const moved = await window.cnori.moveMesh(ent.meshId, mat, shownTransform(ent));
  const now = useSceneStore.getState().entities[ent.id];
  if (now?.meshId !== before.mesh.id) {
    releaseNativeNow('meshes', moved.id);
    if (now) throw new Error(`${ent.name} was changed while it was being moved. Try again.`);
    return;
  }
  const after = {
    mesh: moved,
    transform: transformAfterBake(now.transform, before.transform, before.mesh.globalShift, moved.globalShift),
  };
  before.transform = [...now.transform];
  const show = (s: typeof before) => useSceneStore.getState().updateMeshSummary(ent.id, s.mesh, s.transform);
  useHistoryStore.getState().executeCommand({
    label,
    execute: () => show(after),
    undo: () => show(before),
    retains: () => [before, after].map((s) => ({ id: ent.id, cloudId: null, octreeMeta: null, meshId: s.mesh.id })),
  });
}

/** The scalar fields a cloud can show: its named fields, plus Intensity when it has it, and Z. */
export function showableScalarFields(summary: CloudSummary | null | undefined): string[] {
  if (!summary) return ['Z'];
  const out = [...summary.scalarFieldNames];
  if (summary.hasIntensity && !out.includes('Intensity')) out.unshift('Intensity');
  if (!out.includes('Z')) out.push('Z');
  return out;
}

/**
 * 11.0 review U-01 / U-05: colours a cloud by `field` (as CloudCompare's active scalar field).
 * Z is the elevation mode; any other field is carried by the octree tiles, so a field the current
 * octree does not carry rebuilds it (a display change: not an undo step). Returns false when the
 * field cannot be shown. The ramp range is reset to the field's range.
 */
export async function showScalarFieldAction(
  entityId: string,
  field: string,
  extraDisplayPatch?: Partial<CloudDisplaySettings>
): Promise<boolean> {
  const scene = useSceneStore.getState();
  const ent = scene.entities[entityId];
  if (!ent || ent.kind !== 'pointcloud' || !ent.octreeMeta) return false;
  const meta = ent.octreeMeta;
  if (field === 'Z') {
    const b = meta.localBounds;
    const lo = b?.valid ? b.minZ : 0;
    const hi = b?.valid && b.maxZ > b.minZ ? b.maxZ : lo + 1;
    scene.updateCloudDisplay(
      entityId,
      { colorMode: 'elevation', scalarDisplayMin: lo, scalarDisplayMax: hi, ...extraDisplayPatch },
      true
    );
    return true;
  }
  const carried = meta.scalarName ?? (meta.hasIntensity ? 'Intensity' : 'Z');
  let shownMeta = meta;
  if (carried !== field) {
    if (ent.cloudId === null || !showableScalarFields(ent.cloudSummary).includes(field)) {
      scene.log('warn', `${ent.name} has no "${field}" field to show.`);
      return false;
    }
    const jobs = useJobStore.getState();
    const jid = jobs.startJob(`Show ${field} on ${ent.name}`, 'Rebuilding the display tiles...');
    try {
      const nativeIntensity = field === 'Intensity' && Boolean(ent.cloudSummary?.hasIntensity);
      const res = await jobApi(jid).buildOctree(ent.cloudId, { scalarField: nativeIntensity ? '' : field });
      const now = useSceneStore.getState().entities[entityId];
      if (!now?.cloudSummary || !mountRebuiltOctree(entityId, now.cloudSummary, res.meta)) {
        jobs.failJob(jid, 'the cloud was removed');
        return false;
      }
      jobs.finishJob(jid, res.elapsedMs);
      shownMeta = res.meta;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      jobs.failJob(jid, msg);
      scene.log('error', `Showing ${field} on ${ent.name} failed: ${msg}`);
      return false;
    }
  }
  useSceneStore.getState().updateCloudDisplay(
    entityId,
    {
      colorMode: 'scalar',
      scalarDisplayMin: shownMeta.scalarMin,
      scalarDisplayMax: shownMeta.scalarMax > shownMeta.scalarMin ? shownMeta.scalarMax : shownMeta.scalarMin + 1,
      ...extraDisplayPatch,
    },
    true
  );
  return true;
}

export async function createDemoMeshAction(kind: 'icosphere' | 'plane'): Promise<void> {
  const scene = useSceneStore.getState();
  try {
    const mesh = await window.cnori.createDemoMesh(
      kind,
      kind === 'icosphere' ? 6.0 : 12.0,
      kind === 'icosphere' ? 3 : 2,
      kind === 'icosphere' ? 'Demo_Icosphere' : 'Demo_Plane'
    );
    const eid = scene.addMeshEntity({ name: mesh.name, meshSummary: mesh, recordUndo: true });
    scene.log(
      'ok',
      `Created ${mesh.name}: ${mesh.vertexCount.toLocaleString()} verts, ${mesh.triangleCount.toLocaleString()} tris (Area=${mesh.surfaceArea.toFixed(2)} ${currentUnit()}², Vol=${mesh.signedVolume.toFixed(2)} ${currentUnit()}³)`,
      openedNote(mesh.name, `${mesh.triangleCount.toLocaleString()} triangles`, false, 'Created')
    );
    setTimeout(() => {
      activeEngine?.fitToEntities([eid]);
    }, 50);
  } catch (err) {
    scene.log('error', `Create demo mesh failed: ${err instanceof Error ? err.message : String(err)}`);
  }
}

export async function sampleSelectedMeshAction(
  meshEntityId: string,
  sampleCount: number
): Promise<void> {
  const scene = useSceneStore.getState();
  const ent = scene.entities[meshEntityId];
  if (!ent || ent.kind !== 'mesh' || ent.meshId == null) return;
  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Sample ${ent.name}`, `Sampling ${sampleCount.toLocaleString()} points...`);
  try {
    const res = await jobApi(jid, 0, 0.7).samplePointsOnMesh(ent.meshId, sampleCount);
    const oct = await jobApi(jid, 0.7, 1).buildOctree(res.cloud.id);
    const eid = scene.addPointCloudEntity({
      name: res.cloud.name,
      cloudId: res.cloud.id,
      octreeMeta: oct.meta,
      cloudSummary: res.cloud,
      transform: ent.transform,
      recordUndo: true,
    });
    jobs.finishJob(jid, res.elapsedMs + oct.elapsedMs);
    scene.log(
      'ok',
      `Sampled ${res.cloud.pointCount.toLocaleString()} uniform points on ${ent.name} in ${res.elapsedMs.toFixed(1)} ms`,
      { title: `Sampled ${ent.name}`, message: pointsText(res.cloud.pointCount), action: undoStepAction() }
    );
    setTimeout(() => activeEngine?.fitToEntities([eid]), 30);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Mesh sampling failed: ${msg}`);
  }
}

export async function exportSelectedMeshAction(meshEntityId: string): Promise<void> {
  const scene = useSceneStore.getState();
  const ent = scene.entities[meshEntityId];
  if (!ent || ent.kind !== 'mesh' || ent.meshId == null) return;
  if (refuseLostItems([ent.id])) return;
  const outPath = await window.cnori.saveMeshDialog(`${ent.name.replace(/\.(obj|stl|ply|glb|gltf)$/i, '')}.obj`);
  if (!outPath) return;
  const jobs = useJobStore.getState();
  const jid = jobs.startJob(`Save ${ent.name}`, `Writing ${outPath.split(/[\\/]/).pop()}...`);
  try {
    const res = await jobApi(jid).saveMesh(ent.meshId, outPath);
    jobs.finishJob(jid, res.elapsedMs);
    scene.log('ok', `Exported mesh ${ent.name} -> ${outPath} in ${res.elapsedMs.toFixed(1)} ms`, savedNote(outPath));
    warnExportLosses([{ ent, filePath: outPath }]);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    jobs.failJob(jid, msg);
    scene.log('error', `Export mesh failed: ${msg}`);
  }
}

/** 10.13 L1: high-contrast solid colours, readable on the dark and light viewport backdrops. */
export const DISTINCT_CLOUD_COLORS: readonly [number, number, number][] = [
  [0.98, 0.75, 0.14], // amber
  [0.13, 0.83, 0.93], // cyan
  [0.94, 0.33, 0.31], // red
  [0.51, 0.89, 0.36], // green
  [0.75, 0.52, 0.99], // violet
  [0.98, 0.55, 0.24], // orange
  [0.4, 0.65, 1.0], // blue
  [0.96, 0.45, 0.71], // pink
];

/** What "Colour Clouds Differently" changed, to put back on the next click (if still as applied). */
let distinctColorsApplied: {
  applied: Record<string, { colorMode: CloudDisplaySettings['colorMode']; uniformColor: [number, number, number] }>;
  before: Record<string, { colorMode: CloudDisplaySettings['colorMode']; uniformColor: [number, number, number] }>;
} | null = null;

/**
 * 10.13 L1: after aligning two scans they are both grey, so nobody can see whether they overlap.
 * One click gives every visible point cloud its own solid colour (one undo step); the next click
 * puts the previous colours back, as long as nothing changed them in between (else it re-applies).
 */
export function toggleDistinctCloudColorsAction(): void {
  const scene = useSceneStore.getState();
  const clouds = Object.values(scene.entities).filter(
    (e) => e.kind === 'pointcloud' && e.octreeMeta && isEntityEffectivelyVisible(scene.entities, e.id)
  );
  if (clouds.length === 0) {
    scene.log('warn', 'No visible point cloud to colour.');
    return;
  }
  const same = (a: readonly number[], b: readonly number[]) => a.every((v, i) => v === b[i]);
  const prev = distinctColorsApplied;
  const stillApplied =
    prev !== null &&
    Object.keys(prev.applied).length > 0 &&
    Object.entries(prev.applied).every(([id, d]) => {
      const e = scene.entities[id];
      return !!e && e.display.colorMode === d.colorMode && same(e.display.uniformColor, d.uniformColor);
    });
  if (prev && stillApplied) {
    const patches: Record<string, Partial<CloudDisplaySettings>> = {};
    for (const [id, d] of Object.entries(prev.before)) {
      if (scene.entities[id]) patches[id] = { colorMode: d.colorMode, uniformColor: d.uniformColor };
    }
    scene.updateCloudDisplays(patches, 'Restore cloud colours');
    distinctColorsApplied = null;
    return;
  }
  const patches: Record<string, Partial<CloudDisplaySettings>> = {};
  const applied: NonNullable<typeof distinctColorsApplied>['applied'] = {};
  const before: NonNullable<typeof distinctColorsApplied>['before'] = {};
  clouds.forEach((e, i) => {
    const color = [...DISTINCT_CLOUD_COLORS[i % DISTINCT_CLOUD_COLORS.length]] as [number, number, number];
    before[e.id] = { colorMode: e.display.colorMode, uniformColor: [...e.display.uniformColor] as [number, number, number] };
    applied[e.id] = { colorMode: 'uniform', uniformColor: color };
    patches[e.id] = { colorMode: 'uniform', uniformColor: color };
  });
  scene.updateCloudDisplays(patches, `Colour ${clouds.length} clouds differently`);
  distinctColorsApplied = { applied, before };
}
