/**
 * Engine protocol (ADR-0001): typed messages between
 *   - the renderer engine client  ⇄  the native host (utilityProcess)   [data plane, MessagePort]
 *   - the Electron main process   ⇄  the native host                    [control plane, parentPort]
 *
 * The renderer never talks to the native addon through main. File paths are only honoured by the
 * native host if main granted them first (dialog or validated drop) — ADR-0001 §4a.
 *
 * This module must stay free of Node/Electron imports: it is bundled into the renderer.
 */
import type { CnoriBridgeApi, NativeSystemInfo } from './ipc';

// ---------------------------------------------------------------------------------------------
// Method partition
// ---------------------------------------------------------------------------------------------

/** Bridge methods served by the main process (native dialogs, writing renderer-produced bytes, smoke harness). */
export const SHELL_METHODS = [
  'openFileDialog',
  'saveCnoriDialog',
  'saveMeshDialog',
  'saveGisDialog',
  'saveTextFile',
  'savePngFile',
  'beginFilmExport',
  'writeFilm',
  'commitFilm',
  'abortFilm',
  'getPathsForDroppedFiles',
  'onEngineEvent',
  'setWindowTheme',
  'getRecentFiles',
  'openRecentFile',
  'clearRecentFiles',
  'forgetRecentFile',
  'beginProjectSave',
  'commitProjectSave',
  'abortProjectSave',
  'openProjectDialog',
  'savePipelineFile',
  'openPipelineFile',
  'extractProject',
  'cleanupProjectSession',
  'chooseBatchExportPaths',
  'setDirtyState',
  'onCloseSaveRequested',
  'confirmCloseNow',
  'consumeLaunchFiles',
  'onLaunchFiles',
  'setTaskProgress',
  'showInFolder',
  'getAssistantSettings',
  'setAssistantSettings',
  'askAssistant',
  'cancelAssistant',
  'isSmokeTest',
  'reportSmokeResult',
] as const;

/** Bridge methods implemented by the renderer-side engine client itself (job binding & events). */
export const CLIENT_METHODS = ['bindNextCall', 'cancelJob', 'onJobEvent'] as const;

export type ShellMethod = (typeof SHELL_METHODS)[number];
export type ClientMethod = (typeof CLIENT_METHODS)[number];
export type EngineMethod = Exclude<keyof CnoriBridgeApi, ShellMethod | ClientMethod>;
export type ShellApi = Pick<CnoriBridgeApi, ShellMethod>;

/** Runtime list of every method served by the native host (checked exhaustive at compile time below). */
export const ENGINE_METHODS = [
  'getSystemInfo',
  'runSimdMinMaxProbe',
  'getTestSpiral',
  'loadCloud',
  'generateSyntheticCloud',
  'listClouds',
  'removeCloud',
  'restoreCloudVersion',
  'releaseCloudVersions',
  'getCloudPreview',
  'getCloudLabels',
  'buildOctree',
  'openCnoriCache',
  'finishCnoriOpen',
  'probePointFile',
  'ingestCloudToCache',
  'saveCnoriCache',
  'removeOctree',
  'removeRaster',
  'getRegistryStats',
  'fetchOctreeTilesBatch',
  'computeScalarHistogram',
  'filterCloudByScalar',
  'cloneCloud',
  'mergeClouds',
  'applyTransformToCloud',
  'pickPointOctree',
  'sampleElevationProfile',
  'clipCloudByBox',
  'repeatSliceCloud',
  'segmentCloudPolygon',
  'segmentCloudBrush',
  'subsampleCloud',
  'filterOutliers',
  'estimateNormals',
  'computeGeometricFeatures',
  'extractConnectedComponents',
  'regionGrowSmoothSurfaces',
  'evaluateSfExpression',
  'computeCloudDna',
  'loadMesh',
  'probePly',
  'saveMesh',
  'createDemoMesh',
  'removeMesh',
  'setCacheBudget',
  'getCacheStats',
  'applyTransformToMesh',
  'moveMesh',
  'getMeshBuffers',
  'samplePointsOnMesh',
  'alignPointPairs',
  'alignByTargetLabels',
  'runIcp',
  'computeC2CDistance',
  'computeC2MDistance',
  'computeM3C2Distance',
  'saveCloudFile',
  'saveE57Multi',
  'loadVectorPolylines',
  'saveLineGeometry',
  'loadLineGeometry',
  'runCsf',
  'rasterizeCloud',
  'exportGeoTiff',
  'exportContours',
  'computeVolume2d5',
  'reconstructDelaunay2d5',
  'reconstructScreenedPoisson',
  'detectRansacPrimitives',
  'extractFacets',
  'runVirtualBroom',
  'labelConnectedSurfaces',
] as const satisfies readonly EngineMethod[];

type MissingEngineMethods = Exclude<EngineMethod, (typeof ENGINE_METHODS)[number]>;
// Compile-time exhaustiveness: adding a method to CnoriBridgeApi without routing it fails typecheck.
export const ENGINE_METHODS_EXHAUSTIVE: [MissingEngineMethods] extends [never] ? true : MissingEngineMethods = true;

// ---------------------------------------------------------------------------------------------
// Path grants (ADR-0001 §4a)
// ---------------------------------------------------------------------------------------------

export type PathMode = 'read' | 'write';

/** Which argument of an engine method is a filesystem path, and the grant it requires. */
export const ENGINE_PATH_ARGS: Partial<Record<EngineMethod, { index: number; mode: PathMode }>> = {
  loadCloud: { index: 0, mode: 'read' },
  openCnoriCache: { index: 0, mode: 'read' },
  probePointFile: { index: 0, mode: 'read' },
  // The output goes to the engine's cache folder (EngineServerOptions.cacheDir), never a renderer path.
  ingestCloudToCache: { index: 0, mode: 'read' },
  loadMesh: { index: 0, mode: 'read' },
  probePly: { index: 0, mode: 'read' },
  loadVectorPolylines: { index: 0, mode: 'read' },
  loadLineGeometry: { index: 0, mode: 'read' },
  saveLineGeometry: { index: 2, mode: 'write' },
  saveCnoriCache: { index: 1, mode: 'write' },
  saveMesh: { index: 1, mode: 'write' },
  saveCloudFile: { index: 1, mode: 'write' },
  saveE57Multi: { index: 1, mode: 'write' },
  exportGeoTiff: { index: 1, mode: 'write' },
  // Shapefile export also writes .shx/.dbf/.prj siblings next to the granted path.
  exportContours: { index: 2, mode: 'write' },
};

// ---------------------------------------------------------------------------------------------
// Jobs, cancellation & progress (H-02 / H-03)
// ---------------------------------------------------------------------------------------------

export type JobEvent =
  /** Emitted once per engine call bound to a UI job; `cancellable` is false when the native call has no token. */
  | { type: 'started'; cancellable: boolean }
  /** Native progress, already mapped into the [from, to] range given to `bindNextCall`. */
  | { type: 'progress'; progress: number; stage: string };

/** Errors from cancelled jobs carry this message prefix (Error objects lose custom fields across bridges). */
export const CANCELLED_ERROR_PREFIX = '[cancelled] ';
export const ENGINE_RESTARTED_ERROR_PREFIX = '[engine-restarted] ';
export const ENGINE_UNAVAILABLE_ERROR_PREFIX = '[engine-unavailable] ';

export function isCancelledError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : typeof err === 'string' ? err : '';
  return msg.includes(CANCELLED_ERROR_PREFIX.trim());
}

export type EngineEvent =
  /** `generation` = the engine start whose port the renderer must hold before acting on this. */
  | { type: 'restarted'; reason: string; generation: number }
  | { type: 'unavailable'; reason: string };

/** Payload of ENGINE_IPC.PORT (main → preload) and of the window message (preload → main world). */
export interface EnginePortMessage {
  type: typeof ENGINE_PORT_WINDOW_MESSAGE;
  generation: number;
}

// ---------------------------------------------------------------------------------------------
// Wire messages
// ---------------------------------------------------------------------------------------------

/** Renderer engine client → native host. */
export type EngineRequest =
  | { kind: 'call'; rpcId: number; method: EngineMethod; args: unknown[]; uiJobId?: string }
  | { kind: 'cancel'; rpcId: number; uiJobId: string };

/** Native host → renderer engine client. */
export type EngineReply =
  | { kind: 'result'; rpcId: number; ok: true; value: unknown }
  | { kind: 'result'; rpcId: number; ok: false; error: string }
  | { kind: 'job'; rpcId: number; uiJobId: string; event: JobEvent };

/** Main → native host (process.parentPort). `attach-renderer` carries one MessagePort. */
export type HostControlRequest =
  | { kind: 'grant'; reqId: number; path: string; mode: PathMode }
  | { kind: 'revoke-all'; reqId: number }
  | { kind: 'attach-renderer' }
  /** 12.1b: the app is closing: cancel every call that writes a file. */
  | { kind: 'stop-writing' };

/** Native host → main. */
export type HostControlReply =
  | { kind: 'ready'; systemInfo: NativeSystemInfo; addonPath: string; pid: number }
  | { kind: 'ack'; reqId: number }
  /** 12.1b: how many calls are writing a file now; sent on every change. */
  | { kind: 'writing'; active: number }
  | { kind: 'fatal'; error: string };

/** Channel names between main and preload. */
export const ENGINE_IPC = {
  /** main → preload: carries the renderer end of a fresh engine MessagePort. */
  PORT: 'cnori:engine-port',
  /** main → preload: EngineEvent (restart / unavailable). */
  EVENT: 'cnori:engine-event',
  /** preload → main: paths resolved from a real drop via webUtils.getPathForFile, to be granted for read. */
  GRANT_DROPPED: 'cnori:grant-dropped-paths',
} as const;

/** window.postMessage tag used by the preload to hand the engine port to the renderer main world. */
export const ENGINE_PORT_WINDOW_MESSAGE = 'cnori:engine-port';
