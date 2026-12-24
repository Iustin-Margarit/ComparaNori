/**
 * Engine RPC server core (ADR-0001), independent of Electron so vitest can drive it against the
 * real native addon. The utilityProcess bootstrap (index.ts) wires it to MessagePorts.
 */
import { randomBytes } from 'node:crypto';
import path from 'node:path';
import type { CnoriBridgeApi } from '@shared/ipc';
import { grantKey } from '@shared/grantKey';
import {
  CANCELLED_ERROR_PREFIX,
  ENGINE_PATH_ARGS,
  type EngineMethod,
  type EngineReply,
  type EngineRequest,
  type PathMode,
} from '@shared/engineProtocol';
import type { NativeAddonModule } from './loadAddon';

/** Minimal reply sink (MessagePortMain in production, a capture array in tests). */
export interface ReplySink {
  postMessage(msg: EngineReply): void;
}

type Handlers = { [K in EngineMethod]: (...args: Parameters<CnoriBridgeApi[K]>) => unknown };

export interface EngineServerOptions {
  /**
   * H-27b3: the folder main created for streaming-ingest output (`userData/cnori-cache`). The
   * engine writes only names it makes up itself there; without it `ingestCloudToCache` fails.
   */
  cacheDir?: string;
  /** 12.1b: called with the number of calls writing a file, whenever it changes. */
  onWriting?: (active: number) => void;
}

/** Prefix of every cache file this process writes; main's startup sweep reads the pid back. */
export function cacheFilePrefix(pid: number): string {
  return `ingest-${pid}-`;
}

function createHandlers(native: NativeAddonModule, opts: EngineServerOptions): Handlers {
  let ingestSeq = 0;
  return {
    getSystemInfo: () => native.getSystemInfo(),
    runSimdMinMaxProbe: (sampleCount) => {
      const clamped = Math.max(1, Math.min(Math.floor(sampleCount), 20_000_000));
      return native.simdMinMaxProbeAsync(Math.max(1, Math.ceil(clamped / 6)));
    },
    getTestSpiral: (pointCount) =>
      native.testSpiralAsync(Math.max(1, Math.min(Math.floor(pointCount), 2_000_000))),
    loadCloud: (filePath, options) => native.loadCloudAsync(filePath, options ?? {}).promise,
    generateSyntheticCloud: (options) => native.generateSyntheticCloudAsync(options ?? {}).promise,
    listClouds: () => native.listClouds(),
    removeCloud: (cloudId) => native.removeCloud(cloudId),
    restoreCloudVersion: (cloudId, version) => native.restoreCloudVersion(cloudId, version),
    releaseCloudVersions: (cloudId, versions) => native.releaseCloudVersions(cloudId, versions),
    getCloudPreview: (cloudId, maxPoints = 500_000) => native.getCloudPreviewBuffer(cloudId, maxPoints),
    getCloudLabels: (cloudId) => native.getCloudLabels(cloudId),
    buildOctree: (cloudId, options) => native.buildOctreeAsync(cloudId, options ?? {}).promise,
    openCnoriCache: (filePath, options) => native.openCnoriCacheAsync(filePath, options ?? {}),
    finishCnoriOpen: (octreeId) => native.finishCnoriOpenAsync(octreeId),
    probePointFile: (filePath, options) => native.probePointFileAsync(filePath, options ?? {}),
    ingestCloudToCache: (filePath, options) => {
      if (!opts.cacheDir) throw new Error('ingestCloudToCache: the engine has no cache folder');
      const base = path.join(
        opts.cacheDir,
        `${cacheFilePrefix(process.pid)}${++ingestSeq}-${randomBytes(6).toString('hex')}`
      );
      return native.ingestCloudToCnoriAsync(filePath, base, options ?? {});
    },
    saveCnoriCache: (octreeId, filePath, cloudId) => native.saveCnoriCacheAsync(octreeId, filePath, cloudId),
    removeOctree: (octreeId) => native.removeOctree(octreeId),
    removeRaster: (rasterId) => native.removeRaster(rasterId),
    getRegistryStats: () => native.getRegistryStats(),
    fetchOctreeTilesBatch: (octreeId, nodeIds) =>
      native.fetchOctreeTilesBatch(octreeId, Uint32Array.from(nodeIds)),
    computeScalarHistogram: (cloudId, fieldName = 'Intensity', bins = 128) =>
      native.computeScalarHistogram(cloudId, fieldName, bins),
    filterCloudByScalar: (cloudId, fieldName, minVal, maxVal, splitOutside) =>
      native.filterCloudByScalarAsync(cloudId, fieldName, minVal, maxVal, splitOutside),
    cloneCloud: (cloudId, newName) => native.cloneCloud(cloudId, newName),
    mergeClouds: (cloudIds, mergedName, shown) => native.mergeClouds(cloudIds, mergedName, shown),
    applyTransformToCloud: (cloudId, mat, applyToGlobal, shown) =>
      native.applyTransformToCloud(cloudId, mat, applyToGlobal, shown),
    pickPointOctree: (octreeId, cloudId, params) => native.pickPointOctree(octreeId, cloudId, params),
    sampleElevationProfile: (octreeId, polyline, corridorWidth, numBins, modelMatrix, worldOrigin) =>
      native.sampleElevationProfile(octreeId, polyline, corridorWidth, numBins, modelMatrix, worldOrigin),
    clipCloudByBox: (cloudId, clipBox, modelMatrix, splitOutside) =>
      native.clipCloudByBoxAsync(cloudId, clipBox, modelMatrix, splitOutside),
    repeatSliceCloud: (cloudId, params, modelMatrix) => native.repeatSliceCloudAsync(cloudId, params, modelMatrix),
    segmentCloudPolygon: (cloudId, params) => native.segmentCloudPolygonAsync(cloudId, params),
    segmentCloudBrush: (cloudId, params) => native.segmentCloudBrushAsync(cloudId, params),
    subsampleCloud: (cloudId, params) => native.subsampleCloudAsync(cloudId, params),
    filterOutliers: (cloudId, params) => native.filterOutliersAsync(cloudId, params),
    estimateNormals: (cloudId, params) => native.estimateNormalsAsync(cloudId, params),
    computeGeometricFeatures: (cloudId, radius, featureMask) =>
      native.computeGeometricFeaturesAsync(cloudId, radius, featureMask),
    extractConnectedComponents: (cloudId, params) => native.extractConnectedComponentsAsync(cloudId, params),
    regionGrowSmoothSurfaces: (cloudId, params) => native.regionGrowSmoothSurfacesAsync(cloudId, params),
    evaluateSfExpression: (cloudId, expression, outputFieldName) =>
      native.evaluateSfExpressionAsync(cloudId, expression, outputFieldName),
    computeCloudDna: (cloudId) => native.computeCloudDnaAsync(cloudId),
    loadMesh: (filePath) => native.loadMeshAsync(filePath),
    probePly: (filePath) => native.probePlyAsync(filePath),
    saveMesh: (meshId, filePath) => native.saveMeshAsync(meshId, filePath),
    createDemoMesh: (kind, radius, subdivisions, name) => native.createDemoMesh(kind, radius, subdivisions, name),
    removeMesh: (meshId) => native.removeMesh(meshId),
    setCacheBudget: (bytes) => native.setCacheBudget(bytes),
    getCacheStats: () => native.getCacheStats(),
    applyTransformToMesh: (meshId, mat, applyToGlobal) => native.applyTransformToMesh(meshId, mat, applyToGlobal),
    moveMesh: (meshId, mat, shown) => native.moveMesh(meshId, mat, shown),
    getMeshBuffers: (meshId, scalarIndex) => native.getMeshBuffers(meshId, scalarIndex),
    samplePointsOnMesh: (meshId, sampleCount, seed) => native.samplePointsOnMeshAsync(meshId, sampleCount, seed),
    alignPointPairs: (pairs, constraints) => native.alignPointPairs(pairs, constraints),
    alignByTargetLabels: (refId, aliId, linkedId, constraints, refShown, aliShown, scanShown) =>
      native.alignByTargetLabelsAsync(refId, aliId, linkedId, constraints, refShown, aliShown, scanShown),
    runIcp: (refId, aliId, params, applyTransform, refShown, aliShown) =>
      native.runIcpAsync(refId, aliId, params, applyTransform, refShown, aliShown),
    computeC2CDistance: (refId, cmpId, params, refShown, cmpShown) =>
      native.computeC2CDistanceAsync(refId, cmpId, params, refShown, cmpShown),
    computeC2MDistance: (meshId, cmpId, params, meshShown, cmpShown) =>
      native.computeC2MDistanceAsync(meshId, cmpId, params, meshShown, cmpShown),
    computeM3C2Distance: (c1, c2, params, shown1, shown2) =>
      native.computeM3C2DistanceAsync(c1, c2, params, shown1, shown2),
    saveCloudFile: (cloudId, filePath, binary = true) => native.saveCloudAsync(cloudId, filePath, { binary }),
    saveE57Multi: (cloudIds, filePath) => native.saveE57MultiAsync(cloudIds, filePath),
    loadVectorPolylines: (filePath, options) => native.loadVectorPolylinesAsync(filePath, options ?? {}),
    saveLineGeometry: (vertices, lineIndices, filePath) => native.saveLineGeometryAsync(vertices, lineIndices, filePath),
    loadLineGeometry: (filePath) => native.loadLineGeometryAsync(filePath),
    runCsf: (cloudId, params) => native.runCsfAsync(cloudId, params),
    rasterizeCloud: (cloudId, params, shown) => native.rasterizeCloudAsync(cloudId, params, shown),
    exportGeoTiff: (rasterId, filePath, hillshadeRgb = false) => native.exportGeoTiffAsync(rasterId, filePath, hillshadeRgb),
    exportContours: (rasterId, interval, filePath, startElevation) =>
      native.exportContoursAsync(rasterId, interval, filePath, startElevation),
    computeVolume2d5: (groundId, ceilId, params, groundShown, ceilShown) =>
      native.computeVolume2d5Async(groundId, ceilId, params, groundShown, ceilShown),
    reconstructDelaunay2d5: (cloudId, params) => native.reconstructDelaunayAsync(cloudId, params),
    reconstructScreenedPoisson: (cloudId, params) => native.reconstructPoissonAsync(cloudId, params),
    detectRansacPrimitives: (cloudId, params) => native.detectRansacPrimitivesAsync(cloudId, params),
    extractFacets: (cloudId, params) => native.extractFacetsAsync(cloudId, params),
    runVirtualBroom: (cloudId, params) => native.runVirtualBroomAsync(cloudId, params),
    labelConnectedSurfaces: (cloudId, params) => native.labelConnectedSurfacesAsync(cloudId, params),
  };
}

// ---------------------------------------------------------------------------------------------
// Path grants
// ---------------------------------------------------------------------------------------------

export { grantKey };

function assertPathGranted(grants: Map<string, Set<PathMode>>, method: EngineMethod, args: unknown[]): void {
  if (!Object.hasOwn(ENGINE_PATH_ARGS, method)) return;
  const spec = ENGINE_PATH_ARGS[method as keyof typeof ENGINE_PATH_ARGS];
  if (!spec) return;
  const p = args[spec.index];
  if (typeof p !== 'string' || p.length === 0) {
    throw new Error(`${method}: expected a file path argument`);
  }
  if (!grants.get(grantKey(p))?.has(spec.mode)) {
    throw new Error(
      `Access denied: '${p}' was not chosen by the user for ${spec.mode} (open/save dialog or drag-and-drop).`
    );
  }
}

// ---------------------------------------------------------------------------------------------
// Jobs: uiJobId -> live native job ids; cancelled ui jobs fail fast
// ---------------------------------------------------------------------------------------------

interface ServerState {
  grants: Map<string, Set<PathMode>>;
  liveJobs: Map<string, Set<number>>;
  cancelledUiJobs: Set<string>;
  evictionTimers: Map<string, ReturnType<typeof setTimeout>>;
  /** 12.1b: calls writing a file now. */
  writes: Set<ActiveWrite>;
  /** Set once the app is closing: no new file is started. */
  stopped: boolean;
  onWriting: (active: number) => void;
}

interface ActiveWrite {
  uiJobId?: string;
  /** 0 when the call has no cancellation token. */
  nativeJobId: number;
}

const writesFile = (method: EngineMethod): boolean =>
  Object.hasOwn(ENGINE_PATH_ARGS, method) && ENGINE_PATH_ARGS[method]?.mode === 'write';

function trackJob(liveJobs: ServerState['liveJobs'], uiJobId: string, nativeJobId: number): void {
  let set = liveJobs.get(uiJobId);
  if (!set) liveJobs.set(uiJobId, (set = new Set()));
  set.add(nativeJobId);
}

function untrackJob(liveJobs: ServerState['liveJobs'], uiJobId: string, nativeJobId: number): void {
  const set = liveJobs.get(uiJobId);
  if (!set) return;
  set.delete(nativeJobId);
  if (set.size === 0) liveJobs.delete(uiJobId);
}

// ---------------------------------------------------------------------------------------------
// RPC
// ---------------------------------------------------------------------------------------------

function post(port: ReplySink, msg: EngineReply): void {
  try {
    port.postMessage(msg);
  } catch (err) {
    console.error('[native-host] failed to post reply:', err);
  }
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

async function handleCall(
  state: ServerState,
  native: NativeAddonModule,
  handlers: Handlers,
  port: ReplySink,
  req: Extract<EngineRequest, { kind: 'call' }>
): Promise<void> {
  const { rpcId, method, args, uiJobId } = req;
  let nativeJobId = 0;
  // Native progress is queued through a ThreadSafeFunction and can be dispatched after the worker
  // resolved; once the result is posted, late progress events are dropped.
  let settled = false;
  let write: ActiveWrite | null = null;
  try {
    // Own-property check: a forged method such as 'toString' must not reach Object.prototype.
    if (typeof method !== 'string' || !Object.hasOwn(handlers, method)) {
      throw new Error(`Unknown engine method '${String(method)}'`);
    }
    const handler = handlers[method] as (...a: unknown[]) => unknown;
    assertPathGranted(state.grants, method, args);
    if (uiJobId !== undefined && state.cancelledUiJobs.has(uiJobId)) {
      throw new Error(`${CANCELLED_ERROR_PREFIX}${method} skipped: job was cancelled`);
    }
    if (writesFile(method)) {
      if (state.stopped) throw new Error(`${CANCELLED_ERROR_PREFIX}${method} skipped: the app is closing`);
      state.writes.add((write = { uiJobId, nativeJobId: 0 }));
      state.onWriting(state.writes.size);
    }

    let pending: unknown;
    if (uiJobId !== undefined) {
      nativeJobId = native.beginJob((progress, stage) => {
        if (!settled) post(port, { kind: 'job', rpcId, uiJobId, event: { type: 'progress', progress, stage } });
      });
      try {
        pending = handler(...args);
      } finally {
        // The binding must be consumed synchronously by the native export; if it was not, the
        // call has no cancellation token (e.g. plain file writers) and we say so honestly.
        const unconsumed = native.endPendingJob();
        if (unconsumed) nativeJobId = 0;
        else trackJob(state.liveJobs, uiJobId, nativeJobId);
        post(port, { kind: 'job', rpcId, uiJobId, event: { type: 'started', cancellable: !unconsumed } });
      }
    } else {
      pending = handler(...args);
    }

    if (write) write.nativeJobId = nativeJobId;
    const value = await pending;
    settled = true;
    post(port, { kind: 'result', rpcId, ok: true, value });
  } catch (err) {
    settled = true;
    let msg = errorMessage(err);
    if (uiJobId !== undefined && state.cancelledUiJobs.has(uiJobId) && !msg.startsWith(CANCELLED_ERROR_PREFIX)) {
      msg = `${CANCELLED_ERROR_PREFIX}${msg}`;
    }
    post(port, { kind: 'result', rpcId, ok: false, error: msg });
  } finally {
    if (write) {
      state.writes.delete(write);
      state.onWriting(state.writes.size);
    }
    if (uiJobId !== undefined && nativeJobId !== 0) untrackJob(state.liveJobs, uiJobId, nativeJobId);
    if (uiJobId !== undefined && !state.liveJobs.has(uiJobId)) scheduleCancelledEviction(state, uiJobId);
  }
}

const CANCELLED_MARKER_TTL_MS = 30_000;

/** Keeps a cancelled marker briefly (follow-up calls of the same UI job fail fast), then forgets it. */
function scheduleCancelledEviction(state: ServerState, uiJobId: string): void {
  if (!state.cancelledUiJobs.has(uiJobId)) return;
  clearTimeout(state.evictionTimers.get(uiJobId));
  const t = setTimeout(() => {
    state.evictionTimers.delete(uiJobId);
    if (!state.liveJobs.has(uiJobId)) state.cancelledUiJobs.delete(uiJobId);
  }, CANCELLED_MARKER_TTL_MS);
  t.unref?.();
  state.evictionTimers.set(uiJobId, t);
}

function handleCancel(
  state: ServerState,
  native: NativeAddonModule,
  port: ReplySink,
  req: Extract<EngineRequest, { kind: 'cancel' }>
): void {
  state.cancelledUiJobs.add(req.uiJobId);
  let signalled = false;
  for (const id of state.liveJobs.get(req.uiJobId) ?? []) {
    signalled = native.cancelJob(id) || signalled;
  }
  // Nothing running (late, early or orphan cancel): the marker must still expire.
  if (!state.liveJobs.has(req.uiJobId)) scheduleCancelledEviction(state, req.uiJobId);
  post(port, { kind: 'result', rpcId: req.rpcId, ok: true, value: signalled });
}

export interface EngineServer {
  /** Dispatches one renderer request; replies (results + job events) go to `sink`. */
  handle(sink: ReplySink, req: EngineRequest): Promise<void>;
  grant(path: string, mode: PathMode): void;
  revokeAll(): void;
  /** 12.1b: cancels every call that writes a file (it removes its partial file) and starts no new one. */
  stopWriting(): void;
  /** In-flight bookkeeping (tests). */
  stats(): { liveUiJobs: number; grants: number; cancelledUiJobs: number };
}

export function createEngineServer(native: NativeAddonModule, opts: EngineServerOptions = {}): EngineServer {
  const state: ServerState = {
    grants: new Map(),
    liveJobs: new Map(),
    cancelledUiJobs: new Set(),
    evictionTimers: new Map(),
    writes: new Set(),
    stopped: false,
    onWriting: opts.onWriting ?? (() => {}),
  };
  const handlers = createHandlers(native, opts);
  return {
    async handle(sink, req) {
      if (req?.kind === 'call') await handleCall(state, native, handlers, sink, req);
      else if (req?.kind === 'cancel') handleCancel(state, native, sink, req);
    },
    grant(p, mode) {
      const key = grantKey(p);
      let modes = state.grants.get(key);
      if (!modes) state.grants.set(key, (modes = new Set()));
      modes.add(mode);
    },
    revokeAll() {
      state.grants.clear();
    },
    stopWriting() {
      state.stopped = true;
      for (const w of state.writes) {
        if (w.uiJobId !== undefined) state.cancelledUiJobs.add(w.uiJobId);
        if (w.nativeJobId !== 0) native.cancelJob(w.nativeJobId);
      }
    },
    stats() {
      return { liveUiJobs: state.liveJobs.size, grants: state.grants.size, cancelledUiJobs: state.cancelledUiJobs.size };
    },
  };
}
