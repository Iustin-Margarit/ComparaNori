/**
 * H-07: releases native clouds, octrees and meshes the UI can no longer reach.
 *
 * Mark and sweep, run once per batch of store changes (coalesced on a microtask):
 *   reachable = everything referenced by an entity in the scene
 *             + everything referenced by an entity a history command can bring back (`retains`)
 *   released  = every id seen reachable before that is not reachable now
 *
 * So a deleted entity keeps its native data while the delete can be undone, and loses it when the
 * command leaves the history (overflow, a new command clearing redo, `clear()` / `resetStore()`).
 * An octree replaced by `updateCloudEntityData` (rebuilt after an edit) is released at once, since
 * no command can restore the old one.
 *
 * H-28: cloud versions retained for undo / redo follow the same rule. A version a command reports
 * in `retainsVersions` is released (`releaseCloudVersions`) when no command reports it any more;
 * the engine never drops a head, and evicts unreleased versions only under its RAM budget.
 *
 * Only ids the sweeper has seen reachable are ever released by the sweep: an object a job has just
 * created and not yet mounted on an entity is never touched. Rasters are not entities; their owner
 * (the GeoRecon panel) releases them with `removeRaster`.
 *
 * BL-035: objects a job created and never mounted. `jobApi` reports every result of a call bound to
 * a UI job (`recordJobResult`); the clouds, octrees and meshes it created (`jobObjects.ts`) are kept
 * per job until the job ends (done, failed or cancelled). Then every one that no entity or history
 * step reaches, and that the sweep does not own (never seen reachable), is released: the cloud of a
 * load whose octree build was cancelled, the labelled clone an operator returns beside the split
 * clouds the UI mounts. A result that arrives after its job ended is released at once. So a job must
 * mount what it keeps before it calls `finishJob` / `failJob`.
 *
 * 8.1: something else that keeps native clouds (the pipeline's reusable results) registers itself with
 * `registerNativeHolderSource` and counts as reachable, like the history.
 *
 * After an engine restart (or loss) every id held by an existing entity named an object of the dead
 * process. Such entities are marked stale (`lostItems.ts` shows them as lost) and ignored from then
 * on. Since 12.1a a restarted engine also hands out ids from a new range, so an old id names nothing.
 */
import { ENGINE_RESTARTED_ERROR_PREFIX, ENGINE_UNAVAILABLE_ERROR_PREFIX, type EngineEvent } from '@shared/engineProtocol';
import type { CloudSummary, OctreeMeta } from '@shared/ipc';
import type { NativeHolder, VersionHolder } from './historyStore';
import { useHistoryStore } from './historyStore';
import { useJobStore, type BackgroundJob } from './jobStore';
import { createdObjectsOf, type CreatedObjects } from './jobObjects';
import { useLostItemsStore } from './lostItems';
import { useSceneStore } from './sceneStore';

export interface NativeReleaser {
  removeCloud(cloudId: number): Promise<boolean> | boolean;
  removeOctree(octreeId: number): Promise<boolean> | boolean;
  removeMesh(meshId: number): Promise<boolean> | boolean;
  /** H-28: drops retained cloud versions no undo / redo step reaches. */
  releaseCloudVersions?(cloudId: number, versions: number[]): Promise<number> | number;
  /** Engine lifecycle notices; on `restarted` / `unavailable` existing entities become stale. */
  onEngineEvent?(cb: (ev: EngineEvent) => void): () => void;
}

interface IdSets {
  clouds: Set<number>;
  octrees: Set<number>;
  meshes: Set<number>;
  /** H-28: retained versions per cloud id. */
  versions: Map<number, Set<number>>;
}

const emptySets = (): IdSets => ({ clouds: new Set(), octrees: new Set(), meshes: new Set(), versions: new Map() });

/** Installed engine bridge; null when the sweeper is not running. */
let releaser: NativeReleaser | null = null;
/** Ids seen reachable by the last sweep: the only ones a sweep may release. */
let known: IdSets = emptySets();
let scheduled = false;

/** Entities whose ids belong to a dead engine process (see the header). */
const isStale = (id: string): boolean => useLostItemsStore.getState().ids.has(id);

/** BL-035: objects created by each running job's engine calls, until the job ends. */
let jobObjects = new Map<string, CreatedObjects>();
/**
 * BL-035: every cloud / octree / mesh id the sweep has seen reachable since the engine started, plus
 * those released directly (`releaseNativeNow`). The sweep owns the former (it releases them when
 * they become unreachable) and the latter are gone, so a job never releases either.
 */
let sweepOwned = emptySets();
/** BL-035 review F-02: bumped on every engine restart / loss (`markNativeEntitiesStale`). */
let engineEpoch = 0;

function own(ids: IdSets): void {
  for (const kind of ['clouds', 'octrees', 'meshes'] as const) for (const id of ids[kind]) sweepOwned[kind].add(id);
}

function addHolder(out: IdSets, h: NativeHolder): void {
  if (isStale(h.id)) return;
  if (h.cloudId != null) out.clouds.add(h.cloudId);
  if (h.octreeMeta) out.octrees.add(h.octreeMeta.octreeId);
  if (h.meshId != null) out.meshes.add(h.meshId);
}

function addVersion(out: IdSets, v: VersionHolder): void {
  if (isStale(v.id)) return;
  let set = out.versions.get(v.cloudId);
  if (!set) out.versions.set(v.cloudId, (set = new Set()));
  set.add(v.version);
}

/** Every version an entity shows now (its engine head) or an undo / redo step can restore. */
function forEachVersionHolder(fn: (v: VersionHolder) => void): void {
  for (const ent of Object.values(useSceneStore.getState().entities)) {
    if (ent.cloudId != null && ent.cloudSummary) fn({ id: ent.id, cloudId: ent.cloudId, version: ent.cloudSummary.version });
  }
  const { undoStack, redoStack } = useHistoryStore.getState();
  for (const cmd of undoStack) for (const v of cmd.retainsVersions?.() ?? []) fn(v);
  for (const cmd of redoStack) for (const v of cmd.retainsVersions?.() ?? []) fn(v);
}

export interface NativeHolderSource {
  /** What it keeps now. Holder ids must be new for every object: they mark the dead ones after a restart. */
  holders(): Iterable<NativeHolder>;
  /** The engine that owned them is gone: forget them. */
  engineLost(): void;
}

const holderSources = new Set<NativeHolderSource>();

export function registerNativeHolderSource(source: NativeHolderSource): () => void {
  holderSources.add(source);
  return () => void holderSources.delete(source);
}

/** Call after a source kept or dropped something: records it at once (as a mounted entity) and sweeps. */
export function nativeHoldersChanged(): void {
  if (!releaser) return;
  for (const source of holderSources) {
    for (const h of source.holders()) {
      addHolder(known, h);
      addHolder(sweepOwned, h);
    }
  }
  scheduleSweep();
}

/** Every native id reachable from the scene, the undo / redo history and the registered sources. */
function forEachHolder(fn: (h: NativeHolder) => void): void {
  for (const ent of Object.values(useSceneStore.getState().entities)) fn(ent);
  const { undoStack, redoStack } = useHistoryStore.getState();
  for (const cmd of undoStack) for (const h of cmd.retains?.() ?? []) fn(h);
  for (const cmd of redoStack) for (const h of cmd.retains?.() ?? []) fn(h);
  for (const source of holderSources) for (const h of source.holders()) fn(h);
}

/** Every native id reachable from the scene and the undo / redo history (stale entities excluded). */
export function collectReachableNativeIds(): IdSets {
  const out = emptySets();
  forEachHolder((h) => addHolder(out, h));
  forEachVersionHolder((v) => addVersion(out, v));
  return out;
}

/** Whether the entity's native ids belong to an engine process that is gone. */
export function isNativeEntityStale(entityId: string): boolean {
  return isStale(entityId);
}

/** The engine process was replaced or lost: every entity existing now refers to dead ids. */
export function markNativeEntitiesStale(): void {
  const lost = new Set(useLostItemsStore.getState().ids);
  forEachHolder((h) => lost.add(h.id));
  useLostItemsStore.setState({ ids: lost });
  known = emptySets(); // nothing of the old process can (or may) be released any more
  jobObjects = new Map(); // nor anything a job created there (BL-035)
  sweepOwned = emptySets();
  engineEpoch += 1; // a job-orphan release queued before this names the old engine's ids
  for (const source of holderSources) source.engineLost();
}

function release(kind: keyof IdSets, id: number): void {
  if (!releaser) return;
  const call =
    kind === 'clouds'
      ? () => releaser!.removeCloud(id)
      : kind === 'octrees'
        ? () => releaser!.removeOctree(id)
        : () => releaser!.removeMesh(id);
  void Promise.resolve()
    .then(call)
    .catch((err: unknown) => console.warn(`[nativeResources] release of ${kind} #${id} failed:`, err));
}

function releaseVersions(cloudId: number, versions: number[]): void {
  const api = releaser;
  if (!api?.releaseCloudVersions) return;
  void Promise.resolve()
    .then(() => api.releaseCloudVersions!(cloudId, versions))
    .catch((err: unknown) => console.warn(`[nativeResources] release of cloud #${cloudId} versions failed:`, err));
}

/** Releases every previously reachable id that is no longer reachable. Returns what it released. */
export function sweepNativeResources(): IdSets {
  scheduled = false;
  const reachable = collectReachableNativeIds();
  const released = emptySets();
  for (const kind of ['clouds', 'octrees', 'meshes'] as const) {
    for (const id of known[kind]) {
      if (!reachable[kind].has(id)) {
        released[kind].add(id);
        release(kind, id);
      }
    }
  }
  for (const [cloudId, versions] of known.versions) {
    // A released cloud takes its versions with it.
    if (released.clouds.has(cloudId)) continue;
    const still = reachable.versions.get(cloudId);
    const gone = [...versions].filter((v) => !still?.has(v));
    if (gone.length === 0) continue;
    released.versions.set(cloudId, new Set(gone));
    releaseVersions(cloudId, gone);
  }
  known = reachable;
  own(reachable);
  return released;
}

const isJobActive = (j: BackgroundJob | undefined): boolean => j?.status === 'running' || j?.status === 'cancelling';

/** Whether a job error says the engine that ran its calls was restarted or lost. */
const isEngineGoneError = (error: string | undefined): boolean =>
  !!error &&
  (error.includes(ENGINE_RESTARTED_ERROR_PREFIX.trim()) || error.includes(ENGINE_UNAVAILABLE_ERROR_PREFIX.trim()));

/**
 * BL-035: releases the objects in `created` that were never mounted. Whatever an entity or a
 * history step reaches was mounted on an entity first, and mounting puts it in `sweepOwned`
 * synchronously, so "not owned by the sweep" means "nothing reaches it, nor ever did"; the sweep
 * alone releases the rest (no double release). Runs on a microtask, after the synchronous store
 * updates of the code that ended the job.
 */
function releaseJobOrphans(created: CreatedObjects): void {
  const epoch = engineEpoch;
  queueMicrotask(() => {
    // The engine was replaced meanwhile: these ids name objects of the dead one (review F-02).
    if (!releaser || epoch !== engineEpoch) return;
    for (const kind of ['clouds', 'octrees', 'meshes'] as const) {
      for (const id of created[kind]) if (!sweepOwned[kind].has(id)) release(kind, id);
    }
  });
}

/**
 * BL-035: called by `jobApi` with the result of every engine call bound to UI job `jobId`. Keeps
 * the objects the call created until the job ends; releases them at once if it already has.
 */
export function recordJobResult(jobId: string, method: string, result: unknown): void {
  if (!releaser) return;
  const created = createdObjectsOf(method, result);
  if (!created) return;
  const job = useJobStore.getState().jobs.find((j) => j.id === jobId);
  if (!isJobActive(job)) {
    releaseJobOrphans(created); // nothing mounts a result after its job ended
    return;
  }
  const held = jobObjects.get(jobId);
  if (!held) {
    jobObjects.set(jobId, created);
    return;
  }
  held.clouds.push(...created.clouds);
  held.octrees.push(...created.octrees);
  held.meshes.push(...created.meshes);
}

/** BL-035: the objects recorded for jobs that are still running (for tests and diagnostics). */
export function pendingJobObjects(): ReadonlyMap<string, CreatedObjects> {
  return jobObjects;
}

function scheduleSweep(): void {
  if (scheduled || !releaser) return;
  scheduled = true;
  // Coalesce: a history command changes the scene and then the stacks in one synchronous step.
  queueMicrotask(sweepNativeResources);
}

/**
 * Mounts an octree built for `entityId` (e.g. after an edit). If the entity was deleted while the
 * octree was being built, nothing will ever reference it, so it is released at once (review of
 * 498dc9a, finding 2). Returns whether the entity was updated.
 */
export function mountRebuiltOctree(
  entityId: string,
  cloudSummary: CloudSummary,
  octreeMeta: OctreeMeta
): boolean {
  if (useSceneStore.getState().updateCloudEntityData(entityId, cloudSummary, octreeMeta)) return true;
  releaseNativeNow('octrees', octreeMeta.octreeId);
  return false;
}

/**
 * Releases an object at once, outside the sweep, and marks it handled so the job that created it
 * does not release it again when it ends (BL-035 review F-03).
 */
export function releaseNativeNow(kind: 'clouds' | 'octrees' | 'meshes', id: number): void {
  if (!releaser) return;
  sweepOwned[kind].add(id);
  release(kind, id);
}

/**
 * Starts releasing unreachable native data through `api` (the engine bridge). Returns a function
 * that stops it. Call once at startup.
 */
export function installNativeResourceGc(api: NativeReleaser): () => void {
  releaser = api;
  known = collectReachableNativeIds();
  sweepOwned = emptySets();
  own(known);
  const unsubScene = useSceneStore.subscribe((s, prev) => {
    if (s.entities === prev.entities) return;
    // Record mounted ids synchronously: an entity added and then replaced or removed within the
    // same tick must still be released by the coalesced sweep (review of 498dc9a, finding 1).
    for (const ent of Object.values(s.entities)) {
      addHolder(known, ent);
      addHolder(sweepOwned, ent);
      // A version shown and replaced within the same tick (commit, undo, commit) must be released
      // by the sweep too (review F-06).
      if (ent.cloudId != null && ent.cloudSummary) {
        addVersion(known, { id: ent.id, cloudId: ent.cloudId, version: ent.cloudSummary.version });
      }
    }
    scheduleSweep();
  });
  const unsubHistory = useHistoryStore.subscribe((s, prev) => {
    if (s.undoStack !== prev.undoStack || s.redoStack !== prev.redoStack) scheduleSweep();
  });
  // BL-035: when a job ends, whatever it created and did not mount is released.
  const unsubJobs = useJobStore.subscribe((s, prev) => {
    if (s.jobs === prev.jobs || jobObjects.size === 0) return;
    for (const [jobId, created] of jobObjects) {
      const job = s.jobs.find((j) => j.id === jobId);
      if (isJobActive(job)) continue;
      jobObjects.delete(jobId);
      // Review F-02: a job failed by an engine restart / loss names objects of the dead engine. The
      // new engine's port can be attached (and the job failed) before the 'restarted' notice
      // reaches `markNativeEntitiesStale`, and the new engine reuses ids: release nothing.
      if (job && isEngineGoneError(job.error)) continue;
      releaseJobOrphans(created);
    }
  });
  const unsubEngine = api.onEngineEvent?.(() => markNativeEntitiesStale()) ?? (() => {});
  return () => {
    unsubScene();
    unsubHistory();
    unsubJobs();
    unsubEngine();
    releaser = null;
    known = emptySets();
    useLostItemsStore.setState({ ids: new Set() });
    jobObjects = new Map();
    sweepOwned = emptySets();
    scheduled = false;
  };
}
