/**
 * H-28 / ADR-0002 §4: native edits of a cloud are undoable.
 *
 * An in-place edit (normals, geometric features, SF calculator, C2C / C2M / M3C2 distances, a
 * baked transform, ICP / point-pair alignment) commits a new registry version natively, and the
 * registry retains the version it replaced. `commitCloudEdit` mounts the result on the entity and
 * records a history command whose undo / redo move the native head between those two versions
 * (`restoreCloudVersion`, O(1), no point data copied) and remount the matching summary and octree.
 *
 * The command keeps both octrees (`retains`) and both versions (`retainsVersions`) reachable; the
 * H-07 sweep releases them once the command leaves the history. The native RAM budget may evict a
 * retained version earlier: undoing that step then logs an error and leaves the cloud as it is.
 */
import type { CloudSummary, LabeledPoint, OctreeMeta } from '@shared/ipc';
import { displayOffset, entityDeltaFromDisplay } from '@engine/scene/sceneFrame';
import { useHistoryStore, type NativeHolder } from '../stores/historyStore';
import { isNativeEntityStale, mountRebuiltOctree } from '../stores/nativeResources';
import { entityGlobalShift, IDENTITY_MAT4, invertAffineMat4, multiplyMat4RowMajor, useSceneStore } from '../stores/sceneStore';

interface CloudState {
  cloudSummary: CloudSummary;
  octreeMeta: OctreeMeta | null;
  /**
   * 10.13 L3: the per-point target labels (global coordinates) of this version. A baked transform
   * moves them, so undo / redo must restore them with the points. Undefined = keep what is shown.
   */
  labels?: LabeledPoint[];
  /** BL-086: the entity transform that goes with this version, when the edit baked it into the points. */
  transform?: number[];
}

/** The engine call undo / redo make (the bridge in the app, a stub in tests). */
export type RestoreCloudVersion = (cloudId: number, version: number) => Promise<CloudSummary>;

let restoreImpl: RestoreCloudVersion | null = null;

/** Tests inject the engine call; the app uses `window.cnori`. */
export function setRestoreCloudVersion(fn: RestoreCloudVersion | null): void {
  restoreImpl = fn;
  engineHeads.clear();
}

function restoreCall(): RestoreCloudVersion {
  return restoreImpl ?? ((cloudId, version) => window.cnori.restoreCloudVersion(cloudId, version));
}

/**
 * What the engine holds for an entity's cloud, as far as the UI knows: the state its last commit or
 * its last successful restore left, and a counter of undo / redo moves. When a restore fails, only
 * the latest move remounts `confirmed`, so replies to earlier moves cannot leave the display on a
 * version the engine does not hold (review F-08).
 *
 * Keyed by entity id, not cloud id: an engine restart reuses cloud ids (review F-09). Entries of
 * entities that left the scene are pruned on the next commit; a step that brings one back starts
 * from the state it shows.
 */
interface EngineHead {
  confirmed: CloudState;
  moves: number;
}
const engineHeads = new Map<string, EngineHead>();

/** Number of tracked entities (tests). */
export function trackedEngineHeadCount(): number {
  return engineHeads.size;
}

function pruneEngineHeads(): void {
  const entities = useSceneStore.getState().entities;
  for (const id of [...engineHeads.keys()]) if (!entities[id]) engineHeads.delete(id);
}

/**
 * BL-086: the entity transform left over once `baked` is in the points: the identity, unless the
 * entity was moved again while the edit ran. That later move, `current · baked⁻¹`, stays; an edit
 * may also have changed the global shift, so it is expressed against the new one.
 */
export function transformAfterBake(
  current: readonly number[],
  baked: readonly number[],
  shiftBefore: readonly [number, number, number] = [0, 0, 0],
  shiftAfter: readonly [number, number, number] = [0, 0, 0]
): number[] {
  const inverse = current.every((v, i) => v === baked[i]) ? null : invertAffineMat4([...baked]);
  if (!inverse) return [...IDENTITY_MAT4];
  return entityDeltaFromDisplay(multiplyMat4RowMajor(current, inverse), displayOffset(shiftAfter, shiftBefore));
}

/**
 * Mounts the result of a native edit on `entityId` and records it as an undoable step. `after` is
 * the cloud summary the edit returned and, when the edit rebuilt it, the new octree. Returns false
 * when the entity was deleted while the edit ran (a rebuilt octree is then released at once).
 *
 * BL-086: an edit that moves the points passes `bakedTransform`, the entity transform it was given
 * (`applyTransformToCloud`, ICP, TargetID). It is in the points now, so the entity goes back to the
 * identity in the same step, and undo brings it back together with the old points.
 */
export function commitCloudEdit(
  entityId: string,
  label: string,
  after: { cloudSummary: CloudSummary; octreeMeta?: OctreeMeta; labels?: LabeledPoint[]; bakedTransform?: readonly number[] }
): boolean {
  const scene = useSceneStore.getState();
  const ent = scene.entities[entityId];
  if (!ent || ent.kind !== 'pointcloud' || ent.cloudId === null) {
    if (after.octreeMeta) mountRebuiltOctree(entityId, after.cloudSummary, after.octreeMeta);
    return false;
  }
  const cloudId = ent.cloudId;
  const next: CloudState = {
    cloudSummary: after.cloudSummary,
    octreeMeta: after.octreeMeta ?? ent.octreeMeta,
    labels: after.labels ?? ent.labels,
  };
  if (after.bakedTransform) {
    const shiftAfter = after.octreeMeta?.globalShift ?? after.cloudSummary.globalShift;
    next.transform = transformAfterBake(ent.transform, after.bakedTransform, entityGlobalShift(ent), shiftAfter);
  }
  if (!ent.cloudSummary || ent.cloudSummary.version === after.cloudSummary.version) {
    // Nothing to go back to (no summary known, or the edit committed no new version).
    scene.updateCloudEntityData(entityId, next.cloudSummary, next.octreeMeta ?? undefined, next.labels, next.transform);
    return true;
  }
  const before: CloudState = {
    cloudSummary: ent.cloudSummary,
    octreeMeta: ent.octreeMeta,
    labels: ent.labels,
    transform: next.transform && [...ent.transform],
  };
  // The engine head is `next` now; a reply to an older move must not change the display.
  pruneEngineHeads();
  engineHeads.set(entityId, { confirmed: next, moves: (engineHeads.get(entityId)?.moves ?? 0) + 1 });

  const show = (s: CloudState) =>
    useSceneStore.getState().updateCloudEntityData(entityId, s.cloudSummary, s.octreeMeta ?? undefined, s.labels, s.transform);
  /**
   * Shows `s` and moves the engine head to it. If the engine cannot (the version was evicted under
   * the RAM budget), shows what the engine still holds, so the next edit is not shown on the wrong
   * data.
   */
  const move = (s: CloudState, current: CloudState, verb: string) => {
    if (isNativeEntityStale(entityId)) {
      // The engine that held this cloud is gone and its id may now name another cloud: never send
      // it (review F-09). The step's data cannot come back.
      useSceneStore
        .getState()
        .log('error', `${verb} "${label}" is not possible: the native engine restarted and this step's point data was lost.`, {
          title: `${verb} is not possible for this step`,
          message: 'The processing engine was restarted, so the earlier points are gone. Open the file again to start over.',
        });
      return;
    }
    let head = engineHeads.get(entityId);
    if (!head) {
      // Untracked (pruned while the entity was deleted): the engine holds what the entity shows,
      // which an earlier failed undo may have left different from this step's states (review F-10).
      const shown = useSceneStore.getState().entities[entityId];
      const confirmed: CloudState =
        shown && shown.kind === 'pointcloud' && shown.cloudSummary
          ? { cloudSummary: shown.cloudSummary, octreeMeta: shown.octreeMeta, labels: shown.labels }
          : current;
      engineHeads.set(entityId, (head = { confirmed, moves: 0 }));
    }
    const seq = ++head.moves;
    show(s);
    // Sent before this returns (review F-03): the RPC port keeps call order, so an engine call made
    // right after undo() / redo() reads the restored head. The swap itself is O(1) in the engine.
    let reply: Promise<CloudSummary>;
    try {
      reply = Promise.resolve(restoreCall()(cloudId, s.cloudSummary.version));
    } catch (err) {
      reply = Promise.reject(err);
    }
    reply.then(
      () => {
        const h = engineHeads.get(entityId);
        if (h) h.confirmed = s;
      },
      (err: unknown) => {
        const h = engineHeads.get(entityId);
        // The step did not happen in the engine, so a transform it brought goes back too.
        if (h && h.moves === seq) show({ ...h.confirmed, transform: current.transform });
        useSceneStore.getState().log('error', `${verb} "${label}" failed: ${err instanceof Error ? err.message : String(err)}`);
      }
    );
  };
  const holder = (s: CloudState): NativeHolder => ({ id: entityId, cloudId, octreeMeta: s.octreeMeta });

  let first = true;
  useHistoryStore.getState().executeCommand({
    label,
    execute: () => {
      if (first) {
        first = false; // the engine head is already `next`
        show(next);
      } else {
        move(next, before, 'Redo');
      }
    },
    undo: () => move(before, next, 'Undo'),
    retains: () => [holder(before), holder(next)],
    retainsVersions: () => [
      { id: entityId, cloudId, version: before.cloudSummary.version },
      { id: entityId, cloudId, version: next.cloudSummary.version },
    ],
  });
  return true;
}
