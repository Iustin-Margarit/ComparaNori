/**
 * 12.1a: clouds and meshes whose data was in a processing engine that crashed. Their picture is
 * still on screen, but there is nothing behind it to edit, measure or save. `nativeResources` adds
 * ids here when the engine goes; an item leaves only by being reopened (as a new item) or deleted.
 */
import { create } from 'zustand';
import type { SceneEntity } from './sceneStore';

interface LostItemsState {
  /** Ids of everything that existed when an engine went, folders and polylines included. */
  ids: ReadonlySet<string>;
}

export const useLostItemsStore = create<LostItemsState>(() => ({ ids: new Set<string>() }));

/** Only clouds and meshes live in the engine; folders and polylines survive its crash. */
export function isLostItem(ent: SceneEntity | null | undefined, ids = useLostItemsStore.getState().ids): boolean {
  return !!ent && (ent.kind === 'pointcloud' || ent.kind === 'mesh') && ids.has(ent.id);
}

export const lostReason = (name: string): string =>
  `"${name}" was lost when the processing engine crashed. Reopen its file to keep working with it.`;
