import { useMemo } from 'react';
import { isLostItem, lostReason, useLostItemsStore } from '@ui/stores/lostItems';
import {
  isEntityEffectivelyVisible,
  useSceneStore,
  type SceneEntity,
} from '@ui/stores/sceneStore';

export type ActiveCloudTargetStatus = 'ready' | 'hidden' | 'verifying' | 'lost' | 'none';

export interface ActiveCloudTarget {
  status: ActiveCloudTargetStatus;
  entity: SceneEntity | null;
  /** True only when a selected point cloud is effectively visible and usable for the operator. */
  canRun: boolean;
  /** Human-readable block reason when !canRun. */
  reason?: string;
}

export interface ActiveCloudTargetOptions {
  /** Allow octree-only clouds without native in-memory SoA data (e.g. octree-level subsampling). */
  allowOctreeOnly?: boolean;
}

/**
 * 10.6 review #2: Single shared active-cloud selector used by ALL workbench headers and
 * `*SelectedAction` operators. Strictly selection-only (zero silent fallback to the first cloud
 * in the scene) and explicitly refuses hidden or still-verifying targets.
 */
export function resolveActiveCloudTarget(
  entities: Record<string, SceneEntity>,
  selectedIds: readonly string[],
  options: ActiveCloudTargetOptions = {}
): ActiveCloudTarget {
  const ent =
    selectedIds
      .map((id) => entities[id])
      .find((e): e is SceneEntity => e?.kind === 'pointcloud') ?? null;

  if (!ent) {
    return {
      status: 'none',
      entity: null,
      canRun: false,
      reason: 'Select a visible point cloud in the DB Tree.',
    };
  }

  if (!isEntityEffectivelyVisible(entities, ent.id)) {
    return {
      status: 'hidden',
      entity: ent,
      canRun: false,
      reason: `"${ent.name}" is hidden. Show it in the DB Tree before running operators.`,
    };
  }

  if (isLostItem(ent)) return { status: 'lost', entity: ent, canRun: false, reason: lostReason(ent.name) };

  if (!options.allowOctreeOnly && ent.cloudId === null) {
    if (ent.octreeMeta !== null) {
      return {
        status: 'verifying',
        entity: ent,
        canRun: false,
        reason: `"${ent.name}" is still verifying or view-only (.cnori).`,
      };
    }
    return {
      status: 'none',
      entity: null,
      canRun: false,
      reason: `"${ent.name}" has no native point data loaded.`,
    };
  }

  if (options.allowOctreeOnly && ent.cloudId === null && ent.octreeMeta === null) {
    return {
      status: 'none',
      entity: null,
      canRun: false,
      reason: `"${ent.name}" has no octree or native data loaded.`,
    };
  }

  return {
    status: 'ready',
    entity: ent,
    canRun: true,
  };
}

/** React hook twin of `resolveActiveCloudTarget` so panel headers always match action targets. */
export function useActiveCloudTarget(options?: ActiveCloudTargetOptions): ActiveCloudTarget {
  const entities = useSceneStore((s) => s.entities);
  const selectedIds = useSceneStore((s) => s.selectedIds);
  const lostIds = useLostItemsStore((s) => s.ids);
  const allowOctreeOnly = Boolean(options?.allowOctreeOnly);
  return useMemo(
    () => resolveActiveCloudTarget(entities, selectedIds, { allowOctreeOnly }),
    [entities, selectedIds, allowOctreeOnly, lostIds]
  );
}
