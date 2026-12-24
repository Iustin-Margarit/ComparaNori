import { isLostItem } from '@ui/stores/lostItems';
import { isEntityEffectivelyVisible, type SceneEntity } from '@ui/stores/sceneStore';

/**
 * 10.12 P1-2: Align / ICP / Compare pick two entities (reference + compared/aligned). The same
 * rules as `resolveActiveCloudTarget` apply: hidden entities are never offered, and nothing is
 * guessed from scene order when the choice is ambiguous. Defaults come from the selection.
 *
 * `lostIds` is asked for, not read here: an engine crash changes `useLostItemsStore` and not
 * `entities`, so a panel has to subscribe to it or it keeps offering what is gone.
 */

/** Visible point clouds with native data, in scene order. */
export function operatorClouds(entities: Record<string, SceneEntity>, lostIds: ReadonlySet<string>): SceneEntity[] {
  return Object.values(entities).filter(
    (e) => e.kind === 'pointcloud' && e.cloudId !== null && !isLostItem(e, lostIds) && isEntityEffectivelyVisible(entities, e.id)
  );
}

/** Visible meshes with native data, in scene order. */
export function operatorMeshes(entities: Record<string, SceneEntity>, lostIds: ReadonlySet<string>): SceneEntity[] {
  return Object.values(entities).filter(
    (e) => e.kind === 'mesh' && e.meshId != null && !isLostItem(e, lostIds) && isEntityEffectivelyVisible(entities, e.id)
  );
}

export interface PairChoice {
  /** Reference side ('' = none chosen). */
  ref: string;
  /** Compared / aligned side ('' = none chosen). */
  target: string;
}

/** The single remaining candidate, or '' when there is none or more than one. */
function onlyOther(pool: readonly string[], exclude: string): string {
  const rest = pool.filter((id) => id !== exclude);
  return rest.length === 1 ? rest[0] : '';
}

/**
 * Resolves the pair shown in the two pickers.
 * - A user choice stays while it is still a candidate (visible, loaded); otherwise it is dropped.
 * - Missing sides come from the selection: first selected = reference, second = compared.
 *   With one selected entity it becomes the compared side.
 * - A side is filled from the candidates only when exactly one choice is left.
 */
export function resolvePair(
  candidateIds: readonly string[],
  selectedIds: readonly string[],
  chosen: PairChoice
): PairChoice {
  const valid = new Set(candidateIds);
  let ref = valid.has(chosen.ref) ? chosen.ref : '';
  let target = valid.has(chosen.target) ? chosen.target : '';
  const sel = selectedIds.filter((id) => valid.has(id));

  if (!ref && !target) {
    if (sel.length >= 2) {
      ref = sel[0];
      target = sel[1];
    } else if (sel.length === 1) {
      target = sel[0];
    } else if (candidateIds.length === 2) {
      ref = candidateIds[0];
      target = candidateIds[1];
    }
  }
  if (!ref && target) {
    ref = onlyOther(sel, target) || onlyOther(candidateIds, target);
  }
  if (!target && ref) {
    target = onlyOther(sel, ref) || onlyOther(candidateIds, ref);
  }
  return { ref, target };
}

/** Resolves a single-entity picker (e.g. the C2M mesh): user choice, else selection, else the only one. */
export function resolveSingle(
  candidateIds: readonly string[],
  selectedIds: readonly string[],
  chosen: string
): string {
  if (candidateIds.includes(chosen)) return chosen;
  const sel = selectedIds.find((id) => candidateIds.includes(id));
  if (sel) return sel;
  return candidateIds.length === 1 ? candidateIds[0] : '';
}

/**
 * The two surfaces of a 2.5D volume. A choice stays while it is still offered; otherwise the ground is
 * a CSF ground cloud ("*_Ground", 11.0 review U-10.7) or the first one, and the ceiling the first other.
 */
export function resolveVolumePair(
  clouds: ReadonlyArray<Pick<SceneEntity, 'id' | 'name'>>,
  chosen: { ground: string; ceil: string }
): { ground: string; ceil: string } {
  const offered = (id: string): string => (clouds.some((c) => c.id === id) ? id : '');
  const first = clouds[0]?.id ?? '';
  const ground = offered(chosen.ground) || clouds.find((c) => /_ground$/i.test(c.name))?.id || first;
  return { ground, ceil: offered(chosen.ceil) || clouds.find((c) => c.id !== ground)?.id || first };
}

/** A pair can run only when both sides are chosen and distinct. */
export function isPairRunnable(p: PairChoice): boolean {
  return p.ref !== '' && p.target !== '' && p.ref !== p.target;
}

/**
 * Why a pair operator cannot run yet, in words a first-time user understands ('' when it can).
 * Shown under a disabled run button, so a dim button always comes with its reason.
 */
export function pairBlockedReason(
  p: PairChoice,
  candidateCount: number,
  refWord: string,
  targetWord: string
): string {
  if (isPairRunnable(p)) return '';
  if (candidateCount < 2) return 'Load at least two visible clouds first. Hidden clouds are not offered.';
  if (p.ref === '' && p.target === '') return `Choose the ${refWord} and the ${targetWord} above.`;
  if (p.ref === '') return `Choose the ${refWord} above.`;
  if (p.target === '') return `Choose the ${targetWord} above.`;
  return `The ${refWord} and the ${targetWord} must be different clouds.`;
}
