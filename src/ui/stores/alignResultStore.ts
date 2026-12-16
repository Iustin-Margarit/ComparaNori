import { create } from 'zustand';
import type { PointPairAlignResult } from '@shared/ipc';

/**
 * 10.13 L3 follow-up: the last alignment result outlives the Align panel. The panel unmounts when
 * the user opens another operator or closes the dock, and Auto-Match moves the aligned targets
 * onto the reference, so a re-run solves the identity: a lost report meant the scan could no longer
 * be aligned ("Apply to cloud…" was gone). Kept here, it is still there when the panel comes back.
 */
interface AlignResultState {
  result: PointPairAlignResult | null;
  /** Entity ids of the reference and aligned target clouds the result was solved from. */
  refTargetId: string;
  aliTargetId: string;
  /**
   * Entities this result moved, with the cloud version the move committed. A cloud counts as moved
   * only while it still shows that version, so undoing the move offers it again and redo hides it.
   */
  applied: Record<string, number>;
  /** Entities the result moved with its inverse (onto the aligned side); absent = forward. */
  inverted: Record<string, boolean>;
  setResult: (
    result: PointPairAlignResult | null,
    pair?: { refTargetId: string; aliTargetId: string },
    applied?: Record<string, number>
  ) => void;
  markApplied: (id: string, version: number, inverse?: boolean) => void;
  /** 11.0 review S-03: entity `id` is no longer moved by this result (it was moved back). */
  forgetApplied: (id: string) => void;
}

/** 11.0 review S-02: the store's data, for an undo step to put back. */
export type AlignResultSnapshot = Pick<AlignResultState, 'result' | 'refTargetId' | 'aliTargetId' | 'applied' | 'inverted'>;

export function snapshotAlignResult(): AlignResultSnapshot {
  const { result, refTargetId, aliTargetId, applied, inverted } = useAlignResultStore.getState();
  return { result, refTargetId, aliTargetId, applied, inverted };
}

export function restoreAlignResult(snap: AlignResultSnapshot): void {
  useAlignResultStore.setState({ ...snap });
}

export const useAlignResultStore = create<AlignResultState>((set) => ({
  result: null,
  refTargetId: '',
  aliTargetId: '',
  applied: {},
  inverted: {},
  setResult: (result, pair, applied = {}) =>
    set({ result, refTargetId: pair?.refTargetId ?? '', aliTargetId: pair?.aliTargetId ?? '', applied, inverted: {} }),
  markApplied: (id, version, inverse = false) =>
    set((s) => ({ applied: { ...s.applied, [id]: version }, inverted: { ...s.inverted, [id]: inverse } })),
  forgetApplied: (id) =>
    set((s) => {
      const applied = { ...s.applied };
      const inverted = { ...s.inverted };
      delete applied[id];
      delete inverted[id];
      return { applied, inverted };
    }),
}));

/** True while entity `id` still shows the version this result's move committed. */
export function isAlignApplied(
  applied: Record<string, number>,
  id: string,
  shownVersion: number | undefined
): boolean {
  return id in applied && shownVersion !== undefined && applied[id] === shownVersion;
}

const stem = (name: string) => name.toLowerCase().replace(/\.[a-z0-9]+$/, '').trim();

/**
 * The scan a target cloud belongs to, by name: `sw2-pc` / `sw2_targets` / `sw2 pc.txt` → `sw2`.
 * The longest scan name that prefixes the target name before a separator wins; '' when none does.
 */
export function scanForTargets(
  targetName: string,
  clouds: ReadonlyArray<{ id: string; name: string }>,
  targetId?: string
): string {
  const t = stem(targetName);
  let best = '';
  let bestLen = 0;
  for (const c of clouds) {
    if (c.id === targetId) continue;
    const s = stem(c.name);
    if (s.length === 0 || s.length >= t.length || !t.startsWith(s)) continue;
    if (!/[-_ .]/.test(t[s.length])) continue;
    if (s.length > bestLen) {
      best = c.id;
      bestLen = s.length;
    }
  }
  return best;
}

/**
 * True when `mat` is the alignment result's matrix as text round-trips it (6 decimals): a matrix
 * copied from the report or filled in by "Last Alignment" and applied with Ctrl+T counts as
 * applying the result, so the Align panel stops offering that cloud.
 */
export function isAlignTransform(mat: readonly number[] | null, result: PointPairAlignResult | null): boolean {
  if (!mat || !result?.ok || mat.length !== 16 || result.transform.length !== 16) return false;
  return mat.every((v, i) => Math.abs(v - result.transform[i]) <= 1e-5);
}
