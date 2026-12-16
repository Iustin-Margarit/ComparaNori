/**
 * 10.12 P2-9: held WASD/QE fly keys, kept apart from the engine so the rules are testable.
 * - A key released while the window has no focus never sends keyup, so the camera kept flying
 *   after Alt+Tab: `clear()` runs on window blur and when the page is hidden.
 * - Shift speeds flying up 3x. It was read from the held-key set, which never held 'shift'.
 * - The transform gizmo owns G/R/S, so it switches fly keys off (`setEnabled(false)`); before,
 *   pressing S to scale also flew the camera backwards.
 */
export const FLY_KEYS: ReadonlySet<string> = new Set(['w', 'a', 's', 'd', 'q', 'e']);
export const FLY_BOOST = 3.0;

export interface FlyKeyEventLike {
  key: string;
  shiftKey?: boolean;
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
  target?: unknown;
}

function isTextEntryTarget(target: unknown): boolean {
  const t = target as { tagName?: string; isContentEditable?: boolean } | null | undefined;
  const tag = t?.tagName?.toUpperCase();
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || !!t?.isContentEditable;
}

export class FlyKeyState {
  private readonly held = new Set<string>();
  private shift = false;
  private enabled = true;

  /** True while any fly key is held (the render loop keeps drawing). */
  get active(): boolean {
    return this.held.size > 0;
  }

  isHeld(key: string): boolean {
    return this.held.has(key.toLowerCase());
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    if (!enabled) this.clear();
  }

  keyDown(e: FlyKeyEventLike): void {
    this.shift = !!e.shiftKey;
    if (!this.enabled || isTextEntryTarget(e.target)) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (FLY_KEYS.has(k)) this.held.add(k);
  }

  keyUp(e: FlyKeyEventLike): void {
    this.shift = !!e.shiftKey;
    this.held.delete(e.key.toLowerCase());
  }

  clear(): void {
    this.held.clear();
    this.shift = false;
  }

  /** Per-axis direction (-1, 0, 1) and the speed multiplier. */
  axes(): { fwd: number; right: number; up: number; boost: number } {
    const h = this.held;
    return {
      fwd: (h.has('w') ? 1 : 0) - (h.has('s') ? 1 : 0),
      right: (h.has('d') ? 1 : 0) - (h.has('a') ? 1 : 0),
      up: (h.has('e') ? 1 : 0) - (h.has('q') ? 1 : 0),
      boost: this.shift ? FLY_BOOST : 1.0,
    };
  }
}
