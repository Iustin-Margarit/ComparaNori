/**
 * H-19: render on demand. The rAF loop keeps running (it is cheap), but a frame is rendered only
 * when something visible changed: the camera / viewport (compared by signature), an explicit
 * invalidation (tiles arrived, layers / settings / tools changed, mesh uploaded), or continuous
 * input (keyboard fly). An idle viewport does no GPU work.
 */
export class FrameScheduler {
  private dirty = true;
  private lastSig: Float64Array | null = null;
  renderedFrames = 0;
  skippedFrames = 0;
  /** Whether the camera or viewport was different at the last call (the view is moving). */
  viewChanged = false;
  /** Why frames were rendered (diagnostics). */
  readonly reasons = { invalidated: 0, viewChanged: 0, continuous: 0 };

  /** Told about every `invalidate`, so that a resting loop starts again. */
  onInvalidate: (() => void) | null = null;

  invalidate(): void {
    this.dirty = true;
    this.onInvalidate?.();
  }

  /** Decides for this rAF tick; `sig` describes everything the camera / viewport contributes. */
  shouldRender(sig: ArrayLike<number>, continuous: boolean): boolean {
    let changed = this.lastSig === null || this.lastSig.length !== sig.length;
    if (!changed) {
      const last = this.lastSig as Float64Array;
      for (let i = 0; i < sig.length; ++i) {
        if (last[i] !== sig[i]) {
          changed = true;
          break;
        }
      }
    }
    if (changed) {
      if (!this.lastSig || this.lastSig.length !== sig.length) this.lastSig = new Float64Array(sig.length);
      this.lastSig.set(sig);
    }
    this.viewChanged = changed;
    const render = this.dirty || changed || continuous;
    if (this.dirty) this.reasons.invalidated += 1;
    else if (changed) this.reasons.viewChanged += 1;
    else if (continuous) this.reasons.continuous += 1;
    this.dirty = false;
    if (render) this.renderedFrames += 1;
    else this.skippedFrames += 1;
    return render;
  }
}
